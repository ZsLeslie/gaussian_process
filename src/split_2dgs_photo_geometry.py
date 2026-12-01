"""Adaptively subdivide 2D Gaussian disks on their original tangent planes."""

import math

import numpy as np
from scipy.spatial.transform import Rotation

from render_2dgs_mapping import MIN_ALPHA


# Child standard deviation relative to its tangent cell width. The small overlap
# prevents holes while letting the rendered view resolve the samples individually.
CELL_SIGMA = 0.62
COARSE_CELL_WIDTH = 0.66  # Units of the parent standard deviation.


def _opacity_curve():
    """Convert desired ray opacity into peak alpha on a uniform child lattice."""
    peaks = np.linspace(0.0, 0.99, 2049)
    offsets = np.arange(-3, 4, dtype=np.float64)
    footprint = np.exp(-(offsets[:, None] ** 2 + offsets[None, :] ** 2) / (2 * CELL_SIGMA**2)).ravel()
    neighbors = peaks[:, None] * footprint
    neighbors[neighbors < MIN_ALPHA] = 0.0
    return 1.0 - np.prod(1.0 - neighbors, axis=1), peaks


def _child_opacity(alpha, sizes, local_cam, tangent_cam, matrix, curve):
    """Account for the rasterizer's screen-space minimum when cells get small."""
    composed_levels, peak_levels = curve
    peak = np.interp(alpha, composed_levels, peak_levels)
    projected = local_cam @ matrix.T
    depth = local_cam[:, 2, None, None]
    directions = (matrix @ tangent_cam)[:2]
    differential = (directions[None] - projected[:, :2, None] * tangent_cam[None, 2, :] / depth) / depth
    step = differential * (sizes[:, None, :] / CELL_SIGMA)
    sigma2 = 0.5  # Screen-space floor variance in the preview rasterizer.
    variance = np.linalg.svd(step * CELL_SIGMA, compute_uv=False)[:, 1] ** 2
    low_pass = np.flatnonzero(variance < sigma2)
    offsets = np.arange(-5, 6, dtype=np.float64)
    u, v = np.meshgrid(offsets, offsets, indexing="xy")
    grid = np.column_stack((u.ravel(), v.ravel()))
    physical = np.exp(-0.5 * np.sum(grid**2, axis=1) / CELL_SIGMA**2)
    for start in range(0, len(low_pass), 2048):
        ids = low_pass[start:start + 2048]
        pixel_offset = grid @ step[ids].transpose(0, 2, 1)
        screen = np.exp(-np.sum(pixel_offset**2, axis=2))
        footprint = np.maximum(physical, screen)
        lower = np.zeros(len(ids))
        upper = np.minimum(0.99, peak[ids] + 1e-3)
        for _ in range(15):
            trial = 0.5 * (lower + upper)
            samples = trial[:, None] * footprint
            samples[samples < MIN_ALPHA] = 0.0
            too_opaque = 1.0 - np.prod(1.0 - samples, axis=1) >= alpha[ids]
            lower = np.where(too_opaque, lower, trial)
            upper = np.where(too_opaque, trial, upper)
        peak[ids] = upper
    return peak


def _mask_index(mask, pixels):
    """Make a summed-area index, optionally over one parent's sparse mask."""
    if pixels is None:
        local = mask
        left, top = 0, 0
    else:
        xy = np.asarray(pixels)
        if xy.ndim != 2 or xy.shape[1] != 2 or not np.isfinite(xy).all():
            raise ValueError("parent mask pixels must be a finite N×2 array")
        if not len(xy):
            return None
        if np.any(xy != np.rint(xy)):
            raise ValueError("parent mask coordinates must be integer pixel centers")
        xy = xy.astype(np.int64)
        if (np.any(xy < 0) or np.any(xy[:, 0] >= mask.shape[1]) or np.any(xy[:, 1] >= mask.shape[0])):
            raise ValueError("parent mask coordinates lie outside the image")
        xy = xy[mask[xy[:, 1], xy[:, 0]]]
        if not len(xy):
            return None
        left, top = xy.min(axis=0)
        right, bottom = xy.max(axis=0) + 1
        local = np.zeros((bottom - top, right - left), dtype=bool)
        local[xy[:, 1] - top, xy[:, 0] - left] = True
    table = np.zeros((local.shape[0] + 1, local.shape[1] + 1), dtype=np.int32)
    table[1:, 1:] = local.cumsum(axis=0, dtype=np.int32).cumsum(axis=1, dtype=np.int32)
    return table, np.array([left, top], dtype=np.int64)


def _project_corners(rectangles, center, tangent, matrix):
    u0, v0, u1, v1 = rectangles.T
    corners = np.stack((
        np.column_stack((u0, v0)),
        np.column_stack((u1, v0)),
        np.column_stack((u0, v1)),
        np.column_stack((u1, v1)),
    ), axis=1)
    camera_xyz = corners @ tangent.T + center
    return (camera_xyz @ matrix.T)[..., :2] / camera_xyz[..., 2, None]


def _mask_overlap(corners, index):
    table, origin = index
    corners = corners - origin
    # Query pixel centers plus half a pixel of footprint at each boundary.
    extent = np.array([table.shape[1] - 1, table.shape[0] - 1])
    left, top = np.ceil(np.clip(corners.min(axis=1) - 0.5, 0, extent)).astype(np.int64).T
    right, bottom = np.floor(np.clip(corners.max(axis=1) + 0.5, -1, extent - 1)).astype(np.int64).T + 1
    return table[bottom, right] - table[top, right] - table[bottom, left] + table[top, left] > 0


def _cell_sigmas(corners):
    """Conservative sample scale from the two projected edges along each axis."""
    edges_u = np.maximum(np.linalg.norm(corners[:, 1] - corners[:, 0], axis=1),
                         np.linalg.norm(corners[:, 3] - corners[:, 2], axis=1))
    edges_v = np.maximum(np.linalg.norm(corners[:, 2] - corners[:, 0], axis=1),
                         np.linalg.norm(corners[:, 3] - corners[:, 1], axis=1))
    return CELL_SIGMA * np.column_stack((edges_u, edges_v))


def _split_axis(cells, split, axis):
    selected = cells[split]
    lower, upper = selected.copy(), selected.copy()
    midpoint = 0.5 * (selected[:, axis] + selected[:, axis + 2])
    lower[:, axis + 2] = midpoint
    upper[:, axis] = midpoint
    return np.concatenate((cells[~split], lower, upper), axis=0)


def _split_cells(cells, by_axis):
    along_u = by_axis[:, 0]
    along_v = by_axis[:, 1]
    # Follow the same row order as the first split, duplicating the v decision.
    split_v = np.concatenate((along_v[~along_u], along_v[along_u], along_v[along_u]))
    return _split_axis(_split_axis(cells, along_u, 0), split_v, 1)


def _inside_support(cells, radius):
    lower, upper = cells[:, :2], cells[:, 2:]
    nearest = np.maximum(np.maximum(lower, -upper), 0.0)
    return np.sum(nearest**2, axis=1) <= radius**2


def _split_disk(center, tangent, opacity, matrix, index, near, target, budget):
    if index is None or opacity <= MIN_ALPHA:
        return None, "unaffected"
    radius = math.sqrt(2.0 * math.log(opacity / MIN_ALPHA))
    # Rays can intersect the near plane inside the square. Refusal leaves the
    # old splat intact in this uncommon case rather than creating a giant patch.
    if center[2] - radius * np.sum(np.abs(tangent[2])) <= near:
        return None, "near_plane"
    boundary = np.array([[-radius, -radius, radius, radius]])
    if not _mask_overlap(_project_corners(boundary, center, tangent, matrix), index)[0]:
        return None, "unaffected"

    # Leave already-fine original splats intact.
    projected_center = (matrix @ center)[:2] / center[2]
    projected_tangent = ((matrix @ tangent)[:2] - projected_center[:, None] * tangent[2]) / center[2]
    projected_sigma = np.linalg.norm(projected_tangent, axis=0)
    if projected_sigma.max() <= target:
        return None, "already_fine"

    n = math.ceil(2.0 * radius / COARSE_CELL_WIDTH)
    edges = np.linspace(-radius, radius, n + 1)
    u, v = np.meshgrid(np.arange(n), np.arange(n), indexing="xy")
    active = np.column_stack((edges[u.ravel()], edges[v.ravel()], edges[u.ravel() + 1], edges[v.ravel() + 1]))
    finished = []
    finished_count = 0
    fine_peak = 0.0
    refined = False
    for _ in range(24):
        active = active[_inside_support(active, radius)]
        if not len(active):
            break
        image_corners = _project_corners(active, center, tangent, matrix)
        touches = _mask_overlap(image_corners, index)
        image_sigma = _cell_sigmas(image_corners)
        refine = touches[:, None] & (image_sigma > target)
        chosen = refine.any(axis=1)
        keep = ~chosen
        if keep.any():
            finished.append(active[keep])
            finished_count += int(keep.sum())
            active_fine = keep & touches
            if active_fine.any():
                fine_peak = max(fine_peak, float(image_sigma[active_fine].max()))
        if finished_count > budget:
            return None, "budget"
        if not chosen.any():
            break
        refined = True
        child_count = np.sum(2 ** refine[chosen].sum(axis=1))
        if finished_count + child_count > budget:
            return None, "budget"
        active = _split_cells(active[chosen], refine[chosen])
    else:
        return None, "iteration_limit"
    if not finished or not refined:
        return None, "unaffected"
    cells = np.concatenate(finished, axis=0)
    uv = 0.5 * (cells[:, :2] + cells[:, 2:])
    alpha = opacity * np.exp(-0.5 * np.sum(uv**2, axis=1))
    cell_scales = CELL_SIGMA * (cells[:, 2:] - cells[:, :2])
    # The square partition covers the old finite-opacity ellipse. Discard
    # corners which lie below the parent's own visibility cutoff.
    use = alpha >= MIN_ALPHA
    if np.count_nonzero(use) < 2:
        return None, "unaffected"
    return (uv[use], cell_scales[use], alpha[use], fine_peak), None


def split_parent_gaussians(centers, quats_wxyz, scales, opacities, camera_to_enu, camera_matrix, mask,
                           *, parent_pixel_xy=None, near_m=0.05, target_sigma_px=0.65,
                           max_children=250_000, max_children_per_parent=55_000):
    """Return children for parent disks whose visible support meets the mask.

    Geometry inputs use ENU meters, WXYZ local-to-ENU rotations, linear scales,
    and opacity probabilities. Parent IDs in the output index the supplied arrays.
    This partitions each parent disk in its own tangent coordinates, using coarse
    cells away from the mask and smaller cells where the mask intersects.
    """
    centers = np.asarray(centers, dtype=np.float64)
    quats = np.asarray(quats_wxyz, dtype=np.float64)
    scales = np.asarray(scales, dtype=np.float64)
    opacities = np.asarray(opacities, dtype=np.float64)
    pose = np.asarray(camera_to_enu, dtype=np.float64)
    matrix = np.asarray(camera_matrix, dtype=np.float64)
    mask = np.asarray(mask, dtype=bool)
    n = len(centers)
    if (centers.shape != (n, 3) or quats.shape != (n, 4) or scales.shape != (n, 2)
            or opacities.shape != (n,)):
        raise ValueError("expected N model centers, WXYZ quaternions, scales, and opacities")
    if (not np.isfinite(centers).all() or not np.isfinite(quats).all()
            or not np.isfinite(scales).all() or not np.isfinite(opacities).all()
            or np.any(scales <= 0) or np.any((opacities < 0) | (opacities > 1))):
        raise ValueError("original disks must be finite, with positive scales and probability opacities")
    if (pose.shape != (4, 4) or matrix.shape != (3, 3) or mask.ndim != 2
            or not mask.size or not np.isfinite(pose).all() or not np.isfinite(matrix).all()
            or not np.allclose(pose[3], [0, 0, 0, 1]) or not np.allclose(matrix[2], [0, 0, 1])
            or not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-6)
            or np.linalg.det(pose[:3, :3]) <= 0 or min(matrix[0, 0], matrix[1, 1]) <= 0
            or not math.isfinite(near_m) or near_m <= 0
            or not math.isfinite(target_sigma_px) or target_sigma_px <= 0
            or max_children < 2 or max_children_per_parent < 2):
        raise ValueError("invalid camera, mask, or subdivision targets")
    if parent_pixel_xy is not None and len(parent_pixel_xy) != n:
        raise ValueError("parent_pixel_xy must have one array per parent disk")

    orientation = Rotation.from_quat(quats, scalar_first=True).as_matrix()
    tangent_world = orientation[:, :, :2] * scales[:, None, :]
    tangent_cam = pose[:3, :3].T @ tangent_world
    center_cam = (centers - pose[:3, 3]) @ pose[:3, :3]
    global_index = _mask_index(mask, None) if parent_pixel_xy is None else None
    children = []
    parents = []
    rejected = {}
    cumulative = 0
    plane_error_m = 0.0
    radius_ratio = 0.0
    largest_fine_sigma = 0.0
    opacity_curve = _opacity_curve()
    for parent in range(n):
        index = global_index if parent_pixel_xy is None else _mask_index(mask, parent_pixel_xy[parent])
        available = min(max_children_per_parent, max_children - cumulative)
        parent_opacity = min(opacities[parent], 0.99)
        split, reason = _split_disk(center_cam[parent], tangent_cam[parent], parent_opacity,
                                    matrix, index, near_m, target_sigma_px, available)
        if split is None:
            rejected[reason] = rejected.get(reason, 0) + 1
            continue
        uv, sizes, alpha, fine_sigma = split
        local_cam = uv @ tangent_cam[parent].T + center_cam[parent]
        peak = _child_opacity(alpha, sizes, local_cam, tangent_cam[parent], matrix, opacity_curve)
        visible = peak >= MIN_ALPHA
        if np.count_nonzero(visible) < 2:
            rejected["unaffected"] = rejected.get("unaffected", 0) + 1
            continue
        uv, sizes, local_cam, peak = (array[visible] for array in (uv, sizes, local_cam, peak))
        world = uv @ tangent_world[parent].T + centers[parent]
        image = (local_cam @ matrix.T)[:, :2] / local_cam[:, 2, None]
        children.append((np.full(len(uv), parent, dtype=np.int64), world, sizes * scales[parent],
                         peak, image, local_cam[:, 2]))
        parents.append(parent)
        cumulative += len(uv)
        plane_error_m = max(plane_error_m, float(np.max(np.abs((world - centers[parent]) @ orientation[parent, :, 2]))))
        radius = math.sqrt(2.0 * math.log(parent_opacity / MIN_ALPHA))
        radius_ratio = max(radius_ratio, float(np.max(np.linalg.norm(uv, axis=1)) / radius))
        largest_fine_sigma = max(largest_fine_sigma, fine_sigma)

    if children:
        parent_index, xyz, child_scales, opacity, pixel_xy, depth = [
            np.concatenate(column, axis=0) for column in zip(*children)
        ]
    else:
        parent_index = np.empty(0, dtype=np.int64)
        xyz, child_scales, opacity = np.empty((0, 3)), np.empty((0, 2)), np.empty(0)
        pixel_xy, depth = np.empty((0, 2)), np.empty(0)
    return {
        "split_parent_indices": np.asarray(parents, dtype=np.int64),
        "parent_index": parent_index,
        "centers": xyz,
        "quats_wxyz": quats[parent_index],
        "scales": child_scales,
        "opacities": opacity,
        "pixel_xy": pixel_xy,
        "camera_depth_m": depth,
        "diagnostics": {
            "split_parents": len(parents),
            "child_splats": len(parent_index),
            "skipped_by_reason": rejected,
            "target_sigma_px": float(target_sigma_px),
            "max_refined_cell_sigma_px": largest_fine_sigma,
            "max_plane_error_m": plane_error_m,
            "max_parent_support_radius_ratio": radius_ratio,
        },
    }

