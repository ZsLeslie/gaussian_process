"""CPU forward rendering and mask-to-splat correspondence for a 2DGS PLY."""

import math
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial.transform import Rotation
from scipy.special import expit

from align_2dgs_to_enu import real_sh_band
from ply_io import read_ply_header


MIN_ALPHA = 1.0 / 255.0
MIN_TRANSMITTANCE = 1e-4
TILE_SIZE = 32
SPLAT_BATCH = 128

PIXEL_STATUS = {
    0: "valid",
    1: "no_hit",
    2: "low_ray_opacity",
    3: "mixed_or_unreliable_depth",
}


def _rectangle_samples(x0, y0, nx, ny):
    """Enumerate all integer locations in a batch of rectangles."""
    counts = nx * ny
    rectangle = np.repeat(np.arange(len(counts)), counts)
    local = np.arange(rectangle.size) - np.repeat(np.cumsum(counts) - counts, counts)
    x = x0[rectangle] + local % nx[rectangle]
    y = y0[rectangle] + local // nx[rectangle]
    return rectangle, x, y


def _projected_interval(centers, disc_axes, radius_squared, extent_z, component, near):
    x = centers[:, component]
    z = centers[:, 2]
    ax = disc_axes[:, component]
    az = disc_axes[:, 2]
    quadratic = z * z - extent_z * extent_z
    linear = x * z - radius_squared * np.sum(ax * az, axis=1)
    constant = x * x - radius_squared * np.sum(ax * ax, axis=1)
    radical = np.sqrt(np.maximum(0.0, linear * linear - quadratic * constant))
    tangent = linear + np.copysign(radical, linear)
    with np.errstate(divide="ignore", invalid="ignore"):
        root_a = tangent / quadratic
        root_b = constant / tangent
    root_b[tangent == 0.0] = 0.0
    low = np.minimum(root_a, root_b)
    high = np.maximum(root_a, root_b)

    # A disk crossing the near plane has two additional candidate extrema where its
    # boundary meets z = near. Keep tangent points only on the visible part of the disk.
    crossed = (z - extent_z < near) | (np.abs(quadratic) < 1e-15)
    if np.any(crossed):
        az = az[crossed]
        ax = ax[crossed]
        x, z = x[crossed], z[crossed]
        za = np.linalg.norm(az, axis=1)
        za = np.maximum(za, np.finfo(float).tiny)
        normal = az / za[:, None]
        along = (near - z) / za
        across = np.sqrt(np.maximum(0.0, radius_squared[crossed] - along * along))
        normal_x = np.einsum("ij,ij->i", ax, normal)
        tangent_x = ax[:, 1] * normal[:, 0] - ax[:, 0] * normal[:, 1]
        boundary_center = (x + along * normal_x) / near
        boundary_extent = across * np.abs(tangent_x) / near
        lo = np.minimum(x / z, boundary_center - boundary_extent)
        hi = np.maximum(x / z, boundary_center + boundary_extent)
        for roots in (root_a, root_b):
            root = roots[crossed]
            with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
                axis = ax - root[:, None] * az
                norm_squared = np.einsum("ij,ij->i", axis, axis)
                uv = axis * ((root * z - x) / norm_squared)[:, None]
                depth = z + np.einsum("ij,ij->i", uv, az)
            visible = np.isfinite(root) & (depth >= near - 1e-10)
            lo[visible] = np.minimum(lo[visible], root[visible])
            hi[visible] = np.maximum(hi[visible], root[visible])
        low[crossed] = lo
        high[crossed] = hi
    return low, high


def _screen_rectangles(centers, disc_axes, opacity, K, width, height, near):
    """Bound the perspective projection of each truncated Gaussian disk."""
    radius_squared = 2.0 * np.log(opacity / MIN_ALPHA)
    extent_z = np.sqrt(radius_squared * np.sum(disc_axes[:, 2] ** 2, axis=1))
    low_x, high_x = _projected_interval(centers, disc_axes, radius_squared, extent_z, 0, near)
    low_y, high_y = _projected_interval(centers, disc_axes, radius_squared, extent_z, 1, near)

    with np.errstate(divide="ignore", invalid="ignore"):
        screen_centers = centers[:, :2] / centers[:, 2, None] * (K[0, 0], K[1, 1]) + K[:2, 2]
    screen_centers[centers[:, 2] <= near] = np.inf
    # Match the screen-space minimum footprint used by 2DGS (sigma = 1/sqrt(2) pixels).
    min_radius = np.sqrt(0.5 * radius_squared)
    low_x = np.minimum(low_x * K[0, 0] + K[0, 2], screen_centers[:, 0] - min_radius)
    high_x = np.maximum(high_x * K[0, 0] + K[0, 2], screen_centers[:, 0] + min_radius)
    low_y = np.minimum(low_y * K[1, 1] + K[1, 2], screen_centers[:, 1] - min_radius)
    high_y = np.maximum(high_y * K[1, 1] + K[1, 2], screen_centers[:, 1] + min_radius)

    valid = (high_x >= 0) & (low_x <= width - 1) & (high_y >= 0) & (low_y <= height - 1)
    inside = np.flatnonzero(valid)
    box = np.column_stack((
        np.ceil(np.clip(low_x[inside] - 1e-5, 0, width - 1)),
        np.ceil(np.clip(low_y[inside] - 1e-5, 0, height - 1)),
        np.floor(np.clip(high_x[inside] + 1e-5, 0, width - 1)) + 1,
        np.floor(np.clip(high_y[inside] + 1e-5, 0, height - 1)) + 1,
    )).astype(np.int32)
    has_pixels = (box[:, 0] < box[:, 2]) & (box[:, 1] < box[:, 3])
    return inside[has_pixels], box[has_pixels], screen_centers[inside[has_pixels]]


def _view_colors(vertices, ids, fields, directions, *, clamp=True):
    dc = [fields[f"f_dc_{i}"] for i in range(3)]
    rest_count = sum(field.startswith("f_rest_") for field in fields)
    degree = math.isqrt(rest_count // 3 + 1) - 1
    if degree > 3 or rest_count != 3 * ((degree + 1) ** 2 - 1):
        raise ValueError("expected complete 2DGS spherical harmonics through degree 0, 1, 2 or 3")
    color = 0.5 + (1.0 / math.sqrt(4.0 * math.pi)) * vertices[np.ix_(ids, dc)]
    if degree and len(ids):
        rest = [fields[f"f_rest_{i}"] for i in range(rest_count)]
        coefficients = vertices[np.ix_(ids, rest)].reshape(len(ids), 3, rest_count // 3)
        unit = directions / np.maximum(np.linalg.norm(directions, axis=1, keepdims=True), 1e-12)
        basis = np.concatenate([real_sh_band(band, unit) for band in range(1, degree + 1)], axis=1)
        color += np.einsum("ijk,ik->ij", coefficients, basis, dtype=np.float32, casting="unsafe")
    if clamp:
        np.maximum(color, 0, out=color)
    if not np.isfinite(color).all():
        raise ValueError("2DGS PLY contains nonfinite color coefficients")
    return color


def _read_render_data(ply_path, camera_to_model, K, width, height, near, *, color_gaussian_ids=None):
    ply_path = Path(ply_path)
    with ply_path.open("rb") as file:
        header, count, properties = read_ply_header(file)
    fields = {name.decode("ascii"): i for i, name in enumerate(properties)}
    required = ("x", "y", "z", "opacity", "scale_0", "scale_1", "rot_0", "rot_1", "rot_2", "rot_3")
    required += ("f_dc_0", "f_dc_1", "f_dc_2")
    if any(name not in fields for name in required) or "scale_2" in fields:
        raise ValueError("expected a 2DGS PLY with two scales, WXYZ quaternion, opacity and SH color")
    if count == 0:
        raise ValueError("2DGS PLY has no vertices")

    vertices = np.memmap(ply_path, mode="r", dtype="<f4", offset=len(header), shape=(count, len(fields)))
    xyz_columns = [fields[name] for name in ("x", "y", "z")]
    opacity = expit(vertices[:, fields["opacity"]])
    if not np.isfinite(opacity).all():
        raise ValueError("2DGS PLY contains invalid opacity")
    ids = np.flatnonzero(opacity >= MIN_ALPHA)
    xyz = vertices[np.ix_(ids, xyz_columns)]
    camera_directions = xyz.astype(np.float64) - camera_to_model[:3, 3]
    centers = camera_directions @ camera_to_model[:3, :3]
    # The reference rasterizer excludes a splat when its center is behind the near plane.
    front = centers[:, 2] > near
    ids, camera_directions, centers = ids[front], camera_directions[front], centers[front]
    scales = np.exp(vertices[np.ix_(ids, [fields["scale_0"], fields["scale_1"]])].astype(np.float64))
    if not np.isfinite(centers).all() or not np.isfinite(scales).all() or np.any(scales == 0):
        raise ValueError("2DGS PLY contains invalid positions or scales")
    quaternions = vertices[np.ix_(ids, [fields[f"rot_{i}"] for i in range(4)])]
    local_to_camera = camera_to_model[:3, :3].T @ Rotation.from_quat(
        quaternions, scalar_first=True
    ).as_matrix()
    axes = local_to_camera[:, :, :2]
    inside, box, screen_centers = _screen_rectangles(
        centers, axes * scales[:, None, :], opacity[ids], K, width, height, near
    )
    ids = ids[inside]
    rgb = _view_colors(vertices, ids, fields, camera_directions[inside])
    center = centers[inside].astype(np.float32)
    normal = local_to_camera[inside, :, 2].astype(np.float32)
    u = (axes[inside, :, 0] / scales[inside, 0, None]).astype(np.float32)
    v = (axes[inside, :, 1] / scales[inside, 1, None]).astype(np.float32)
    data = {
        "id": ids.astype(np.int32),
        "rgb": rgb,
        "opacity": opacity[ids],
        "z": center[:, 2],
        "normal": normal,
        "normal_offset": np.einsum("ij,ij->i", normal, center),
        "u": u,
        "u_offset": np.einsum("ij,ij->i", u, center),
        "v": v,
        "v_offset": np.einsum("ij,ij->i", v, center),
        "box": box,
        "screen": screen_centers.astype(np.float32),
        "vertex_count": count,
    }
    if color_gaussian_ids is not None:
        if len(color_gaussian_ids) and (color_gaussian_ids[0] < 0 or color_gaussian_ids[-1] >= count):
            raise ValueError("color Gaussian IDs must be valid PLY vertex rows")
        selected_xyz = vertices[np.ix_(color_gaussian_ids, xyz_columns)]
        directions = selected_xyz.astype(np.float64) - camera_to_model[:3, 3]
        data["raw_gaussian_rgb"] = _view_colors(vertices, color_gaussian_ids, fields, directions, clamp=False)
    return data


def _dot_ray(vectors, indices, x, y):
    return vectors[indices, 0] * x + vectors[indices, 1] * y + vectors[indices, 2]


def _tile_samples(data, splats, tile, active):
    x0, y0, x1, y1 = tile
    box = data["box"][splats]
    width = x1 - x0
    if np.count_nonzero(active) < active.size // 3:
        active_indices = np.flatnonzero(active)
        ay, ax = np.divmod(active_indices, width)
        ax, ay = ax + x0, ay + y0
        valid = (box[:, 0, None] <= ax) & (ax < box[:, 2, None])
        valid &= (box[:, 1, None] <= ay) & (ay < box[:, 3, None])
        local, pixels = np.nonzero(valid)
        return splats[local], ax[pixels], ay[pixels], active_indices[pixels]

    left = np.maximum(box[:, 0], x0)
    top = np.maximum(box[:, 1], y0)
    nx = np.maximum(0, np.minimum(box[:, 2], x1) - left)
    ny = np.maximum(0, np.minimum(box[:, 3], y1) - top)
    local, x, y = _rectangle_samples(left, top, nx, ny)
    pixel = (y - y0) * width + x - x0
    keep = active[pixel]
    return splats[local[keep]], x[keep], y[keep], pixel[keep]


def _ray_samples(data, splats, tile, active, K, near, physical_only=False):
    sid, x, y, pixel = _tile_samples(data, splats, tile, active)
    x, y = x.astype(np.float32), y.astype(np.float32)

    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    ray_x = (x - cx) / fx
    ray_y = (y - cy) / fy
    denominator = _dot_ray(data["normal"], sid, ray_x, ray_y)
    depth = np.divide(
        data["normal_offset"][sid], denominator,
        out=np.full(len(sid), np.inf, dtype=np.float32), where=np.abs(denominator) > 1e-8,
    )
    valid_depth = np.isfinite(depth) & (depth > near)
    local_u = depth[valid_depth] * _dot_ray(data["u"], sid[valid_depth], ray_x[valid_depth], ray_y[valid_depth])
    local_u -= data["u_offset"][sid[valid_depth]]
    local_v = depth[valid_depth] * _dot_ray(data["v"], sid[valid_depth], ray_x[valid_depth], ray_y[valid_depth])
    local_v -= data["v_offset"][sid[valid_depth]]
    rho = np.full(len(sid), np.inf, dtype=np.float32)
    rho[valid_depth] = local_u ** 2 + local_v ** 2
    exact_alpha = np.minimum(0.99, data["opacity"][sid] * np.exp(-0.5 * rho))
    if physical_only:
        hit = exact_alpha >= MIN_ALPHA
        return pixel[hit], sid[hit], depth[hit], exact_alpha[hit]

    dx, dy = x - data["screen"][sid, 0], y - data["screen"][sid, 1]
    filter_alpha = data["opacity"][sid] * np.exp(-(dx * dx + dy * dy))
    use_filter = filter_alpha > exact_alpha
    alpha = np.minimum(0.99, np.maximum(filter_alpha, exact_alpha)).astype(np.float32)
    # Use the projected center depth when a sample is only the screen-space antialiasing filter.
    z = np.where(use_filter, data["z"][sid], depth)
    hit = (alpha >= MIN_ALPHA) & (z > near)
    return pixel[hit], sid[hit], z[hit], alpha[hit]


def _front_to_back(pixel, depth, alpha, splats, sort_by_ray_depth):
    if sort_by_ray_depth:
        sort = np.lexsort((splats, depth, pixel))
    else:
        sort = np.argsort(pixel, kind="stable")
    pixel, depth, alpha = pixel[sort], depth[sort], alpha[sort]
    splats = splats[sort]
    hits, starts, counts = np.unique(pixel, return_index=True, return_counts=True)
    after = np.cumsum(np.log1p(-alpha.astype(np.float64)))
    before = np.concatenate(([0.0], after[:-1]))
    transmittance = np.exp(before - np.repeat(before[starts], counts))
    transmittance_after = transmittance * (1.0 - alpha)
    weights = np.where(transmittance >= MIN_TRANSMITTANCE, transmittance * alpha, 0.0)
    coverage = 1.0 - transmittance_after[starts + counts - 1]
    return pixel, depth, splats, hits, starts, weights, coverage, transmittance_after


def _map_tile(data, splats, tile, masked, K, near, meters_per_unit, result, matches):
    mask_active = masked >= 0
    if not np.any(mask_active):
        return
    chunks = []
    for first in range(0, len(splats), SPLAT_BATCH):
        sample = _ray_samples(
            data, splats[first:first + SPLAT_BATCH], tile, mask_active, K, near, physical_only=True,
        )
        if len(sample[0]):
            chunks.append(sample)
    if not chunks:
        return
    pixels, sid, depth, alpha = (np.concatenate(column) for column in zip(*chunks))
    pixels, depth, sid, hits, _, weights, _, after = _front_to_back(
        pixels, depth, alpha, sid, sort_by_ray_depth=True,
    )
    physical_depth = np.full(len(masked), np.inf, dtype=np.float32)
    reaches_half = after <= 0.5
    np.minimum.at(physical_depth, pixels[reaches_half], depth[reaches_half] * meters_per_unit)
    result["pixel_status"][masked[hits]] = np.where(np.isfinite(physical_depth[hits]), 3, 2)

    # Keep physical contributors near the median-opacity surface, not background behind it.
    surface = physical_depth[pixels]
    finite = np.isfinite(surface)
    difference = np.abs(depth * meters_per_unit - surface)
    band = np.maximum(0.05, 0.025 * surface)
    useful = finite & (difference <= band) & (weights >= 1e-4)
    local_support = np.bincount(pixels[useful], weights=weights[useful], minlength=len(masked))
    good_pixels = mask_active & (local_support >= 0.5)
    result["surface_depth_m"][masked[good_pixels]] = physical_depth[good_pixels]
    result["pixel_status"][masked[good_pixels]] = 0
    use = useful & good_pixels[pixels]
    if np.any(use):
        matches.append((masked[pixels[use]], data["id"][sid[use]], weights[use].astype(np.float32)))


def _render_tile(data, splats, tile, K, near, meters_per_unit, result, mask_indices, matches, color_fit):
    x0, y0, x1, y1 = tile
    box = data["box"][splats]
    overlap = (box[:, 0] < x1) & (box[:, 1] < y1) & (box[:, 2] > x0) & (box[:, 3] > y0)
    splats = splats[overlap]
    if not len(splats):
        return
    splats = splats[np.argsort(data["z"][splats], kind="stable")]
    height, width = y1 - y0, x1 - x0
    pixel_count = height * width
    masked = mask_indices[y0:y1, x0:x1].ravel()
    collect_colors = color_fit is not None and np.any(masked >= 0)
    transmittance = np.ones(pixel_count, dtype=np.float64)
    color = np.zeros((pixel_count, 3), dtype=np.float32)
    view_depth = np.full(pixel_count, np.nan, dtype=np.float32)
    for first in range(0, len(splats), SPLAT_BATCH):
        active = transmittance >= MIN_TRANSMITTANCE
        if not np.any(active):
            break
        pixels, sid, depth, alpha = _ray_samples(
            data, splats[first:first + SPLAT_BATCH], tile, active, K, near,
        )
        if not len(pixels):
            continue
        pixels, depth, sid, hits, starts, weights, coverage, after = _front_to_back(
            pixels, depth, alpha, sid, sort_by_ray_depth=False,
        )
        before = transmittance[pixels]
        weights *= before
        weights[after * before < MIN_TRANSMITTANCE] = 0.0
        color[hits] += np.add.reduceat(data["rgb"][sid] * weights[:, None], starts, axis=0)
        if collect_colors:
            rows = masked[pixels]
            columns = color_fit["columns"][sid]
            include = (rows >= 0) & (columns >= 0) & (weights > 0)
            if np.any(include):
                color_fit["matches"].append((rows[include], columns[include], weights[include]))
        depth_positions = np.flatnonzero((before > 0.5) & (after * before <= 0.5))
        crossing_pixels, first_crossing = np.unique(pixels[depth_positions], return_index=True)
        view_depth[crossing_pixels] = depth[depth_positions[first_crossing]] * meters_per_unit
        transmittance[hits] *= 1.0 - coverage
    result["rgb"][y0:y1, x0:x1] = np.rint(np.clip(color, 0.0, 1.0) * 255.0).astype(np.uint8).reshape(height, width, 3)
    result["alpha"][y0:y1, x0:x1] = (1.0 - transmittance).reshape(height, width)
    result["depth_m"][y0:y1, x0:x1] = view_depth.reshape(height, width)
    if color_fit is None:
        _map_tile(data, splats, tile, masked, K, near, meters_per_unit, result, matches)
    elif collect_colors:
        color_fit["baseline_rgb"][masked[masked >= 0]] = color[masked >= 0]


def render_mapping(ply_path, camera_to_model, camera_matrix, mask, meters_per_unit=1.0, near_m=0.05,
                   *, color_gaussian_ids=None):
    """Return RGB, alpha, metric depth, and a CSR array of visible 2DGS contributions.

    RGB preview uses 2DGS center-depth ordering and screen-space antialiasing.
    Metric surface depth and correspondence use the physical intersections in true ray
    order. The returned Gaussian IDs are zero-based vertex row numbers in ply_path.
    Each CSR row is one image-space (x, y) coordinate in pixel_xy.

    With color_gaussian_ids, color_fit contains the preview color contribution
    matrix for those rows (sorted by ID), pre-clip baseline RGB, and unclamped
    view RGB for each requested Gaussian. This mode skips the physical mapping.
    """
    mask = np.asarray(mask, dtype=bool)
    K = np.asarray(camera_matrix, dtype=np.float64)
    pose = np.asarray(camera_to_model, dtype=np.float64)
    if mask.ndim != 2 or not mask.size:
        raise ValueError("mask must be a nonempty two-dimensional image")
    if K.shape != (3, 3) or not np.isfinite(K).all() or K[0, 0] <= 0 or K[1, 1] <= 0:
        raise ValueError("expected finite camera intrinsics with positive focal lengths")
    if not np.allclose(K[2], (0, 0, 1)) or not np.allclose((K[0, 1], K[1, 0]), (0, 0)):
        raise ValueError("expected zero-skew pinhole intrinsics")
    if pose.shape != (4, 4) or not np.isfinite(pose).all() or not np.allclose(pose[3], (0, 0, 0, 1)):
        raise ValueError("expected a finite homogeneous camera-to-model matrix")
    rotation = pose[:3, :3]
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6) or np.linalg.det(rotation) <= 0:
        raise ValueError("camera-to-model matrix must contain a proper rotation")
    if not math.isfinite(meters_per_unit) or meters_per_unit <= 0:
        raise ValueError("meters_per_unit must be finite and positive")
    if not math.isfinite(near_m) or near_m <= 0:
        raise ValueError("near_m must be finite and positive")
    if color_gaussian_ids is not None:
        color_gaussian_ids = np.asarray(color_gaussian_ids)
        if color_gaussian_ids.ndim != 1 or not np.issubdtype(color_gaussian_ids.dtype, np.integer):
            raise ValueError("color Gaussian IDs must be a one-dimensional integer array")
        sorted_ids = np.unique(color_gaussian_ids)
        if len(sorted_ids) != len(color_gaussian_ids):
            raise ValueError("color Gaussian IDs must be unique")
        color_gaussian_ids = sorted_ids
    height, width = mask.shape
    near = near_m / meters_per_unit
    data = _read_render_data(ply_path, pose, K, width, height, near, color_gaussian_ids=color_gaussian_ids)
    y, x = np.nonzero(mask)
    mask_indices = np.full((height, width), -1, dtype=np.int32)
    mask_indices[y, x] = np.arange(len(x), dtype=np.int32)
    result = {
        "rgb": np.zeros((height, width, 3), dtype=np.uint8),
        "depth_m": np.full((height, width), np.nan, dtype=np.float32),
        "alpha": np.zeros((height, width), dtype=np.float32),
        "pixel_xy": np.column_stack((x, y)).astype(np.int32),
        "pixel_status": np.ones(len(x), dtype=np.uint8),
        "surface_depth_m": np.full(len(x), np.nan, dtype=np.float32),
    }
    color_fit = None
    if color_gaussian_ids is not None:
        columns = np.full(len(data["id"]), -1, dtype=np.int32)
        slots = np.searchsorted(data["id"], color_gaussian_ids)
        candidates = np.flatnonzero(slots < len(data["id"]))
        visible = candidates[data["id"][slots[candidates]] == color_gaussian_ids[candidates]]
        columns[slots[visible]] = visible
        color_fit = {
            "columns": columns,
            "baseline_rgb": np.zeros((len(x), 3), dtype=np.float32),
            "matches": [],
        }
    matches = []
    box = data["box"]
    lower, upper = box[:, :2] // TILE_SIZE, (box[:, 2:] - 1) // TILE_SIZE
    tile_splats, tx, ty = _rectangle_samples(
        lower[:, 0], lower[:, 1], upper[:, 0] - lower[:, 0] + 1, upper[:, 1] - lower[:, 1] + 1
    )
    nx = (width + TILE_SIZE - 1) // TILE_SIZE
    tile_ids = ty * nx + tx
    order = np.argsort(tile_ids, kind="stable")
    tile_keys, starts = np.unique(tile_ids[order], return_index=True)
    ends = np.append(starts[1:], len(order))
    for key, start, end in zip(tile_keys, starts, ends):
        row, column = divmod(int(key), nx)
        x0, y0 = TILE_SIZE * column, TILE_SIZE * row
        tile = (x0, y0, min(x0 + TILE_SIZE, width), min(y0 + TILE_SIZE, height))
        _render_tile(data, tile_splats[order[start:end]], tile, K, near, meters_per_unit, result,
                     mask_indices, matches, color_fit)

    if color_fit is not None:
        shape = (len(x), len(color_gaussian_ids))
        if color_fit["matches"]:
            rows, columns, color_weights = (np.concatenate(column) for column in zip(*color_fit["matches"]))
            matrix = csr_matrix((color_weights, (rows, columns)), shape=shape)
        else:
            matrix = csr_matrix(shape, dtype=np.float64)
        result["color_fit"] = {
            "matrix": matrix,
            "baseline_rgb": color_fit["baseline_rgb"],
            "raw_gaussian_rgb": data["raw_gaussian_rgb"],
            "gaussian_ids": color_gaussian_ids,
        }

    match_rows = np.empty(0, dtype=np.int32)
    ids = np.empty(0, dtype=np.int32)
    weights = np.empty(0, dtype=np.float32)
    if matches:
        match_rows, ids, weights = (np.concatenate(column) for column in zip(*matches))
        order = np.argsort(match_rows, kind="stable")
        ids, weights = ids[order], weights[order]
    counts = np.bincount(match_rows, minlength=len(x))
    result.update(
        offsets=np.concatenate(([0], np.cumsum(counts, dtype=np.int64))),
        gaussian_ids=ids,
        weights=weights,
        metadata={
            "renderer": "CPU perspective-correct 2DGS disk ray intersections",
            "preview_depth": "center-sorted optical-axis meters at cumulative opacity of 0.5",
            "surface_depth": "ray-sorted physical optical-axis meters at cumulative opacity of 0.5",
            "near_m": near_m,
            "depth_band": "max(0.05 m, 2.5% of the median-opacity depth)",
            "minimum_surface_weight": 0.5,
            "weight": "front-to-back transmittance times alpha, filtered by physical front surface",
            "pixel_status_codes": PIXEL_STATUS,
            "vertex_count": data["vertex_count"],
            "onscreen_splats": len(data["id"]),
        },
    )
    return result
