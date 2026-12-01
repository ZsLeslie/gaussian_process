"""Select original front-surface 2DGS parents for local photo refinement."""

from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from ply_io import read_ply_header


def _read_mapped_rays(mapping):
    pixels = np.asarray(mapping["pixel_xy"])
    depth = np.asarray(mapping["surface_depth_m"], dtype=np.float64)
    status = np.asarray(mapping["pixel_status"])
    offsets = np.asarray(mapping["offsets"])
    ids = np.asarray(mapping["gaussian_ids"])
    weights = np.asarray(mapping["weights"], dtype=np.float64)

    if pixels.ndim != 2 or pixels.shape[1] != 2 or pixels.dtype.kind not in "iu":
        raise ValueError("expected integer image pixel coordinates (N by 2)")
    size = len(pixels)
    if depth.shape != (size,) or status.shape != (size,):
        raise ValueError("pixel status and depth must match the pixel coordinates")
    if offsets.shape != (size + 1,) or offsets.dtype.kind not in "iu":
        raise ValueError("expected N + 1 integer pixel offsets")
    if ids.ndim != 1 or ids.dtype.kind not in "iu" or ids.shape != weights.shape:
        raise ValueError("expected one Gaussian row ID per contribution weight")
    if offsets[0] != 0 or offsets[-1] != len(ids) or np.any(offsets[1:] < offsets[:-1]):
        raise ValueError("pixel offsets must span the contributions in ascending order")
    if not np.isfinite(weights).all() or np.any(weights < 0):
        raise ValueError("Gaussian contribution weights must be finite and nonnegative")

    valid = status == 0
    if not valid.any() or not np.isfinite(depth[valid]).all() or np.any(depth[valid] <= 0):
        raise ValueError("need a mask with valid positive front-surface depths")
    valid_index = np.full(size, -1, dtype=np.int64)
    valid_index[valid] = np.arange(np.count_nonzero(valid))

    rows = np.repeat(valid_index, np.diff(offsets.astype(np.int64)))
    visible = (rows >= 0) & (weights > 0)
    return pixels[valid], depth[valid], rows[visible], ids[visible], weights[visible]


def _planes_in_camera(ply_path, ids, camera_to_enu):
    with Path(ply_path).open("rb") as source:
        header, count, properties = read_ply_header(source)
        if ids[0] < 0 or ids[-1] >= count:
            raise ValueError("mapping references Gaussian rows outside the PLY")
        fields = [properties.index(name) for name in (
            b"x", b"y", b"z", b"rot_0", b"rot_1", b"rot_2", b"rot_3",
        )]
    vertices = np.memmap(ply_path, mode="r", dtype="<f4", offset=len(header),
                         shape=(count, len(properties)))
    selected = vertices[np.ix_(ids, fields)].astype(np.float64)
    if not np.isfinite(selected).all():
        raise ValueError("mapped Gaussian positions and orientations must be finite")
    normal_enu = Rotation.from_quat(selected[:, 3:], scalar_first=True).apply(
        np.broadcast_to([0.0, 0.0, 1.0], (len(selected), 3))
    )
    basis = camera_to_enu[:3, :3]
    centers = (selected[:, :3] - camera_to_enu[:3, 3]) @ basis
    normals = normal_enu @ basis
    return normals, np.einsum("ij,ij->i", centers, normals)


def select_photo_parents(ply_path, camera_to_enu, camera_matrix, mapping, *,
                         target_fraction=0.85, max_depth_error_m=0.05,
                         min_pixel_relative_weight=0.10, max_parents=None):
    """Select dominant mapped splats whose exact ray intersections are on the leaf.

    The PLY and camera transform use the same ENU coordinates in meters, while
    mapping depths are OpenCV camera Z in meters. Coverage is measured in usable
    front-surface contribution weight, excluding insignificant per-ray tails.
    Each returned owner is the best selected contributor at that pixel. The
    per-parent pixel arrays also retain useful overlapping observations so
    subdivision can be concentrated where a parent actually affects the mask.
    """
    if not 0 < target_fraction <= 1:
        raise ValueError("target_fraction must be in (0, 1]")
    if not np.isfinite(max_depth_error_m) or max_depth_error_m <= 0:
        raise ValueError("max_depth_error_m must be finite and positive")
    if not 0 <= min_pixel_relative_weight <= 1:
        raise ValueError("min_pixel_relative_weight must be in [0, 1]")
    if max_parents is not None and (not isinstance(max_parents, (int, np.integer)) or max_parents < 1):
        raise ValueError("max_parents must be a positive integer")

    pose = np.asarray(camera_to_enu, dtype=np.float64)
    K = np.asarray(camera_matrix, dtype=np.float64)
    if pose.shape != (4, 4) or K.shape != (3, 3) or not np.isfinite(pose).all() or not np.isfinite(K).all():
        raise ValueError("invalid camera transform or intrinsics")
    pixels, depths, rows, mapped_ids, weights = _read_mapped_rays(mapping)
    if not len(mapped_ids):
        raise ValueError("the valid mask has no visible Gaussian contributions")

    ids, columns = np.unique(mapped_ids, return_inverse=True)
    normals, numerators = _planes_in_camera(ply_path, ids, pose)
    homogeneous = np.column_stack((pixels, np.ones(len(pixels))))
    rays = np.linalg.solve(K, homogeneous.T).T
    denominators = np.einsum("ij,ij->i", normals[columns], rays[rows])
    ray_depths = np.full(len(rows), np.inf)
    np.divide(numerators[columns], denominators, out=ray_depths,
              where=np.abs(denominators) > 1e-8)
    depth_error = np.abs(ray_depths - depths[rows])
    on_sheet = (ray_depths > 0) & (depth_error <= max_depth_error_m)
    if not on_sheet.any():
        raise ValueError("mapped Gaussian planes have no hits close to the observed front surface")

    strongest = np.zeros(len(pixels))
    np.maximum.at(strongest, rows[on_sheet], weights[on_sheet])
    useful = on_sheet & (weights >= min_pixel_relative_weight * strongest[rows])
    scores = np.bincount(columns[useful], weights=weights[useful], minlength=len(ids))
    ranked = np.lexsort((ids, -scores))
    ranked = ranked[scores[ranked] > 0]
    cumulative = np.cumsum(scores[ranked])
    needed = int(np.searchsorted(cumulative, target_fraction * cumulative[-1])) + 1
    if max_parents is not None:
        needed = min(needed, max_parents)
    chosen = np.sort(ranked[:needed])

    chosen_hit = useful & np.isin(columns, chosen)
    hit_rows = rows[chosen_hit]
    hit_parents = columns[chosen_hit]
    hit_weights = weights[chosen_hit]
    ordering = np.lexsort((hit_parents, depth_error[chosen_hit], -hit_weights, hit_rows))
    winner_rows, first = np.unique(hit_rows[ordering], return_index=True)
    owner_ids = np.full(len(pixels), -1, dtype=np.int64)
    owner_ids[winner_rows] = ids[hit_parents[ordering[first]]]

    used = np.argsort(hit_parents, kind="stable")
    boundaries = np.searchsorted(hit_parents[used], chosen, side="left")
    by_parent = np.split(hit_rows[used], boundaries[1:])
    parent_pixels = {int(ids[column]): pixels[np.unique(parent_rows)]
                     for column, parent_rows in zip(chosen, by_parent, strict=True)}

    mapped_weight = float(weights.sum())
    near_weight = float(weights[on_sheet].sum())
    selected_weight = float(hit_weights.sum())
    diagnostics = {
        "valid_pixels": len(pixels),
        "pixels_with_near_surface": int(np.count_nonzero(strongest)),
        "pixels_with_selected_parent": len(winner_rows),
        "selected_pixel_fraction": len(winner_rows) / len(pixels),
        "mapped_parent_count": len(ids),
        "near_parent_count": int(np.unique(columns[on_sheet]).size),
        "selected_parent_count": len(chosen),
        "max_depth_error_m": float(max_depth_error_m),
        "near_weight_fraction": near_weight / mapped_weight,
        "selected_weight_fraction_of_near": selected_weight / near_weight,
        "selected_weight_fraction_of_usable": selected_weight / float(cumulative[-1]),
        "selected_weight_fraction_of_mapped": selected_weight / mapped_weight,
    }
    return {
        "parent_ids": ids[chosen],
        "parent_scores": scores[chosen],
        "pixel_xy": pixels,
        "owner_ids": owner_ids,
        "parent_pixels": parent_pixels,
        "diagnostics": diagnostics,
    }

