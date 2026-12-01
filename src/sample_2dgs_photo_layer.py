"""Select the old leaf surface and sample its appearance outside the photo mask."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from ply_io import read_ply_header
from render_2dgs_mapping import MIN_ALPHA, SPLAT_BATCH, TILE_SIZE, _ray_samples, _read_render_data, render_mapping


NEAR_SHEET_DISTANCE_M = 0.05


def ply_header_with_vertex_count(header, count):
    lines = header.splitlines(keepends=True)
    for i, line in enumerate(lines):
        if line.split()[:2] == [b"element", b"vertex"]:
            ending = b"\r\n" if line.endswith(b"\r\n") else b"\n"
            lines[i] = f"element vertex {count}".encode("ascii") + ending
            return b"".join(lines)
    raise ValueError("PLY header does not declare vertices")


def _write_layer_subset(ply_path, selected, subset_path):
    with ply_path.open("rb") as source:
        header, count, properties = read_ply_header(source)
    data = np.memmap(ply_path, mode="r", dtype="<f4", offset=len(header), shape=(count, len(properties)))
    with subset_path.open("xb") as output:
        output.write(ply_header_with_vertex_count(header, len(selected)))
        data[selected].tofile(output)


def _rect_camera(K, left, top):
    local_K = K.copy()
    local_K[:2, 2] -= (left, top)
    return local_K


def _find_extra_near_sheet_ids(ply_path, camera_to_model, K, mask, mask_depth, near_m):
    rows, cols = mask.nonzero()
    left, top, right, bottom = cols.min(), rows.min(), cols.max() + 1, rows.max() + 1
    local_mask = mask[top:bottom, left:right]
    local_depth = mask_depth[top:bottom, left:right]
    local_K = _rect_camera(K, left, top)
    width, height = right - left, bottom - top
    data = _read_render_data(ply_path, camera_to_model, local_K, width, height, near_m)
    box = data["box"]
    found = []
    for y0 in range(0, height, TILE_SIZE):
        for x0 in range(0, width, TILE_SIZE):
            x1, y1 = min(x0 + TILE_SIZE, width), min(y0 + TILE_SIZE, height)
            depth = local_depth[y0:y1, x0:x1].ravel()
            active = local_mask[y0:y1, x0:x1].ravel() & np.isfinite(depth)
            if not active.any():
                continue
            splats = np.flatnonzero((box[:, 0] < x1) & (box[:, 2] > x0) & (box[:, 1] < y1) & (box[:, 3] > y0))
            for first in range(0, len(splats), SPLAT_BATCH):
                indices = splats[first:first + SPLAT_BATCH]
                pixel, sid, z, _ = _ray_samples(
                    data, indices, (x0, y0, x1, y1), active, local_K, near_m, physical_only=True,
                )
                on_surface = np.abs(z - depth[pixel]) <= NEAR_SHEET_DISTANCE_M
                if on_surface.any():
                    found.append(np.unique(data["id"][sid[on_surface]]))
    return np.unique(np.concatenate(found)) if found else np.empty(0, dtype=np.int64)


def sample_photo_layer(ply_path, camera_to_model, camera_matrix, mask, mask_depth_m, mapped_ids, near_m, work_dir):
    """Get original row IDs to replace and straight RGB/alpha for exterior pixels.

    Camera-space z is in meters. The full image mask has integer OpenCV pixel
    centers. Point row IDs are in the original model. The image coordinates in
    the returned exterior sample arrays are global, even though rendering is
    done in a bounded tile. Exterior depth is NaN at partial-coverage pixels.
    """
    ply_path, work_dir = Path(ply_path), Path(work_dir)
    K = np.asarray(camera_matrix, dtype=np.float64)
    pose = np.asarray(camera_to_model, dtype=np.float64)
    mask = np.asarray(mask, dtype=bool)
    if mask.ndim != 2 or not mask.any():
        raise ValueError("expected a nonempty image mask")
    if not np.isfinite(near_m) or near_m <= 0:
        raise ValueError("near clipping depth must be finite and positive")
    depth = np.asarray(mask_depth_m, dtype=np.float32)
    if depth.ndim == 1 and len(depth) == np.count_nonzero(mask):
        depth_image = np.full(mask.shape, np.nan, dtype=np.float32)
        depth_image[mask] = depth
    elif depth.shape == mask.shape:
        depth_image = depth
    else:
        raise ValueError("expected camera-z per masked pixel or a full-resolution depth image")
    supported = np.isfinite(depth_image[mask])
    if not supported.any() or np.any(depth_image[mask][supported] <= near_m):
        raise ValueError("mask has no supported surface depth or a depth before the near plane")

    with ply_path.open("rb") as file:
        _, count, _ = read_ply_header(file)
    ids = np.asarray(mapped_ids)
    if ids.ndim != 1 or ids.dtype.kind not in "iu" or not len(ids) or ids.min() < 0 or ids.max() >= count:
        raise ValueError("expected a nonempty array of valid 2DGS vertex IDs")
    ids = np.unique(ids.astype(np.int64))
    nearby = _find_extra_near_sheet_ids(ply_path, pose, K, mask, depth_image, near_m)
    removed = np.union1d(ids, nearby)

    with TemporaryDirectory(prefix=".old-leaf-splats-", dir=work_dir) as temporary:
        subset = Path(temporary) / "old_leaf.ply"
        _write_layer_subset(ply_path, removed, subset)
        height, width = mask.shape
        data = _read_render_data(subset, pose, K, width, height, near_m)
        box = data["box"]
        if not len(box):
            raise ValueError("selected leaf splats do not intersect the query image")
        left, top = box[:, :2].min(axis=0)
        right, bottom = box[:, 2:].max(axis=0)
        local_mask = mask[top:bottom, left:right]
        crop = render_mapping(subset, pose, _rect_camera(K, left, top), np.zeros_like(local_mask), near_m=near_m)

    exterior = (~local_mask) & (crop["alpha"] >= MIN_ALPHA)
    y, x = exterior.nonzero()
    opacity = crop["alpha"][y, x]
    straight = crop["rgb"][y, x].astype(np.float32) / (255.0 * opacity[:, None])
    return {
        "removed_ids": removed,
        "pixel_xy": np.column_stack((x + left, y + top)).astype(np.int32),
        "rgb": np.clip(straight, 0.0, 1.0),
        "opacity": opacity,
        "depth_m": crop["depth_m"][y, x],
        "bounds_xyxy": [int(left), int(top), int(right), int(bottom)],
        "diagnostics": {
            "mapped_original_gaussians": int(len(ids)),
            "additional_near_sheet_gaussians": int(len(removed) - len(ids)),
            "near_sheet_distance_m": NEAR_SHEET_DISTANCE_M,
            "exterior_pixels": int(len(x)),
        },
    }
