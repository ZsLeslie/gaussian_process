"""Rank COLMAP reference images by predicted support in the query camera."""

import struct

import numpy as np


POINT_RECORD = struct.Struct("<QdddBBBdQ")
OBSERVATION = np.dtype([("xy", "<f8", (2,)), ("point_id", "<i8")])
GRID_COLS = 8
GRID_ROWS = 6


def _read_sparse_xyz(points_path):
    with points_path.open("rb") as file:
        header = file.read(8)
        if len(header) != 8:
            raise ValueError(f"{points_path}: missing COLMAP point count")
        count, = struct.unpack("<Q", header)
        point_ids = np.empty(count, dtype=np.uint64)
        xyz = np.empty((count, 3), dtype=np.float64)
        for index in range(count):
            record = file.read(POINT_RECORD.size)
            if len(record) != POINT_RECORD.size:
                raise ValueError(f"{points_path}: truncated COLMAP point record")
            point_id, x, y, z, _, _, _, _, track_length = POINT_RECORD.unpack(record)
            point_ids[index] = point_id
            xyz[index] = (x, y, z)
            file.seek(track_length * 8, 1)
        if file.tell() != points_path.stat().st_size:
            raise ValueError(f"{points_path}: COLMAP tracks do not match the file size")
    order = np.argsort(point_ids)
    return point_ids[order], xyz[order]


def rank_references_by_covisibility(images_path, points_path, all_references, initial_pose, sim3,
                                   camera_matrix, image_size):
    """Reorder reference records by expected query support in the existing sparse model.

    Reference records come from select_references. The initial pose is camera-to-ENU
    and sim3 maps the COLMAP reconstruction into ENU. Camera position and viewing
    angle softly favor similar views, while projected track coverage determines
    which scene regions each image can help match.
    """
    point_ids, xyz = _read_sparse_xyz(points_path)
    scale, rotation, translation = sim3
    relative = scale * (xyz @ rotation.T) + translation - initial_pose[:3, 3]
    query_xyz = relative @ initial_pose[:3, :3]
    del relative
    depth = query_xyz[:, 2]
    focal = np.diag(camera_matrix)[:2]
    pixels = query_xyz[:, :2] / np.maximum(depth[:, None], 1.0) * focal + camera_matrix[:2, 2]

    width, height = image_size
    edge = np.array([width - 1, height - 1])
    outside = np.maximum(0.0, np.maximum(-pixels, pixels - edge))
    # Allow imperfect DJI telemetry to move points across the query image edge.
    # Translation uncertainty has a stronger effect at shorter ranges.
    margin = 2.5 + focal[0] * (0.025 + 5.5 / np.maximum(depth, 4.0))
    weight = np.exp(-0.5 * np.sum((outside / margin[:, None]) ** 2, axis=1))
    weight[depth <= 2.0] = 0.0

    grid_size = np.array([GRID_COLS, GRID_ROWS])
    tile = (np.clip(pixels, 0, edge) * grid_size / (width, height)).astype(np.intp)
    tile_ids = tile[:, 1] * GRID_COLS + tile[:, 0]
    ranked = []
    with images_path.open("rb") as file:
        for reference in all_references:
            distance_score, name, _, _, offset, count, distance_m, angle_deg, _ = reference
            file.seek(offset)
            records = file.read(count * OBSERVATION.itemsize)
            if len(records) != count * OBSERVATION.itemsize:
                raise ValueError(f"{images_path}: truncated observations for {name}")
            observed_ids = np.frombuffer(records, dtype=OBSERVATION)["point_id"]
            tracked = np.unique(observed_ids[observed_ids >= 0]).astype(np.uint64)
            index = np.searchsorted(point_ids, tracked)
            available = index < len(point_ids)
            index = index[available]
            index = index[point_ids[index] == tracked[available]]
            tiles = np.bincount(tile_ids[index], weights=weight[index], minlength=GRID_ROWS * GRID_COLS)
            # Reward points distributed over the query rather than a single cluster.
            coverage = np.sqrt(tiles).sum()
            similarity = np.exp(-0.5 * (angle_deg / 70.0)**2 - 0.5 * (distance_m / 100.0)**2)
            ranked.append((-coverage * similarity, distance_score, name, reference))
    ranked.sort(key=lambda item: item[:3])
    return [reference for _, _, _, reference in ranked]

