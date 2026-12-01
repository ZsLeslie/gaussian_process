import json
import math
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
from scipy.special import sph_harm_y

from ply_io import atomic_ply_output, json_comment, read_ply_header


def read_camera_centers(path):
    cameras = json.loads(path.read_text(encoding="utf-8-sig"))
    names = [camera["img_name"] for camera in cameras]
    centers = np.asarray([camera["position"] for camera in cameras], dtype=np.float64)
    if not names or centers.shape != (len(names), 3) or not np.isfinite(centers).all():
        raise ValueError(f"{path}: expected finite 3D camera centers")
    return names, centers


def wgs84_to_ecef(gps):
    lat, lon = np.radians(gps[..., :2]).T
    height = gps[..., 2]
    eccentricity_squared = 1 - (1 - 1 / 298.257223563) ** 2
    radius = 6378137.0 / np.sqrt(1 - eccentricity_squared * np.sin(lat) ** 2)
    return np.stack((
        (radius + height) * np.cos(lat) * np.cos(lon),
        (radius + height) * np.cos(lat) * np.sin(lon),
        (radius * (1 - eccentricity_squared) + height) * np.sin(lat),
    ), axis=-1)


def ecef_to_enu_rotation(origin):
    lat, lon = np.radians(origin[:2])
    sin_lat, cos_lat = np.sin(lat), np.cos(lat)
    sin_lon, cos_lon = np.sin(lon), np.cos(lon)
    return np.array([
        [-sin_lon, cos_lon, 0],
        [-sin_lat * cos_lon, -sin_lat * sin_lon, cos_lat],
        [cos_lat * cos_lon, cos_lat * sin_lon, sin_lat],
    ])


def wgs84_to_enu(gps, origin):
    return (wgs84_to_ecef(gps) - wgs84_to_ecef(origin)) @ ecef_to_enu_rotation(origin).T


def fit_similarity(source, target):
    # Umeyama least-squares similarity with a proper rotation.
    source_mean, target_mean = source.mean(axis=0), target.mean(axis=0)
    source_centered = source - source_mean
    target_centered = target - target_mean
    covariance = target_centered.T @ source_centered / len(source)
    left, singular_values, right = np.linalg.svd(covariance)
    if singular_values[1] <= singular_values[0] * 1e-12:
        return None

    signs = np.array([1.0, 1.0, np.sign(np.linalg.det(left @ right))])
    rotation = (left * signs) @ right
    source_variance = np.sum(source_centered ** 2) / len(source)
    scale = (singular_values @ signs) / source_variance
    translation = target_mean - scale * (rotation @ source_mean)
    return scale, rotation, translation


def alignment_errors(source, target, transform):
    scale, rotation, translation = transform
    return np.linalg.norm(scale * (source @ rotation.T) + translation - target, axis=1)


def robust_similarity(source, target, max_error):
    rng = np.random.default_rng(0)
    best_score = (0, -math.inf)
    best_transform = None
    best_inliers = None
    for _ in range(512):
        sample = rng.choice(len(source), 3, replace=False)
        transform = fit_similarity(source[sample], target[sample])
        if transform is None:
            continue
        errors = alignment_errors(source, target, transform)
        inliers = errors <= max_error
        score = (np.count_nonzero(inliers), -np.sum(errors[inliers] ** 2))
        if score > best_score:
            best_score, best_transform, best_inliers = score, transform, inliers

    if best_score[0] < 3:
        raise ValueError("could not fit a similarity with three non-collinear GPS matches")

    for _ in range(10):
        transform = fit_similarity(source[best_inliers], target[best_inliers])
        if transform is None:
            break
        inliers = alignment_errors(source, target, transform) <= max_error
        if np.count_nonzero(inliers) < 3:
            break
        best_transform = transform
        if np.array_equal(inliers, best_inliers):
            break
        best_inliers = inliers
    return best_transform


def estimate_georeference(cameras_path, exif_json_path, max_error):
    exif_data = json.loads(exif_json_path.read_text(encoding="utf-8"))
    if exif_data["coordinate_system"] != "WGS84":
        raise ValueError(f"{exif_json_path}: expected WGS84 GPS coordinates")
    origin_name = exif_data["enu_origin_image"]
    images = exif_data["images"]
    origin_info = images[origin_name]
    gps_fields = ("latitude_deg", "longitude_deg", "height_m")
    origin = np.array([origin_info[field] for field in gps_fields], dtype=np.float64)
    gps_by_stem = {Path(name).stem: gps for name, gps in images.items()}
    if len(gps_by_stem) != len(images):
        raise ValueError(f"{exif_json_path}: GPS image names must have unique stems")

    names, centers = read_camera_centers(cameras_path)
    indices = [index for index, name in enumerate(names) if Path(name).stem in gps_by_stem]
    if len(indices) < 3:
        raise ValueError("at least three camera centers must match EXIF GPS image names")
    gps = np.array([
        [gps_by_stem[Path(names[index]).stem][field] for field in gps_fields]
        for index in indices
    ], dtype=np.float64)
    if not np.isfinite(gps).all() or not np.isfinite(origin).all():
        raise ValueError(f"{exif_json_path}: GPS positions must be finite")

    source, target = centers[indices], wgs84_to_enu(gps, origin)
    transform = robust_similarity(source, target, max_error)
    scale, matrix, translation = transform
    rotation = Rotation.from_matrix(matrix)
    errors = alignment_errors(source, target, transform)
    stats = {
        "matched_cameras": len(indices),
        "total_cameras": len(names),
        "inlier_cameras": int(np.count_nonzero(errors <= max_error)),
        "inlier_threshold_m": max_error,
        "mean_m": float(np.mean(errors)),
        "median_m": float(np.median(errors)),
        "p95_m": float(np.percentile(errors, 95)),
        "max_m": float(np.max(errors)),
    }
    enu_to_ecef = np.eye(4)
    enu_to_ecef[:3, :3] = ecef_to_enu_rotation(origin).T
    enu_to_ecef[:3, 3] = wgs84_to_ecef(origin)
    georeference = {
        "coordinate_system": "WGS84 local ENU (meters)",
        "axes": ["east", "north", "up"],
        "enu_origin": {"image": origin_name, **origin_info},
        "height_source": exif_data["height_source"],
        "enu_to_ecef": {
            "target_crs": "EPSG:4978",
            "matrix_4x4": enu_to_ecef.tolist(),
            "convention": "[X, Y, Z, 1] = matrix_4x4 @ [east, north, up, 1]",
        },
        "model_to_enu": {
            "scale": float(scale),
            "quaternion_wxyz": rotation.as_quat(scalar_first=True).tolist(),
            "translation_m": translation.tolist(),
        },
        "camera_alignment": stats,
    }
    return (scale, rotation, translation), georeference


def align_from_exif(input_path, cameras_path, exif_json_path, output_path, max_error):
    (scale, rotation, translation), georeference = estimate_georeference(cameras_path, exif_json_path, max_error)
    return align_ply(input_path, output_path, scale, rotation, translation, georeference), georeference


def real_sh_band(degree, directions):
    # 2DGS uses real SH in m=-l..l order with the Condon-Shortley phase.
    x, y, z = directions.T
    polar = np.arccos(np.clip(z, -1, 1))
    azimuth = np.arctan2(y, x)
    orders = np.arange(-degree, degree + 1)
    harmonics = sph_harm_y(degree, np.abs(orders), polar[:, None], azimuth[:, None])
    return np.where(orders < 0, harmonics.imag, harmonics.real) * np.where(orders == 0, 1, math.sqrt(2))


def sh_rotation(rotation, degree):
    # Fit each band independently so that c_enu evaluated at d_enu gives
    # the same color as c_model evaluated at R^-1 d_enu.
    samples = np.arange(32) + 0.5
    z = 1 - 2 * samples / len(samples)
    azimuth = math.pi * (3 - math.sqrt(5)) * samples
    radius = np.sqrt(1 - z * z)
    enu_directions = np.column_stack((radius * np.cos(azimuth), radius * np.sin(azimuth), z))
    model_directions = rotation.inv().apply(enu_directions)

    count = (degree + 1) ** 2 - 1
    transform = np.zeros((count, count))
    for band in range(1, degree + 1):
        indices = slice(band ** 2 - 1, (band + 1) ** 2 - 1)
        enu_basis = real_sh_band(band, enu_directions)
        model_basis = real_sh_band(band, model_directions)
        transform[indices, indices] = np.linalg.lstsq(enu_basis, model_basis, rcond=None)[0]
    return transform


def align_ply(input_path, output_path, scale, rotation, translation, georeference):
    with input_path.open("rb") as source:
        header, vertex_count, properties = read_ply_header(source)
        fields = {name.decode("ascii"): index for index, name in enumerate(properties)}
        xyz = [fields[name] for name in ("x", "y", "z")]
        scales = [fields[name] for name in ("scale_0", "scale_1")]
        rotations = [fields[f"rot_{i}"] for i in range(4)]
        normals = [fields[name] for name in ("nx", "ny", "nz") if name in fields]
        if len(normals) not in (0, 3):
            raise ValueError("expected either zero or three normal fields")

        sh_count = sum(name.startswith("f_rest_") for name in fields)
        degree = math.isqrt(sh_count // 3 + 1) - 1
        if degree > 3 or sh_count != 3 * ((degree + 1) ** 2 - 1):
            raise ValueError("expected complete 2DGS spherical harmonics through degree 0, 1, 2 or 3")
        sh_fields = [fields[f"f_rest_{i}"] for i in range(sh_count)]
        sh_transform = sh_rotation(rotation, degree)

        # Keep the origin and CRS with the PLY, in a standard PLY comment.
        header_lines = header.splitlines(keepends=True)
        line_ending = b"\r\n" if header_lines[1].endswith(b"\r\n") else b"\n"
        header_lines.insert(2, json_comment("georeference", georeference, line_ending))

        log_scale = math.log(scale)
        stride = len(properties)
        batch_size = 32768
        with atomic_ply_output(output_path) as target:
            target.writelines(header_lines)
            for first_vertex in range(0, vertex_count, batch_size):
                count = min(batch_size, vertex_count - first_vertex)
                vertices = np.fromfile(source, dtype="<f4", count=count * stride).reshape(count, stride)
                vertices[:, xyz] = scale * rotation.apply(vertices[:, xyz]) + translation
                vertices[:, scales] = vertices[:, scales].astype(np.float64) + log_scale
                local_rotations = Rotation.from_quat(vertices[:, rotations], scalar_first=True)
                vertices[:, rotations] = (rotation * local_rotations).as_quat(scalar_first=True)
                if normals:
                    vertices[:, normals] = rotation.apply(vertices[:, normals])
                if sh_count:
                    coefficients = vertices[:, sh_fields].reshape(count, 3, -1)
                    vertices[:, sh_fields] = (coefficients @ sh_transform.T).reshape(count, sh_count)
                vertices.tofile(target)
    return vertex_count
