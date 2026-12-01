"""Localize a query photo against the observed 2D–3D tracks of a COLMAP model."""

import json
import struct
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from rank_2dgs_references import rank_references_by_covisibility


CAMERA_RECORD = struct.Struct("<iiQQ")
# Parameter counts indexed by COLMAP camera model ID.
CAMERA_PARAMETER_COUNTS = (3, 4, 4, 5, 8, 8, 12, 5, 4, 5, 12, 16, 4, 5, 3, 4, 6, 2)
IMAGE_RECORD = struct.Struct("<idddddddi")
POINT_RECORD = struct.Struct("<QdddBBBdQ")
OBSERVATION = np.dtype([("xy", "<f8", (2,)), ("point_id", "<i8")])
OBSERVATION_RADIUS_PX = 1.5
PNP_THRESHOLD_PX = 4.0


def read_query_intrinsics(pose_path, camera_matrix=None):
    """Read the OpenCV pinhole matrix, preferring an explicit calibration."""
    if camera_matrix is None:
        metadata = json.loads(Path(pose_path).read_text(encoding="utf-8-sig"))
        camera_matrix = metadata["intrinsics"]["K"]
    matrix = np.asarray(camera_matrix, dtype=np.float64)
    if (matrix.shape != (3, 3) or not np.isfinite(matrix).all()
            or matrix[0, 0] <= 0 or matrix[1, 1] <= 0
            or not np.allclose(matrix[2], [0, 0, 1])
            or matrix[0, 1] != 0 or matrix[1, 0] != 0):
        raise ValueError("expected a finite OpenCV pinhole camera matrix with positive focal lengths")
    return matrix


def read_colmap_camera_sizes(cameras_path):
    sizes = {}
    with cameras_path.open("rb") as file:
        count, = struct.unpack("<Q", file.read(8))
        for _ in range(count):
            camera_id, model_id, width, height = CAMERA_RECORD.unpack(file.read(CAMERA_RECORD.size))
            if not 0 <= model_id < len(CAMERA_PARAMETER_COUNTS):
                raise ValueError(f"{cameras_path}: unsupported COLMAP camera model ID {model_id}")
            file.seek(CAMERA_PARAMETER_COUNTS[model_id] * 8, 1)
            sizes[camera_id] = (width, height)
        if file.tell() != cameras_path.stat().st_size:
            raise ValueError(f"{cameras_path}: COLMAP camera records do not match the file size")
    return sizes


def read_colmap_image_index(images_path):
    """Index image poses and observation offsets without loading all observations."""
    with images_path.open("rb") as file:
        count, = struct.unpack("<Q", file.read(8))
        for _ in range(count):
            image_id, *pose, camera_id = IMAGE_RECORD.unpack(file.read(IMAGE_RECORD.size))
            name = bytearray()
            byte = file.read(1)
            while byte and byte != b"\0":
                name.extend(byte)
                byte = file.read(1)
            if not byte:
                raise ValueError(f"{images_path}: missing COLMAP image name terminator")
            num_observations, = struct.unpack("<Q", file.read(8))
            offset = file.tell()
            file.seek(num_observations * OBSERVATION.itemsize, 1)
            rotation = Rotation.from_quat(pose[:4], scalar_first=True).as_matrix().T
            center = -rotation @ pose[4:]
            yield name.decode("utf-8"), image_id, camera_id, rotation, center, offset, num_observations
        if file.tell() != images_path.stat().st_size:
            raise ValueError(f"{images_path}: COLMAP image records do not match the file size")


def select_references(images_path, image_path, reference_dir, initial_pose, sim3, reference_count):
    scale, model_rotation, model_translation = sim3
    camera_sizes = read_colmap_camera_sizes(images_path.with_name("cameras.bin"))
    ranked = []
    for name, image_id, camera_id, rotation, center, offset, count in read_colmap_image_index(images_path):
        path = reference_dir / name
        if path.stem == image_path.stem or count == 0 or not path.is_file():
            continue
        center_enu = scale * (model_rotation @ center) + model_translation
        direction_enu = model_rotation @ rotation[:, 2]
        distance = float(np.linalg.norm(center_enu - initial_pose[:3, 3]))
        angle = float(np.degrees(np.arccos(np.clip(direction_enu @ initial_pose[:3, 2], -1, 1))))
        ranked.append((distance + 0.25 * angle, name, path, image_id, offset, count, distance, angle,
                       camera_sizes[camera_id]))
    if len(ranked) < 2:
        raise ValueError(f"fewer than two reference images from {images_path} exist in {reference_dir}")
    return sorted(ranked, key=lambda item: (item[0], item[1]))[:reference_count]


def detect_features(path, detector):
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_GRAYSCALE | cv2.IMREAD_IGNORE_ORIENTATION)
    if image is None:
        raise ValueError(f"could not decode image: {path}")
    keypoints, descriptors = detector.detectAndCompute(image, None)
    pixels = np.asarray([point.pt for point in keypoints], dtype=np.float64).reshape(-1, 2)
    return image.shape[::-1], pixels, descriptors


def match_tracks(query_pixels, query_descriptors, reference_pixels, reference_descriptors, observations, matcher):
    if reference_descriptors is None or len(reference_descriptors) < 2:
        return 0, 0, []
    nearest = matcher.knnMatch(query_descriptors, reference_descriptors, k=2)
    ratio_matches = [first for first, second in nearest if first.distance < 0.75 * second.distance]
    unique = {}
    for match in sorted(ratio_matches, key=lambda item: item.distance):
        unique.setdefault(match.trainIdx, match.queryIdx)
    if len(unique) < 8:
        return len(unique), 0, []
    reference_ids = np.asarray(list(unique))
    query_ids = np.asarray(list(unique.values()))
    _, inlier_mask = cv2.findFundamentalMat(
        query_pixels[query_ids], reference_pixels[reference_ids], cv2.USAC_MAGSAC, 2.0, 0.999, 5000,
    )
    if inlier_mask is None:
        return len(unique), 0, []
    inliers = inlier_mask.ravel().astype(bool)
    # COLMAP stores pixel centers at (0.5, 0.5), while OpenCV SIFT uses (0, 0).
    distance, nearest_observation = cKDTree(observations["xy"] - 0.5).query(reference_pixels[reference_ids[inliers]])
    point_ids = observations["point_id"][nearest_observation]
    linked = (distance <= OBSERVATION_RADIUS_PX) & (point_ids >= 0)
    pairs = list(zip(query_ids[inliers][linked], point_ids[linked]))
    return len(unique), int(inliers.sum()), pairs


def read_colmap_points(points_path, point_ids):
    points = {}
    with points_path.open("rb") as file:
        count, = struct.unpack("<Q", file.read(8))
        for _ in range(count):
            point_id, x, y, z, _, _, _, _, track_length = POINT_RECORD.unpack(file.read(POINT_RECORD.size))
            if point_id in point_ids:
                points[point_id] = (x, y, z)
                if len(points) == len(point_ids):
                    break
            file.seek(track_length * 8, 1)
    if point_ids - points.keys():
        raise ValueError(f"{points_path}: referenced COLMAP point IDs are missing")
    return points


def resolve_candidates(candidates, query_pixels):
    points_by_pixel = {}
    for (query_id, point_id), references in candidates.items():
        pixel = tuple(query_pixels[query_id])
        points_by_pixel.setdefault(pixel, {}).setdefault(point_id, set()).update(references)
    pixels_by_point = {}
    for pixel, points in points_by_pixel.items():
        ranked = sorted(points, key=lambda point_id: -len(points[point_id]))
        point_id = ranked[0]
        if len(ranked) == 1 or len(points[point_id]) > len(points[ranked[1]]):
            pixels_by_point.setdefault(point_id, []).append((pixel, points[point_id]))
    matches = []
    for point_id, references_by_pixel in pixels_by_point.items():
        ranked = sorted(references_by_pixel, key=lambda item: -len(item[1]))
        pixel, references = ranked[0]
        if len(ranked) == 1 or len(references) > len(ranked[1][1]):
            matches.append((pixel, point_id, references))
    return matches


def reprojection_errors(geometry, pixels, matrix, rvec, tvec):
    predicted = cv2.projectPoints(geometry, rvec, tvec, matrix, None)[0][:, 0, :]
    errors = np.linalg.norm(predicted - pixels, axis=1)
    depth = geometry @ cv2.Rodrigues(rvec)[0][2] + tvec.ravel()[2]
    return np.where(depth > 0, errors, np.inf)


def solve_pose(geometry, pixels, matrix):
    if len(geometry) < 6:
        return None
    success, rvec, tvec, inliers = cv2.solvePnPRansac(
        geometry, pixels, matrix, None, iterationsCount=8000, reprojectionError=PNP_THRESHOLD_PX,
        confidence=0.999, flags=cv2.SOLVEPNP_AP3P,
    )
    if not success or inliers is None or len(inliers) < 6:
        return None
    ids = inliers.ravel()
    rvec, tvec = cv2.solvePnPRefineLM(geometry[ids], pixels[ids], matrix, None, rvec, tvec)
    errors = reprojection_errors(geometry, pixels, matrix, rvec, tvec)
    inliers = errors <= PNP_THRESHOLD_PX
    if inliers.sum() < 6:
        return None
    rotation = cv2.Rodrigues(rvec)[0].T
    return rvec, tvec, rotation, -rotation @ tvec.ravel(), inliers, errors


def validate_reference_groups(geometry, pixels, camera_matrix, support, scale):
    groups = []
    solutions = []
    for parity in (0, 1):
        used = np.asarray([any(index % 2 == parity for index in refs) for refs in support])
        fit = solve_pose(geometry[used], pixels[used], camera_matrix)
        if fit is None:
            groups.append({"group": parity, "fitted": False, "pairs": int(used.sum())})
            continue
        rvec, tvec, rotation, center, inliers, errors = fit
        diagnostics = {"group": parity, "fitted": True, "pairs": int(used.sum()),
                       "inliers": int(inliers.sum()), "median_reprojection_px": float(np.median(errors[inliers]))}
        if np.any(~used):
            held_out = reprojection_errors(geometry[~used], pixels[~used], camera_matrix, rvec, tvec)
            median = float(np.median(held_out))
            diagnostics.update(held_out_pairs=len(held_out), held_out_inliers=int(np.count_nonzero(held_out <= PNP_THRESHOLD_PX)),
                               held_out_median_px=median if np.isfinite(median) else None)
        groups.append(diagnostics)
        solutions.append((rotation, center))
    result = {"groups": groups, "passed": None, "center_difference_m": None, "rotation_difference_deg": None}
    if len(solutions) == 2:
        (first_r, first_c), (second_r, second_c) = solutions
        result["center_difference_m"] = float(scale * np.linalg.norm(first_c - second_c))
        result["rotation_difference_deg"] = float(np.degrees(Rotation.from_matrix(first_r @ second_r.T).magnitude()))
        medians = [group.get("held_out_median_px") for group in groups]
        if all("held_out_pairs" in group for group in groups):
            result["passed"] = all(value is not None and value <= PNP_THRESHOLD_PX for value in medians)
    return result


def localize_image(image_path, pose_path, sparse_dir, reference_dir, georeference, camera_matrix, reference_count=8):
    """Return a JSON-serializable pose and verification in model and ENU frames."""
    image_path, pose_path, sparse_dir, reference_dir = map(Path, (image_path, pose_path, sparse_dir, reference_dir))
    if reference_count < 2:
        raise ValueError("reference_count must be at least 2")
    camera_matrix = read_query_intrinsics(pose_path, camera_matrix)
    metadata = json.loads(pose_path.read_text(encoding="utf-8-sig"))
    if metadata.get("image") and Path(metadata["image"]).name != image_path.name:
        raise ValueError(f"{pose_path}: pose belongs to a different image")
    query_pose = metadata["pose"]
    if query_pose.get("camera_axes") != "opencv_x_right_y_down_z_forward" or query_pose.get("image_mirrored_x_relative_to_pose", False):
        raise ValueError("query pose must correspond to the image's unmirrored OpenCV camera axes")
    camera_to_ecef = np.asarray(query_pose["camera_to_ecef"], dtype=np.float64)
    enu_to_ecef = np.asarray(georeference["enu_to_ecef"]["matrix_4x4"], dtype=np.float64)
    for name, transform in (("camera_to_ecef", camera_to_ecef), ("enu_to_ecef", enu_to_ecef)):
        if (transform.shape != (4, 4) or not np.isfinite(transform).all()
                or not np.allclose(transform[3], [0, 0, 0, 1])
                or not np.allclose(transform[:3, :3].T @ transform[:3, :3], np.eye(3), atol=1e-6)
                or np.linalg.det(transform[:3, :3]) <= 0):
            raise ValueError(f"{name} must be a finite proper rigid transformation")
    initial_pose = np.linalg.solve(enu_to_ecef, camera_to_ecef)
    model_transform = georeference["model_to_enu"]
    scale = float(model_transform["scale"])
    model_rotation = Rotation.from_quat(model_transform["quaternion_wxyz"], scalar_first=True).as_matrix()
    model_translation = np.asarray(model_transform["translation_m"], dtype=np.float64)
    if not np.isfinite(scale) or scale <= 0 or model_translation.shape != (3,) or not np.isfinite(model_translation).all():
        raise ValueError("invalid model-to-ENU scale or translation")
    images_path = sparse_dir / "images.bin"
    points_path = sparse_dir / "points3D.bin"
    sim3 = (scale, model_rotation, model_translation)
    reference_pool = select_references(images_path, image_path, reference_dir, initial_pose, sim3, None)
    detector = cv2.SIFT_create(nfeatures=6500)
    image_size, query_pixels, query_descriptors = detect_features(image_path, detector)
    if query_descriptors is None or len(query_descriptors) < 8:
        raise ValueError(f"{image_path}: too few SIFT features for localization")
    output_size = metadata.get("output_size")
    if output_size and image_size != (output_size["width"], output_size["height"]):
        raise ValueError(f"{pose_path}: pose metadata image size does not match the actual image")
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    cache = {}

    def attempt(references, method):
        candidates = {}
        reference_diagnostics = []
        with images_path.open("rb") as file:
            for index, (_, name, path, image_id, offset, count, distance, angle, expected_size) in enumerate(references):
                if image_id not in cache:
                    size, reference_pixels, descriptors = detect_features(path, detector)
                    if size != expected_size:
                        raise ValueError(f"{path}: reference image size {size} differs from COLMAP size {expected_size}")
                    file.seek(offset)
                    observations = np.frombuffer(file.read(count * OBSERVATION.itemsize), dtype=OBSERVATION)
                    cache[image_id] = match_tracks(query_pixels, query_descriptors, reference_pixels,
                                                   descriptors, observations, matcher)
                matched, geometric, pairs = cache[image_id]
                for pair in pairs:
                    candidates.setdefault(pair, set()).add(index)
                reference_diagnostics.append({"image": name, "colmap_image_id": image_id, "distance_m": distance,
                                              "angle_deg": angle, "sift_matches": matched,
                                              "geometric_inliers": geometric, "linked_matches": len(pairs)})
        matches = resolve_candidates(candidates, query_pixels)
        diagnostics = {
            "reference_selection": method,
            "reference_count": len(references),
            "references": reference_diagnostics,
            "candidate_pairs": len(candidates),
            "unambiguous_pairs": len(matches),
        }
        if len(matches) < 6:
            return None, {**diagnostics, "status": "too_few_correspondences"}
        points = read_colmap_points(points_path, {point_id for _, point_id, _ in matches})
        geometry = np.asarray([points[point_id] for _, point_id, _ in matches], dtype=np.float64)
        pixels = np.asarray([pixel for pixel, _, _ in matches], dtype=np.float64)
        support = [refs for _, _, refs in matches]
        fit = solve_pose(geometry, pixels, camera_matrix)
        if fit is None:
            return None, {**diagnostics, "status": "pnp_failed"}
        _, _, _, _, inliers, errors = fit
        split = validate_reference_groups(geometry, pixels, camera_matrix, support, scale)
        diagnostics.update({
            "status": "validated" if split["passed"] else "split_failed",
            "multi_reference_pairs": sum(len(refs) > 1 for refs in support),
            "pnp_threshold_px": PNP_THRESHOLD_PX,
            "inliers": int(inliers.sum()),
            "unique_inlier_query_pixels": int(np.count_nonzero(inliers)),
            "median_reprojection_px": float(np.median(errors[inliers])),
            "p90_reprojection_px": float(np.percentile(errors[inliers], 90)),
            "inlier_pixel_bounds_xyxy": np.concatenate((pixels[inliers].min(axis=0), pixels[inliers].max(axis=0))).tolist(),
            "split_validation": split,
        })
        return fit, diagnostics

    fit, diagnostics = attempt(reference_pool[:reference_count], "position_and_angle")
    if diagnostics["status"] != "validated":
        overlap_refs = rank_references_by_covisibility(images_path, points_path, reference_pool,
                                                      initial_pose, sim3, camera_matrix, image_size)
        other_fit, other = attempt(overlap_refs[:reference_count], "projected_colmap_overlap")
        attempts = [{key: result[key] for key in ("reference_selection", "unambiguous_pairs", "status")}
                    for result in (diagnostics, other)]
        if other["status"] == "validated" or fit is None:
            fit, diagnostics = other_fit, other
        diagnostics["reference_attempts"] = attempts
    if fit is None:
        raise ValueError(f"PnP/RANSAC could not estimate a supported query pose at {PNP_THRESHOLD_PX:g} px: "
                         f"{diagnostics['reference_attempts']}")
    _, _, rotation, center, _, _ = fit
    camera_to_model = np.eye(4)
    camera_to_model[:3, :3] = rotation
    camera_to_model[:3, 3] = center
    camera_to_enu = np.eye(4)
    camera_to_enu[:3, :3] = model_rotation @ rotation
    camera_to_enu[:3, 3] = scale * (model_rotation @ center) + model_translation
    return {
        "image": image_path.name,
        "image_size": {"width": image_size[0], "height": image_size[1]},
        "camera_axes": "opencv_x_right_y_down_z_forward",
        "camera_matrix": camera_matrix.tolist(),
        "camera_to_model": camera_to_model.tolist(),
        "camera_to_enu": camera_to_enu.tolist(),
        "camera_to_ecef": (enu_to_ecef @ camera_to_enu).tolist(),
        "initial_camera_to_enu": initial_pose.tolist(),
        "diagnostics": diagnostics,
    }
