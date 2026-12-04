import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from PIL import Image

from align_2dgs_to_enu import estimate_georeference
from exif_gps import extract_exif_to_json
from localize_2dgs_image import localize_image
from ply_io import read_ply_header
from render_2dgs_mapping import render_mapping


DATASET = Path(r"D:\Data\DjiData\拍摄带畸变参数")
QUERY_CALIBRATION = Path(r"D:\Data\DjiData\24PYIZ4wKO\calib_m4e.json")
QUERY_NAME = "1789805870959.jpg"
INPUT_ERRORS = (OSError, KeyError, TypeError, ValueError, cv2.error)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def query_camera_matrix(args, image_size, pose_path):
    if args.intrinsics is not None:
        fx, fy, cx, cy = args.intrinsics
        return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]]), "command line"

    calibration = args.calibration
    if calibration is None and args.image.name == QUERY_NAME and QUERY_CALIBRATION.is_file():
        calibration = QUERY_CALIBRATION
    if calibration is None:
        metadata = read_json(pose_path)
        source = metadata["intrinsics"].get("focal_length_source", "query pose JSON")
        if "estimate" in source:
            raise ValueError("query JSON contains estimated intrinsics; supply --calibration or --intrinsics")
        return np.asarray(metadata["intrinsics"]["K"], dtype=np.float64), source

    data = read_json(calibration)
    source_size = (data["image_width"], data["image_height"])
    if any(dimension <= 0 for dimension in source_size):
        raise ValueError(f"{calibration}: calibration dimensions must be positive")
    oriented_size = read_json(pose_path).get("oriented_source_size")
    if source_size != image_size and oriented_size is not None:
        if source_size != (oriented_size["width"], oriented_size["height"]):
            raise ValueError("calibration size must match the query image or its oriented source image")
    factors = np.asarray(image_size, dtype=np.float64) / source_size
    matrix = np.asarray(data["K"], dtype=np.float64)
    if matrix.shape != (3, 3):
        raise ValueError(f"{calibration}: expected a 3 by 3 camera matrix")
    matrix[:2, :2] *= factors[:, None]
    matrix[:2, 2] = (matrix[:2, 2] + 0.5) * factors - 0.5
    return matrix, str(calibration.resolve())


def read_model_georeference(model):
    with model.open("rb") as source:
        header, count, _ = read_ply_header(source)
    prefix = b"comment georeference "
    for line in header.splitlines():
        if line.startswith(prefix):
            return count, json.loads(line[len(prefix):])
    return count, None


def get_georeference(args, embedded, stage):
    if embedded is not None:
        if embedded.get("coordinate_system") != "WGS84 local ENU (meters)":
            raise ValueError("the model's georeference must describe WGS84 local ENU")
        if args.georeference is not None:
            external = read_json(args.georeference)
            for key in ("enu_to_ecef", "model_to_enu"):
                if external[key] != embedded[key]:
                    raise ValueError(f"--georeference disagrees with the model's embedded {key}")
        return embedded, "embedded PLY metadata"
    if args.georeference is not None:
        return read_json(args.georeference), str(args.georeference.resolve())

    # The untransformed model can use an existing sidecar or the same EXIF fit as process_2dgs.py.
    for parent in (args.model.parent / "wgs84", args.workspace / "output" / "wgs84"):
        sidecar = parent / "georeference.json"
        try:
            return read_json(sidecar), str(sidecar.resolve())
        except (FileNotFoundError, PermissionError):
            continue
    exif_path = stage / "exif_gps.json"
    extract_exif_to_json(args.gps_images, exif_path)
    _, georeference = estimate_georeference(args.cameras, exif_path, 2.0)
    exif_path.unlink()
    return georeference, "EXIF fit to cameras.json"


def load_scene(args, stage):
    count, embedded = read_model_georeference(args.model)
    georeference, source = get_georeference(args, embedded, stage)
    return count, "enu" if embedded is not None else "model", georeference, source


def save_overlay(photo, result, mask, path):
    render = result["rgb"]
    strength = 0.5 * np.clip(result["alpha"], 0, 1)[..., None]
    blend = np.rint(np.clip(photo * (1 - strength) + render * 0.5, 0, 255)).astype(np.uint8)
    borders, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    panels = [photo.copy(), render.copy(), blend]
    for panel, title in zip(panels, ("PHOTO", "2DGS", "OVERLAY"), strict=True):
        cv2.drawContours(panel, borders, -1, (30, 240, 90), 2, cv2.LINE_AA)
        cv2.putText(panel, title, (32, 62), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 0), 8, cv2.LINE_AA)
        cv2.putText(panel, title, (32, 62), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 2, cv2.LINE_AA)
    Image.fromarray(np.concatenate(panels, axis=1)).save(path)


def run_pipeline(args, scene=None):
    output_dir = args.output_dir
    if os.path.lexists(output_dir):
        raise FileExistsError(f"output directory already exists: {output_dir}")
    output_parent = output_dir.parent.resolve()
    output_parent.mkdir(parents=True, exist_ok=True)
    output_dir = output_parent / output_dir.name
    with Image.open(args.image) as image:
        photo = np.asarray(image.convert("RGB"))
    with Image.open(args.mask) as image:
        mask = np.asarray(image.convert("L")) > 0
    if mask.shape != photo.shape[:2] or not mask.any():
        raise ValueError("mask must be nonempty and have the same dimensions as the query image")

    camera_matrix, calibration_source = query_camera_matrix(args, photo.shape[1::-1], args.pose)
    with TemporaryDirectory(prefix=".mask-mapping-", dir=output_parent) as temporary:
        stage = Path(temporary).resolve()
        count, model_frame, georeference, georeference_source = scene if scene is not None else load_scene(args, stage)
        print("[1-3/4] Select references, match sparse tracks, and solve PnP.", flush=True)
        localization = localize_image(args.image, args.pose, args.sparse, args.reference_images,
                                      georeference, camera_matrix, args.references)
        diagnostics = localization["diagnostics"]
        split = diagnostics["split_validation"]
        if not split["passed"]:
            raise ValueError(f"reference groups did not validate the estimated pose: {json.dumps(split)}. "
                             f"Reference attempts: {diagnostics.get('reference_attempts', [])}")
        if diagnostics["reference_selection"] == "projected_colmap_overlap":
            print("        Retried with reference images ranked by projected COLMAP overlap.", flush=True)
        print(f"        {diagnostics['inliers']} PnP inliers, median {diagnostics['median_reprojection_px']:.2f} px. "
              f"Reference groups differ by {split['center_difference_m']:.3f} m and "
              f"{split['rotation_difference_deg']:.3f} degrees.", flush=True)

        print(f"[4/4] Render and map mask pixels against {count:,} 2D Gaussians.", flush=True)
        scene_scale = float(georeference["model_to_enu"]["scale"])
        meters_per_unit = 1.0 if model_frame == "enu" else scene_scale
        # The upstream rasterizer clips at 0.2 training units, in either PLY frame.
        result = render_mapping(args.model, np.asarray(localization[f"camera_to_{model_frame}"]),
                                camera_matrix, mask, meters_per_unit=meters_per_unit, near_m=0.2 * scene_scale)
        valid_pixels = int(np.count_nonzero(result["pixel_status"] == 0))
        if valid_pixels == 0:
            raise ValueError("the mask has no supported 2DGS surface intersections at the estimated pose")
        localization.update({
            "camera_matrix_source": calibration_source,
            "georeference_source": georeference_source,
            "georeference": georeference,
            "mask_mapping": {
                **result["metadata"],
                "mask": str(args.mask.resolve()),
                "model": str(args.model.resolve()),
                "model_frame": model_frame,
                "model_gaussians": count,
                "masked_pixels": int(np.count_nonzero(mask)),
                "valid_pixels": valid_pixels,
                "unique_gaussians": int(len(np.unique(result["gaussian_ids"]))),
                "gaussian_id_convention": "zero-based vertex row of the supplied PLY",
                "mapping_layout": "for pixel i, use gaussian_ids[offsets[i]:offsets[i+1]] and matching weights",
            },
        })
        with (stage / "pose_refined.json").open("x", encoding="utf-8") as file:
            json.dump(localization, file, ensure_ascii=False, indent=2, allow_nan=False)
            file.write("\n")
        save_overlay(photo, result, mask, stage / "alignment_overlay.png")
        np.savez_compressed(stage / "mask_mapping.npz", **{
            key: result[key] for key in
            ("depth_m", "alpha", "pixel_xy", "surface_depth_m", "offsets", "gaussian_ids", "weights", "pixel_status")
        })
        if os.path.lexists(output_dir):
            raise FileExistsError(f"output directory already exists: {output_dir}")
        stage.rename(output_dir)
    print(f"Mapped {valid_pixels:,} of {np.count_nonzero(mask):,} mask pixels. Saved outputs to {output_dir}", flush=True)
    return localization["mask_mapping"]


def read_batch(manifest):
    manifest = manifest.resolve()
    items = read_json(manifest)
    if not isinstance(items, list) or not items:
        raise ValueError(f"{manifest}: expected a nonempty JSON array of mapping jobs")

    keys = ("image", "pose", "mask")
    jobs = []
    for index, item in enumerate(items, 1):
        if not isinstance(item, dict) or set(item) != set(keys):
            raise ValueError(f"{manifest}: job {index} must contain image, pose and mask paths")
        if any(not isinstance(item[key], str) or not item[key].strip() for key in keys):
            raise ValueError(f"{manifest}: job {index} paths must be nonempty strings")
        jobs.append({key: manifest.parent / item[key] for key in keys})
    return jobs


def run_batch(args):
    jobs = read_batch(args.batch)
    output_dir = args.output_dir
    if os.path.lexists(output_dir):
        raise FileExistsError(f"output directory already exists: {output_dir}")
    parent = output_dir.parent.resolve()
    parent.mkdir(parents=True, exist_ok=True)
    output_dir = parent / output_dir.name
    with TemporaryDirectory(prefix=".mask-scene-", dir=parent) as temporary:
        scene = load_scene(args, Path(temporary))
    output_dir.mkdir()

    results = []
    for index, paths in enumerate(jobs, 1):
        destination = output_dir / f"{index:03d}_{paths['image'].stem}"
        job = argparse.Namespace(**{**vars(args), **paths, "output_dir": destination})
        record = {**{key: str(path) for key, path in paths.items()}, "output_dir": destination.name}
        print(f"[{index}/{len(jobs)}] {job.image.name} with {job.mask.name}", flush=True)
        try:
            cv2.setRNGSeed(7)
            stats = run_pipeline(job, scene)
            record.update(status="ok", masked_pixels=stats["masked_pixels"], valid_pixels=stats["valid_pixels"])
        except INPUT_ERRORS as error:
            record.update(status="failed", error=str(error))
            print(f"Job {index} failed: {error}", flush=True)
        results.append(record)

    succeeded = sum(record["status"] == "ok" for record in results)
    failed = len(results) - succeeded
    summary = {"total": len(results), "succeeded": succeeded, "failed": failed, "jobs": results}
    summary_path = output_dir / "batch_summary.json"
    with TemporaryDirectory(prefix=".summary-", dir=output_dir) as temporary:
        staged_summary = Path(temporary) / summary_path.name
        staged_summary.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        staged_summary.rename(summary_path)
    print(f"Batch finished: {succeeded} succeeded, {failed} failed. Summary: {summary_path}", flush=True)
    return failed


def main():
    workspace = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Localize a query image using COLMAP tracks and map its mask to 2DGS.")
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--image", type=Path, default=workspace / "images" / QUERY_NAME)
    inputs.add_argument("--batch", type=Path, help="JSON array of jobs with image, pose and mask paths")
    parser.add_argument("--pose", type=Path, help="query sidecar JSON (default: IMAGE.jpg.json)")
    parser.add_argument("--mask", type=Path, help="binary mask (default: masks/IMAGE_STEM.png)")
    parser.add_argument("--sparse", type=Path, default=workspace / "sparse" / "0")
    parser.add_argument("--reference-images", type=Path, default=DATASET / "images_2560x1440")
    parser.add_argument("--references", type=int, default=8)
    parser.add_argument("--model", type=Path, default=workspace / "point_cloud" / "iteration_30000" / "point_cloud.ply",
                        help="full original 2DGS PLY or ENU PLY with embedded georeference")
    parser.add_argument("--georeference", type=Path, help="existing model-to-ENU JSON sidecar")
    parser.add_argument("--gps-images", type=Path, default=DATASET / "images_raw",
                        help="original EXIF JPEGs used if a georeference sidecar cannot be read")
    parser.add_argument("--cameras", type=Path, default=workspace / "cameras.json",
                        help="training cameras used to fit georeference from EXIF GPS")
    intrinsics = parser.add_mutually_exclusive_group()
    intrinsics.add_argument("--calibration", type=Path, help="calibration JSON with K and image dimensions")
    intrinsics.add_argument("--intrinsics", type=float, nargs=4, metavar=("FX", "FY", "CX", "CY"),
                            help="intrinsics of the processed, undistorted query image")
    parser.add_argument("--output-dir", type=Path,
                        help="new output directory (default: mask_mapping/IMAGE_STEM or mask_mapping/BATCH_STEM_batch)")
    args = parser.parse_args()
    args.workspace = workspace
    if args.references < 2:
        parser.error("--references must be at least 2")

    try:
        if args.batch is not None:
            if args.pose is not None or args.mask is not None:
                parser.error("--pose and --mask must be specified per job in the batch JSON")
            args.output_dir = args.output_dir or workspace / "mask_mapping" / f"{args.batch.stem}_batch"
            if run_batch(args):
                parser.exit(1)
        else:
            args.pose = args.pose or args.image.with_name(args.image.name + ".json")
            args.mask = args.mask or workspace / "masks" / f"{args.image.stem}.png"
            args.output_dir = args.output_dir or workspace / "mask_mapping" / args.image.stem
            cv2.setRNGSeed(7)
            run_pipeline(args)
    except INPUT_ERRORS as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
