import argparse
import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from align_2dgs_to_enu import align_from_exif
from crop_2dgs_by_camera_bounds import crop_by_camera_bounds
from exif_gps import extract_exif_to_json


def run_pipeline(args, output_dir):
    if os.path.lexists(output_dir):
        raise FileExistsError(f"output directory already exists: {output_dir}")
    output_parent = output_dir.parent.resolve()
    output_parent.mkdir(parents=True, exist_ok=True)
    output_dir = output_parent / output_dir.name

    # Publish the outputs together once processing succeeds.
    with TemporaryDirectory(prefix=".exif-pipeline-", dir=output_parent) as temporary:
        stage = Path(temporary).resolve()
        if stage.parent != output_parent:
            raise ValueError("temporary output is outside the output parent")
        exif_path = stage / "exif_gps.json"
        enu_path = stage / ("point_cloud_wgs84_enu.ply" if args.no_crop else "point_cloud_enu.ply")

        extracted, skipped = extract_exif_to_json(args.images, exif_path, args.origin_image)
        print(f"Extracted EXIF GPS from {extracted:,} images ({skipped:,} skipped).", flush=True)

        count, georeference = align_from_exif(args.input, args.cameras, exif_path, enu_path, args.max_error_m)
        alignment = georeference["camera_alignment"]
        scale = georeference["model_to_enu"]["scale"]
        print(f"Aligned {count:,} Gaussians to ENU at scale {scale:.12f}.", flush=True)
        print(
            f"Camera matches {alignment['matched_cameras']:,}, inliers {alignment['inlier_cameras']:,}, "
            f"median residual {alignment['median_m']:.3f} m.",
            flush=True,
        )

        if args.no_crop:
            with (stage / "georeference.json").open("x", encoding="utf-8") as file:
                json.dump(georeference, file, ensure_ascii=False, indent=2, allow_nan=False)
                file.write("\n")
            exif_path.unlink()
        else:
            crop_path = stage / f"point_cloud_enu_camera_box_{args.keep}.ply"
            crop = crop_by_camera_bounds(enu_path, args.cameras, crop_path, args.keep)
            print(f"Kept {crop['output_gaussians']:,} Gaussians {args.keep} the camera bounds.", flush=True)
        if os.path.lexists(output_dir):
            raise FileExistsError(f"output directory already exists: {output_dir}")
        stage.rename(output_dir)

    print(f"Saved outputs to {output_dir}")


def main():
    workspace = Path(__file__).resolve().parents[1]
    model_dir = workspace / "point_cloud" / "iteration_30000"
    parser = argparse.ArgumentParser(description="Georeference a 2DGS PLY from EXIF GPS and optionally crop it.")
    parser.add_argument("--images", type=Path, default=Path(r"D:\Data\DjiData\拍摄带畸变参数\images_raw"),
                        help="directory containing the original JPEGs")
    parser.add_argument("--cameras", type=Path, default=workspace / "cameras.json",
                        help="2DGS cameras.json in the model coordinate system")
    parser.add_argument("--input", type=Path, default=model_dir / "point_cloud.ply",
                        help="original 2DGS PLY in the model coordinate system")
    parser.add_argument("--output-dir", type=Path,
                        help="new output directory (default: exif_pipeline or wgs84 next to the input PLY)")
    parser.add_argument("--origin-image", help="JPEG filename for the ENU origin (default: first JPEG with GPS)")
    parser.add_argument("--max-error-m", type=float, default=2.0, help="camera alignment inlier threshold (default: 2 m)")
    parser.add_argument("--no-crop", action="store_true", help="write the full WGS84 ENU model and georeference only")
    parser.add_argument("--keep", choices=("inside", "outside"), default="inside", help="which side of the box to keep")
    args = parser.parse_args()
    if not math.isfinite(args.max_error_m) or args.max_error_m <= 0:
        parser.error("--max-error-m must be finite and positive")

    output_dir = args.output_dir or args.input.parent / ("wgs84" if args.no_crop else "exif_pipeline")
    try:
        run_pipeline(args, output_dir)
    except (OSError, KeyError, ValueError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
