import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from align_2dgs_to_enu import read_camera_centers
from ply_io import atomic_ply_output, json_comment, read_ply_header


def camera_bounds(cameras_path, header_lines):
    prefix = b"comment georeference "
    for line in header_lines:
        if line.startswith(prefix):
            georeference = json.loads(line[len(prefix):])
            break
    else:
        raise ValueError("input PLY is missing the ENU georeference from align_2dgs_to_enu.py")

    transform = georeference["model_to_enu"]
    rotation = Rotation.from_quat(transform["quaternion_wxyz"], scalar_first=True)
    _, centers = read_camera_centers(cameras_path)
    enu_centers = transform["scale"] * rotation.apply(centers) + transform["translation_m"]
    return enu_centers.min(axis=0), enu_centers.max(axis=0), len(centers)


def crop_by_camera_bounds(input_path, cameras_path, output_path, keep):
    if keep not in ("inside", "outside"):
        raise ValueError("keep must be inside or outside")
    with input_path.open("rb") as source:
        header, vertex_count, properties = read_ply_header(source)
        header_lines = header.splitlines(keepends=True)
        lower, upper, camera_count = camera_bounds(cameras_path, header_lines)

        xyz = [properties.index(axis) for axis in (b"x", b"y", b"z")]
        vertices = np.memmap(
            source, dtype="<f4", mode="r", offset=len(header), shape=(vertex_count, len(properties))
        )
        centers = vertices[:, xyz]
        inside = ((centers >= lower) & (centers <= upper)).all(axis=1)
        selected = inside if keep == "inside" else ~inside
        kept_count = int(np.count_nonzero(selected))
        stats = {
            "camera_count": camera_count,
            "min_enu_m": lower.tolist(),
            "max_enu_m": upper.tolist(),
            "input_gaussians": vertex_count,
            "inside_gaussians": int(np.count_nonzero(inside)),
            "keep": keep,
            "output_gaussians": kept_count,
        }

        vertex_line = next(i for i, line in enumerate(header_lines) if line.split()[:2] == [b"element", b"vertex"])
        ending = b"\r\n" if header_lines[vertex_line].endswith(b"\r\n") else b"\n"
        header_lines[vertex_line] = f"element vertex {kept_count}".encode("ascii") + ending
        header_lines.insert(vertex_line, json_comment("camera_bounds", stats, ending))

        batch_size = 32768
        with atomic_ply_output(output_path) as target:
            target.writelines(header_lines)
            for first in range(0, vertex_count, batch_size):
                batch = slice(first, first + batch_size)
                vertices[batch][selected[batch]].tofile(target)
    return stats


def main():
    workspace = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Crop an ENU 2DGS PLY using the training camera bounding box.")
    parser.add_argument("--input", type=Path, required=True, help="aligned PLY with embedded ENU georeference")
    parser.add_argument("--cameras", type=Path, default=workspace / "cameras.json",
                        help="training cameras.json in the original model frame")
    parser.add_argument("--output", type=Path, required=True, help="new output PLY path")
    parser.add_argument("--keep", choices=("inside", "outside"), default="inside",
                        help="retain Gaussian centers inside or outside the box (default: inside)")
    args = parser.parse_args()

    try:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        stats = crop_by_camera_bounds(args.input, args.cameras, args.output, args.keep)
    except (OSError, KeyError, ValueError) as error:
        parser.exit(1, f"Error: {error}\n")

    print(f"Kept {stats['output_gaussians']:,} of {stats['input_gaussians']:,} Gaussians {args.keep} the camera bounds.")
    print(f"Saved cropped PLY to {args.output}")


if __name__ == "__main__":
    main()
