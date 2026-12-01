"""Map masked photo RGB to an existing 2DGS surface through DC colors."""

import argparse
import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation

from align_2dgs_to_enu import align_ply
from ply_io import atomic_ply_output, json_comment, read_ply_header
from render_2dgs_mapping import render_mapping


def load_mapping(directory, image_path, mask):
    pose = json.loads((directory / "pose_refined.json").read_text(encoding="utf-8-sig"))
    if pose["image"] != image_path.name:
        raise ValueError("the refined pose belongs to a different image")
    with np.load(directory / "mask_mapping.npz", allow_pickle=False) as data:
        pixels = data["pixel_xy"]
        y, x = np.nonzero(mask)
        if not np.array_equal(pixels, np.column_stack((x, y))):
            raise ValueError("the input mask does not match the stored pixel mapping")
        valid = data["pixel_status"] == 0
        depths = data["surface_depth_m"]
        ids = np.unique(data["gaussian_ids"])
    if not len(ids) or ids.dtype.kind not in "iu" or not np.any(valid):
        raise ValueError("the stored mapping has no visible Gaussian rows")
    if valid.shape != (len(pixels),) or depths.shape != valid.shape:
        raise ValueError("invalid masked pixel depths or status array")
    if not np.isfinite(depths[valid]).all() or np.any(depths[valid] <= 0):
        raise ValueError("valid pixels must have finite positive front-surface depths")
    return pose, pixels[valid], depths[valid], ids


def transfer_colors(fit, target_rgb):
    weights = fit["matrix"].astype(np.float64)
    raw_colors = fit["raw_gaussian_rgb"].astype(np.float64)
    old_colors = np.maximum(0.0, raw_colors)
    residual = target_rgb - fit["baseline_rgb"]
    if weights.shape != (len(residual), len(raw_colors)) or not weights.nnz:
        raise ValueError("no selected Gaussian rows contribute to the masked preview")

    support = np.asarray(weights.sum(axis=0)).ravel()[:, None]
    source_colors = np.divide(weights.T @ target_rgb, support, out=old_colors.copy(), where=support > 0)
    delta = source_colors - old_colors
    effect = weights @ delta
    power = np.sum(effect**2)
    if not np.isfinite(power) or power <= 0:
        raise ValueError("mapped photo colors do not produce a visible change")
    # Only interpolate towards photo colors. Unrestricted inverse fitting can
    # assign extreme colors to large splats that cancel at the observed pixels.
    strength = float(np.clip(np.sum(effect * residual) / power, 0, 1))
    colors = old_colors + strength * delta
    # The renderer clamps negative SH colors to zero. Preserve an old negative raw
    # channel if the fitted channel should still render as zero.
    fitted_raw = np.where((colors <= 1e-8) & (raw_colors < 0), raw_colors, colors)
    return (fitted_raw - raw_colors) * math.sqrt(4 * math.pi)


def write_colors(source, target, ids, changes, annotation):
    with source.open("rb") as input_file:
        header, count, names = read_ply_header(input_file)
        dc = [names.index(f"f_dc_{i}".encode("ascii")) for i in range(3)]
        headers = header.splitlines(keepends=True)
        ending = b"\r\n" if headers[1].endswith(b"\r\n") else b"\n"
        headers.insert(2, json_comment("photo_rgb_transfer", annotation, ending))
        with atomic_ply_output(target) as output:
            output.writelines(headers)
            for first in range(0, count, 32768):
                length = min(32768, count - first)
                rows = np.fromfile(input_file, dtype="<f4", count=length * len(names)).reshape(length, len(names))
                start, end = np.searchsorted(ids, (first, first + length))
                rows[np.ix_(ids[start:end] - first, dc)] += changes[start:end]
                rows.tofile(output)


def verify_color_only(source, target, selected_ids):
    with source.open("rb") as original, target.open("rb") as edited:
        _, count, names = read_ply_header(original)
        _, new_count, new_names = read_ply_header(edited)
        if count != new_count or names != new_names:
            raise ValueError("the recolored model changed the PLY row count or properties")
        dc = [names.index(f"f_dc_{i}".encode("ascii")) for i in range(3)]
        fixed = [i for i in range(len(names)) if i not in dc]
        changed_count = 0
        for first in range(0, count, 32768):
            length = min(32768, count - first)
            a, b = (np.fromfile(file, dtype="<u4", count=length * len(names)).reshape(length, len(names))
                    for file in (original, edited))
            if not np.array_equal(a[:, fixed], b[:, fixed]):
                raise ValueError("a geometry, opacity or higher-order SH field changed")
            changed = first + np.flatnonzero(np.any(a[:, dc] != b[:, dc], axis=1))
            if not np.isin(changed, selected_ids).all():
                raise ValueError("a color changed on a Gaussian outside the stored mapping")
            changed_count += len(changed)
    return count, changed_count


def save_pixel_positions(path, pixels, depths, colors, K, pose):
    rays = np.column_stack((pixels, np.ones(len(pixels)))) @ np.linalg.inv(K).T
    points = (rays * depths[:, None]) @ pose[:3, :3].T + pose[:3, 3]
    np.savez_compressed(path, pixel_xy=pixels, rgb=colors, xyz_enu_m=points, camera_depth_m=depths)


def save_preview(path, photo, before, after, full):
    h, w = photo.shape[:2]
    canvas = Image.new("RGB", (max(3 * w + 12, full.shape[1]), h + full.shape[0] + 62), (23, 26, 31))
    draw = ImageDraw.Draw(canvas)
    for index, (label, panel) in enumerate(zip(
            ("SOURCE PHOTO", "ORIGINAL 2DGS", "RGB ON ORIGINAL 2DGS"), (photo, before, after), strict=True)):
        left = index * (w + 6)
        draw.text((left + 8, 8), label, fill=(243, 245, 246))
        canvas.paste(Image.fromarray(panel), (left, 27))
    draw.text((8, h + 38), "OBLIQUE VIEW  +10 DEG", fill=(243, 245, 246))
    canvas.paste(Image.fromarray(full), ((canvas.width - full.shape[1]) // 2, h + 62))
    canvas.save(path)


def run(args):
    if os.path.lexists(args.output_dir):
        raise FileExistsError(f"output directory already exists: {args.output_dir}")
    with Image.open(args.image) as source_image:
        photo = np.asarray(source_image.convert("RGB"))
    with Image.open(args.mask) as input_mask:
        mask = np.asarray(input_mask.convert("L")) > 0
    if mask.shape != photo.shape[:2] or not mask.any():
        raise ValueError("the mask must match the image size and contain foreground pixels")
    pose_info, pixels, depths, ids = load_mapping(args.mapping_dir, args.image, mask)
    georeference = pose_info["georeference"]
    if georeference["coordinate_system"] != "WGS84 local ENU (meters)":
        raise ValueError("the stored mapping must have a WGS84 ENU georeference")
    pose = np.asarray(pose_info["camera_to_enu"], dtype=np.float64)
    K = np.asarray(pose_info["camera_matrix"], dtype=np.float64)
    sim3 = georeference["model_to_enu"]
    scale = float(sim3["scale"])
    near_m = 0.2 * scale
    mapping = pose_info["mask_mapping"]
    source = Path(mapping["model"])

    parent = args.output_dir.parent.resolve()
    parent.mkdir(parents=True, exist_ok=True)
    destination = parent / args.output_dir.name
    with TemporaryDirectory(prefix=".rgb-source-", dir=parent) as work_path, \
            TemporaryDirectory(prefix=".rgb-output-", dir=parent) as stage_path:
        work, stage = Path(work_path).resolve(), Path(stage_path).resolve()
        if work.parent != parent or stage.parent != parent:
            raise ValueError("temporary directories must stay in the output parent")
        if mapping["model_frame"] == "model":
            base = work / "original_enu.ply"
            rotation = Rotation.from_quat(sim3["quaternion_wxyz"], scalar_first=True)
            align_ply(source, base, scale, rotation, np.asarray(sim3["translation_m"]), georeference)
        elif mapping["model_frame"] == "enu":
            base = source
        else:
            raise ValueError("unknown mapped model frame")
        with base.open("rb") as file:
            _, count, _ = read_ply_header(file)
        if count != mapping["model_gaussians"] or ids[0] < 0 or ids[-1] >= count:
            raise ValueError("model rows do not match the stored mapping")

        x, y = pixels.T
        height, width = mask.shape
        margin = 48
        left, right = max(0, int(x.min()) - margin), min(width, int(x.max()) + margin + 1)
        top, bottom = max(0, int(y.min()) - margin), min(height, int(y.max()) + margin + 1)
        local_K = K.copy()
        local_K[:2, 2] -= (left, top)
        local_mask = np.zeros((bottom - top, right - left), dtype=bool)
        local_mask[y - top, x - left] = True
        print(f"[1/3] Trace contributions for {len(pixels):,} masked pixels and {len(ids):,} original Gaussians.",
              flush=True)
        before = render_mapping(base, pose, local_K, local_mask, near_m=near_m, color_gaussian_ids=ids)
        np.testing.assert_array_equal(before["pixel_xy"], pixels - (left, top))
        fit = before["color_fit"]
        rgb = photo[y, x]
        changes = transfer_colors(fit, rgb.astype(np.float64) / 255.0)

        print("[2/3] Write RGB to existing Gaussian rows and verify geometry bitwise.", flush=True)
        target = stage / "point_cloud_wgs84_enu_photo_rgb_v1.ply"
        write_colors(base, target, fit["gaussian_ids"], changes, {
            "image": args.image.name,
            "masked_pixels": len(pixels),
            "gaussian_rows": len(ids),
            "modified_fields": ["f_dc_0", "f_dc_1", "f_dc_2"],
            "method": "masked front-surface weighted RGB on original Gaussian geometry",
        })
        count, changed = verify_color_only(base, target, ids)
        save_pixel_positions(stage / "photo_surface_pixels.npz", pixels, depths, rgb, K, pose)

        print("[3/3] Compare masked color and render the oblique view.", flush=True)
        after = render_mapping(target, pose, local_K, np.zeros_like(local_mask), near_m=near_m)
        np.testing.assert_array_equal(before["alpha"], after["alpha"])
        np.testing.assert_array_equal(before["depth_m"], after["depth_m"])
        preview_colors = [frame["rgb"][local_mask].astype(np.float64) for frame in (before, after)]
        old_error, new_error = (float(np.mean(np.abs(color - rgb))) for color in preview_colors)
        if not changed or new_error >= old_error:
            raise ValueError(f"the exported RGB fit did not improve the masked render ({old_error:.2f} to {new_error:.2f})")

        center_pixel = np.r_[np.mean(pixels, axis=0), 1.0]
        anchor = pose[:3, :3] @ (np.linalg.solve(K, center_pixel) * np.median(depths)) + pose[:3, 3]
        orbit = Rotation.from_rotvec(math.radians(10.0) * -pose[:3, 1]).as_matrix()
        oblique = pose.copy()
        oblique[:3, :3] = orbit @ pose[:3, :3]
        oblique[:3, 3] = anchor + orbit @ (pose[:3, 3] - anchor)
        w = 768
        h = round(w * height / width)
        small_K = K.copy()
        factors = np.array([w / width, h / height])
        small_K[:2, :2] *= factors[:, None]
        small_K[:2, 2] = (small_K[:2, 2] + 0.5) * factors - 0.5
        full = render_mapping(target, oblique, small_K, np.zeros((h, w), bool), near_m=near_m)["rgb"]
        save_preview(stage / "photo_rgb_preview.png", photo[top:bottom, left:right], before["rgb"], after["rgb"], full)
        if os.path.lexists(destination):
            raise FileExistsError(f"output directory already exists: {destination}")
        stage.rename(destination)

    print(f"Saved {count:,} Gaussian rows; RGB changed on {changed:,} rows.", flush=True)
    print(f"Masked mean absolute RGB error: {old_error:.2f} -> {new_error:.2f} / 255.", flush=True)
    print(f"Saved outputs to {destination}", flush=True)


def main():
    workspace = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, default=workspace / "images" / "1789805870959.jpg")
    parser.add_argument("--mask", type=Path, default=workspace / "masks" / "1789805870959.png")
    parser.add_argument("--mapping-dir", type=Path, default=workspace / "mask_mapping" / "output")
    parser.add_argument("--output-dir", type=Path, default=workspace / "mask_mapping" / "photo_rgb_v1_1789805870959")
    try:
        run(parser.parse_args())
    except (OSError, KeyError, ValueError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()

