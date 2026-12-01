"""Refine masked photo colors by splitting original 2DGS tangent planes in place."""

import argparse
import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageDraw
from scipy.special import expit, logit
from scipy.spatial.transform import Rotation

from align_2dgs_to_enu import align_ply
from ply_io import atomic_ply_output, json_comment, read_ply_header
from project_2dgs_photo import load_mapping
from render_2dgs_mapping import _view_colors, render_mapping
from sample_2dgs_photo_layer import ply_header_with_vertex_count
from select_2dgs_photo_parents import select_photo_parents
from split_2dgs_photo_geometry import split_parent_gaussians


def load_rows(path, ids):
    with path.open("rb") as file:
        header, count, properties = read_ply_header(file)
    if not len(ids) or np.min(ids) < 0 or np.max(ids) >= count:
        raise ValueError("selected Gaussian rows do not exist in the input PLY")
    data = np.memmap(path, mode="r", dtype="<f4", offset=len(header), shape=(count, len(properties)))
    return data[ids].copy(), {key.decode("ascii"): i for i, key in enumerate(properties)}


def photo_colors(photo, supported, coordinates):
    # Interpolate only between valid source texels and keep a hard membership test.
    height, width = supported.shape
    origin = np.floor(coordinates).astype(np.int64)
    fraction = coordinates - origin
    numerator = np.zeros((len(coordinates), 3), dtype=np.float64)
    denominator = np.zeros(len(coordinates), dtype=np.float64)
    for off_x, off_y in ((0, 0), (1, 0), (0, 1), (1, 1)):
        x, y = (origin + (off_x, off_y)).T
        good = (x >= 0) & (x < width) & (y >= 0) & (y < height)
        good[good] &= supported[y[good], x[good]]
        wx = fraction[:, 0] if off_x else 1 - fraction[:, 0]
        wy = fraction[:, 1] if off_y else 1 - fraction[:, 1]
        weight = (wx * wy)[good]
        numerator[good] += weight[:, None] * photo[y[good], x[good]]
        denominator[good] += weight
    if np.any(denominator <= 0):
        raise ValueError("a colored child did not reach a valid source pixel")
    return numerator / (255.0 * denominator[:, None])


def choose_texture_children(split, selection, supported, mapped_pixels, depths):
    parent_indices = np.asarray(split["parent_index"])
    xy = np.asarray(split["pixel_xy"])
    z = np.asarray(split["camera_depth_m"])
    height, width = supported.shape
    good = (np.isfinite(xy).all(axis=1) & np.isfinite(z) &
            (xy[:, 0] >= -0.5) & (xy[:, 0] < width - 0.5) &
            (xy[:, 1] >= -0.5) & (xy[:, 1] < height - 0.5))
    candidates = np.flatnonzero(good)
    x, y = np.floor(xy[candidates] + 0.5).astype(np.int64).T
    candidates = candidates[supported[y, x]]
    x, y = np.floor(xy[candidates] + 0.5).astype(np.int64).T

    depth_image = np.full(supported.shape, np.nan)
    depth_image[mapped_pixels[:, 1], mapped_pixels[:, 0]] = depths
    owner_image = np.full(supported.shape, -1, dtype=np.int64)
    owner_pixels = selection["pixel_xy"]
    owner_image[owner_pixels[:, 1], owner_pixels[:, 0]] = selection["owner_ids"]
    parents = selection["parent_ids"][parent_indices[candidates]]
    near = np.abs(z[candidates] - depth_image[y, x])
    owns = parents == owner_image[y, x]

    # Neighbors on essentially the same surface can share color. Limit other
    # parents to pixels where the saved visibility pass recorded a contribution.
    same_sheet = np.zeros(len(candidates), dtype=bool)
    for parent in np.unique(parents[~owns]):
        rows = (parents == parent) & ~owns & (near <= 0.02)
        group = selection["parent_pixels"][int(parent)]
        if len(group) and np.any(rows):
            known = group[:, 1] * width + group[:, 0]
            same_sheet[rows] = np.isin(y[rows] * width + x[rows], known)
    return candidates[(owns & (near <= 0.05)) | same_sheet]


def write_split(source, target, removed, children, annotation):
    with source.open("rb") as input_file:
        header, count, names = read_ply_header(input_file)
        total = count - len(removed) + len(children)
        lines = ply_header_with_vertex_count(header, total).splitlines(keepends=True)
        ending = b"\r\n" if lines[1].endswith(b"\r\n") else b"\n"
        lines.insert(2, json_comment("photo_tangent_split", annotation, ending))
        with atomic_ply_output(target) as output:
            output.writelines(lines)
            for first in range(0, count, 32768):
                n = min(32768, count - first)
                vertices = np.fromfile(input_file, dtype="<f4", count=n * len(names)).reshape(n, len(names))
                start, end = np.searchsorted(removed, (first, first + n))
                keep = np.ones(n, dtype=bool)
                keep[removed[start:end] - first] = False
                vertices[keep].tofile(output)
            children.tofile(output)
    return total


def verify_split(source, target, removed, children, parent_rows, actual_parent, fields):
    xyz = [fields[name] for name in ("x", "y", "z")]
    quat = [fields[f"rot_{i}"] for i in range(4)]
    with source.open("rb") as original, target.open("rb") as refined:
        _, count, fields_original = read_ply_header(original)
        _, new_count, fields_refined = read_ply_header(refined)
        if new_count != count - len(removed) + len(children) or fields_original != fields_refined:
            raise ValueError("unexpected split PLY row count or layout")
        stride = len(fields_original)
        for first in range(0, count, 32768):
            n = min(32768, count - first)
            rows = np.fromfile(original, dtype="<u4", count=n * stride).reshape(n, stride)
            start, end = np.searchsorted(removed, (first, first + n))
            keep = np.ones(n, dtype=bool)
            keep[removed[start:end] - first] = False
            actual = np.fromfile(refined, dtype="<u4", count=int(keep.sum()) * stride).reshape(-1, stride)
            np.testing.assert_array_equal(rows[keep], actual)
        written = np.fromfile(refined, dtype="<f4", count=len(children) * stride).reshape(-1, stride)
        np.testing.assert_array_equal(written, children)
    normals = Rotation.from_quat(parent_rows[actual_parent][:, quat], scalar_first=True).as_matrix()[:, :, 2]
    offset = written[:, xyz].astype(np.float64) - parent_rows[actual_parent][:, xyz]
    plane_error = np.max(np.abs(np.einsum("ij,ij->i", offset, normals)))
    tolerance = max(1e-5, 8 * np.finfo(np.float32).eps * np.abs(written[:, xyz]).max())
    if plane_error > tolerance:
        raise ValueError(f"children are displaced off their original parent planes ({plane_error:.6g} m)")
    return float(plane_error)


def color_child_rows(target, first_row, rows, children, rgb, pose, fields):
    raw = _view_colors(children, rows, fields,
                       children[rows][:, [fields[key] for key in ("x", "y", "z")]] - pose[:3, 3],
                       clamp=False)
    dc = [fields[f"f_dc_{i}"] for i in range(3)]
    changes = (rgb - raw) * math.sqrt(4 * math.pi)
    children[np.ix_(rows, dc)] += changes
    with target.open("rb") as file:
        header, count, names = read_ply_header(file)
    editable = np.memmap(target, mode="r+", dtype="<f4", offset=len(header), shape=(count, len(names)))
    editable[np.ix_(first_row + rows, dc)] = children[np.ix_(rows, dc)]
    editable.flush()
    del editable


def save_preview(path, photo, before, split, final, sides):
    h, w = photo.shape[:2]
    side_h, side_w = sides[0].shape[:2]
    canvas = Image.new("RGB", (max(4 * w + 18, 2 * side_w + 6), h + side_h + 58), (23, 26, 31))
    draw = ImageDraw.Draw(canvas)
    titles = ("SOURCE PHOTO", "ORIGINAL 2DGS", "SPLIT, INHERITED COLORS", "SPLIT, SOURCE RGB")
    for i, (title, image) in enumerate(zip(titles, (photo, before, split, final), strict=True)):
        left = i * (w + 6)
        draw.text((left + 6, 8), title, fill=(244, 246, 248))
        canvas.paste(Image.fromarray(image), (left, 25))
    for i, (title, image) in enumerate(zip(("OBLIQUE +18 DEG / ORIGINAL", "OBLIQUE +18 DEG / REFINED"),
                                           sides, strict=True)):
        left = i * (side_w + 6)
        draw.text((left + 6, h + 35), title, fill=(244, 246, 248))
        canvas.paste(Image.fromarray(image), (left, h + 58))
    canvas.save(path)


def render_oblique(paths, pose, K, pixels, depths, shape, near_m):
    center_ray = np.linalg.solve(K, (*np.mean(pixels, axis=0), 1.0))
    anchor = pose[:3, :3] @ (center_ray * np.median(depths)) + pose[:3, 3]
    orbit = Rotation.from_rotvec(math.radians(18.0) * -pose[:3, 1]).as_matrix()
    turn = pose.copy()
    turn[:3, :3] = orbit @ pose[:3, :3]
    turn[:3, 3] = anchor + orbit @ (pose[:3, 3] - anchor)
    height, width = shape
    w = 520
    h = round(w * height / width)
    factors = np.array([w / width, h / height])
    small = K.copy()
    small[:2, :2] *= factors[:, None]
    small[:2, 2] = (small[:2, 2] + 0.5) * factors - 0.5
    empty = np.zeros((h, w), dtype=bool)
    return [render_mapping(path, turn, small, empty, near_m=near_m)["rgb"] for path in paths]


def run(args):
    if os.path.lexists(args.output_dir):
        raise FileExistsError(f"output directory already exists: {args.output_dir}")
    with Image.open(args.image) as source_image:
        photo = np.asarray(source_image.convert("RGB"))
    with Image.open(args.mask) as mask_image:
        mask = np.asarray(mask_image.convert("L")) > 0
    if mask.shape != photo.shape[:2] or not mask.any():
        raise ValueError("mask must match the image with a nonempty foreground")
    pose_info, pixels, depths, _ = load_mapping(args.mapping_dir, args.image, mask)
    georef = pose_info["georeference"]
    if georef["coordinate_system"] != "WGS84 local ENU (meters)":
        raise ValueError("the mapping must contain WGS84 ENU georeferencing")
    pose = np.asarray(pose_info["camera_to_enu"], dtype=np.float64)
    K = np.asarray(pose_info["camera_matrix"], dtype=np.float64)
    transform = georef["model_to_enu"]
    scale = float(transform["scale"])
    near_m = 0.2 * scale
    mapping_info = pose_info["mask_mapping"]
    source = Path(mapping_info["model"])
    parent = args.output_dir.parent.resolve()
    parent.mkdir(parents=True, exist_ok=True)
    destination = parent / args.output_dir.name

    with TemporaryDirectory(prefix=".split-source-", dir=parent) as scratch, \
            TemporaryDirectory(prefix=".split-output-", dir=parent) as staging:
        work, stage = Path(scratch).resolve(), Path(staging).resolve()
        if work.parent != parent or stage.parent != parent:
            raise ValueError("temporary directories must stay in the output parent")
        if mapping_info["model_frame"] == "model":
            base = work / "original_enu.ply"
            rotation = Rotation.from_quat(transform["quaternion_wxyz"], scalar_first=True)
            align_ply(source, base, scale, rotation, np.asarray(transform["translation_m"]), georef)
        elif mapping_info["model_frame"] == "enu":
            base = source
        else:
            raise ValueError("unknown model frame in mapping")
        with base.open("rb") as file:
            _, base_count, _ = read_ply_header(file)
        if base_count != mapping_info["model_gaussians"]:
            raise ValueError("the PLY vertex count differs from the mapped model")

        print("[1/4] Select visible parents and split their own tangent planes.", flush=True)
        with np.load(args.mapping_dir / "mask_mapping.npz", allow_pickle=False) as stored:
            selection = select_photo_parents(base, pose, K, stored, target_fraction=args.coverage)
        parent_ids = np.asarray(selection["parent_ids"])
        order = np.lexsort((parent_ids, -selection["parent_scores"]))
        parent_ids = parent_ids[order]
        selection["parent_ids"] = parent_ids
        print(f"       Selected {len(parent_ids):,} parents covering "
              f"{selection['diagnostics']['selected_weight_fraction_of_mapped']:.1%} of the mapped weight.", flush=True)
        rows, fields = load_rows(base, parent_ids)
        xyz = [fields[k] for k in ("x", "y", "z")]
        quat = [fields[f"rot_{i}"] for i in range(4)]
        log_scales = [fields["scale_0"], fields["scale_1"]]
        opacity = fields["opacity"]
        supported = np.zeros_like(mask)
        supported[pixels[:, 1], pixels[:, 0]] = True
        split = split_parent_gaussians(
            rows[:, xyz], rows[:, quat], np.exp(rows[:, log_scales].astype(np.float64)), expit(rows[:, opacity]),
            pose, K, supported, near_m=near_m, target_sigma_px=args.sigma_px,
            parent_pixel_xy=[selection["parent_pixels"][int(key)] for key in parent_ids],
        )
        child_parents = np.asarray(split["parent_index"])
        removed = np.sort(parent_ids[np.asarray(split["split_parent_indices"])])
        if not len(child_parents) or not len(removed):
            raise ValueError("the selected surface had no splats requiring subdivision")
        children = rows[child_parents].copy()
        children[:, xyz] = split["centers"]
        children[:, log_scales] = np.log(split["scales"])
        children[:, opacity] = logit(np.clip(split["opacities"], 1e-6, 1 - 1e-6))
        if not np.isfinite(children).all():
            raise ValueError("invalid child Gaussian parameters")

        paint = choose_texture_children(split, selection, supported, pixels, depths)
        if not len(paint):
            raise ValueError("no child projected onto its supported masked surface")
        rgb = photo_colors(photo, supported, split["pixel_xy"][paint])
        target = stage / "point_cloud_wgs84_enu_photo_split.ply"
        annotation = {
            "image": args.image.name,
            "method": "adaptive split on each replaced Gaussian's original tangent plane",
            "parents": int(len(removed)),
            "children": int(len(children)),
            "photo_colored_children": int(len(paint)),
            "target_sigma_px": args.sigma_px,
            "selection": selection["diagnostics"],
            "subdivision": split["diagnostics"],
        }
        count = write_split(base, target, removed, children, annotation)
        plane_error = verify_split(base, target, removed, children, rows, child_parents, fields)
        print(f"[2/4] Verify the inherited-color split. Parents {len(removed):,}; children {len(children):,}.", flush=True)
        height, width = mask.shape
        x, y = pixels.T
        left, right = max(0, int(x.min()) - 48), min(width, int(x.max()) + 49)
        top, bottom = max(0, int(y.min()) - 48), min(height, int(y.max()) + 49)
        crop_K = K.copy()
        crop_K[:2, 2] -= (left, top)
        local_mask = supported[top:bottom, left:right]
        empty = np.zeros_like(local_mask)
        before = render_mapping(base, pose, crop_K, empty, near_m=near_m)
        inherited = render_mapping(target, pose, crop_K, local_mask, near_m=near_m)
        np.testing.assert_array_equal(inherited["pixel_xy"], pixels - (left, top))
        depth_after = inherited["surface_depth_m"]
        keeps_front = inherited["pixel_status"] == 0
        if not np.any(keeps_front):
            raise ValueError("the split did not preserve a visible front surface")
        depth_delta = np.abs(depth_after[keeps_front] - depths[keeps_front])
        opacity_delta = np.abs(inherited["alpha"] - before["alpha"])
        print(f"       Max child plane offset {plane_error:.6f} m; front-depth P95 "
              f"{np.percentile(depth_delta, 95):.4f} m; preview alpha MAE {opacity_delta.mean():.4f}.", flush=True)

        print(f"[3/4] Apply the source RGB to {len(paint):,} front-surface children.", flush=True)
        color_child_rows(target, count - len(children), paint, children, rgb, pose, fields)
        final = render_mapping(target, pose, crop_K, empty, near_m=near_m)
        np.testing.assert_array_equal(final["alpha"], inherited["alpha"])
        np.testing.assert_array_equal(final["depth_m"], inherited["depth_m"])
        reference = photo[y, x].astype(np.float64)
        error = [float(np.mean(np.abs(render["rgb"][local_mask] - reference)))
                 for render in (before, inherited, final)]
        if error[2] >= min(error[:2]):
            raise ValueError(f"refined color did not improve the masked render: {error}")

        print("[4/4] Compare the original and refined shape from an oblique view.", flush=True)
        sides = render_oblique((base, target), pose, K, pixels, depths, mask.shape, near_m)
        save_preview(stage / "photo_split_preview.png", photo[top:bottom, left:right],
                     before["rgb"], inherited["rgb"], final["rgb"], sides)
        if os.path.lexists(destination):
            raise FileExistsError(f"output directory already exists: {destination}")
        stage.rename(destination)
    print(f"Saved {count:,} Gaussian rows to {destination}", flush=True)
    print(f"Masked RGB MAE (/255): original {error[0]:.2f}, split {error[1]:.2f}, colored {error[2]:.2f}.", flush=True)


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, default=root / "images" / "1789805870959.jpg")
    parser.add_argument("--mask", type=Path, default=root / "masks" / "1789805870959.png")
    parser.add_argument("--mapping-dir", type=Path, default=root / "mask_mapping" / "output")
    parser.add_argument("--output-dir", type=Path, default=root / "mask_mapping" / "photo_split_1789805870959")
    parser.add_argument("--sigma-px", type=float, default=0.65, help="target projected child sigma in masked regions")
    parser.add_argument("--coverage", type=float, default=0.85, help="target fraction of near-surface contribution")
    try:
        run(parser.parse_args())
    except (OSError, KeyError, ValueError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()

