import json
import math

from PIL import Image


def exif_gps(path):
    with Image.open(path) as image:
        gps = image.getexif().get_ifd(34853)

    if not {1, 2, 3, 4, 6}.issubset(gps):
        return None
    try:
        latitude, longitude = (
            sum(float(part) / divisor for part, divisor in zip(gps[tag], (1, 60, 3600), strict=True))
            for tag in (2, 4)
        )
        height = float(gps[6])
    except (TypeError, ValueError, OverflowError):
        return None

    if gps[1] not in ("N", "S") or gps[3] not in ("E", "W"):
        return None
    if not 0 <= latitude <= 90 or not 0 <= longitude <= 180 or not math.isfinite(height):
        return None
    return {
        "latitude_deg": -latitude if gps[1] == "S" else latitude,
        "longitude_deg": -longitude if gps[3] == "W" else longitude,
        "height_m": -height if gps.get(5) in (1, b"\x01") else height,
    }


def extract_exif_to_json(images_dir, output_path, origin_image=None):
    positions, skipped = {}, []
    for path in sorted(images_dir.iterdir()):
        if not path.is_file() or path.suffix.lower() not in (".jpg", ".jpeg"):
            continue
        position = exif_gps(path)
        if position is None:
            skipped.append(path.name)
        else:
            positions[path.name] = position

    if not positions:
        raise ValueError(f"{images_dir}: no JPEGs with usable EXIF GPS")
    origin_image = origin_image or next(iter(positions))
    if origin_image not in positions:
        raise ValueError(f"origin image has no usable EXIF GPS: {origin_image}")

    data = {
        "coordinate_system": "WGS84",
        "height_source": "EXIF GPSAltitude",
        "enu_origin_image": origin_image,
        "images": positions,
        "images_without_usable_gps": skipped,
    }
    with output_path.open("x", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2, allow_nan=False)
        file.write("\n")
    return len(positions), len(skipped)
