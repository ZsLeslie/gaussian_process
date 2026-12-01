from contextlib import contextmanager
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile


def read_ply_header(source):
    first_line = source.readline()
    format_line = source.readline()
    if first_line.split() != [b"ply"] or format_line.split() != [
        b"format", b"binary_little_endian", b"1.0"
    ]:
        raise ValueError("expected a binary little-endian PLY file")

    header = bytearray(first_line + format_line)
    vertex_count = None
    properties = []
    for line in source:
        header.extend(line)
        tokens = line.split()
        if tokens == [b"end_header"]:
            break
        if not tokens or tokens[0] in (b"comment", b"obj_info"):
            continue
        if tokens[:2] == [b"element", b"vertex"] and len(tokens) == 3 and vertex_count is None:
            vertex_count = int(tokens[2])
        elif tokens[0] == b"property" and len(tokens) == 3 and vertex_count is not None:
            if tokens[1] not in (b"float", b"float32"):
                raise ValueError("expected float32 vertex properties")
            properties.append(tokens[2])
        else:
            raise ValueError("expected a PLY with a single vertex element")
    else:
        raise ValueError("missing PLY end_header")

    if vertex_count is None or vertex_count < 0 or len(set(properties)) != len(properties):
        raise ValueError("invalid PLY vertex count or property list")
    if os.fstat(source.fileno()).st_size != len(header) + vertex_count * len(properties) * 4:
        raise ValueError("PLY payload size does not match its vertex layout")

    return header, vertex_count, properties


def ply_header_with_vertex_count(header, count):
    lines = header.splitlines(keepends=True)
    for i, line in enumerate(lines):
        if line.split()[:2] == [b"element", b"vertex"]:
            ending = b"\r\n" if line.endswith(b"\r\n") else b"\n"
            lines[i] = f"element vertex {count}".encode("ascii") + ending
            return b"".join(lines)
    raise ValueError("PLY header does not declare vertices")


def json_comment(name, data, line_ending):
    text = f"comment {name} " + json.dumps(data, separators=(",", ":"), allow_nan=False)
    return text.encode("ascii") + line_ending


@contextmanager
def atomic_ply_output(output_path):
    if os.path.lexists(output_path):
        raise FileExistsError(f"output already exists: {output_path}")

    temp_path = None
    try:
        with NamedTemporaryFile("wb", dir=output_path.parent, suffix=".tmp", delete=False) as target:
            temp_path = Path(target.name)
            yield target

        # Publish a completed PLY, including when another process uses the same output path.
        if os.name == "nt":
            temp_path.rename(output_path)
        else:
            os.link(temp_path, output_path)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
