"""Symmetric nearest-neighbor distances for two meshes in a common mm frame."""

import argparse
import json
from pathlib import Path

import numpy as np

try:
    from scipy.spatial import cKDTree
except ImportError:
    cKDTree = None


def read_obj(path):
    vertices = []
    used = set()
    with path.open(encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, 1):
            fields = line.partition("#")[0].split()
            if not fields or fields[0] not in ("v", "f"):
                continue
            if len(fields) < 4:
                raise ValueError(f"{path}:{line_number}: incomplete OBJ record")
            if fields[0] == "v":
                vertices.append([float(x) for x in fields[1:4]])
                continue
            face = set()
            for field in fields[1:]:
                index = int(field.split("/")[0])
                offset = index - 1 if index > 0 else len(vertices) + index
                if not 0 <= offset < len(vertices):
                    raise ValueError(f"{path}:{line_number}: invalid vertex index")
                face.add(offset)
            if len(face) < 3:
                raise ValueError(f"{path}:{line_number}: invalid face")
            used.update(face)
    return [vertices[i] for i in used]


def read_binary_stl(path):
    with path.open("rb") as stream:
        header = stream.read(84)
        count = int.from_bytes(header[80:84], "little")
        if path.stat().st_size != 84 + 50 * count:
            raise ValueError(f"{path}: expected binary STL with 50 bytes per facet")
        facet = np.dtype([("normal", "<f4", 3), ("xyz", "<f4", (3, 3)), ("attr", "<u2")])
        triangles = np.fromfile(stream, dtype=facet, count=count)
        return triangles["xyz"].reshape(-1, 3)


def mesh_vertices(path):
    path = Path(path)
    if path.suffix.lower() == ".obj":
        return read_obj(path)
    if path.suffix.lower() == ".stl":
        return read_binary_stl(path)
    raise ValueError(f"{path}: expected OBJ or binary STL")


def unique_points(vertices):
    points = np.asarray(vertices, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or not len(points):
        raise ValueError("expected a nonempty N x 3 vertex array")
    if not np.isfinite(points).all():
        raise ValueError("coordinates must be finite")
    return np.unique(points, axis=0)


def nearest(source, target):
    if cKDTree is not None:
        return cKDTree(target).query(source, k=1)[0]

    # Bound temporary storage even when both meshes have many vertices.
    best = np.full(len(source), np.inf)
    for i in range(0, len(source), 256):
        block = source[i:i + 256]
        minimum = best[i:i + len(block)]
        for j in range(0, len(target), 1024):
            delta = block[:, None, :] - target[None, j:j + 1024, :]
            squared = np.einsum("ijk,ijk->ij", delta, delta)
            np.minimum(minimum, squared.min(axis=1), out=minimum)
    return np.sqrt(best)


def distances_mm(vertices_a, vertices_b):
    """Compute CD and HD from face vertices given in millimeters."""
    a = unique_points(vertices_a)
    b = unique_points(vertices_b)
    forward = nearest(a, b)
    reverse = nearest(b, a)
    return {
        "chamfer_mm": float((forward.mean() + reverse.mean()) / 2),
        "hausdorff_mm": float(max(forward.max(), reverse.max())),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mesh_a", type=Path, help="OBJ or binary STL in mm")
    parser.add_argument("mesh_b", type=Path, help="OBJ or binary STL in mm")
    args = parser.parse_args()
    try:
        result = distances_mm(mesh_vertices(args.mesh_a), mesh_vertices(args.mesh_b))
        print(json.dumps(result, allow_nan=False))
    except (ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
