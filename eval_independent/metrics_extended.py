"""Compare vertex and area-uniform point metrics and bootstrap case means."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .metrics import distances_mm, mesh_vertices, read_binary_stl


def triangles(path):
    path = Path(path)
    if path.suffix.lower() == ".stl":
        return read_binary_stl(path).astype(float).reshape(-1, 3, 3)
    if path.suffix.lower() != ".obj":
        raise ValueError("expected OBJ or binary STL")
    vertices = []
    faces = []
    with path.open(encoding="utf-8-sig") as stream:
        for line in stream:
            fields = line.partition("#")[0].split()
            if not fields or fields[0] not in ("v", "f"):
                continue
            if len(fields) < 4:
                raise ValueError("incomplete OBJ record")
            if fields[0] == "v":
                vertices.append([float(x) for x in fields[1:4]])
                continue
            indices = []
            for field in fields[1:]:
                index = int(field.split("/")[0])
                offset = index - 1 if index > 0 else len(vertices) + index
                if not 0 <= offset < len(vertices):
                    raise ValueError("invalid OBJ vertex index")
                indices.append(offset)
            # Fan triangulation assumes convex planar polygons.
            for i in range(1, len(indices) - 1):
                faces.append([indices[0], indices[i], indices[i + 1]])
    if not faces:
        raise ValueError("no faces")
    return np.asarray(vertices)[faces]


def sample_surface(mesh, count, rng):
    if count < 1:
        raise ValueError("sample count must be positive")
    edges = mesh[:, 1:] - mesh[:, :1]
    weights = np.linalg.norm(np.cross(edges[:, 0], edges[:, 1]), axis=1)
    total = weights.sum()
    if not np.isfinite(total) or total <= 0:
        raise ValueError("expected finite positive mesh area")
    selected = rng.choice(len(mesh), size=count, p=weights / total)
    # Reflect the upper half of a unit square onto the unit triangle.
    uv = rng.random((count, 2))
    outside = uv.sum(axis=1) > 1
    uv[outside] = 1 - uv[outside]
    return mesh[selected, 0] + np.einsum("ni,nij->nj", uv, edges[selected])


def compare(predicted, reference, samples=4096, seed=0):
    paths = [predicted, reference]
    vertex = distances_mm(*(mesh_vertices(path) for path in paths))
    rng = np.random.default_rng(seed)
    clouds = [sample_surface(triangles(path), samples, rng) for path in paths]
    return {"vertex": vertex, "surface": distances_mm(*clouds)}


def bootstrap(values, seed, repeats=1000):
    """Resample rows jointly so all metrics retain the same case pairing."""
    values = np.asarray(values, dtype=float)
    n = len(values)
    if not n or repeats < 1 or not np.isfinite(values).all():
        raise ValueError("expected finite case metrics and positive repeat count")
    rng = np.random.default_rng(seed)
    means = np.array([values[rng.integers(n, size=n)].mean(axis=0) for _ in range(repeats)])
    return np.percentile(means, [2.5, 97.5], axis=0)


def tooth_type(fdi):
    if len(fdi) != 2 or fdi[0] not in "1234" or fdi[1] not in "12345678":
        raise ValueError(f"expected permanent tooth FDI code, got {fdi!r}")
    return ("incisor", "incisor", "canine", "premolar", "premolar",
            "molar", "molar", "molar")[int(fdi[1]) - 1]


def summarize(cases, seed=0):
    if not cases:
        raise ValueError("no cases")
    groups = defaultdict(list)
    for case in cases:
        source, fdi = case["source"], case["fdi"]
        kind = tooth_type(fdi)
        for key in [(), ("source",), ("fdi",), ("tooth_type",),
                    ("source", "fdi"), ("source", "tooth_type")]:
            labels = dict(source=source, fdi=fdi, tooth_type=kind)
            groups[tuple((field, labels[field]) for field in key)].append(case)
    results = []
    columns = [(method, metric) for method in ("vertex", "surface")
               for metric in ("chamfer_mm", "hausdorff_mm")]
    for key, members in groups.items():
        values = np.array([[case[m][k] for m, k in columns] for case in members])
        low, high = bootstrap(values, seed)
        result = dict(group=dict(key), n=len(members), vertex={}, surface={})
        for i, (method, metric) in enumerate(columns):
            result[method][metric] = dict(mean=values[:, i].mean(), ci95=[low[i], high[i]])
        results.append(result)
    return results


def batch(manifest, samples=4096, seed=0):
    manifest = Path(manifest)
    cases = []
    seen = set()
    with manifest.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            fields = ("case_id", "source", "fdi", "predicted", "reference")
            if any(not (row.get(field) or "").strip() for field in fields):
                raise ValueError(f"required CSV fields: {fields}")
            case_id, source, fdi, pred, ref = (row[field].strip() for field in fields)
            tooth_type(fdi)
            if case_id in seen:
                raise ValueError(f"duplicate case_id {case_id}")
            seen.add(case_id)
            scores = compare(manifest.parent / pred, manifest.parent / ref, samples, seed)
            cases.append(dict(case_id=case_id, source=source, fdi=fdi, **scores))
    return dict(samples=samples, seed=seed, bootstrap_repeats=1000,
                cases=cases, summary=summarize(cases, seed))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="predicted mesh or case CSV")
    parser.add_argument("reference", nargs="?", type=Path)
    parser.add_argument("--samples", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    try:
        if args.reference is None:
            result = batch(args.input, args.samples, args.seed)
        else:
            result = compare(args.input, args.reference, args.samples, args.seed)
        print(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2))
    except (ValueError, OSError) as error:
        parser.error(str(error))
