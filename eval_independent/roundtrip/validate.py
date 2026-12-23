"""Independent CPU rasterization and file-based round-trip measurements."""
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from PIL import Image

from .restore import load_frame

SCALE = 20.0
ORIGIN = np.array([12., -7., 5.])
CENTER = np.array([1., -0.5, 0.75])
HALF = np.array([4., 3., 2.])
RADIUS = 4.


def box():
    corners = np.array(list(np.ndindex(2, 2, 2))) * 2 - 1
    faces = []
    for axis in range(3):
        for side in (-1, 1):
            a, b, c, d = corners[corners[:, axis] == side]
            faces.extend([[a, b, c], [b, c, d]])
    return CENTER + HALF * np.asarray(faces)


def sphere():
    rings, sectors = 32, 64
    theta = np.linspace(0, np.pi, rings + 1)[:, None]
    phi = np.arange(sectors) * 2 * np.pi / sectors
    xyz = np.stack(np.broadcast_arrays(np.sin(theta) * np.cos(phi),
                                       np.cos(theta), np.sin(theta) * np.sin(phi)), axis=-1)
    nxt = np.roll(xyz, -1, axis=1)
    upper = np.stack([xyz[:-2], xyz[1:-1], nxt[1:-1]], axis=2)
    lower = np.stack([xyz[1:-1], nxt[1:-1], nxt[2:]], axis=2)
    return CENTER + RADIUS * np.concatenate([upper, lower]).reshape(-1, 3, 3)


def cameras(sign):
    matrices = {}
    for view in range(7):
        angle = np.deg2rad(60 * (view - 1))
        elevation = np.deg2rad(40 * sign)
        if view == 0:
            back = np.array([0., sign, 0.])
            up = [0, 0, 1]
        else:
            back = np.array([np.cos(angle) * np.cos(elevation), np.sin(elevation),
                             np.sin(angle) * np.cos(elevation)])
            up = [0, sign, 0]
        right = np.cross(up, back)
        right /= np.linalg.norm(right)
        rotation = np.stack([right, np.cross(right, back), -back])
        matrices[str(view)] = np.column_stack([rotation, [0, 0, 1.2]]).tolist()
    return dict(E=matrices, near=0.3, far=2.1, f_over_w=35/32)


def render(triangles, matrix, size):
    # Rasterize projected triangles with perspective-correct barycentric weights.
    camera = triangles / SCALE @ matrix[:, :3].T + matrix[:, 3]
    screen = size * (0.5 + (35/32) * camera[..., :2] / camera[..., 2:])
    depth = np.full((size, size), 2.1)
    reference = np.zeros((size, size, 3))
    for triangle, xy, z in zip(triangles, screen, camera[..., 2]):
        left, top = np.maximum(0, np.floor(xy.min(axis=0)).astype(int))
        right, bottom = np.minimum(size, np.ceil(xy.max(axis=0)).astype(int))
        basis = np.column_stack([xy, np.ones(3)])
        if abs(np.linalg.det(basis)) < 1e-12:
            continue
        y, x = np.mgrid[top:bottom, left:right]
        pixels = np.column_stack([x.ravel() + .5, y.ravel() + .5, np.ones(x.size)])
        weights = pixels @ np.linalg.inv(basis)
        inside = np.all(weights >= -1e-10, axis=1)
        if not inside.any():
            continue
        weights = weights[inside] / z
        distance = 1 / weights.sum(axis=1)
        rows, cols = y.ravel()[inside], x.ravel()[inside]
        visible = distance < depth[rows, cols]
        rows, cols = rows[visible], cols[visible]
        depth[rows, cols] = distance[visible]
        reference[rows, cols] = (weights[visible] * distance[visible, None]) @ triangle
    valid = depth < 2.1
    rgb = np.zeros_like(reference, dtype=np.uint8)
    rgb[valid] = np.round(128 + 16 * reference[valid]).astype(np.uint8)
    return rgb, ((depth - .3) / 1.8).astype("<f4"), reference[valid] + ORIGIN


def write_frame(folder, view, rgb, depth):
    stem = folder / f"crown_{view}"
    Image.fromarray(rgb).save(f"{stem}_rgb.png")
    subprocess.run([
        "ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "gbrpf32le",
        "-s", f"{len(depth)}x{len(depth)}", "-i", "pipe:0", "-frames:v", "1",
        "-c:v", "exr", "-compression", "zip16", "-f", "image2", "-update", "1",
        f"{stem}_depth_0001.exr"
    ], input=depth.tobytes() * 3, check=True)


def measure(name, triangles, sign):
    camera = cameras(sign)
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        (folder / "cam.json").write_text(json.dumps(camera))
        for view, matrix in camera["E"].items():
            rgb, depth, truth = render(triangles, np.array(matrix), 512 if view == "0" else 128)
            write_frame(folder, view, rgb, depth)
            points, colors = load_frame(folder, "crown", view, SCALE, ORIGIN)
            np.testing.assert_array_equal(colors, rgb[depth < 1])
            error = np.linalg.norm(points - truth, axis=1)
            if not len(error) or error.max() > 2e-6:
                raise AssertionError(f"{name} view {view} reconstruction failed")
            local = points - ORIGIN - CENTER
            if name == "sphere":
                surface = np.abs(np.linalg.norm(local, axis=1) - RADIUS)
            else:
                delta = np.abs(local) - HALF
                surface = np.linalg.norm(np.maximum(delta, 0), axis=1) + np.maximum(-delta.max(axis=1), 0)
            yield np.column_stack([error, surface])


def report(label, errors):
    error, surface = errors.T
    print(f"| {label} | {len(error)} | {error.mean():.4g} | {np.sqrt(np.mean(error**2)):.4g} "
          f"| {error.max():.4g} | {surface.mean():.4g} | {surface.max():.4g} |")


if __name__ == "__main__":
    print("| 형상·악·시점 | 점 수 | 대응 평균 | 대응 RMS | 대응 최대 | 표면 평균 | 표면 최대 |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    all_errors = []
    for shape, mesh in [("sphere", sphere()), ("box", box())]:
        for jaw, direction in [("하악", 1), ("상악", -1)]:
            frames = list(measure(shape, mesh, direction))
            for index, errors in enumerate(frames):
                report(f"{shape} {jaw} {index}", errors)
            report(f"{shape} {jaw} 합계", np.concatenate(frames))
            all_errors.extend(frames)
    report("전체", np.concatenate(all_errors))
