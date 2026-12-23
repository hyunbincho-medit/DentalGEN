"""Unproject a render_rgbd frame into a colored world-space point cloud."""
import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image


def restore(rgb, depth, camera, view, mm_per_unit, origin_mm=(0, 0, 0), opposite=False):
    height, width = depth.shape
    if height != width or rgb.shape != (height, width, 3):
        raise ValueError("expected matching square RGB and depth images")
    extrinsic = np.asarray(camera["E"][str(view)], dtype=float).copy()
    if extrinsic.shape != (3, 4) or not np.isfinite(extrinsic).all():
        raise ValueError("invalid camera matrix")
    rotation = extrinsic[:, :3]
    if not np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-6):
        raise ValueError("expected an orthonormal camera rotation")
    if opposite:
        if int(view) != 0:
            raise ValueError("opposite has only view 0")
        # Opposite camera looks back with the same image-up and distance.
        rotation[[0, 2]] *= -1
    near, far = camera["near"], camera["far"]
    focal = width * camera["f_over_w"]
    origin = np.asarray(origin_mm, dtype=float)
    if origin.shape != (3,) or not np.isfinite(origin).all():
        raise ValueError("invalid origin")
    if not np.isfinite([near, far, focal, mm_per_unit]).all() or not (
        0 < near < far and focal > 0 and mm_per_unit > 0
    ):
        raise ValueError("invalid projection or scale")
    rows, cols = np.nonzero(np.isfinite(depth) & (depth > 0) & (depth < 1))
    z = near + (far - near) * depth[rows, cols].astype(float)
    xyz = np.column_stack(((cols + 0.5 - width / 2) * z / focal,
                           (rows + 0.5 - height / 2) * z / focal, z))
    world = (xyz - extrinsic[:, 3]) @ rotation
    return world * mm_per_unit + origin, rgb[rows, cols]


def load_frame(folder, name, view, mm_per_unit, origin_mm=(0, 0, 0)):
    folder = Path(folder)
    camera = json.loads((folder / "cam.json").read_text())
    stem = f"{name}_{view}"
    with Image.open(folder / (stem + "_rgb.png")) as image:
        rgb = np.asarray(image.convert("RGB"))
    files = list(folder.glob(stem + "_depth_*.exr"))
    if len(files) != 1:
        raise ValueError(f"expected one depth frame for {stem}")
    raw = subprocess.check_output([
        "ffmpeg", "-v", "error", "-nostdin", "-f", "image2", "-pattern_type", "none",
        "-i", str(files[0].resolve()),
        "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "gbrpf32le", "pipe:1"
    ])
    depth = np.frombuffer(raw, dtype="<f4").reshape(3, *rgb.shape[:2])[0]
    return restore(rgb, depth, camera, view, mm_per_unit, origin_mm, name == "opposite")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--name", default="crown", choices=[
        "crown", "adjacent_margin", "adjacent", "margin", "opposite"])
    parser.add_argument("--view", type=int, default=0, choices=range(7))
    parser.add_argument("--mm-per-unit", type=float, required=True)
    parser.add_argument("--origin-mm", type=float, nargs=3, default=(0, 0, 0))
    args = parser.parse_args()
    points, colors = load_frame(args.folder, args.name, args.view, args.mm_per_unit, args.origin_mm)
    with args.output.open("xb") as output:
        np.savez(output, xyz_mm=points, rgb=colors)
