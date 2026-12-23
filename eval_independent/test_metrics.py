import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from eval_independent.metrics import distances_mm, mesh_vertices


def sphere_obj(radius, rings=24, sectors=48):
    """UV sphere with a single vertex at each pole."""
    yield f"v 0 0 {radius}"
    for row in range(1, rings):
        theta = np.pi * row / rings
        for col in range(sectors):
            phi = 2 * np.pi * col / sectors
            r = radius * np.sin(theta)
            yield f"v {r * np.cos(phi)} {r * np.sin(phi)} {radius * np.cos(theta)}"
    yield f"v 0 0 {-radius}"
    bottom = 2 + (rings - 1) * sectors
    for col in range(sectors):
        a = 2 + col
        b = 2 + (col + 1) % sectors
        yield f"f 1 {a} {b}"
        for _ in range(rings - 2):
            yield f"f {a} {a + sectors} {b + sectors} {b}"
            a += sectors
            b += sectors
        yield f"f {bottom} {b} {a}"


class MeshTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.a = Path(folder.name) / "a.obj"
        self.b = Path(folder.name) / "b.obj"

    def test_concentric_spheres(self):
        for path, radius in [(self.a, 2), (self.b, 2.75)]:
            path.write_text("\n".join(sphere_obj(radius)))
        a, b = mesh_vertices(self.a), mesh_vertices(self.b)
        for value in distances_mm(a, b).values():
            self.assertAlmostEqual(value, 0.75)
        self.assertEqual(distances_mm(a, a), {"chamfer_mm": 0, "hausdorff_mm": 0})

    def test_parallel_planes_cli(self):
        self.a.write_text("v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nf -4 -3 -2 -1\nv 99 99 99\n")
        plane = self.b.with_suffix(".stl")
        with plane.open("wb") as stream:
            stream.write(struct.pack("<80sI", b"plane", 2))
            for triangle in [(0, 0, 1, 0, 1, 1), (0, 0, 1, 1, 0, 1)]:
                stream.write(struct.pack("<3f", 0, 0, 1))
                for x, y in zip(triangle[::2], triangle[1::2]):
                    stream.write(struct.pack("<3f", x, y, 2.5))
                stream.write(b"\0\0")
        output = subprocess.check_output(
            [sys.executable, "-B", Path(__file__).with_name("metrics.py"), self.a, plane]
        )
        self.assertEqual(json.loads(output), {"chamfer_mm": 2.5, "hausdorff_mm": 2.5})

    def test_extra_vertex(self):
        triangle = "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n"
        self.a.write_text(triangle)
        self.b.write_text(triangle + "v 0 0 4\nf 1 2 4\nv 0 0 0\nf 5 2 3\n")
        a, b = mesh_vertices(self.a), mesh_vertices(self.b)
        for first, second in [(a, b), (b, a)]:
            self.assertEqual(distances_mm(first, second), {"chamfer_mm": 0.5, "hausdorff_mm": 4})

    def test_bad_input(self):
        for record in ["", "v 0 0 0\n", "v 0 0 0\nf 1 2 3", "v nan 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3"]:
            self.a.write_text(record)
            with self.assertRaises(ValueError):
                distances_mm(mesh_vertices(self.a), [[0, 0, 0]])


if __name__ == "__main__":
    unittest.main()
