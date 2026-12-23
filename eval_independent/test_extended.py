import tempfile
import unittest
from pathlib import Path

import numpy as np

from .metrics_extended import batch, bootstrap, compare, sample_surface
from .roundtrip.restore import restore
from .roundtrip.validate import cameras


def plane(path, z, subdivide=False):
    lines = [f"v {x} {y} {z}" for x, y in [(0, 0), (1, 0), (1, 1), (0, 1)]]
    if subdivide:
        lines.append(f"v 0.5 0.5 {z}")
        lines.extend(f"f {i} {i % 4 + 1} 5" for i in range(1, 5))
    else:
        lines.append("f 1 2 3 4")
    path.write_text("\n".join(lines))


class ExtendedTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.a = self.root / "a.obj"
        self.b = self.root / "b.obj"
        plane(self.a, 0)

    def test_area_and_centroid(self):
        triangles = np.array([[[0, 0, 0], [1, 0, 0], [0, 1, 0]],
                              [[0, 0, 1], [2, 0, 1], [0, 2, 1]]])
        rng = np.random.default_rng(0)
        points = sample_surface(triangles, 50000, rng)
        np.testing.assert_allclose(points.mean(axis=0), [.6, .6, .8], atol=.01)
        with self.assertRaises(ValueError):
            sample_surface(triangles * 0, 10, rng)

    def test_sampling(self):
        plane(self.b, 0, True)
        score = compare(self.a, self.b, 1024)
        self.assertEqual(score, compare(self.a, self.b, 1024))
        self.assertAlmostEqual(score["vertex"]["chamfer_mm"], np.sqrt(.5) / 10)
        self.assertAlmostEqual(score["vertex"]["hausdorff_mm"], np.sqrt(.5))
        self.assertLess(score["surface"]["chamfer_mm"], .03)
        self.assertLess(score["surface"]["hausdorff_mm"], .1)
        plane(self.b, 2)
        for distance in compare(self.a, self.b, 1024)["surface"].values():
            self.assertGreaterEqual(distance, 2)
            self.assertLess(distance, 2.005)

    def test_groups_and_ci(self):
        plane(self.b, 2)
        manifest = self.root / "cases.csv"
        manifest.write_text("case_id,source,fdi,predicted,reference\n"
                            "a,natural,11,a.obj,a.obj\n"
                            "b,natural,12,a.obj,b.obj\n"
                            "c,technician,36,a.obj,b.obj\n")
        rows = batch(manifest, 64)["summary"]
        groups = {tuple(sorted(row["group"].items())): row for row in rows}
        self.assertAlmostEqual(groups[()]["vertex"]["chamfer_mm"]["mean"], 4 / 3)
        self.assertEqual(groups[(("fdi", "36"),)]["n"], 1)
        natural = groups[(("source", "natural"), ("tooth_type", "incisor"))]
        self.assertEqual(natural["vertex"]["hausdorff_mm"], {"mean": 1, "ci95": [0, 2]})
        np.testing.assert_array_equal(bootstrap([[7]], 0), [[7], [7]])

    def test_opposite_and_clipping(self):
        depth = np.array([[0., 1., np.nan], [1., .25, 1.], [1., 1., 1.]])
        rgb = np.zeros((3, 3, 3), dtype=np.uint8)
        for sign in [-1, 1]:
            xyz, colors = restore(rgb, depth, cameras(sign), 0, 20, opposite=True)
            np.testing.assert_allclose(xyz, [[0, -9 * sign, 0]])
            self.assertEqual(colors.shape, (1, 3))
