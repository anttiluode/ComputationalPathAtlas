"""Plumbing tests on a random tiny model.   python -m unittest test_atlas"""
import os
import tempfile
import unittest

import numpy as np

import atlas


class T(unittest.TestCase):
    def test_auc(self):
        self.assertEqual(atlas.auc([0.9, 0.8, 0.1, 0.2], [1, 1, 0, 0]), 1.0)
        self.assertEqual(atlas.auc([0.1, 0.2, 0.9, 0.8], [1, 1, 0, 0]), 0.0)
        self.assertIsNone(atlas.auc([0.1, 0.2], [1, 1]))
        self.assertEqual(atlas.auc([0.5, 0.5, 0.5, 0.5], [1, 0, 1, 0]), 0.5)

    def test_ridge_recovers_a_map(self):
        rng = np.random.default_rng(0)
        X = rng.standard_normal((500, 10))
        W = rng.standard_normal((10, 10))
        B, xm, ym = atlas.ridge(X, X @ W, 1e-9)
        self.assertLess(np.abs((X - xm) @ B + ym - X @ W).max(), 1e-4)

    def test_whole_run_writes_the_page(self):
        with tempfile.TemporaryDirectory() as d:
            folder = atlas.main(["--tiny", "--out", d, "--ops", "opposite,next"])
            for f in ("atlas.json", "atlas.html"):
                self.assertTrue(os.path.exists(os.path.join(folder, f)))


if __name__ == "__main__":
    unittest.main()
