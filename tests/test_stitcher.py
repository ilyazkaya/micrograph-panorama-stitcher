import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import tifffile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from stitch_cell_panoramas import FLOOR, Tile, edge_weights, read_tile, stitch  # noqa: E402


class StitcherTests(unittest.TestCase):
    def test_legacy_average_floor_on_export_and_z_interpolation(self):
        t1 = Tile(np.broadcast_to(np.array([500, 900], dtype=np.uint16)[:, None, None], (2, 3, 4)),
                  0, 0, 0, 1e-6, 2e-6, 2e-6)
        t2 = Tile(np.broadcast_to(np.array([900, 1000, 1100], dtype=np.uint16)[:, None, None], (3, 3, 4)),
                  -2e-6, -2e-6, 0, 1e-6, 2e-6, 1e-6)
        flat, stack, step = stitch([t1, t2])
        self.assertEqual(stack.shape, (3, 4, 6))
        self.assertEqual(step, 1e-6)
        np.testing.assert_array_equal(stack[:, 2, 0], [500, 700, 900])
        np.testing.assert_array_equal(stack[:, 2, 2], [700, 850, 1000])
        self.assertEqual(int(flat[2, 2]), 850)
        self.assertEqual(int(flat[0, 0]), 0)

    def test_correction_removes_background_steps_without_moving_signal(self):
        a = np.full((3, 24, 24), 1200, dtype=np.uint16)
        b = np.full((3, 24, 24), 2000, dtype=np.uint16)
        a[1, 10, 16] += 800
        b[1, 10, 4] += 800
        tiles = [Tile(a, 0, 0, 0, 1e-6, 1e-6, 1e-6),
                 Tile(b, -12e-6, 0, 0, 1e-6, 1e-6, 1e-6)]
        before, v1, step1 = stitch(tiles)
        after, v2, step2 = stitch(tiles, "corrected")
        self.assertEqual(before.shape, after.shape)
        self.assertEqual(v1.shape, v2.shape)
        self.assertEqual(step1, step2)
        self.assertGreater(int(before[0, -1]) - int(before[0, 0]), 0)
        self.assertTrue(np.all(after[0] == FLOOR))
        self.assertEqual(np.unravel_index(v2.argmax(), v2.shape), (1, 13, 16))
        self.assertEqual(int(v2[1, 13, 16]), FLOOR + 800)

    def test_edges_positive_and_constant_single_tile(self):
        weights = edge_weights((17, 17), 4)
        self.assertEqual(weights[8, 8], 1)
        self.assertEqual(weights[0, 8], .25)
        self.assertEqual(weights[0, 0], .25)
        t = Tile(np.full((2, 17, 17), 1000, np.uint16), 0, 0, 0, 1e-6, 1e-6, 1e-6)
        flat, stack, _ = stitch([t], "corrected")
        self.assertTrue(np.all(flat == FLOOR))
        self.assertTrue(np.all(stack == FLOOR))

    def test_cli_default_calibration_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as work:
            base = Path(work)
            tile = base / "tile_ch1.tif"
            tifffile.imwrite(tile, np.arange(18, dtype=np.uint16).reshape(2, 3, 3) + 300,
                             photometric="minisblack", metadata={"axes": "ZYX"})
            (base / "tile.txt").write_text("Xpos:0\nYpos:0\nZpos:0\nXpixSize:5e-7\n"
                                           "YpixSize:5e-7\nZstepSize:1e-6\n", encoding="utf-8")
            inputs = [tile]
            target = base / "outputs"
            cmd = [sys.executable, str(ROOT / "stitch_cell_panoramas.py"), "-o", str(target),
                   *map(str, inputs)]
            subprocess.run(cmd, check=True, capture_output=True)
            subprocess.run([*cmd, "--mode", "corrected"], check=True, capture_output=True)
            self.assertNotEqual(subprocess.run(cmd, capture_output=True).returncode, 0)
            self.assertEqual(len(list(target.iterdir())), 6)
            tiles = [read_tile(p) for p in inputs]
            expected, expected_z, _ = stitch(tiles, "legacy")
            for prefix in ("panorama", "panorama_corrected"):
                for dim in ("2d", "3d"):
                    with tifffile.TiffFile(target / f"{prefix}_{dim}.tiff") as tif:
                        ij = tif.imagej_metadata
                        self.assertEqual(ij["unit"], "um")
                        self.assertEqual(tif.pages[0].tags["XResolution"].value, (2, 1))
                        self.assertEqual(tif.pages[0].tags["YResolution"].value, (2, 1))
                        if dim == "3d":
                            self.assertEqual(ij["spacing"], 1.0)
                            self.assertEqual(tif.series[0].axes, "ZYX")
                            self.assertFalse(tif.is_bigtiff)
                        if prefix == "panorama":
                            np.testing.assert_array_equal(tif.asarray(), np.maximum(
                                expected if dim == "2d" else expected_z, FLOOR))

    def test_mixed_xy_scale_rejected(self):
        image = np.ones((1, 2, 2), np.uint16)
        with self.assertRaisesRegex(ValueError, "different XY"):
            stitch([Tile(image, 0, 0, 0, 1e-6, 1e-6, 1e-6),
                    Tile(image, 0, 0, 0, 2e-6, 1e-6, 1e-6)])


if __name__ == "__main__":
    unittest.main()
