import importlib.util
import unittest
from pathlib import Path

import numpy as np


PATH = Path(__file__).with_name("prepare_corner_sequences_v37.py")
SPEC = importlib.util.spec_from_file_location("prepare_v37", PATH)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


class CropTest(unittest.TestCase):
    def test_center_maps_to_crop_center(self):
        image = np.zeros((100, 120, 3), dtype=np.uint8)
        _, matrix = MODULE.square_crop(image, np.asarray([60.0, 50.0]), 80.0, 256)
        point = MODULE.transform_points(np.asarray([[60.0, 50.0]]), matrix)
        np.testing.assert_allclose(point[0], [128.0, 128.0], atol=1e-5)

    def test_stable_seed_depends_on_sequence(self):
        self.assertEqual(MODULE.stable_seed("a", 1), MODULE.stable_seed("a", 1))
        self.assertNotEqual(MODULE.stable_seed("a", 1), MODULE.stable_seed("b", 1))

    def test_multiscale_bucket_is_sequence_stable(self):
        fractions = [0.36, 0.43, 0.51, 0.62]
        first = MODULE.sequence_target_fraction("clip_left", fractions, 7)
        second = MODULE.sequence_target_fraction("clip_left", fractions, 7)
        self.assertEqual(first, second)
        self.assertIn(first, fractions)

    def test_multiscale_bucket_rejects_invalid_contract(self):
        with self.assertRaises(ValueError):
            MODULE.sequence_target_fraction("clip", [], 7)
        with self.assertRaises(ValueError):
            MODULE.sequence_target_fraction("clip", [1.2], 7)


if __name__ == "__main__":
    unittest.main()
