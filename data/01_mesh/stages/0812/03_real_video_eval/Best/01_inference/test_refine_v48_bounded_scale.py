#!/usr/bin/env python3
import importlib.util
import unittest
from pathlib import Path

import numpy as np


PATH = Path(__file__).with_name("refine_v48_bounded_scale.py")
SPEC = importlib.util.spec_from_file_location("v50_scale", PATH)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class BoundedScaleTests(unittest.TestCase):
    def test_scale_preserves_center_and_shape(self):
        points = np.asarray([[0, 0], [2, 0], [2, 2], [0, 2]] * 2, np.float64)
        scaled = MODULE.scale_about_center(points, 1.2)
        np.testing.assert_allclose(scaled.mean(0), points.mean(0))
        np.testing.assert_allclose(MODULE.normalized_shape(scaled), MODULE.normalized_shape(points))

    def test_state_step_is_bounded(self):
        self.assertAlmostEqual(MODULE.update_scale_state(1.0, 2.0, 1.0, 0.03), 1.03)
        self.assertAlmostEqual(MODULE.update_scale_state(1.0, 0.0, 1.0, 0.03), 0.97)

    def test_absolute_tag_does_not_leak_scale_into_later_frames(self):
        self.assertAlmostEqual(MODULE.scale_state_after_tag("absolute", 2.0), 1.0)
        self.assertAlmostEqual(MODULE.scale_state_after_tag("scale_only", 2.0), 2.0)

    def test_stable_tag_gate_drops_flicker_and_ramps_boundaries(self):
        rows = []
        for present in [False, True, False, True, True, True, True, True, False]:
            rows.append({"objects": [{
                "wrist_roi_index": 0,
                "v32_tag_face_applied": present,
            }]})
        alphas = MODULE.stable_tag_alphas(rows, min_run=5, ramp_frames=3)
        self.assertNotIn((1, 0), alphas)
        self.assertAlmostEqual(alphas[(3, 0)], 1 / 3)
        self.assertAlmostEqual(alphas[(4, 0)], 2 / 3)
        self.assertAlmostEqual(alphas[(5, 0)], 1.0)
        self.assertAlmostEqual(alphas[(6, 0)], 2 / 3)
        self.assertAlmostEqual(alphas[(7, 0)], 1 / 3)


if __name__ == "__main__":
    unittest.main()
