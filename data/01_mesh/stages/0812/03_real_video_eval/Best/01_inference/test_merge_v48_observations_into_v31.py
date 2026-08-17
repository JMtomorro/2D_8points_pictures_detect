#!/usr/bin/env python3
from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path


PATH = Path(__file__).with_name("merge_v48_observations_into_v31.py")
SPEC = importlib.util.spec_from_file_location("v48_merge", PATH)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


class MergeObservationTests(unittest.TestCase):
    def test_preserves_structured_corners_and_presence(self):
        baseline = [{"frame": 0, "objects": [{
            "wrist_roi_index": 0, "presence": 0.8, "accepted": True,
            "corners_frame": [[1.0, 2.0]] * 8,
            "heatmap_peaks_frame": [[3.0, 4.0]] * 8,
            "corner_visibility": [0.5] * 8,
            "corner_concentration": [0.6] * 8,
        }]}]
        candidate = [{"frame": 0, "objects": [{
            "wrist_roi_index": 0,
            "heatmap_peaks_frame": [[5.0, 6.0]] * 8,
            "corner_visibility": [0.7] * 8,
            "corner_concentration": [0.8] * 8,
        }]}]
        merged, report = MODULE.merge_rows(baseline, candidate)
        item = merged[0]["objects"][0]
        self.assertEqual(item["corners_frame"], [[1.0, 2.0]] * 8)
        self.assertEqual(item["presence"], 0.8)
        self.assertEqual(item["heatmap_peaks_frame"], [[5.0, 6.0]] * 8)
        self.assertEqual(report["replaced_objects"], 1)


if __name__ == "__main__":
    unittest.main()
