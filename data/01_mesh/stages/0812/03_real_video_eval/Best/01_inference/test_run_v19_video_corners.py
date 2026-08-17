#!/usr/bin/env python3
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_v19_video_corners import (
    clip_crop_box,
    find_wrist_item,
    normalized_to_frame,
    resolve_decoder_config,
    temporal_frame_indices,
)


class VideoCornerGeometryTests(unittest.TestCase):
    def test_clip_crop_box_stays_nonempty(self):
        self.assertEqual(clip_crop_box([-10.2, -3.0, 120.4, 80.8], 100, 70), (0, 0, 100, 70))
        self.assertEqual(clip_crop_box([99.9, 69.9, 120, 90], 100, 70), (99, 69, 100, 70))

    def test_normalized_crop_to_frame(self):
        points = np.asarray([[0.0, 0.0], [1.0, 1.0], [0.5, 0.5]], dtype=np.float32)
        actual = normalized_to_frame(points, (10, 20, 110, 220))
        expected = np.asarray([[10, 20], [109, 219], [59.5, 119.5]], dtype=np.float32)
        np.testing.assert_allclose(actual, expected)

    def test_v39_checkpoint_uses_frozen_training_decoder_defaults(self):
        config = {
            "architecture": "ResNet18-FPN-V39-joint-single-frame",
            "heatmap_size": 64,
            "heatmap_outputs": 8,
        }
        self.assertEqual(
            resolve_decoder_config(config),
            {
                "heatmap_size": 64,
                "visibility_threshold": 0.30,
                "concentration_threshold": 0.70,
                "completion_alpha": 1.0,
            },
        )

    def test_legacy_checkpoint_decoder_values_are_preserved(self):
        config = {
            "heatmap_size": 64,
            "visibility_threshold": 0.5,
            "concentration_threshold": 0.9,
            "completion_alpha": 0.25,
        }
        self.assertEqual(resolve_decoder_config(config), config)

    def test_temporal_checkpoint_uses_frozen_decoder_defaults(self):
        config = {
            "architecture": "ResNet18_FPN_zero_init_temporal_residual",
            "heatmap_size": 64,
            "heatmap_outputs": 8,
            "clip_length": 3,
        }
        self.assertEqual(
            resolve_decoder_config(config),
            {
                "heatmap_size": 64,
                "visibility_threshold": 0.30,
                "concentration_threshold": 0.70,
                "completion_alpha": 1.0,
            },
        )

    def test_wrist_matching_never_falls_back_to_other_hand(self):
        prediction = {"boxes": [
            {"wrist_roi_index": 1, "xyxy": [1, 2, 3, 4]},
            {"wrist_roi_index": 0, "xyxy": [5, 6, 7, 8]},
        ]}
        self.assertEqual(find_wrist_item(prediction, 0)["xyxy"], [5, 6, 7, 8])
        self.assertIsNone(find_wrist_item(prediction, 2))

    def test_causal_temporal_indices_do_not_use_future_frames(self):
        self.assertEqual(temporal_frame_indices(0, 5, 3, "causal"), [0, 0, 0])
        self.assertEqual(temporal_frame_indices(1, 5, 3, "causal"), [0, 0, 1])
        self.assertEqual(temporal_frame_indices(4, 5, 3, "causal"), [2, 3, 4])


if __name__ == "__main__":
    unittest.main()
