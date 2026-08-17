import importlib.util
import json
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path

import torch
import numpy as np


PATH = Path(__file__).with_name("train_corner_temporal_v38.py")
SPEC = importlib.util.spec_from_file_location("temporal_v38", PATH)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


class TemporalContractTest(unittest.TestCase):
    def test_conv_expansion_is_exact_center_initialization(self):
        weight = torch.randn(4, 3, 3, 3)
        expanded = MODULE.expand_conv_weight(weight, 3)
        torch.testing.assert_close(expanded[:, 3:6], weight)
        self.assertEqual(int(torch.count_nonzero(expanded[:, :3])), 0)
        self.assertEqual(int(torch.count_nonzero(expanded[:, 6:])), 0)

    def test_boundary_indices_repeat_nearest_frame(self):
        self.assertEqual(MODULE.temporal_indices(0, 5, 3), [0, 0, 1])
        self.assertEqual(MODULE.temporal_indices(4, 5, 3), [3, 4, 4])
        self.assertEqual(MODULE.temporal_indices(2, 5, 3), [1, 2, 3])

    def test_causal_indices_never_use_future_frames(self):
        self.assertEqual(MODULE.temporal_indices(0, 5, 3, "causal"), [0, 0, 0])
        self.assertEqual(MODULE.temporal_indices(2, 5, 3, "causal"), [0, 1, 2])
        self.assertEqual(MODULE.temporal_indices(4, 5, 3, "causal"), [2, 3, 4])

    def test_neighbor_crop_is_mapped_into_target_coordinates(self):
        neighbor = {"crop_center_full_px": [110, 100], "crop_side_full_px": 100}
        target = {"crop_center_full_px": [100, 100], "crop_side_full_px": 100}
        matrix = MODULE.neighbor_to_target_matrix(neighbor, target, 200)
        point = np.asarray([100, 100, 1], dtype=np.float32)
        np.testing.assert_allclose(matrix @ point, [120, 100])

    def test_zero_temporal_adapter_causal_ignores_history(self):
        torch.manual_seed(4)
        model = MODULE.TemporalCornerNet(
            heatmap_size=16, clip_length=3, temporal_mode="causal"
        ).eval()
        current = torch.randn(1, 3, 64, 64)
        history_a = [torch.randn_like(current), torch.randn_like(current)]
        history_b = [torch.randn_like(current), torch.randn_like(current)]
        with torch.no_grad():
            first = model(torch.cat(history_a + [current], dim=1))[0]
            second = model(torch.cat(history_b + [current], dim=1))[0]
        torch.testing.assert_close(first, second)

    def test_zero_temporal_adapter_ignores_neighbors(self):
        torch.manual_seed(3)
        model = MODULE.TemporalCornerNet(heatmap_size=16, clip_length=3).eval()
        center = torch.randn(1, 3, 64, 64)
        left_a, right_a = torch.randn_like(center), torch.randn_like(center)
        left_b, right_b = torch.randn_like(center), torch.randn_like(center)
        with torch.no_grad():
            first = model(torch.cat([left_a, center, right_a], dim=1))[0]
            second = model(torch.cat([left_b, center, right_b], dim=1))[0]
        torch.testing.assert_close(first, second)

    def test_temporal_adapter_is_preserved_when_resuming_post_training(self):
        source = MODULE.TemporalCornerNet(heatmap_size=16, clip_length=3)
        with torch.no_grad():
            source.temporal_adapter.weight.fill_(0.25)
        target = MODULE.TemporalCornerNet(heatmap_size=16, clip_length=3)
        restored = MODULE.initialize_from_single_frame(
            target, {"model": source.state_dict()}
        )
        self.assertTrue(restored)
        torch.testing.assert_close(
            target.temporal_adapter.weight, source.temporal_adapter.weight
        )

    def test_replay_gate_rejects_regression(self):
        baseline = {"pck@0.05_diag": 0.83, "neg_fp_at_conf_min": 0.05}
        acceptable = {"pck@0.05_diag": 0.828, "neg_fp_at_conf_min": 0.054}
        regressed = {"pck@0.05_diag": 0.81, "neg_fp_at_conf_min": 0.05}
        self.assertTrue(MODULE.passes_replay_gate(acceptable, baseline))
        self.assertFalse(MODULE.passes_replay_gate(regressed, baseline))

    def test_temporal_gate_rejects_pck_regression(self):
        baseline = {"pck@0.05_diag": 0.85}
        self.assertTrue(MODULE.passes_temporal_gate(
            {"pck@0.05_diag": 0.848}, baseline
        ))
        self.assertFalse(MODULE.passes_temporal_gate(
            {"pck@0.05_diag": 0.84}, baseline
        ))

    def test_temporal_gate_rejects_occluded_regression(self):
        baseline = {
            "pck@0.05_diag": 0.80,
            "strata": {"fused_occluded": {"pck@0.05_diag": 0.60}},
        }
        candidate = {
            "pck@0.05_diag": 0.82,
            "strata": {"fused_occluded": {"pck@0.05_diag": 0.58}},
        }
        self.assertFalse(MODULE.passes_temporal_gate(candidate, baseline))

    def test_frozen_stage_keeps_batchnorm_in_eval_mode(self):
        model = MODULE.TemporalCornerNet(heatmap_size=16, clip_length=3)
        MODULE.configure_train_mode(model, freeze_single_frame=True)
        self.assertFalse(model.stem[1].training)
        self.assertTrue(model.temporal_adapter.training)
        for name, parameter in model.named_parameters():
            self.assertEqual(parameter.requires_grad, name.startswith("temporal_adapter"))

    def test_fixed_domain_sampling_is_independent_of_dataset_counts(self):
        rows = [
            *[{"domain": "v51_scaled_aligned_temporal_synth"} for _ in range(2)],
            *[{"domain": "v18_replay_synth"} for _ in range(8)],
        ]
        weights = MODULE.domain_sampling_weights(rows, 0.65, 4.0)
        probability = weights / weights.sum()
        self.assertAlmostEqual(float(probability[:2].sum()), 0.65)
        self.assertAlmostEqual(float(probability[2:].sum()), 0.35)

    def test_loader_honors_fixed_samples_per_epoch(self):
        rows = [
            {"sequence_id": "temporal", "timestep": 0,
             "domain": "v51_scaled_aligned_temporal_synth"},
            {"sequence_id": "replay", "timestep": 0,
             "domain": "v18_replay_synth"},
        ]
        args = Namespace(
            clip_length=3, heatmap_size=64, sigma=1.8,
            temporal_mode="causal", align_crops=True,
            temporal_sampling_fraction=0.65, temporal_sampling_weight=4.0,
            seed=7, batch_size=2, num_workers=0, samples_per_epoch=10,
        )
        data_loader = MODULE.loader(rows, args, train=True)
        self.assertEqual(data_loader.sampler.num_samples, 10)

    def test_manifest_relative_crop_is_resolved_from_manifest_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / "manifest.jsonl"
            manifest.write_text(
                json.dumps({"crop_image": "crops/example.jpg"}) + "\n",
                encoding="utf-8",
            )
            row = MODULE.load_jsonl(manifest)[0]
            self.assertEqual(row["crop_image"], str((root / "crops/example.jpg").resolve()))


if __name__ == "__main__":
    unittest.main()
