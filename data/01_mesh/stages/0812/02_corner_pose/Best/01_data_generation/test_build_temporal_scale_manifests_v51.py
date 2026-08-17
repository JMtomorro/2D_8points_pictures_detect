import importlib.util
import unittest
from pathlib import Path


PATH = Path(__file__).with_name("build_temporal_scale_manifests_v51.py")
SPEC = importlib.util.spec_from_file_location("scale_v51", PATH)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class TemporalScaleManifestTests(unittest.TestCase):
    def test_nested_train_subsets_share_frozen_validation(self):
        rows = []
        for clip in range(5):
            split = "train" if clip < 4 else "val"
            for side in ("L", "R"):
                rows.append({
                    "clip_index": clip,
                    "sequence_id": f"{clip}_{side}",
                    "split": split,
                })
        subsets = MODULE.build_subsets(rows, [2, 4])
        small_train = {r["clip_index"] for r in subsets[2] if r["split"] == "train"}
        large_train = {r["clip_index"] for r in subsets[4] if r["split"] == "train"}
        self.assertTrue(small_train < large_train)
        for subset in subsets.values():
            self.assertEqual(
                {r["clip_index"] for r in subset if r["split"] == "val"}, {4}
            )

    def test_overlap_is_rejected(self):
        rows = [
            {"clip_index": 0, "split": "train"},
            {"clip_index": 0, "split": "val"},
        ]
        with self.assertRaises(ValueError):
            MODULE.build_subsets(rows, [1])


if __name__ == "__main__":
    unittest.main()
