#!/usr/bin/env python3
"""Replace only V31 heatmap observations while preserving its structured baseline."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def by_wrist(row: dict) -> dict[int, dict]:
    return {int(item["wrist_roi_index"]): item for item in row.get("objects", [])}


def merge_rows(baseline_rows: list[dict], observation_rows: list[dict]) -> tuple[list[dict], dict]:
    if len(observation_rows) > len(baseline_rows):
        raise ValueError("observation stream is longer than baseline")
    output = []
    replaced_objects = replaced_corners = 0
    for index, observation_row in enumerate(observation_rows):
        baseline_row = baseline_rows[index]
        if int(baseline_row["frame"]) != int(observation_row["frame"]):
            raise ValueError(f"frame mismatch at row {index}")
        candidates = by_wrist(observation_row)
        for item in baseline_row.get("objects", []):
            wrist = int(item["wrist_roi_index"])
            candidate = candidates.get(wrist)
            if candidate is None:
                item["v48_observation_replaced"] = False
                continue
            peaks = np.asarray(candidate["heatmap_peaks_frame"], dtype=np.float64)
            visibility = np.asarray(candidate["corner_visibility"], dtype=np.float64)
            concentration = np.asarray(candidate["corner_concentration"], dtype=np.float64)
            if peaks.shape != (8, 2) or visibility.shape != (8,) or concentration.shape != (8,):
                raise ValueError(f"invalid V48 observation shape at frame {index}, wrist {wrist}")
            item["heatmap_peaks_frame_v31"] = item["heatmap_peaks_frame"]
            item["corner_visibility_v31"] = item["corner_visibility"]
            item["corner_concentration_v31"] = item["corner_concentration"]
            item["heatmap_peaks_frame"] = peaks.tolist()
            item["corner_visibility"] = visibility.tolist()
            item["corner_concentration"] = concentration.tolist()
            item["corner_reliability"] = (visibility * concentration).tolist()
            item["v48_temporal_support"] = candidate.get("temporal_support", [])
            item["v48_auxiliary_corner_ids"] = candidate.get("auxiliary_corner_ids", [])
            item["v48_observation_replaced"] = True
            replaced_objects += 1
            replaced_corners += 8
        output.append(baseline_row)
    return output, {
        "frames": len(output),
        "replaced_objects": replaced_objects,
        "replaced_corners": replaced_corners,
        "contract": "V31 structured corners/presence frozen; only heatmap observation fields replaced",
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--observations", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows, report = merge_rows(read_jsonl(args.baseline), read_jsonl(args.observations))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    args.output.with_name("merge_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
