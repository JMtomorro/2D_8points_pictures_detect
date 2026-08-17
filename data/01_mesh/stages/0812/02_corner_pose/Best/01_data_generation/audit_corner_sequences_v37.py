#!/usr/bin/env python3
"""Audit sequence identity/splits/motion and render a fixed-ID crop sheet."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np


EDGES = (
    (0, 1), (1, 2), (2, 3), (3, 0),
    (4, 5), (5, 6), (6, 7), (7, 4),
    (0, 4), (1, 5), (2, 6), (3, 7),
)


def distribution(values: list[float]) -> dict:
    if not values:
        return {"n": 0, "median": None, "p10": None, "p90": None}
    array = np.asarray(values, dtype=np.float64)
    return {
        "n": int(array.size), "median": float(np.median(array)),
        "p10": float(np.percentile(array, 10)), "p90": float(np.percentile(array, 90)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sheet-sequences", type=int, default=6)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.manifest.read_text(encoding="utf-8").splitlines()]
    sequences: dict[str, list[dict]] = {}
    for row in rows:
        sequences.setdefault(row["sequence_id"], []).append(row)
    lengths = Counter()
    view_modes, scale_buckets = Counter(), Counter()
    render_profiles, screen_contracts, occlusion_modes = Counter(), Counter(), Counter()
    split_by_sequence = {}
    motion, hidden_fraction, target_fraction = [], [], []
    failures = []
    for sequence_id, sequence in sequences.items():
        sequence.sort(key=lambda row: int(row["timestep"]))
        lengths[len(sequence)] += 1
        splits = {row["split"] for row in sequence}
        if len(splits) != 1:
            failures.append(f"split leakage within {sequence_id}")
        split_by_sequence[sequence_id] = next(iter(splits))
        if [int(row["timestep"]) for row in sequence] != list(range(len(sequence))):
            failures.append(f"non-contiguous timesteps in {sequence_id}")
        for row in sequence:
            if row.get("compliance") != "SYNTH_ONLY":
                failures.append(f"non-synthetic sample {row['sample_id']}")
            if row.get("corner_id_policy") != "fixed_0_to_7":
                failures.append(f"corner policy mismatch {row['sample_id']}")
            hidden_fraction.append(1.0 - float(np.mean(row["visibility"])))
            target_fraction.append(float(row["target_fraction"]))
            view_modes[str(row.get("view_mode", "missing"))] += 1
            scale_buckets[f"{float(row.get('target_fraction_bucket', -1)):.2f}"] += 1
            render_profiles[str(row.get("render_profile", "missing"))] += 1
            screen_contracts[str(row.get("screen_contract", "missing"))] += 1
            occlusion_modes[str(row.get("occlusion_mode", "missing"))] += 1
            if row.get("render_profile") == "v46_v44_directional":
                if row.get("screen_contract") != "v43_realistic_upper_left_tag_with_2p5mm_bezel":
                    failures.append(f"V46 screen contract mismatch {row['sample_id']}")
                if row.get("occlusion_mode") != "none":
                    failures.append(f"V46 procedural occluder present {row['sample_id']}")
        for previous, current in zip(sequence, sequence[1:]):
            a = np.asarray(previous["corners_2d_crop"], dtype=np.float64)
            b = np.asarray(current["corners_2d_crop"], dtype=np.float64)
            motion.append(float(np.linalg.norm(b - a, axis=1).mean() / 256.0))

    args.output.mkdir(parents=True, exist_ok=True)
    selected = [seq for seq in sorted(sequences) if split_by_sequence[seq] == "train"][:args.sheet_sequences]
    if selected:
        clip_length = max(len(sequences[seq]) for seq in selected)
        sheet = np.zeros((len(selected) * 256, clip_length * 256, 3), dtype=np.uint8)
        for row_index, sequence_id in enumerate(selected):
            for col, row in enumerate(sequences[sequence_id]):
                image = cv2.imread(row["crop_image"], cv2.IMREAD_COLOR)
                points = np.rint(np.asarray(row["corners_2d_crop"])).astype(int)
                visible = np.asarray(row["visibility"], dtype=bool)
                for a, b in EDGES:
                    cv2.line(image, tuple(points[a]), tuple(points[b]), (255, 220, 20), 2, cv2.LINE_AA)
                for corner_id, point in enumerate(points):
                    color = (40, 255, 40) if visible[corner_id] else (0, 120, 255)
                    cv2.circle(image, tuple(point), 4, color, -1, cv2.LINE_AA)
                    cv2.putText(image, str(corner_id), tuple(point + [4, -4]),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv2.LINE_AA)
                cv2.putText(image, f"{sequence_id} t={row['timestep']}", (5, 18),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
                sheet[row_index * 256:(row_index + 1) * 256, col * 256:(col + 1) * 256] = image
        cv2.imwrite(str(args.output / "CONTACT_SHEET.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 92])

    train_clips = {int(row["clip_index"]) for row in rows if row["split"] == "train"}
    val_clips = {int(row["clip_index"]) for row in rows if row["split"] == "val"}
    if train_clips & val_clips:
        failures.append("clip identity leaks across train/val")
    report = {
        "status": "PASS" if not failures else "FAIL",
        "failures": failures,
        "samples": len(rows), "sequences": len(sequences),
        "sequence_lengths": {str(k): v for k, v in sorted(lengths.items())},
        "train_clips": len(train_clips), "val_clips": len(val_clips),
        "clip_overlap": len(train_clips & val_clips),
        "normalized_corner_motion": distribution(motion),
        "hidden_corner_fraction": distribution(hidden_fraction),
        "target_fraction": distribution(target_fraction),
        "target_fraction_buckets": dict(sorted(scale_buckets.items())),
        "view_modes": dict(sorted(view_modes.items())),
        "render_profiles": dict(sorted(render_profiles.items())),
        "screen_contracts": dict(sorted(screen_contracts.items())),
        "occlusion_modes": dict(sorted(occlusion_modes.items())),
        "compliance": "SYNTH_ONLY",
    }
    (args.output / "audit.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if failures:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
