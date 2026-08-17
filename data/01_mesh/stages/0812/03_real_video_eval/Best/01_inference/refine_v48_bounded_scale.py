#!/usr/bin/env python3
"""Conservative V48 refinement: Tag anchors and calibrated scale only.

The V48 center and non-Tag projected shape/orientation are frozen.  V45 legal
hypotheses can contribute only a Tag-calibrated scalar size, with confidence,
range and per-frame step gates.  This prevents synthetic pose templates from
creating false orientation, translation or presentation latency.
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--hypotheses", required=True, type=Path)
    parser.add_argument("--template-cache", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--tag-mode", choices=("absolute", "scale_only"), default="absolute")
    parser.add_argument("--shape-gate", type=float, default=0.18)
    parser.add_argument("--scale-blend", type=float, default=0.55)
    parser.add_argument("--scale-ratio-min", type=float, default=0.80)
    parser.add_argument("--scale-ratio-max", type=float, default=1.25)
    parser.add_argument("--scale-state-alpha", type=float, default=0.60)
    parser.add_argument("--max-scale-step", type=float, default=0.03)
    parser.add_argument("--tag-min-run", type=int, default=5)
    parser.add_argument("--tag-ramp-frames", type=int, default=5)
    return parser.parse_args()


def by_wrist(row: dict) -> dict[int, dict]:
    return {int(item["wrist_roi_index"]): item for item in row.get("objects", [])}


def extent(points: np.ndarray) -> float:
    return max(float(np.linalg.norm(np.ptp(np.asarray(points), axis=0))), 1e-6)


def normalized_shape(points: np.ndarray) -> np.ndarray:
    points = np.asarray(points, dtype=np.float64)
    return (points - points.mean(axis=0)) / extent(points)


def shape_distance(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(normalized_shape(a) - normalized_shape(b), axis=1).mean())


def scale_about_center(points: np.ndarray, ratio: float) -> np.ndarray:
    points = np.asarray(points, dtype=np.float64)
    center = points.mean(axis=0, keepdims=True)
    return center + float(ratio) * (points - center)


def update_scale_state(previous: float, target: float, alpha: float,
                       max_step: float) -> float:
    proposed = float(previous) + float(alpha) * (float(target) - float(previous))
    return float(previous) + float(np.clip(proposed - float(previous), -max_step, max_step))


def scale_state_after_tag(tag_mode: str, tag_ratio: float) -> float:
    """Do not leak an absolute Tag replacement into later non-Tag frames."""
    return 1.0 if tag_mode == "absolute" else float(tag_ratio)


def stable_tag_alphas(hypothesis_rows: list[dict], min_run: int,
                      ramp_frames: int) -> dict[tuple[int, int], float]:
    """Keep sustained Tag runs and soften only their evidence boundaries."""
    wrists = sorted({
        int(obj["wrist_roi_index"])
        for row in hypothesis_rows for obj in row.get("objects", [])
    })
    present = {
        (frame_index, int(obj["wrist_roi_index"]))
        for frame_index, row in enumerate(hypothesis_rows)
        for obj in row.get("objects", [])
        if obj.get("v32_tag_face_applied", False)
    }
    alphas: dict[tuple[int, int], float] = {}
    frame_count = len(hypothesis_rows)
    ramp_frames = max(int(ramp_frames), 1)
    for wrist in wrists:
        start = None
        for frame_index in range(frame_count + 1):
            is_present = frame_index < frame_count and (frame_index, wrist) in present
            if is_present and start is None:
                start = frame_index
            if not is_present and start is not None:
                end = frame_index
                if end - start >= int(min_run):
                    for index in range(start, end):
                        entry_alpha = 1.0 if start == 0 else min(
                            1.0, (index - start + 1) / ramp_frames
                        )
                        exit_alpha = 1.0 if end == frame_count else min(
                            1.0, (end - index) / ramp_frames
                        )
                        alphas[(index, wrist)] = min(entry_alpha, exit_alpha)
                start = None
    return alphas


def candidate_bucket(records: list[dict], candidate: dict) -> float:
    return float(records[int(candidate["template_index"])]["target_fraction_bucket"])


def learn_tag_calibration(hypothesis_rows: list[dict], records: list[dict],
                          shape_gate: float = 0.15) -> dict[tuple[int, float], float]:
    samples: dict[tuple[int, float], list[float]] = {}
    for row in hypothesis_rows:
        for obj in row.get("objects", []):
            if not obj.get("v32_tag_face_applied", False):
                continue
            tag = np.asarray(obj["corners_frame"], dtype=np.float64)
            for candidate in obj.get("v49_template_candidates", []):
                points = np.asarray(candidate["corners_frame"], dtype=np.float64)
                if shape_distance(tag, points) > shape_gate:
                    continue
                key = (int(obj["wrist_roi_index"]), candidate_bucket(records, candidate))
                samples.setdefault(key, []).append(extent(tag) / extent(points))
    return {
        key: float(np.median(values))
        for key, values in samples.items()
        if len(values) >= 5
    }


def closest_shape_candidate(reference: np.ndarray, candidates: list[dict]) -> tuple[dict | None, float]:
    best, best_distance = None, float("inf")
    for candidate in candidates:
        distance = shape_distance(reference, np.asarray(candidate["corners_frame"]))
        if distance < best_distance:
            best, best_distance = candidate, distance
    return best, best_distance


def main() -> int:
    args = parse_args()
    references = [json.loads(line) for line in args.reference.read_text().splitlines()]
    hypotheses = [json.loads(line) for line in args.hypotheses.read_text().splitlines()]
    if args.max_frames > 0:
        references = references[:args.max_frames]
        hypotheses = hypotheses[:args.max_frames]
    if len(references) != len(hypotheses):
        raise ValueError("reference and hypothesis lengths differ")
    records = torch.load(args.template_cache, map_location="cpu", weights_only=False)["records"]
    calibration = learn_tag_calibration(hypotheses, records)
    tag_alphas = stable_tag_alphas(
        hypotheses, args.tag_min_run, args.tag_ramp_frames
    )

    output_rows = copy.deepcopy(references)
    scale_state: dict[int, float] = {}
    tag_objects = scale_objects = rejected_objects = 0
    ratios = []
    for frame_index, (output_row, hypothesis_row) in enumerate(zip(output_rows, hypotheses)):
        if int(output_row["frame"]) != int(hypothesis_row["frame"]):
            raise ValueError("frame mismatch")
        hypothesis_by_wrist = by_wrist(hypothesis_row)
        for obj in output_row.get("objects", []):
            wrist = int(obj["wrist_roi_index"])
            hypothesis = hypothesis_by_wrist.get(wrist)
            if not obj.get("accepted", False) or hypothesis is None:
                continue
            reference = np.asarray(obj["corners_frame"], dtype=np.float64)
            obj["corners_frame_v48_reference"] = copy.deepcopy(obj["corners_frame"])
            tag_alpha = tag_alphas.get((frame_index, wrist), 0.0)
            if hypothesis.get("v32_tag_face_applied", False) and tag_alpha > 0.0:
                tag = np.asarray(hypothesis["corners_frame"], dtype=np.float64)
                raw_tag_ratio = extent(tag) / extent(reference)
                if args.tag_mode == "absolute":
                    output = reference + tag_alpha * (tag - reference)
                else:
                    output = scale_about_center(
                        reference, 1.0 + tag_alpha * (raw_tag_ratio - 1.0)
                    )
                tag_ratio = extent(output) / extent(reference)
                scale_state[wrist] = scale_state_after_tag(args.tag_mode, tag_ratio)
                obj["corners_frame"] = output.tolist()
                obj["v50_source"] = f"tag_{args.tag_mode}"
                obj["v50_tag_alpha"] = tag_alpha
                obj["v50_scale_ratio"] = tag_ratio
                tag_objects += 1
                ratios.append(tag_ratio)
                continue

            candidate, distance = closest_shape_candidate(
                reference, hypothesis.get("v49_template_candidates", [])
            )
            target_ratio = 1.0
            source = "v48_frozen"
            if candidate is not None and distance <= args.shape_gate:
                bucket = candidate_bucket(records, candidate)
                correction = calibration.get((wrist, bucket))
                if correction is not None:
                    calibrated_extent = extent(np.asarray(candidate["corners_frame"])) * correction
                    raw_ratio = calibrated_extent / extent(reference)
                    raw_ratio = float(np.clip(
                        raw_ratio, args.scale_ratio_min, args.scale_ratio_max
                    ))
                    target_ratio = 1.0 + args.scale_blend * (raw_ratio - 1.0)
                    source = "v45_tag_calibrated_scale_only"
                    scale_objects += 1
            else:
                rejected_objects += 1
            previous = scale_state.get(wrist, 1.0)
            current = update_scale_state(
                previous, target_ratio, args.scale_state_alpha, args.max_scale_step
            )
            scale_state[wrist] = current
            obj["corners_frame"] = scale_about_center(reference, current).tolist()
            obj["v50_source"] = source
            obj["v50_shape_distance"] = distance
            obj["v50_scale_ratio"] = current
            ratios.append(current)

    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "frame_predictions.jsonl").open("w", encoding="utf-8") as handle:
        for row in output_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary = {
        "version": "V50_conservative_tag_calibrated_scale",
        "frames": len(output_rows),
        "tag_mode": args.tag_mode,
        "tag_objects": tag_objects,
        "scale_objects": scale_objects,
        "shape_gate_rejected_objects": rejected_objects,
        "tag_bucket_calibration": {
            f"wrist{wrist}_scale{bucket:.2f}": value
            for (wrist, bucket), value in sorted(calibration.items())
        },
        "scale_ratio": {
            "median": float(np.median(ratios)),
            "p05": float(np.quantile(ratios, 0.05)),
            "p95": float(np.quantile(ratios, 0.95)),
        },
        "parameters": {
            key: value for key, value in vars(args).items()
            if not isinstance(value, Path)
        },
        "contract": "Non-Tag V48 center/orientation/shape frozen; V45 contributes bounded scalar size only",
    }
    (args.output / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
