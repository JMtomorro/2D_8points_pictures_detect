#!/usr/bin/env python3
"""Build stable pose-network crops from V13 candidates and the V15 verifier.

This is deliberately a crop bridge, not a new detector.  It keeps the V15
fallback-safe selection, unions a nested companion proposal when one proposal
only covers the mount, pads the union, and applies light crop-only EMA.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import cv2
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "02_training"))
from crop_verifier_model import image_to_tensor, load_verifier, square_crop


def area(box):
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def intersection(a, b):
    return max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(
        0.0, min(a[3], b[3]) - max(a[1], b[1])
    )


def iou(a, b):
    inter = intersection(a, b)
    return inter / max(area(a) + area(b) - inter, 1e-9)


def overlap_over_smaller(a, b):
    return intersection(a, b) / max(min(area(a), area(b)), 1e-9)


def center(box):
    return (box[0] + box[2]) / 2, (box[1] + box[3]) / 2


def union_box(a, b):
    return [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]


def pose_square(box, proposal_scale, min_roi_fraction, max_roi_fraction, roi, width, height):
    cx, cy = center(box)
    roi_side = max(roi[2] - roi[0], roi[3] - roi[1])
    proposal_side = max(box[2] - box[0], box[3] - box[1]) * proposal_scale
    side = min(max(proposal_side, roi_side * min_roi_fraction), roi_side * max_roi_fraction)
    half = side / 2
    return [max(0.0, cx - half), max(0.0, cy - half),
            min(float(width - 1), cx + half), min(float(height - 1), cy + half)]


def ema_box(previous, current, alpha):
    if previous is None or iou(previous, current) < 0.10:
        return current
    return [alpha * c + (1.0 - alpha) * p for p, c in zip(previous, current)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True)
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--roi-predictions", required=True)
    parser.add_argument("--verifier", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--gate-threshold", type=float, default=0.10)
    parser.add_argument("--min-nested-overlap", type=float, default=0.60)
    parser.add_argument("--min-area-ratio", type=float, default=0.25)
    parser.add_argument("--max-area-ratio", type=float, default=4.0)
    parser.add_argument("--proposal-scale", type=float, default=1.60)
    parser.add_argument("--min-roi-fraction", type=float, default=0.55)
    parser.add_argument("--max-roi-fraction", type=float, default=0.90)
    parser.add_argument("--ema-alpha", type=float, default=0.65)
    args = parser.parse_args()

    predictions = json.loads(Path(args.predictions).read_text())
    roi_frames = json.loads(Path(args.roi_predictions).read_text())
    if len(predictions) != len(roi_frames):
        raise ValueError("prediction streams have different frame counts")

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model, checkpoint = load_verifier(args.verifier, device)
    context = float(checkpoint.get("context", 1.25))
    crop_size = int(checkpoint.get("crop_size", 128))
    capture = cv2.VideoCapture(args.video)

    previous_selected = [None, None]
    previous_crop = [None, None]
    output = []
    union_count = rescue_count = smoothed_count = 0

    for frame_index, (pred_frame, roi_frame) in enumerate(zip(predictions, roi_frames)):
        ok, frame = capture.read()
        if not ok:
            raise RuntimeError(f"video ended at frame {frame_index}")
        height, width = frame.shape[:2]
        detections = pred_frame["boxes"]
        if detections:
            batch = torch.stack([
                image_to_tensor(square_crop(frame, det["xyxy"], context, crop_size))
                for det in detections
            ]).to(device)
            with torch.no_grad():
                probabilities = torch.sigmoid(model(batch)).cpu().tolist()
        else:
            probabilities = []

        selected_items = []
        used = set()
        current_selected = [None, None]
        current_crop = [None, None]
        rois = roi_frame["wrist_rois"]

        for roi_index, roi in enumerate(rois[:2]):
            x1, y1, x2, y2 = roi
            roi_side = max(x2 - x1, y2 - y1)
            roi_cy = (y1 + y2) / 2
            candidates = []
            for det_index, (det, probability) in enumerate(zip(detections, probabilities)):
                if det_index in used:
                    continue
                cx, cy = center(det["xyxy"])
                if not (x1 <= cx <= x2 and y1 <= cy <= y2):
                    continue
                vertical = abs(cy - roi_cy) / max(roi_side, 1)
                continuity = iou(previous_selected[roi_index]["xyxy"], det["xyxy"]) \
                    if previous_selected[roi_index] else 0.0
                base_score = det["confidence"] * math.exp(-2.5 * vertical) + 0.18 * continuity
                candidates.append({
                    "index": det_index,
                    "det": det,
                    "probability": probability,
                    "vertical": vertical,
                    "continuity": continuity,
                    "base_score": base_score,
                })

            if not candidates:
                continue

            baseline = max(candidates, key=lambda item: item["base_score"])
            chosen = baseline
            if baseline["probability"] < args.gate_threshold:
                eligible = [item for item in candidates if item["probability"] >= args.gate_threshold]
                if eligible:
                    chosen = max(eligible, key=lambda item: item["base_score"])
                    rescue_count += chosen["index"] != baseline["index"]

            chosen_box = chosen["det"]["xyxy"]
            chosen_area = area(chosen_box)
            companions = []
            for item in candidates:
                if item["index"] == chosen["index"] or item["probability"] < args.gate_threshold:
                    continue
                ratio = area(item["det"]["xyxy"]) / max(chosen_area, 1e-9)
                nested_overlap = overlap_over_smaller(chosen_box, item["det"]["xyxy"])
                if (args.min_area_ratio <= ratio <= args.max_area_ratio
                        and nested_overlap >= args.min_nested_overlap):
                    companions.append((nested_overlap, area(item["det"]["xyxy"]), item))

            companion = max(companions, default=None, key=lambda value: (value[0], value[1]))
            raw_crop = list(chosen_box)
            if companion is not None:
                raw_crop = union_box(raw_crop, companion[2]["det"]["xyxy"])
                union_count += 1
            raw_crop = pose_square(raw_crop, args.proposal_scale, args.min_roi_fraction,
                                   args.max_roi_fraction, roi, width, height)
            crop_box = ema_box(previous_crop[roi_index], raw_crop, args.ema_alpha)
            if previous_crop[roi_index] is not None and crop_box != raw_crop:
                smoothed_count += 1

            used.add(chosen["index"])
            item = dict(chosen["det"])
            item.update({
                "xyxy": crop_box,
                "detector_xyxy": chosen_box,
                "raw_crop_xyxy": raw_crop,
                "companion_xyxy": None if companion is None else companion[2]["det"]["xyxy"],
                "wrist_roi_index": roi_index,
                "verifier_probability": chosen["probability"],
                "selection_reason": "v15_rescue" if chosen["index"] != baseline["index"] else "v15_baseline",
                "crop_policy": "nested_companion_union+roi_bounded_square+crop_ema",
                "proposal_scale": args.proposal_scale,
                "min_roi_fraction": args.min_roi_fraction,
                "max_roi_fraction": args.max_roi_fraction,
                "ema_alpha": args.ema_alpha,
                "prior_iou": chosen["continuity"],
            })
            current_selected[roi_index] = dict(chosen["det"])
            current_crop[roi_index] = crop_box
            selected_items.append(item)

        previous_selected = current_selected
        previous_crop = current_crop
        selected_items.sort(key=lambda item: item["xyxy"][0])
        output.append({"frame": pred_frame["frame"], "count": len(selected_items),
                       "boxes": selected_items, "wrist_rois": rois})

    capture.release()
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output, indent=2) + "\n")
    report = {
        "frames": len(output),
        "detections": sum(frame["count"] for frame in output),
        "unioned_pose_crops": union_count,
        "v15_rescues": rescue_count,
        "smoothed_pose_crops": smoothed_count,
        "device": str(device),
        "policy": "fallback-safe V15 selection followed by nested proposal union, ROI-bounded square crop, and crop-only EMA",
        "claim_limit": "Output boxes are pose-network crops, not tight object detections.",
    }
    output_path.with_name("v16_run_summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
