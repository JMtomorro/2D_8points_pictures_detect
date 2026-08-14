#!/usr/bin/env python3
"""Fuse a synthetic crop verifier into the fixed V13 wrist/temporal selector."""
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


def center(box): return (box[0]+box[2])/2, (box[1]+box[3])/2


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1]); x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2-x1)*max(0.0, y2-y1)
    union = (a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-inter
    return inter/max(union, 1e-9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--predictions", required=True)
    ap.add_argument("--roi-predictions", required=True)
    ap.add_argument("--verifier", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--verifier-weight", type=float, default=.05,
                    help="Frozen from synthetic candidate ranking; do not tune on real labels.")
    ap.add_argument("--mode", choices=("rescue_gate", "soft_rank"), default="rescue_gate")
    ap.add_argument("--gate-threshold", type=float, default=.10,
                    help="In rescue mode, replace baseline only when it fails this synthetic-val gate.")
    args = ap.parse_args()
    predictions = json.loads(Path(args.predictions).read_text())
    roi_frames = json.loads(Path(args.roi_predictions).read_text())
    if len(predictions) != len(roi_frames): raise ValueError("prediction streams have different frame counts")
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model, checkpoint = load_verifier(args.verifier, device)
    context, size = float(checkpoint.get("context", 1.25)), int(checkpoint.get("crop_size", 128))
    capture = cv2.VideoCapture(args.video)
    previous = [None, None]; output = []; all_probs = []
    for frame_index, (pred_frame, roi_frame) in enumerate(zip(predictions, roi_frames)):
        ok, frame = capture.read()
        if not ok: raise RuntimeError(f"video ended at frame {frame_index}")
        detections = pred_frame["boxes"]
        if detections:
            batch = torch.stack([image_to_tensor(square_crop(frame, d["xyxy"], context, size)) for d in detections]).to(device)
            with torch.no_grad(): probs = torch.sigmoid(model(batch)).cpu().tolist()
        else: probs = []
        all_probs.extend(probs)
        rois = roi_frame["wrist_rois"]; selected = []; used = set(); current = [None, None]
        for roi_index, roi in enumerate(rois[:2]):
            x1, y1, x2, y2 = roi; side = max(x2-x1, y2-y1); roi_cy = (y1+y2)/2
            candidates = []
            for det_index, (det, verifier_prob) in enumerate(zip(detections, probs)):
                if det_index in used: continue
                cx, cy = center(det["xyxy"])
                if not (x1 <= cx <= x2 and y1 <= cy <= y2): continue
                vertical = abs(cy-roi_cy)/max(side, 1); geometry = math.exp(-2.5*vertical)
                continuity = iou(previous[roi_index]["xyxy"], det["xyxy"]) if previous[roi_index] else 0.0
                base_score = det["confidence"]*geometry + .18*continuity
                fused_score = base_score + args.verifier_weight*verifier_prob
                candidates.append((fused_score, det_index, det, vertical, continuity, verifier_prob, base_score))
            if candidates:
                baseline = max(candidates, key=lambda x: x[6])
                rescued = False
                if args.mode == "rescue_gate" and baseline[5] < args.gate_threshold:
                    eligible = [x for x in candidates if x[5] >= args.gate_threshold]
                    chosen = max(eligible, key=lambda x: x[6]) if eligible else baseline
                    rescued = chosen is not baseline
                elif args.mode == "soft_rank":
                    chosen = max(candidates, key=lambda x: x[0])
                else:
                    chosen = baseline
                score, det_index, det, vertical, continuity, verifier_prob, base_score = chosen
                used.add(det_index); item = dict(det)
                item.update({"wrist_roi_index": roi_index, "selection_score": score, "base_selection_score": base_score,
                             "verifier_probability": verifier_prob, "verifier_weight": args.verifier_weight,
                             "verifier_mode": args.mode, "verifier_rescued": rescued,
                             "vertical_offset_norm": vertical, "prior_iou": continuity})
                current[roi_index] = item; selected.append(item)
        previous = current; selected.sort(key=lambda item: item["xyxy"][0])
        output.append({"frame": pred_frame["frame"], "count": len(selected), "boxes": selected, "wrist_rois": rois})
    capture.release()
    path = Path(args.output); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(output, indent=2)+"\n")
    report = {"frames": len(output), "detections": sum(x["count"] for x in output),
              "verifier_weight": args.verifier_weight, "verifier_threshold": checkpoint.get("threshold"),
              "mean_candidate_verifier_probability": sum(all_probs)/max(len(all_probs), 1),
              "mode": args.mode, "gate_threshold": args.gate_threshold,
              "integration": "fallback-safe candidate rescue; no frame-level hard deletion" if args.mode == "rescue_gate" else "soft ranking; no hard deletion",
              "real_data_use": "inference/evaluation only; never training"}
    path.with_name("verifier_run_summary.json").write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__": main()
