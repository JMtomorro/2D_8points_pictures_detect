#!/usr/bin/env python3
"""Refine B1b labels with wrist-region priors + hard negatives."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import os

os.environ.setdefault(
    "YOLO_CONFIG_DIR",
    str(Path(__file__).resolve().parents[2] / "data" / "05_test" / "_runtime" / "ultralytics"),
)
from ultralytics import YOLO


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--curation-dir", type=Path, required=True)
    p.add_argument(
        "--detector",
        type=Path,
        default=Path("data/04_train/yolo_action4_dual_pilot/weights/best.pt"),
    )
    p.add_argument("--device", type=str, default="0")
    p.add_argument("--out-accepted", type=Path, required=True)
    return p.parse_args()


def iou(a, b):
    a, b = np.array(a), np.array(b)
    inter = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(
        0, min(a[3], b[3]) - max(a[1], b[1])
    )
    aa = (a[2] - a[0]) * (a[3] - a[1])
    bb = (b[2] - b[0]) * (b[3] - b[1])
    return inter / max(aa + bb - inter, 1e-6)


def score_box(xyxy, conf, w, h):
    x1, y1, x2, y2 = xyxy
    bw, bh = x2 - x1, y2 - y1
    cx, cy = (x1 + x2) / 2 / w, (y1 + y2) / 2 / h
    side = min(bw, bh)
    if side < 35 or max(bw, bh) > 0.4 * max(w, h):
        return -1
    if bw / max(bh, 1) > 3.5 or bh / max(bw, 1) > 3.5:
        return -1
    # prefer mid/lower image (wrists in POV), punish top-only wallpaper boxes
    y_prior = 1.0 - abs(cy - 0.62)
    size_prior = 1.0 - abs((side / max(w, h)) - 0.06) * 3
    return float(conf) * 0.7 + 0.2 * y_prior + 0.1 * max(0, size_prior)


def main():
    args = parse_args()
    accepted = json.loads((args.curation_dir / "accepted.json").read_text())
    needs = json.loads((args.curation_dir / "needs_manual.json").read_text())
    proposals = json.loads(
        (args.curation_dir / "proposals" / "proposals.json").read_text()
    )
    det = YOLO(str(args.detector))

    refined = {}
    # keep strong auto duals; re-score singles
    for key, rec in accepted.items():
        boxes = rec["boxes_xyxy"]
        w, h = rec["size"]
        if len(boxes) >= 2:
            # keep top2 by score
            scored = sorted(
                boxes, key=lambda b: -score_box(b, 0.8, w, h)
            )
            keep = []
            for b in scored:
                if score_box(b, 0.8, w, h) < 0:
                    continue
                if any(iou(b, k) > 0.5 for k in keep):
                    continue
                keep.append(b)
                if len(keep) == 2:
                    break
            if keep:
                refined[key] = {
                    "source": "auto_dual_refined",
                    "boxes_xyxy": keep,
                    "image": rec["image"],
                    "size": [w, h],
                }
        else:
            # single: only keep if score strong and not tiny false
            b = boxes[0]
            conf = (rec.get("confs") or [0.6])[0]
            if score_box(b, conf, w, h) >= 0.55 and conf >= 0.65:
                refined[key] = {
                    "source": "auto_single_strict",
                    "boxes_xyxy": [b],
                    "image": rec["image"],
                    "size": [w, h],
                }

    # rescue needs_manual with low-conf + prior
    for key in needs:
        prop = proposals.get(key)
        if not prop:
            continue
        image_path = prop["image"]
        w, h = prop["size"]
        image = cv2.imread(image_path, cv2.IMREAD_COLOR)
        res = det.predict(source=image, conf=0.08, device=args.device, verbose=False)[0]
        cands = []
        if res.boxes is not None:
            for box, conf in zip(
                res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy()
            ):
                xyxy = [float(v) for v in box]
                s = score_box(xyxy, float(conf), w, h)
                if s > 0.35:
                    cands.append((s, xyxy, float(conf)))
        cands.sort(reverse=True)
        keep = []
        for s, xyxy, conf in cands:
            if any(iou(xyxy, k) > 0.45 for k in keep):
                continue
            keep.append(xyxy)
            if len(keep) == 2:
                break
        if keep:
            refined[key] = {
                "source": "prior_rescue",
                "boxes_xyxy": keep,
                "image": image_path,
                "size": [w, h],
            }
        else:
            # hard negative: teach model not to fire on jacket/grid alone
            refined[key] = {
                "source": "hard_negative",
                "boxes_xyxy": [],
                "image": image_path,
                "size": [w, h],
            }

    args.out_accepted.parent.mkdir(parents=True, exist_ok=True)
    args.out_accepted.write_text(json.dumps(refined, indent=2) + "\n")
    n_pos = sum(1 for v in refined.values() if v["boxes_xyxy"])
    n_neg = sum(1 for v in refined.values() if not v["boxes_xyxy"])
    n_dual = sum(1 for v in refined.values() if len(v["boxes_xyxy"]) == 2)
    print(
        json.dumps(
            {
                "total": len(refined),
                "positive": n_pos,
                "hard_negative": n_neg,
                "dual": n_dual,
                "out": str(args.out_accepted),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
