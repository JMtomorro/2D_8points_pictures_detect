#!/usr/bin/env python3
"""Build a time-spaced independent 2D corner eval queue (not for training).

Samples frames with a minimum gap so adjacent-frame leakage is avoided.
Writes pad1.20 crops + a list for optional future labeling / protocol eval.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault(
    "YOLO_CONFIG_DIR",
    str(Path(__file__).resolve().parents[2] / "data" / "05_test" / "_runtime" / "ultralytics"),
)

import cv2
import numpy as np
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parents[2]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--video", type=Path, default=ROOT / "data/00_raw/test_video/head_left_rgb_raw.mp4")
    p.add_argument("--detector", type=Path, default=ROOT / "data/04_train/yolo_action4_b1c_mix/weights/best.pt")
    p.add_argument("--out-dir", type=Path, default=ROOT / "data/05_test/real_corner_indep_spaced_crops")
    p.add_argument("--out-list", type=Path, default=ROOT / "data/05_test/real_corner_indep_spaced_top60.txt")
    p.add_argument("--meta-out", type=Path, default=ROOT / "data/05_test/real_corner_indep_spaced_meta.json")
    p.add_argument("--padding", type=float, default=1.20)
    p.add_argument("--target", type=int, default=60)
    p.add_argument("--min-frame-gap", type=int, default=40)
    p.add_argument("--conf", type=float, default=0.35)
    p.add_argument("--device", default="0")
    return p.parse_args()


def square_crop(image, xyxy, padding, out_size=256):
    h, w = image.shape[:2]
    x1, y1, x2, y2 = map(float, xyxy)
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    side = max(max(x2 - x1, y2 - y1) * padding, 8.0)
    x0 = int(round(cx - side / 2))
    y0 = int(round(cy - side / 2))
    x1i = x0 + int(round(side))
    y1i = y0 + int(round(side))
    pad_l, pad_t = max(0, -x0), max(0, -y0)
    pad_r, pad_b = max(0, x1i - w), max(0, y1i - h)
    work = image
    if any(v > 0 for v in (pad_l, pad_t, pad_r, pad_b)):
        work = cv2.copyMakeBorder(
            image, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_CONSTANT, value=(0, 0, 0)
        )
        x0 += pad_l
        y0 += pad_t
        x1i += pad_l
        y1i += pad_t
    crop = cv2.resize(work[y0:y1i, x0:x1i], (out_size, out_size))
    return crop, {"xyxy": [x1, y1, x2, y2], "side": side, "origin_xy": [float(x0 - pad_l), float(y0 - pad_t)]}


def main() -> int:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    det = YOLO(str(args.detector))
    cap = cv2.VideoCapture(str(args.video))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    # Uniform time grid with enforced gap.
    step = max(args.min_frame_gap, n // max(args.target, 1))
    chosen = []
    meta = {}
    last_kept = -10**9
    for fid in range(0, n, max(step // 2, 1)):
        if len(chosen) >= args.target:
            break
        if fid - last_kept < args.min_frame_gap:
            continue
        cap.set(cv2.CAP_PROP_POS_FRAMES, fid)
        ok, frame = cap.read()
        if not ok:
            continue
        res = det.predict(source=frame, conf=args.conf, device=args.device, verbose=False)[0]
        if res.boxes is None or len(res.boxes) == 0:
            continue
        boxes = res.boxes.xyxy.cpu().numpy()
        confs = res.boxes.conf.cpu().numpy()
        order = np.argsort(-confs)[:2]
        kept_this_frame = 0
        for local_i, idx in enumerate(order):
            if len(chosen) >= args.target:
                break
            xyxy = boxes[idx]
            # Prefer reasonably large boxes (clear Action4).
            side = max(xyxy[2] - xyxy[0], xyxy[3] - xyxy[1])
            if side < 80:
                continue
            crop, cmeta = square_crop(frame, xyxy, args.padding)
            name = f"frame_{fid:06d}_full_det{local_i}.jpg"
            cv2.imwrite(str(args.out_dir / name), crop)
            rec = {
                "name": name,
                "frame_id": fid,
                "det_i": local_i,
                "conf": float(confs[idx]),
                "box_xyxy": [float(v) for v in xyxy],
                "crop_meta": cmeta,
                "padding": args.padding,
                "purpose": "independent_spaced_eval_or_label_queue_NOT_for_training_until_split_frozen",
            }
            chosen.append(name)
            meta[name] = rec
            kept_this_frame += 1
        if kept_this_frame:
            last_kept = fid
    cap.release()
    args.out_list.write_text("\n".join(chosen) + "\n", encoding="utf-8")
    args.meta_out.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    summary = {
        "n": len(chosen),
        "min_frame_gap": args.min_frame_gap,
        "padding": args.padding,
        "out_dir": str(args.out_dir),
        "out_list": str(args.out_list),
        "note": "Do not mix into training until an explicit train/holdout split is frozen.",
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
