#!/usr/bin/env python3
"""Rebuild hard-todo corner crops at padding=1.20 from the source video.

Uses existing hard_todo frame ids when available; also scans denser frames and
ranks by low heatmap peak / large left-right asymmetry for a fresh pad120 queue.

Usage:
  source scripts/activate_hccepose.sh
  python scripts/05_test/build_hard_todo_pad120.py
"""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path

os.environ.setdefault(
    "YOLO_CONFIG_DIR",
    str(Path(__file__).resolve().parents[2] / "data" / "05_test" / "_runtime" / "ultralytics"),
)

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from infer_crop_pose import ResNetFPNCornerNet, decode_local_softargmax


ROOT = Path(__file__).resolve().parents[2]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--video", type=Path, default=ROOT / "data/00_raw/test_video/head_left_rgb_raw.mp4")
    p.add_argument("--detector", type=Path, default=ROOT / "data/04_train/yolo_action4_b1c_mix/weights/best.pt")
    p.add_argument(
        "--corner-ckpt",
        type=Path,
        default=ROOT / "data/04_train/corner_heatmap_v2_resnet_b3b_geo/best.pt",
    )
    p.add_argument("--legacy-list", type=Path, default=ROOT / "data/05_test/real_corner_hard_todo.txt")
    p.add_argument("--out-dir", type=Path, default=ROOT / "data/05_test/real_corner_hard_todo_crops_pad120")
    p.add_argument("--out-full", type=Path, default=ROOT / "data/05_test/real_corner_hard_todo_pad120.txt")
    p.add_argument("--out-top32", type=Path, default=ROOT / "data/05_test/real_corner_hard_todo_pad120_top32.txt")
    p.add_argument("--meta-out", type=Path, default=ROOT / "data/05_test/real_corner_hard_todo_pad120_meta.json")
    p.add_argument("--padding", type=float, default=1.20)
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--stride", type=int, default=15, help="Extra scan stride on full video")
    p.add_argument("--top-k", type=int, default=32)
    p.add_argument("--device", type=str, default="0")
    return p.parse_args()


def square_crop(image, xyxy, padding, out_size=256):
    h, w = image.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in xyxy]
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
    return crop, {
        "xyxy": [x1, y1, x2, y2],
        "origin_xy": [float(x0 - pad_l), float(y0 - pad_t)],
        "side": side,
    }


def peak_score(model, device, crop_bgr):
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(3, 1, 1)
    rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    tensor = torch.from_numpy(rgb.transpose(2, 0, 1)).float().to(device) / 255.0
    tensor = ((tensor - mean) / std).unsqueeze(0)
    with torch.no_grad():
        logits = model(tensor)
        peaks = torch.sigmoid(logits).amax(dim=(-1, -2))[0].cpu().numpy()
        corners = decode_local_softargmax(logits)[0].cpu().numpy()
    return float(peaks.mean()), float(peaks.min()), corners


def parse_legacy_frames(path: Path) -> set[int]:
    frames: set[int] = set()
    if not path.exists():
        return frames
    for line in path.read_text(encoding="utf-8").splitlines():
        m = re.search(r"frame_(\d+)", line)
        if m:
            frames.add(int(m.group(1)))
    return frames


def main() -> int:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    det = YOLO(str(args.detector))
    ckpt = torch.load(args.corner_ckpt, map_location=device, weights_only=False)
    hm = int(ckpt.get("config", {}).get("heatmap_size", 64))
    corner_net = ResNetFPNCornerNet(hm).to(device)
    corner_net.load_state_dict(ckpt["model"])
    corner_net.eval()

    legacy = parse_legacy_frames(args.legacy_list)
    # Prefer mid/late hard regions; always include legacy hard frames.
    scan_frames = set(legacy)
    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        raise FileNotFoundError(args.video)
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    for f in range(0, n_frames, max(args.stride, 1)):
        scan_frames.add(f)
    # densify late segment where final fails
    for f in range(2400, n_frames, max(args.stride // 2, 1)):
        scan_frames.add(f)

    candidates = []
    meta = {}
    for frame_id in sorted(scan_frames):
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_id)
        ok, frame = cap.read()
        if not ok:
            continue
        results = det.predict(source=frame, conf=args.conf, device=args.device, verbose=False)[0]
        if results.boxes is None or len(results.boxes) == 0:
            continue
        boxes = results.boxes.xyxy.cpu().numpy()
        confs = results.boxes.conf.cpu().numpy()
        order = np.argsort(-confs)[:2]
        for local_i, idx in enumerate(order):
            xyxy = boxes[idx]
            conf = float(confs[idx])
            crop, cmeta = square_crop(frame, xyxy, args.padding)
            peak_mean, peak_min, _ = peak_score(corner_net, device, crop)
            # Lower peak → harder; boost legacy hard frames and late frames.
            hardness = (1.0 - peak_mean) * 2.0 + (1.0 - peak_min)
            if frame_id in legacy:
                hardness += 0.35
            if frame_id >= 2400:
                hardness += 0.25
            name = f"frame_{frame_id:06d}_full_det{local_i}.jpg"
            out_path = args.out_dir / name
            cv2.imwrite(str(out_path), crop)
            rec = {
                "name": name,
                "frame_id": frame_id,
                "det_i": local_i,
                "conf": conf,
                "peak_mean": peak_mean,
                "peak_min": peak_min,
                "hardness": hardness,
                "legacy": frame_id in legacy,
                "box_xyxy": [float(v) for v in xyxy],
                "crop_meta": cmeta,
                "padding": args.padding,
            }
            candidates.append(rec)
            meta[name] = rec

    cap.release()
    candidates.sort(key=lambda r: -r["hardness"])
    # Dedup: at most one crop per (frame, det) already; also spread by frame.
    chosen = []
    used_frames: set[int] = set()
    for rec in candidates:
        # allow both hands on same frame, but prefer diversity after ~16
        if len(chosen) >= args.top_k * 3:
            break
        if rec["frame_id"] in used_frames and len(chosen) >= max(args.top_k // 2, 8):
            # still allow second hand on hard frames early
            if sum(1 for c in chosen if c["frame_id"] == rec["frame_id"]) >= 2:
                continue
        chosen.append(rec)
        used_frames.add(rec["frame_id"])

    full_names = [c["name"] for c in candidates]
    top_names = [c["name"] for c in chosen[: args.top_k]]
    args.out_full.write_text("\n".join(full_names) + "\n", encoding="utf-8")
    args.out_top32.write_text("\n".join(top_names) + "\n", encoding="utf-8")
    args.meta_out.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    summary = {
        "n_candidates": len(candidates),
        "n_top": len(top_names),
        "padding": args.padding,
        "legacy_frames": sorted(legacy),
        "out_dir": str(args.out_dir),
        "out_top32": str(args.out_top32),
        "top32": top_names,
        "note": "Label visible corners only on pad1.20 crops; do not continue on old 1.35 queue.",
    }
    summary_path = args.out_top32.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
