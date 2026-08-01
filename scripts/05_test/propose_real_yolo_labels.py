#!/usr/bin/env python3
"""Propose YOLO boxes on real frames, then curate accept/reject/adjust labels.

Workflow:
1) Run detector → proposals JSON + preview images
2) Auto-accept high-confidence dual detections with size priors
3) Export YOLO dataset; leftover frames listed for manual JSON overrides
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

os.environ.setdefault(
    "YOLO_CONFIG_DIR",
    str(Path(__file__).resolve().parents[2] / "data" / "05_test" / "_runtime" / "ultralytics"),
)

import cv2
import numpy as np
from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--images-dir", type=Path, required=True)
    p.add_argument("--pattern", type=str, default="frame_*.jpg")
    p.add_argument(
        "--detector",
        type=Path,
        default=Path("data/04_train/yolo_action4_dual_pilot/weights/best.pt"),
    )
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--conf", type=float, default=0.15)
    p.add_argument("--accept-conf", type=float, default=0.55)
    p.add_argument("--min-side", type=int, default=40)
    p.add_argument("--max-side-frac", type=float, default=0.45)
    p.add_argument("--overrides", type=Path, default=None, help="manual boxes JSON")
    p.add_argument("--device", type=str, default="0")
    return p.parse_args()


def xyxy_to_yolo(xyxy, w, h):
    x1, y1, x2, y2 = xyxy
    bw, bh = x2 - x1, y2 - y1
    cx, cy = (x1 + x2) / 2.0 / w, (y1 + y2) / 2.0 / h
    return cx, cy, bw / w, bh / h


def box_ok(xyxy, w, h, min_side, max_side_frac):
    x1, y1, x2, y2 = xyxy
    bw, bh = x2 - x1, y2 - y1
    if min(bw, bh) < min_side:
        return False
    if max(bw, bh) > max_side_frac * max(w, h):
        return False
    # reject near-empty edge strips that are too thin relative to other dim
    if bw / max(bh, 1) > 4 or bh / max(bw, 1) > 4:
        return False
    return True


def main() -> int:
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    prop_dir = args.output / "proposals"
    prev_dir = args.output / "previews"
    prop_dir.mkdir(exist_ok=True)
    prev_dir.mkdir(exist_ok=True)

    # only full-res frames (exclude *_half.jpg)
    images = sorted(
        p
        for p in args.images_dir.glob(args.pattern)
        if p.suffix.lower() in {".jpg", ".jpeg", ".png"} and "_half" not in p.name
    )
    det = YOLO(str(args.detector))
    overrides = {}
    if args.overrides and args.overrides.exists():
        overrides = json.loads(args.overrides.read_text())

    proposals = {}
    accepted = {}
    rejected_reasons = {}

    for image_path in images:
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            continue
        h, w = image.shape[:2]
        key = image_path.name
        if key in overrides:
            boxes = overrides[key]
            accepted[key] = {
                "source": "override",
                "boxes_xyxy": boxes,
                "image": str(image_path),
                "size": [w, h],
            }
            proposals[key] = accepted[key]
            continue

        res = det.predict(
            source=image, conf=args.conf, device=args.device, verbose=False
        )[0]
        boxes = []
        if res.boxes is not None and len(res.boxes):
            xyxy = res.boxes.xyxy.cpu().numpy()
            confs = res.boxes.conf.cpu().numpy()
            for box, conf in zip(xyxy, confs):
                boxes.append(
                    {
                        "xyxy": [float(v) for v in box],
                        "conf": float(conf),
                    }
                )
        boxes = sorted(boxes, key=lambda b: -b["conf"])
        proposals[key] = {
            "image": str(image_path),
            "size": [w, h],
            "boxes": boxes,
        }

        # auto-accept: top2 with conf>=accept, size ok, not heavily overlapping
        keep = []
        for b in boxes:
            if b["conf"] < args.accept_conf:
                continue
            if not box_ok(b["xyxy"], w, h, args.min_side, args.max_side_frac):
                continue
            keep.append(b)
            if len(keep) >= 2:
                break

        # NMS-ish: if second overlaps first too much, drop
        if len(keep) == 2:
            a = np.array(keep[0]["xyxy"])
            b = np.array(keep[1]["xyxy"])
            inter = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(
                0, min(a[3], b[3]) - max(a[1], b[1])
            )
            area_a = (a[2] - a[0]) * (a[3] - a[1])
            area_b = (b[2] - b[0]) * (b[3] - b[1])
            iou = inter / max(area_a + area_b - inter, 1e-6)
            if iou > 0.5:
                keep = keep[:1]

        vis = image.copy()
        for b in boxes[:5]:
            x1, y1, x2, y2 = map(int, b["xyxy"])
            color = (40, 220, 40) if b in keep else (80, 80, 220)
            cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
            cv2.putText(
                vis,
                f"{b['conf']:.2f}",
                (x1, max(20, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                color,
                2,
            )
        cv2.imwrite(str(prev_dir / key), vis)

        if keep:
            accepted[key] = {
                "source": "auto",
                "boxes_xyxy": [b["xyxy"] for b in keep],
                "confs": [b["conf"] for b in keep],
                "image": str(image_path),
                "size": [w, h],
            }
        else:
            rejected_reasons[key] = "no_high_conf_valid_box"

    (prop_dir / "proposals.json").write_text(
        json.dumps(proposals, indent=2) + "\n", encoding="utf-8"
    )
    (args.output / "accepted.json").write_text(
        json.dumps(accepted, indent=2) + "\n", encoding="utf-8"
    )
    (args.output / "needs_manual.json").write_text(
        json.dumps(rejected_reasons, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "images": len(images),
                "accepted": len(accepted),
                "needs_manual": len(rejected_reasons),
                "output": str(args.output),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
