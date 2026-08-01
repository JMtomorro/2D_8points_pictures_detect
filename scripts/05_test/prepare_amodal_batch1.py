#!/usr/bin/env python3
"""Prepare first amodal labeling batch: extract crops from video via H1 telemetry.

Also writes a todo list for label_amodal_crops.py.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--todo",
        type=Path,
        default=Path("data/05_test/labels/amodal_todo_s9_1_v0.json"),
    )
    p.add_argument(
        "--telemetry",
        type=Path,
        default=Path(
            "data/05_test/stages/STAGE-B9_1_temporal_trial/"
            "S9_0_family_hyst/H1_hyst/FINAL_H1_hyst.jsonl"
        ),
    )
    p.add_argument(
        "--video",
        type=Path,
        default=Path("data/00_raw/test_video/head_left_rgb_raw.mp4"),
    )
    p.add_argument(
        "--output",
        type=Path,
        default=Path("data/05_test/labels/amodal_batch1_crops"),
    )
    p.add_argument("--pad", type=float, default=1.20)
    return p.parse_args()


def crop_xyxy(frame, xyxy, pad):
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in xyxy]
    bw, bh = max(x2 - x1, 1.0), max(y2 - y1, 1.0)
    cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    side = max(bw, bh) * pad
    xa = int(round(cx - 0.5 * side))
    ya = int(round(cy - 0.5 * side))
    xb = int(round(cx + 0.5 * side))
    yb = int(round(cy + 0.5 * side))
    xa, ya = max(0, xa), max(0, ya)
    xb, yb = min(w, xb), min(h, yb)
    if xb - xa < 16 or yb - ya < 16:
        return None, None
    crop = frame[ya:yb, xa:xb]
    crop = cv2.resize(crop, (256, 256), interpolation=cv2.INTER_LINEAR)
    return crop, [xa, ya, xb, yb]


def main():
    args = parse_args()
    todo = json.loads(args.todo.read_text())
    # index telemetry by (frame, track)
    tel = {}
    if args.telemetry.exists():
        for line in args.telemetry.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if not r.get("draw"):
                continue
            key = (int(r["frame_idx"]), int(r.get("track_id") or 0))
            tel[key] = r
            # also keep best-by-conf per frame
            fk = (int(r["frame_idx"]), -1)
            prev = tel.get(fk)
            if prev is None or float(r.get("det_conf") or 0) > float(prev.get("det_conf") or 0):
                tel[fk] = r

    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        raise SystemExit(f"cannot open {args.video}")

    list_names = []
    meta = []
    for item in todo:
        seq = item["sequence_id"]
        track = int(item.get("track_id", 0))
        for fi in item.get("frames", []):
            fi = int(fi)
            cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
            ok, fr = cap.read()
            if not ok:
                continue
            row = tel.get((fi, track)) or tel.get((fi, -1))
            if row is None or row.get("xyxy") is None:
                # fallback center crop
                h, w = fr.shape[:2]
                side = int(min(h, w) * 0.35)
                cx, cy = w // 2, h // 2
                xyxy = [cx - side // 2, cy - side // 2, cx + side // 2, cy + side // 2]
            else:
                xyxy = row["xyxy"]
            crop, box = crop_xyxy(fr, xyxy, args.pad)
            if crop is None:
                continue
            name = f"{seq}_f{fi:06d}_t{track}.jpg"
            cv2.imwrite(str(out / name), crop)
            list_names.append(name)
            meta.append(
                {
                    "crop": name,
                    "sequence_id": seq,
                    "frame_idx": fi,
                    "track_id": track,
                    "xyxy_frame": box,
                    "object_state_hint": item.get("object_state_hint"),
                    "schema_id": "action4_bb8_v1",
                    "bbox_definition": "action4_body_v1",
                }
            )

    cap.release()
    list_path = out / "todo_batch1.txt"
    list_path.write_text("\n".join(list_names) + "\n")
    (out / "meta_batch1.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"wrote {len(list_names)} crops -> {out}")
    print(f"list: {list_path}")


if __name__ == "__main__":
    main()
