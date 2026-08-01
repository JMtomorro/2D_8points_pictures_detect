#!/usr/bin/env python3
"""Amodal 8-corner labeling (schema SIGNED).

Always place all 8 coordinates (guess if occluded). Then set visibility /
supervision. Unlike manual_label_corners, 'v' does NOT write NaN.

Keys:
  left-click = place next corner 0..7 (amodal position)
  u = undo
  r = reset
  v = toggle visibility of last placed / current-1 corner
  i = toggle supervision_mask of last placed corner (ignore if unsure)
  1/2/3 = object_state CLEAR / PARTIAL / ABSENT
  n = save & next (requires 8 points)
  s = skip
  [ ] = scroll cheat sheet
  q = quit

Usage:
  source scripts/activate_hccepose.sh
  python scripts/05_test/label_amodal_crops.py \
    --crops data/05_test/labels/amodal_batch1_crops \
    --list  data/05_test/labels/amodal_batch1_crops/todo_batch1.txt \
    --meta  data/05_test/labels/amodal_batch1_crops/meta_batch1.json \
    --output data/05_test/labels/amodal_sequences_v1.json \
    --cheat-sheet data/05_test/result/picture/VIEW_BB8_real_id_panel.jpg
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

COLORS = [
    (0, 255, 255),
    (0, 200, 255),
    (0, 140, 255),
    (0, 80, 255),
    (80, 255, 80),
    (40, 220, 40),
    (255, 180, 0),
    (255, 80, 80),
]
EDGES = [
    (0, 1), (1, 2), (2, 3), (3, 0),
    (4, 5), (5, 6), (6, 7), (7, 4),
    (0, 4), (1, 5), (2, 6), (3, 7),
]
ID_HINTS = [
    "0 bottom (-X,-Y)",
    "1 bottom (-X,+Y)",
    "2 bottom (+X,+Y)",
    "3 bottom (+X,-Y)",
    "4 top    (-X,-Y)",
    "5 top    (-X,+Y)",
    "6 top    (+X,+Y)",
    "7 top    (+X,-Y)",
]
STATES = ["PRESENT_CLEAR", "PRESENT_PARTIAL", "ABSENT"]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--crops", type=Path, required=True)
    p.add_argument("--list", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--meta", type=Path, default=None)
    p.add_argument(
        "--cheat-sheet",
        type=Path,
        default=Path("data/05_test/result/picture/VIEW_BB8_real_id_panel.jpg"),
    )
    p.add_argument("--scale", type=float, default=2.5)
    p.add_argument("--cheat-width", type=int, default=440)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    names = [
        ln.strip()
        for ln in args.list.read_text().splitlines()
        if ln.strip() and not ln.startswith("#")
    ]
    meta_by = {}
    if args.meta and args.meta.exists():
        for m in json.loads(args.meta.read_text()):
            meta_by[m["crop"]] = m

    labels: dict = {}
    if args.output.exists():
        labels = json.loads(args.output.read_text())

    start = 0
    while start < len(names) and names[start] in labels:
        start += 1
    if start:
        print(f"resume: {start}/{len(names)}")

    cheat = None
    if args.cheat_sheet.exists():
        cheat = cv2.imread(str(args.cheat_sheet))
        if cheat is not None:
            h, w = cheat.shape[:2]
            nh = int(round(h * (args.cheat_width / float(w))))
            cheat = cv2.resize(cheat, (args.cheat_width, nh))
    ref_y0 = 0

    idx = start
    while idx < len(names):
        name = names[idx]
        path = args.crops / name
        if not path.exists():
            print("missing", path)
            idx += 1
            continue
        image = cv2.imread(str(path))
        h, w = image.shape[:2]
        points: list = [None] * 8
        visib = [1] * 8
        superv = [1] * 8
        state = (meta_by.get(name) or {}).get("object_state_hint") or "PRESENT_PARTIAL"
        if name in labels:
            old = labels[name]
            for i, p in enumerate((old.get("corners_2d_amodal") or [])[:8]):
                points[i] = [float(p[0]), float(p[1])]
            visib = list(old.get("visibility") or visib)
            superv = list(old.get("supervision_mask") or superv)
            state = old.get("object_state", state)
        cur = next((i for i in range(8) if points[i] is None), 8)
        crop_w, crop_h = int(w * args.scale), int(h * args.scale)
        win = "amodal-bb8"
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)

        def on_mouse(event, x, y, flags, param):
            nonlocal cur
            if event != cv2.EVENT_LBUTTONDOWN or cur >= 8:
                return
            if x >= crop_w:
                return
            points[cur] = [x / args.scale, y / args.scale]
            cur += 1

        cv2.setMouseCallback(win, on_mouse)

        while True:
            vis = cv2.resize(image, (crop_w, crop_h), interpolation=cv2.INTER_NEAREST)
            for a, b in EDGES:
                if points[a] is not None and points[b] is not None:
                    pa = (int(points[a][0] * args.scale), int(points[a][1] * args.scale))
                    pb = (int(points[b][0] * args.scale), int(points[b][1] * args.scale))
                    cv2.line(vis, pa, pb, (0, 0, 255), 2, cv2.LINE_AA)
            for i, p in enumerate(points):
                if p is None:
                    continue
                pt = (int(p[0] * args.scale), int(p[1] * args.scale))
                cv2.circle(vis, pt, 8, COLORS[i], -1, cv2.LINE_AA)
                tag = str(i)
                if not visib[i]:
                    tag += "h"  # hidden
                if not superv[i]:
                    tag += "i"  # ignore
                cv2.putText(
                    vis, tag, (pt[0] + 8, pt[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.8, COLORS[i], 2
                )
            hint = ID_HINTS[cur] if cur < 8 else "DONE — n save"
            cv2.rectangle(vis, (0, 0), (vis.shape[1], 70), (0, 0, 0), -1)
            cv2.putText(
                vis,
                f"[{idx+1}/{len(names)}] {name} next={cur if cur < 8 else 'DONE'} {hint}",
                (8, 22),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1,
            )
            cv2.putText(
                vis,
                f"state={state}  click|u|r|v=vis|i=ignore|1/2/3 state|n|s|q",
                (8, 48),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (180, 220, 255),
                1,
            )
            panel = np.full((crop_h, args.cheat_width, 3), 24, dtype=np.uint8)
            if cheat is not None:
                max_y0 = max(0, cheat.shape[0] - crop_h)
                ref_y0 = int(np.clip(ref_y0, 0, max_y0))
                chunk = cheat[ref_y0 : ref_y0 + crop_h]
                panel[: chunk.shape[0]] = chunk
            canvas = np.concatenate([vis, panel], axis=1)
            cv2.imshow(win, canvas)
            key = cv2.waitKey(20) & 0xFF
            if key == ord("u") and cur > 0:
                cur -= 1
                points[cur] = None
            elif key == ord("r"):
                points = [None] * 8
                visib = [1] * 8
                superv = [1] * 8
                cur = 0
            elif key == ord("v"):
                j = cur - 1 if cur > 0 else 0
                if points[j] is not None:
                    visib[j] = 0 if visib[j] else 1
            elif key == ord("i"):
                j = cur - 1 if cur > 0 else 0
                if points[j] is not None:
                    superv[j] = 0 if superv[j] else 1
            elif key == ord("1"):
                state = "PRESENT_CLEAR"
            elif key == ord("2"):
                state = "PRESENT_PARTIAL"
            elif key == ord("3"):
                state = "ABSENT"
            elif key == ord("["):
                ref_y0 = max(0, ref_y0 - 120)
            elif key == ord("]"):
                ref_y0 += 120
            elif key == ord("n"):
                if any(p is None for p in points):
                    print("need all 8 amodal points")
                    continue
                m = meta_by.get(name) or {}
                labels[name] = {
                    "schema_id": "action4_bb8_v1",
                    "bbox_definition": "action4_body_v1",
                    "crop_image": str(path),
                    "size": [w, h],
                    "corners_2d_amodal": [[float(p[0]), float(p[1])] for p in points],
                    "visibility": [int(v) for v in visib],
                    "supervision_mask": [int(s) for s in superv],
                    "object_state": state,
                    "sequence_id": m.get("sequence_id"),
                    "frame_idx": m.get("frame_idx"),
                    "track_id": m.get("track_id", 0),
                    "xyxy_frame": m.get("xyxy_frame"),
                    "source": "manual_amodal_batch1",
                }
                args.output.parent.mkdir(parents=True, exist_ok=True)
                args.output.write_text(json.dumps(labels, indent=2) + "\n")
                print(
                    "saved",
                    name,
                    "vis",
                    sum(visib),
                    "sup",
                    sum(superv),
                    state,
                    f"({len(labels)} total)",
                )
                idx += 1
                break
            elif key == ord("s"):
                idx += 1
                break
            elif key == ord("q"):
                args.output.parent.mkdir(parents=True, exist_ok=True)
                args.output.write_text(json.dumps(labels, indent=2) + "\n")
                cv2.destroyAllWindows()
                print("quit", len(labels))
                return 0

    cv2.destroyAllWindows()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(labels, indent=2) + "\n")
    print("done", len(labels))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
