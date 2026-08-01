#!/usr/bin/env python3
"""Manual 8-corner labeling on Action4 crops.

Click corners in order 0→7 (object-frame BB8 identity, same as synth GT).
If a corner is invisible/uncertain: press 'v' to mark NaN for current index and advance.

Right panel shows REAL previously-labeled photos (not the schematic).

Usage (needs display):
  source scripts/activate_hccepose.sh
  python scripts/05_test/make_real_bb8_id_reference.py
  python scripts/05_test/manual_label_corners.py \
    --crops data/05_test/real_corner_indep_spaced_crops \
    --list data/05_test/real_corner_spaced_todo_top30.txt \
    --output data/05_test/real_corner_spaced_labels.json \
    --cheat-sheet data/05_test/VIEW_BB8_real_id_panel.jpg

Keys:
  left-click = place next corner (0..7)
  u = undo last point
  r = reset all 8 on this crop
  v = mark current corner invisible (skip / NaN)
  n = save & next
  s = skip without saving
  [ ] = scroll real reference panel
  q = quit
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
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 0),
    (4, 5),
    (5, 6),
    (6, 7),
    (7, 4),
    (0, 4),
    (1, 5),
    (2, 6),
    (3, 7),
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


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--crops", type=Path, required=True)
    p.add_argument("--list", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--cheat-sheet",
        type=Path,
        default=Path("data/05_test/VIEW_BB8_real_id_panel.jpg"),
        help="Real-photo BB8 ID reference panel",
    )
    p.add_argument("--scale", type=float, default=2.5, help="crop display upscale")
    p.add_argument(
        "--cheat-width",
        type=int,
        default=440,
        help="width of reference panel in the composite window",
    )
    return p.parse_args()


def load_ref_image(path: Path, width: int) -> np.ndarray | None:
    if not path.exists():
        return None
    img = cv2.imread(str(path))
    if img is None:
        return None
    h, w = img.shape[:2]
    nh = int(round(h * (width / float(w))))
    return cv2.resize(img, (width, nh), interpolation=cv2.INTER_AREA)


def slice_ref_panel(
    full: np.ndarray | None, width: int, height: int, y0: int
) -> tuple[np.ndarray, int]:
    panel = np.full((height, width, 3), 24, dtype=np.uint8)
    if full is None:
        cv2.putText(
            panel,
            "real ref missing — run make_real_bb8_id_reference.py",
            (12, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 0, 255),
            1,
        )
        return panel, 0
    max_y0 = max(0, full.shape[0] - height)
    y0 = int(np.clip(y0, 0, max_y0))
    chunk = full[y0 : y0 + height]
    panel[: chunk.shape[0]] = chunk
    cv2.rectangle(panel, (0, height - 52), (width, height), (0, 0, 0), -1)
    cv2.putText(
        panel,
        "REAL labeled photos (scroll: [ ])",
        (8, height - 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (0, 220, 255),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        panel,
        "match colors/IDs — invisible: v",
        (8, height - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (200, 200, 200),
        1,
        cv2.LINE_AA,
    )
    return panel, y0


def main() -> int:
    args = parse_args()
    names = [
        ln.strip()
        for ln in args.list.read_text().splitlines()
        if ln.strip() and not ln.startswith("#")
    ]
    labels: dict = {}
    if args.output.exists():
        labels = json.loads(args.output.read_text())

    start = 0
    while start < len(names) and names[start] in labels:
        start += 1
    if start:
        print(f"resume: {start}/{len(names)} already labeled")

    ref_full = load_ref_image(args.cheat_sheet, args.cheat_width)
    if ref_full is None:
        print(
            "WARNING: real ref panel missing — generate with:\n"
            "  python scripts/05_test/make_real_bb8_id_reference.py"
        )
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
        if name in labels:
            raw = labels[name].get("corners_2d_crop", [])
            for i, p in enumerate(raw[:8]):
                if p is None or (
                    isinstance(p, list) and len(p) == 2 and any(np.isnan(p))
                ):
                    points[i] = [-1.0, -1.0]
                else:
                    points[i] = [float(p[0]), float(p[1])]
        cur = next((i for i in range(8) if points[i] is None), 8)

        crop_w = int(w * args.scale)
        crop_h = int(h * args.scale)

        win = "bb8-corners + REAL id refs"
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(win, crop_w + args.cheat_width, crop_h)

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
            vis = cv2.resize(
                image, (crop_w, crop_h), interpolation=cv2.INTER_NEAREST
            )
            for a, b in EDGES:
                if (
                    points[a] is not None
                    and points[b] is not None
                    and points[a][0] >= 0
                    and points[b][0] >= 0
                ):
                    pa = (
                        int(points[a][0] * args.scale),
                        int(points[a][1] * args.scale),
                    )
                    pb = (
                        int(points[b][0] * args.scale),
                        int(points[b][1] * args.scale),
                    )
                    cv2.line(vis, pa, pb, (0, 0, 255), 2, cv2.LINE_AA)
            for i, p in enumerate(points):
                if p is None or p[0] < 0:
                    continue
                pt = (int(p[0] * args.scale), int(p[1] * args.scale))
                cv2.circle(vis, pt, 8, COLORS[i], -1, cv2.LINE_AA)
                cv2.putText(
                    vis,
                    str(i),
                    (pt[0] + 10, pt[1] - 8),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.0,
                    COLORS[i],
                    2,
                    cv2.LINE_AA,
                )

            hint = ID_HINTS[cur] if cur < 8 else "DONE — press n to save"
            status = (
                f"[{idx+1}/{len(names)}] {name}  next={cur if cur < 8 else 'DONE'}  "
                f"{hint}"
            )
            keys = "click|u undo|v invisible|r reset|n save|s skip|[ ] scroll-ref|q quit"
            cv2.rectangle(vis, (0, 0), (vis.shape[1], 56), (0, 0, 0), -1)
            cv2.putText(
                vis, status, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1
            )
            cv2.putText(
                vis, keys, (10, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 220, 255), 1
            )
            for i in range(8):
                x0 = 10 + i * 70
                y0 = crop_h - 28
                state = "·"
                if points[i] is not None:
                    state = "v" if points[i][0] < 0 else "●"
                cv2.putText(
                    vis,
                    f"{i}{state}",
                    (x0, y0),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    COLORS[i],
                    2,
                )

            cheat, ref_y0 = slice_ref_panel(
                ref_full, args.cheat_width, crop_h, ref_y0
            )
            canvas = np.concatenate([vis, cheat], axis=1)
            cv2.imshow(win, canvas)
            key = cv2.waitKey(20) & 0xFF
            if key == ord("u"):
                if cur > 0:
                    cur -= 1
                    points[cur] = None
            elif key == ord("v") and cur < 8:
                points[cur] = [-1.0, -1.0]
                cur += 1
            elif key == ord("r"):
                points = [None] * 8
                cur = 0
            elif key == ord("["):
                ref_y0 = max(0, ref_y0 - 120)
            elif key == ord("]"):
                ref_y0 += 120
            elif key == ord("n"):
                if any(p is None for p in points):
                    print("need all 8 (click or v) before save")
                    continue
                corners = []
                visib = []
                for p in points:
                    if p[0] < 0:
                        corners.append([float("nan"), float("nan")])
                        visib.append(0)
                    else:
                        corners.append([float(p[0]), float(p[1])])
                        visib.append(1)
                labels[name] = {
                    "crop_image": str(path),
                    "size": [w, h],
                    "corners_2d_crop": corners,
                    "visib": visib,
                    "source": "manual_corners_spaced",
                }
                args.output.parent.mkdir(parents=True, exist_ok=True)
                args.output.write_text(json.dumps(labels, indent=2) + "\n")
                print("saved", name, "visib", sum(visib), f"({len(labels)} total)")
                idx += 1
                break
            elif key == ord("s"):
                idx += 1
                break
            elif key == ord("q"):
                args.output.parent.mkdir(parents=True, exist_ok=True)
                args.output.write_text(json.dumps(labels, indent=2) + "\n")
                cv2.destroyAllWindows()
                print("quit", len(labels), "labeled")
                return 0

    cv2.destroyAllWindows()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(labels, indent=2) + "\n")
    print("done", len(labels))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
