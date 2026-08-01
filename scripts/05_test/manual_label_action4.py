#!/usr/bin/env python3
"""Interactive manual bbox labeling for Action4 (B1c).

Usage (needs display):
  python scripts/05_test/manual_label_action4.py \
    --images data/05_test/head_left_label_pool \
    --list data/05_test/b1c_todo_frames.txt \
    --output data/05_test/b1c_manual_labels.json

Keys:
  mouse drag = draw box
  n = next image (save current)
  u = undo last box
  d = delete all boxes on this image (hard negative)
  s = skip without saving changes
  q = quit
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--images", type=Path, required=True)
    p.add_argument("--list", type=Path, required=True, help="txt of filenames to label")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--scale", type=float, default=0.35, help="display scale")
    return p.parse_args()


class LabelState:
    def __init__(self, image_bgr, scale):
        self.orig = image_bgr
        self.scale = scale
        self.boxes = []  # xyxy in original coords
        self.drawing = False
        self.p0 = None
        self.cur = None

    def disp(self):
        vis = cv2.resize(
            self.orig,
            (
                int(self.orig.shape[1] * self.scale),
                int(self.orig.shape[0] * self.scale),
            ),
        )
        for b in self.boxes:
            x1, y1, x2, y2 = [int(v * self.scale) for v in b]
            cv2.rectangle(vis, (x1, y1), (x2, y2), (40, 220, 40), 2)
        if self.drawing and self.p0 and self.cur:
            cv2.rectangle(vis, self.p0, self.cur, (0, 255, 255), 2)
        cv2.putText(
            vis,
            f"boxes={len(self.boxes)}  drag|u undo|d empty|n next|s skip|q quit",
            (10, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2,
        )
        return vis


def main():
    args = parse_args()
    names = [
        line.strip()
        for line in args.list.read_text().splitlines()
        if line.strip() and not line.startswith("#")
    ]
    labels = {}
    if args.output.exists():
        labels = json.loads(args.output.read_text())

    idx = 0
    while idx < len(names):
        name = names[idx]
        path = args.images / name
        if not path.exists():
            print("missing", path)
            idx += 1
            continue
        image = cv2.imread(str(path))
        st = LabelState(image, args.scale)
        if name in labels:
            st.boxes = [list(b) for b in labels[name].get("boxes_xyxy", [])]

        win = "b1c-manual"
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)

        def on_mouse(event, x, y, flags, param):
            if event == cv2.EVENT_LBUTTONDOWN:
                st.drawing = True
                st.p0 = (x, y)
                st.cur = (x, y)
            elif event == cv2.EVENT_MOUSEMOVE and st.drawing:
                st.cur = (x, y)
            elif event == cv2.EVENT_LBUTTONUP and st.drawing:
                st.drawing = False
                x1 = int(min(st.p0[0], x) / st.scale)
                y1 = int(min(st.p0[1], y) / st.scale)
                x2 = int(max(st.p0[0], x) / st.scale)
                y2 = int(max(st.p0[1], y) / st.scale)
                if x2 - x1 > 8 and y2 - y1 > 8:
                    st.boxes.append([x1, y1, x2, y2])
                st.p0 = st.cur = None

        cv2.setMouseCallback(win, on_mouse)
        while True:
            cv2.imshow(win, st.disp())
            key = cv2.waitKey(20) & 0xFF
            if key == ord("u") and st.boxes:
                st.boxes.pop()
            elif key == ord("d"):
                st.boxes = []
            elif key == ord("n"):
                h, w = image.shape[:2]
                labels[name] = {
                    "image": str(path),
                    "size": [w, h],
                    "boxes_xyxy": st.boxes,
                    "source": "manual",
                }
                args.output.write_text(json.dumps(labels, indent=2) + "\n")
                print("saved", name, "n=", len(st.boxes))
                idx += 1
                break
            elif key == ord("s"):
                idx += 1
                break
            elif key == ord("q"):
                args.output.write_text(json.dumps(labels, indent=2) + "\n")
                cv2.destroyAllWindows()
                print("quit", len(labels), "labeled")
                return 0

    cv2.destroyAllWindows()
    args.output.write_text(json.dumps(labels, indent=2) + "\n")
    print("done", len(labels))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
