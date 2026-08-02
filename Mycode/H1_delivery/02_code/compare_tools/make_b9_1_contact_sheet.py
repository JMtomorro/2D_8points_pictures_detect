#!/usr/bin/env python3
"""Fixed-timestamp contact sheet: raw | soft-v1 | candidate."""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


TIMES = {
    "open": [0.5, 1.5, 2.5, 4.0],
    "button_A": [38, 40, 42, 44, 46],
    "button_B": [50, 52, 54, 55],
    "end": [85, 87, 90, 92, 94],
    "clear_control": [10, 12, 15, 18],
}
START_SEC = {
    "open": 0.0,
    "button_A": 38.0,
    "button_B": 50.0,
    "end": 85.0,
    "clear_control": 10.0,
}


def grab(path: Path, local_t: float, fps: float = 14.985):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return None
    frame_i = int(round(local_t * fps))
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(frame_i, 0))
    ok, fr = cap.read()
    cap.release()
    return fr if ok else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", type=Path, required=True)
    ap.add_argument("--v1-dir", type=Path, required=True)
    ap.add_argument("--cand-dir", type=Path, required=True)
    ap.add_argument("--cand-name", type=str, default="cand")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--out-fps", type=float, default=14.985)
    args = ap.parse_args()

    rows = []
    for bucket, times in TIMES.items():
        for t in times:
            cells = []
            local_t = max(0.0, float(t) - START_SEC[bucket])
            for d, tag in [
                (args.raw_dir, "raw"),
                (args.v1_dir, "v1"),
                (args.cand_dir, args.cand_name),
            ]:
                vp = d / f"VIEW_{bucket}.mp4"
                fr = grab(vp, local_t, args.out_fps)
                if fr is None:
                    fr = np.zeros((360, 480, 3), dtype=np.uint8)
                else:
                    h = 360
                    w = int(fr.shape[1] * h / fr.shape[0])
                    fr = cv2.resize(fr, (w, h))
                cv2.putText(
                    fr,
                    f"{tag} {bucket}@{t}s",
                    (12, 28),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 255),
                    2,
                    cv2.LINE_AA,
                )
                cells.append(fr)
            mh = min(c.shape[0] for c in cells)
            cells = [c[:mh] for c in cells]
            # force equal cell width
            cell_w = 480
            norm = []
            for c in cells:
                if c.shape[1] != cell_w:
                    c = cv2.resize(c, (cell_w, mh))
                norm.append(c)
            rows.append(np.concatenate(norm, axis=1))
    # all rows now width = 3*480
    sheet = np.concatenate(rows, axis=0)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.output), sheet)
    print("wrote", args.output, sheet.shape)


if __name__ == "__main__":
    main()
