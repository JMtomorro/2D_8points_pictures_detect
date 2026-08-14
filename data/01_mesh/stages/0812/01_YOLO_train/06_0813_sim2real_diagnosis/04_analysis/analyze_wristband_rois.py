#!/usr/bin/env python3
"""Visualize broad, fixed HSV wristband proposals on frozen evaluation frames.

This is an inference-time structural prior. It does not consume real labels and
does not alter training data or model weights.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def wrist_rois(image: np.ndarray) -> tuple[list[list[int]], np.ndarray]:
    height, width = image.shape[:2]
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    # Fixed broad green range for the fluorescent edge specified by the device.
    mask = cv2.inRange(hsv, (35, 70, 45), (95, 255, 255))
    mask[: int(height * 0.35)] = 0
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    merged = cv2.dilate(mask, np.ones((25, 25), np.uint8), iterations=1)
    count, _, stats, centers = cv2.connectedComponentsWithStats(merged)
    candidates = []
    for index in range(1, count):
        x, y, w, h, area = stats[index]
        if area < 350 or w < 24 or h < 15:
            continue
        cx, cy = centers[index]
        candidates.append((float(area), float(cx), float(cy), [int(x), int(y), int(x + w), int(y + h)]))
    # At most two physical wrists; prefer substantial components separated in x.
    candidates.sort(reverse=True)
    selected = []
    for candidate in candidates:
        if all(abs(candidate[1] - prior[1]) > width * 0.12 for prior in selected):
            selected.append(candidate)
        if len(selected) == 2:
            break
    rois = []
    side = int(round(min(width, height) * 0.52))
    for _, cx, cy, _ in selected:
        x1 = int(np.clip(round(cx - side / 2), 0, width - side))
        y1 = int(np.clip(round(cy - side / 2), int(height * 0.30), height - side))
        rois.append([x1, y1, x1 + side, y1 + side])
    rois.sort()
    return rois, mask


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--frames", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    frames_dir = Path(args.frames)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    report = {}
    panels = []
    for path in sorted(frames_dir.glob("*.png")):
        image = cv2.imread(str(path))
        rois, mask = wrist_rois(image)
        canvas = image.copy()
        for index, (x1, y1, x2, y2) in enumerate(rois):
            cv2.rectangle(canvas, (x1, y1), (x2, y2), (255, 180, 0), 3)
            cv2.putText(canvas, f"wrist ROI {index}", (x1, max(24, y1 - 8)), 0, 0.7, (255, 180, 0), 2)
        report[path.stem] = rois
        panel = np.hstack((cv2.resize(canvas, (640, 488)), cv2.cvtColor(cv2.resize(mask, (640, 488)), cv2.COLOR_GRAY2BGR)))
        panels.append(panel)
    (output / "wrist_rois.json").write_text(json.dumps(report, indent=2) + "\n")
    if panels:
        cv2.imwrite(str(output / "wrist_roi_debug.jpg"), np.vstack(panels))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
