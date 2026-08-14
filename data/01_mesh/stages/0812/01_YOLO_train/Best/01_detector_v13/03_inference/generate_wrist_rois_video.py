#!/usr/bin/env python3
"""Generate fixed HSV wrist proposals for every video frame."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def wrist_rois(image: np.ndarray) -> list[list[int]]:
    height, width = image.shape[:2]
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (35, 70, 45), (95, 255, 255))
    mask[: int(height * .35)] = 0
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    merged = cv2.dilate(mask, np.ones((25, 25), np.uint8), iterations=1)
    count, _, stats, centers = cv2.connectedComponentsWithStats(merged)
    candidates = []
    for index in range(1, count):
        x, y, w, h, area = stats[index]
        if area < 350 or w < 24 or h < 15:
            continue
        cx, cy = centers[index]
        candidates.append((float(area), float(cx), float(cy)))
    candidates.sort(reverse=True)
    selected = []
    for candidate in candidates:
        if all(abs(candidate[1] - prior[1]) > width * .12 for prior in selected):
            selected.append(candidate)
        if len(selected) == 2:
            break
    side = int(round(min(width, height) * .52))
    rois = []
    for _, cx, cy in selected:
        x1 = int(np.clip(round(cx - side / 2), 0, width - side))
        y1 = int(np.clip(round(cy - side / 2), int(height * .30), height - side))
        rois.append([x1, y1, x1 + side, y1 + side])
    rois.sort()
    return rois


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--video', required=True)
    p.add_argument('--output', required=True)
    a = p.parse_args()
    capture = cv2.VideoCapture(a.video)
    frames = []
    index = 0
    while True:
        ok, image = capture.read()
        if not ok:
            break
        frames.append({'frame': index, 'count': 0, 'boxes': [], 'wrist_rois': wrist_rois(image)})
        index += 1
    capture.release()
    output = Path(a.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(frames, indent=2) + '\n')
    histogram = {str(n): sum(len(frame['wrist_rois']) == n for frame in frames) for n in range(3)}
    print(json.dumps({'frames': len(frames), 'roi_count_histogram': histogram}))


if __name__ == '__main__':
    main()
