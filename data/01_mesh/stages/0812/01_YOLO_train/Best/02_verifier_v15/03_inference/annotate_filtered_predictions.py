#!/usr/bin/env python3
"""Annotate a video with final filtered predictions and wrist ROIs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True)
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    predictions = json.loads(Path(args.predictions).read_text(encoding="utf-8"))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    capture = cv2.VideoCapture(args.video)
    fps = capture.get(cv2.CAP_PROP_FPS)
    width, height = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    index = 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        item = predictions[index]
        for roi in item.get("wrist_rois", []):
            x1, y1, x2, y2 = [round(value) for value in roi]
            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 210, 0), 2)
        for box in item.get("boxes", []):
            x1, y1, x2, y2 = [round(value) for value in box["xyxy"]]
            cv2.rectangle(frame, (x1, y1), (x2, y2), (40, 220, 40), 4)
            cv2.putText(frame, f"Action4 {box['confidence']:.2f}", (x1, max(28, y1-8)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (40,220,40), 2, cv2.LINE_AA)
        writer.write(frame)
        index += 1
    capture.release()
    writer.release()
    if index != len(predictions):
        raise RuntimeError(f"Frame count mismatch: video={index}, predictions={len(predictions)}")
    print({"frames": index, "output": str(output)})


if __name__ == "__main__":
    main()
