#!/usr/bin/env python3
"""Action4 inference inside wristband-derived ROIs.

The HSV proposal is a fixed deployment prior based on the physical fluorescent
wristband. Real labels are not used by this script.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from torchvision.ops import nms
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "04_analysis"))
from analyze_wristband_rois import wrist_rois


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", required=True)
    parser.add_argument("--video", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--conf", type=float, default=0.01)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="0")
    args = parser.parse_args()

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    capture = cv2.VideoCapture(args.video)
    fps = capture.get(cv2.CAP_PROP_FPS)
    width, height = int(capture.get(3)), int(capture.get(4))
    writer = cv2.VideoWriter(str(output / "annotated.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    model = YOLO(args.weights)
    frames, samples = [], []

    index = 0
    while True:
        ok, image = capture.read()
        if not ok:
            break
        rois, _ = wrist_rois(image)
        boxes, scores = [], []
        for x1, y1, x2, y2 in rois:
            result = model.predict(
                image[y1:y2, x1:x2], imgsz=args.imgsz, conf=args.conf,
                iou=0.5, max_det=6, device=args.device, verbose=False,
            )[0]
            if result.boxes is None:
                continue
            for box, score in zip(result.boxes.xyxy.cpu().numpy(), result.boxes.conf.cpu().numpy()):
                boxes.append([float(box[0] + x1), float(box[1] + y1), float(box[2] + x1), float(box[3] + y1)])
                scores.append(float(score))
        keep = nms(torch.tensor(boxes), torch.tensor(scores), 0.45).tolist() if boxes else []
        chosen = [{"xyxy": boxes[i], "confidence": scores[i]} for i in keep[:4]]
        chosen.sort(key=lambda item: item["xyxy"][0])
        frames.append({"frame": index, "count": len(chosen), "boxes": chosen, "wrist_rois": rois})

        canvas = image.copy()
        for x1, y1, x2, y2 in rois:
            cv2.rectangle(canvas, (x1, y1), (x2, y2), (255, 160, 0), 1)
        for detection in chosen:
            x1, y1, x2, y2 = map(round, detection["xyxy"])
            cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(canvas, f"action4 {detection['confidence']:.2f}", (x1, max(20, y1 - 5)), 0, 0.55, (0, 255, 0), 2)
        writer.write(canvas)
        if index % 60 == 0:
            samples.append(cv2.resize(canvas, (640, 488)))
        index += 1

    capture.release()
    writer.release()
    counts = np.array([frame["count"] for frame in frames])
    confidences = [box["confidence"] for frame in frames for box in frame["boxes"]]
    summary = {
        "frames": len(frames), "fps": fps, "threshold": args.conf,
        "roi_strategy": "fixed broad HSV green wristband proposal",
        "frames_with_two_rois_fraction": float(np.mean([len(frame["wrist_rois"]) == 2 for frame in frames])),
        "frames_ge_1_fraction": float(np.mean(counts >= 1)),
        "frames_eq_2_fraction": float(np.mean(counts == 2)),
        "mean_detections_per_frame": float(np.mean(counts)),
        "mean_detection_confidence": float(np.mean(confidences)) if confidences else 0.0,
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (output / "frame_predictions.json").write_text(json.dumps(frames, indent=2) + "\n")
    if samples:
        cv2.imwrite(str(output / "sample_contact_sheet.jpg"), np.hstack(samples))
    print("WRIST_ROI_SUMMARY=" + json.dumps(summary))


if __name__ == "__main__":
    main()
