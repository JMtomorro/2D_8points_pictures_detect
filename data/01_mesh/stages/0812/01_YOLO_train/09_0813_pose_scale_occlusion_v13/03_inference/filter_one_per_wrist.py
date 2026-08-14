#!/usr/bin/env python3
"""Keep at most one detector candidate per fixed wrist ROI."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def center(box):
    return (box[0] + box[2]) / 2, (box[1] + box[3]) / 2


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--roi-predictions", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    predictions = json.loads(Path(args.predictions).read_text())
    roi_frames = json.loads(Path(args.roi_predictions).read_text())
    if len(predictions) != len(roi_frames):
        raise ValueError("prediction streams have different frame counts")
    output_frames = []
    for pred_frame, roi_frame in zip(predictions, roi_frames):
        rois = roi_frame["wrist_rois"]
        selected = []
        used = set()
        for roi_index, (x1, y1, x2, y2) in enumerate(rois):
            candidates = []
            for det_index, detection in enumerate(pred_frame["boxes"]):
                if det_index in used:
                    continue
                cx, cy = center(detection["xyxy"])
                if x1 <= cx <= x2 and y1 <= cy <= y2:
                    candidates.append((detection["confidence"], det_index, detection))
            if candidates:
                _, det_index, detection = max(candidates)
                used.add(det_index)
                item = dict(detection)
                item["wrist_roi_index"] = roi_index
                selected.append(item)
        selected.sort(key=lambda item: item["xyxy"][0])
        output_frames.append({
            "frame": pred_frame["frame"],
            "count": len(selected),
            "boxes": selected,
            "wrist_rois": rois,
        })
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(output_frames, indent=2) + "\n")
    print(json.dumps({"frames": len(output_frames), "detections": sum(f["count"] for f in output_frames)}))


if __name__ == "__main__":
    main()
