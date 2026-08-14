#!/usr/bin/env python3
"""Select V13 candidates with fixed geometry, continuity, and V14 overlap vote.

The output boxes always come from V13. V14 cannot suppress/delete a V13
candidate; it contributes only a bounded overlap bonus when candidates compete.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def center(box):
    return (box[0] + box[2]) / 2, (box[1] + box[3]) / 2


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
    return inter / max(union, 1e-9)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--v13-predictions", required=True)
    parser.add_argument("--v14-predictions", required=True)
    parser.add_argument("--roi-predictions", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--consensus-weight", type=float, default=0.12)
    args = parser.parse_args()
    v13 = json.loads(Path(args.v13_predictions).read_text(encoding="utf-8"))
    v14 = json.loads(Path(args.v14_predictions).read_text(encoding="utf-8"))
    rois = json.loads(Path(args.roi_predictions).read_text(encoding="utf-8"))
    if not (len(v13) == len(v14) == len(rois)):
        raise ValueError("Prediction streams have different frame counts")
    previous = [None, None]
    output = []
    for primary, reviewer, roi_frame in zip(v13, v14, rois):
        selected, used, current = [], set(), [None, None]
        for roi_index, roi in enumerate(roi_frame["wrist_rois"][:2]):
            x1, y1, x2, y2 = roi
            side, roi_cy = max(x2-x1, y2-y1), (y1+y2)/2
            candidates = []
            for det_index, det in enumerate(primary["boxes"]):
                if det_index in used:
                    continue
                cx, cy = center(det["xyxy"])
                if not (x1 <= cx <= x2 and y1 <= cy <= y2):
                    continue
                vertical = abs(cy-roi_cy)/max(side, 1)
                geometry = math.exp(-2.5*vertical)
                continuity = iou(previous[roi_index]["xyxy"], det["xyxy"]) if previous[roi_index] else 0.0
                agreement = max((iou(det["xyxy"], vote["xyxy"]) for vote in reviewer["boxes"]), default=0.0)
                score = det["confidence"]*geometry + 0.18*continuity + args.consensus_weight*agreement
                candidates.append((score, det_index, det, vertical, continuity, agreement))
            if candidates:
                score, det_index, det, vertical, continuity, agreement = max(candidates)
                used.add(det_index)
                item = dict(det)
                item.update({"wrist_roi_index": roi_index, "selection_score": score,
                             "vertical_offset_norm": vertical, "prior_iou": continuity,
                             "v14_overlap_vote": agreement})
                current[roi_index] = item
                selected.append(item)
        previous = current
        selected.sort(key=lambda item: item["xyxy"][0])
        output.append({"frame": primary["frame"], "count": len(selected), "boxes": selected,
                       "wrist_rois": roi_frame["wrist_rois"]})
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"frames": len(output), "detections": sum(item["count"] for item in output),
                      "consensus_weight": args.consensus_weight}))


if __name__ == "__main__":
    main()
