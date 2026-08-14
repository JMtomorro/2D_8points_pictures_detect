#!/usr/bin/env python3
"""Select one candidate per wrist using fixed wrist geometry and temporal continuity.

The rule is label-free: candidates close to the wrist ROI's vertical centre are
preferred, then continuity with the prior selected box breaks ambiguities.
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


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--predictions', required=True)
    p.add_argument('--roi-predictions', required=True)
    p.add_argument('--output', required=True)
    a = p.parse_args()
    predictions = json.loads(Path(a.predictions).read_text())
    roi_frames = json.loads(Path(a.roi_predictions).read_text())
    if len(predictions) != len(roi_frames):
        raise ValueError('prediction streams have different frame counts')

    previous = [None, None]
    output = []
    for pred_frame, roi_frame in zip(predictions, roi_frames):
        rois = roi_frame['wrist_rois']
        selected = []
        used = set()
        current = [None, None]
        for roi_index, roi in enumerate(rois[:2]):
            x1, y1, x2, y2 = roi
            side = max(x2 - x1, y2 - y1)
            roi_cy = (y1 + y2) / 2
            candidates = []
            for det_index, det in enumerate(pred_frame['boxes']):
                if det_index in used:
                    continue
                cx, cy = center(det['xyxy'])
                if not (x1 <= cx <= x2 and y1 <= cy <= y2):
                    continue
                vertical = abs(cy - roi_cy) / max(side, 1)
                geometry = math.exp(-2.5 * vertical)
                continuity = iou(previous[roi_index]['xyxy'], det['xyxy']) if previous[roi_index] else 0.0
                # Confidence remains primary, while fixed geometry prevents a
                # high-score collar far above the wrist from taking the slot.
                score = det['confidence'] * geometry + 0.18 * continuity
                candidates.append((score, det_index, det, vertical, continuity))
            if candidates:
                score, det_index, det, vertical, continuity = max(candidates)
                used.add(det_index)
                item = dict(det)
                item.update({'wrist_roi_index': roi_index, 'selection_score': score,
                             'vertical_offset_norm': vertical, 'prior_iou': continuity})
                current[roi_index] = item
                selected.append(item)
        previous = current
        selected.sort(key=lambda item: item['xyxy'][0])
        output.append({'frame': pred_frame['frame'], 'count': len(selected), 'boxes': selected, 'wrist_rois': rois})

    path = Path(a.output); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(output, indent=2) + '\n')
    print(json.dumps({'frames': len(output), 'detections': sum(x['count'] for x in output)}))


if __name__ == '__main__':
    main()
