#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2-x1) * max(0, y2-y1)
    union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
    return inter / max(union, 1e-9)


def longest_run(values, predicate):
    best = current = 0
    for value in values:
        current = current + 1 if predicate(value) else 0
        best = max(best, current)
    return best


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--predictions', required=True)
    p.add_argument('--fps', type=float, required=True)
    p.add_argument('--output', required=True)
    a = p.parse_args()
    frames = json.loads(Path(a.predictions).read_text())
    counts = [f['count'] for f in frames]
    confidences = [b['confidence'] for f in frames for b in f['boxes']]
    continuity = []
    for previous, current in zip(frames, frames[1:]):
        pboxes = {b.get('wrist_roi_index'): b for b in previous['boxes']}
        cboxes = {b.get('wrist_roi_index'): b for b in current['boxes']}
        continuity.extend(iou(pboxes[k]['xyxy'], cboxes[k]['xyxy']) for k in pboxes.keys() & cboxes.keys())
    report = {
        'frames': len(frames), 'fps': a.fps, 'duration_seconds': len(frames)/a.fps,
        'frames_ge_1_fraction': sum(x >= 1 for x in counts)/len(counts),
        'frames_eq_2_fraction': sum(x == 2 for x in counts)/len(counts),
        'frames_0': sum(x == 0 for x in counts), 'frames_1': sum(x == 1 for x in counts),
        'frames_2': sum(x == 2 for x in counts), 'mean_detections': statistics.mean(counts),
        'mean_confidence': statistics.mean(confidences) if confidences else 0,
        'mean_consecutive_iou': statistics.mean(continuity) if continuity else 0,
        'consecutive_iou_ge_0.3_fraction': sum(x >= .3 for x in continuity)/max(len(continuity), 1),
        'longest_zero_detection_run_frames': longest_run(counts, lambda x: x == 0),
        'longest_not_two_run_frames': longest_run(counts, lambda x: x != 2),
        'metric_note': 'Coverage/stability proxies only; full video has no exhaustive ground-truth boxes.',
    }
    Path(a.output).write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
