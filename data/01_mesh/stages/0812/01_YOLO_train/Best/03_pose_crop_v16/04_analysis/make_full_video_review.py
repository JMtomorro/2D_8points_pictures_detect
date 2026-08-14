#!/usr/bin/env python3
"""Create time-uniform and failure-focused review sheets for a video prediction JSON."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True)
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--samples", type=int, default=24)
    parser.add_argument("--columns", type=int, default=4)
    return parser.parse_args()


def contiguous_ranges(indices: list[int]) -> list[tuple[int, int]]:
    if not indices:
        return []
    ranges: list[tuple[int, int]] = []
    start = previous = indices[0]
    for index in indices[1:]:
        if index != previous + 1:
            ranges.append((start, previous))
            start = index
        previous = index
    ranges.append((start, previous))
    return ranges


def evenly_spaced(values: list[int], count: int) -> list[int]:
    if count <= 0 or not values:
        return []
    if len(values) <= count:
        return values
    positions = np.linspace(0, len(values) - 1, count).round().astype(int)
    return [values[position] for position in positions]


def render_frame(frame: np.ndarray, prediction: dict, fps: float, tile_w: int, tile_h: int) -> np.ndarray:
    output = frame.copy()
    for roi in prediction.get("wrist_rois", []):
        x1, y1, x2, y2 = (int(round(value)) for value in roi)
        cv2.rectangle(output, (x1, y1), (x2, y2), (255, 210, 0), 2)
    for box in prediction.get("boxes", []):
        x1, y1, x2, y2 = (int(round(value)) for value in box["xyxy"])
        confidence = float(box.get("confidence", 0.0))
        cv2.rectangle(output, (x1, y1), (x2, y2), (40, 220, 40), 4)
        cv2.putText(
            output,
            f"Action4 {confidence:.2f}",
            (x1, max(28, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (40, 220, 40),
            2,
            cv2.LINE_AA,
        )
    index = int(prediction["frame"])
    label = f"t={index / fps:05.1f}s  frame={index}  final={prediction['count']}"
    cv2.rectangle(output, (0, 0), (output.shape[1], 46), (0, 0, 0), -1)
    cv2.putText(output, label, (14, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.82, (255, 255, 255), 2, cv2.LINE_AA)
    return cv2.resize(output, (tile_w, tile_h), interpolation=cv2.INTER_AREA)


def make_sheet(
    capture: cv2.VideoCapture,
    predictions: list[dict],
    indices: list[int],
    fps: float,
    columns: int,
    title: str,
) -> np.ndarray:
    tile_w, tile_h = 480, 366
    rows = math.ceil(len(indices) / columns)
    header_h = 68
    sheet = np.full((header_h + rows * tile_h, columns * tile_w, 3), 24, dtype=np.uint8)
    cv2.putText(sheet, title, (18, 43), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (245, 245, 245), 2, cv2.LINE_AA)
    for position, index in enumerate(indices):
        capture.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, frame = capture.read()
        if not ok:
            raise RuntimeError(f"Could not read frame {index}")
        tile = render_frame(frame, predictions[index], fps, tile_w, tile_h)
        row, column = divmod(position, columns)
        y1 = header_h + row * tile_h
        x1 = column * tile_w
        sheet[y1 : y1 + tile_h, x1 : x1 + tile_w] = tile
    return sheet


def range_record(start: int, end: int, fps: float) -> dict:
    return {
        "start_frame": start,
        "end_frame": end,
        "frames": end - start + 1,
        "start_seconds": round(start / fps, 3),
        "end_seconds": round(end / fps, 3),
        "duration_seconds": round((end - start + 1) / fps, 3),
    }


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    predictions = json.loads(Path(args.predictions).read_text(encoding="utf-8"))
    capture = cv2.VideoCapture(args.video)
    if not capture.isOpened():
        raise RuntimeError(f"Could not open {args.video}")
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    frame_count = len(predictions)

    uniform_indices = np.linspace(0, frame_count - 1, args.samples).round().astype(int).tolist()
    uniform_sheet = make_sheet(
        capture,
        predictions,
        uniform_indices,
        fps,
        args.columns,
        "Full-video uniform review | green=final Action4, cyan=wrist search ROI",
    )
    cv2.imwrite(str(output_dir / "full_video_uniform_contact_sheet.jpg"), uniform_sheet, [cv2.IMWRITE_JPEG_QUALITY, 94])

    zero_indices = [index for index, item in enumerate(predictions) if item["count"] == 0]
    single_indices = [index for index, item in enumerate(predictions) if item["count"] == 1]
    zero_ranges = contiguous_ranges(zero_indices)
    not_two_ranges = contiguous_ranges([index for index, item in enumerate(predictions) if item["count"] < 2])
    zero_midpoints = [(start + end) // 2 for start, end in zero_ranges]
    failure_indices = evenly_spaced(zero_midpoints, min(12, len(zero_midpoints)))
    failure_indices += evenly_spaced(single_indices, max(0, args.samples - len(failure_indices)))
    failure_indices = sorted(dict.fromkeys(failure_indices))[: args.samples]
    failure_sheet = make_sheet(
        capture,
        predictions,
        failure_indices,
        fps,
        args.columns,
        "Failure-focused review | final=0/1 difficult moments (not ground-truth scoring)",
    )
    cv2.imwrite(str(output_dir / "full_video_failure_contact_sheet.jpg"), failure_sheet, [cv2.IMWRITE_JPEG_QUALITY, 94])

    segment_size = max(1, int(round(fps * 10.0)))
    segments = []
    for start in range(0, frame_count, segment_size):
        end = min(start + segment_size, frame_count)
        items = predictions[start:end]
        counts = np.array([item["count"] for item in items], dtype=np.int32)
        confidences = [float(box["confidence"]) for item in items for box in item.get("boxes", [])]
        segments.append(
            {
                "start_seconds": round(start / fps, 3),
                "end_seconds": round(end / fps, 3),
                "frames": len(items),
                "frames_ge_1_fraction": float(np.mean(counts >= 1)),
                "frames_eq_2_fraction": float(np.mean(counts == 2)),
                "mean_detections": float(np.mean(counts)),
                "mean_confidence": float(np.mean(confidences)) if confidences else 0.0,
            }
        )

    event_report = {
        "video": str(Path(args.video)),
        "fps": fps,
        "frames": frame_count,
        "legend": {"green": "final Action4 detection", "cyan": "wrist search ROI, not a detection"},
        "zero_detection_ranges": [range_record(start, end, fps) for start, end in zero_ranges],
        "not_two_detection_ranges": [range_record(start, end, fps) for start, end in not_two_ranges],
        "ten_second_segments": segments,
        "note": "No exhaustive real-video ground truth; these are coverage/stability diagnostics, not accuracy metrics.",
    }
    (output_dir / "full_video_event_ranges.json").write_text(
        json.dumps(event_report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    capture.release()


if __name__ == "__main__":
    main()
