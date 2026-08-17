#!/usr/bin/env python3
"""V35 confidence-aware, object-scale smoothing for V32 projected cuboids."""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np

from postprocess_v29_detector_anchor import (
    EDGES,
    contiguous_segments,
    refit_projective,
)
from postprocess_v30_tag_face import h264_transcode_command


def low_pass_alpha(cutoff_hz: float | np.ndarray, frequency_hz: float) -> np.ndarray:
    cutoff = np.maximum(np.asarray(cutoff_hz, dtype=np.float64), 1e-6)
    dt = 1.0 / max(float(frequency_hz), 1e-6)
    tau = 1.0 / (2.0 * np.pi * cutoff)
    return 1.0 / (1.0 + tau / dt)


def one_euro_filter(
    values: np.ndarray,
    frequency_hz: float,
    min_cutoff_hz: float,
    beta: float,
    derivative_cutoff_hz: float = 1.0,
    value_scale: np.ndarray | None = None,
) -> np.ndarray:
    """Causal One-Euro filter with a scalar speed shared by each value vector."""
    values = np.asarray(values, dtype=np.float64)
    if values.ndim == 1:
        values = values[:, None]
    if len(values) <= 1:
        return values.copy()
    if value_scale is None:
        scale = np.ones(len(values), dtype=np.float64)
    else:
        scale = np.asarray(value_scale, dtype=np.float64).reshape(len(values))
    output = values.copy()
    derivative_hat = np.zeros(values.shape[1], dtype=np.float64)
    derivative_alpha = float(low_pass_alpha(derivative_cutoff_hz, frequency_hz))
    for index in range(1, len(values)):
        derivative = (
            (values[index] - values[index - 1])
            * float(frequency_hz)
            * max(float(scale[index]), 1e-6)
        )
        derivative_hat += derivative_alpha * (derivative - derivative_hat)
        speed = float(np.linalg.norm(derivative_hat) / np.sqrt(values.shape[1]))
        cutoff = float(min_cutoff_hz) + float(beta) * speed
        alpha = float(low_pass_alpha(cutoff, frequency_hz))
        output[index] = output[index - 1] + alpha * (
            values[index] - output[index - 1]
        )
    return output


def limit_transition_scale(previous: np.ndarray, current: np.ndarray,
                           max_abs_log_step: float) -> np.ndarray:
    """Bound scale caused only by a Tag-observation availability transition."""
    previous = np.asarray(previous, dtype=np.float64)
    current = np.asarray(current, dtype=np.float64)
    if max_abs_log_step <= 0.0:
        return current.copy()
    previous_extent = max(float(np.linalg.norm(np.ptp(previous, axis=0))), 1e-6)
    current_extent = max(float(np.linalg.norm(np.ptp(current, axis=0))), 1e-6)
    log_step = float(np.log(current_extent / previous_extent))
    bounded = float(np.clip(log_step, -max_abs_log_step, max_abs_log_step))
    target_extent = previous_extent * float(np.exp(bounded))
    center = current.mean(axis=0, keepdims=True)
    return center + (current - center) * (target_extent / current_extent)


def bidirectional_one_euro(
    values: np.ndarray,
    frequency_hz: float,
    min_cutoff_hz: float,
    beta: float,
    derivative_cutoff_hz: float = 1.0,
    value_scale: np.ndarray | None = None,
) -> np.ndarray:
    """Average causal filters in both directions to remove visible phase lag."""
    values = np.asarray(values, dtype=np.float64)
    forward = one_euro_filter(
        values, frequency_hz, min_cutoff_hz, beta,
        derivative_cutoff_hz, value_scale,
    )
    reverse_scale = None if value_scale is None else np.asarray(value_scale)[::-1]
    backward = one_euro_filter(
        values[::-1], frequency_hz, min_cutoff_hz, beta,
        derivative_cutoff_hz, reverse_scale,
    )[::-1]
    return 0.5 * (forward + backward)


def decompose_similarity(
    sequence: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split points into image center, log RMS size, and normalized shape."""
    sequence = np.asarray(sequence, dtype=np.float64)
    center = sequence.mean(axis=1)
    centered = sequence - center[:, None, :]
    rms = np.sqrt(np.square(centered).sum(axis=2).mean(axis=1))
    rms = np.maximum(rms, 1e-6)
    shape = centered / rms[:, None, None]
    return center, np.log(rms), shape


def compose_similarity(
    center: np.ndarray, log_scale: np.ndarray, shape: np.ndarray,
) -> np.ndarray:
    center = np.asarray(center, dtype=np.float64)
    log_scale = np.asarray(log_scale, dtype=np.float64)
    shape = np.asarray(shape, dtype=np.float64)
    return center[:, None, :] + np.exp(log_scale)[:, None, None] * shape


def adaptive_structure_smooth(
    sequence: np.ndarray,
    xyz: np.ndarray,
    image_wh: tuple[int, int],
    frequency_hz: float,
    center_min_cutoff: float,
    center_beta: float,
    scale_min_cutoff: float,
    scale_beta: float,
    shape_min_cutoff: float,
    shape_beta: float,
    derivative_cutoff: float,
    center_blend: float,
    scale_blend: float,
    shape_blend: float,
    projective_prior_strength: float,
    tag_anchor: np.ndarray | None = None,
    blend_weights: np.ndarray | None = None,
) -> np.ndarray:
    """Smooth motion and projected shape separately, then restore projectivity."""
    sequence = np.asarray(sequence, dtype=np.float64)
    if len(sequence) < 3:
        return sequence.copy()
    center, log_scale, shape = decompose_similarity(sequence)
    object_scale = np.exp(log_scale)
    center_filtered = bidirectional_one_euro(
        center, frequency_hz, center_min_cutoff, center_beta,
        derivative_cutoff, value_scale=1.0 / object_scale,
    )
    scale_filtered = bidirectional_one_euro(
        log_scale[:, None], frequency_hz, scale_min_cutoff, scale_beta,
        derivative_cutoff,
    )[:, 0]
    flat_shape = shape.reshape(len(shape), -1)
    shape_filtered = bidirectional_one_euro(
        flat_shape, frequency_hz, shape_min_cutoff, shape_beta,
        derivative_cutoff,
    ).reshape(shape.shape)
    weights = (
        np.ones(len(sequence), dtype=np.float64)
        if blend_weights is None
        else np.clip(np.asarray(blend_weights, dtype=np.float64), 0.0, 1.0)
    )
    center_target = center + (
        float(center_blend) * weights[:, None] * (center_filtered - center)
    )
    scale_target = log_scale + (
        float(scale_blend) * weights * (scale_filtered - log_scale)
    )
    shape_target = shape + (
        float(shape_blend) * weights[:, None, None] * (shape_filtered - shape)
    )
    target = compose_similarity(center_target, scale_target, shape_target)

    width, height = image_wh
    image_scale = np.asarray([max(width - 1, 1), max(height - 1, 1)])
    output = sequence.copy()
    for index, (current, smoothed) in enumerate(zip(sequence, target)):
        output[index] = refit_projective(
            smoothed / image_scale,
            current / image_scale,
            xyz,
            projective_prior_strength,
        ) * image_scale
    if tag_anchor is not None:
        anchors = np.asarray(tag_anchor, dtype=bool).reshape(len(sequence))
        output[anchors] = sequence[anchors]
    return output


def distribution(values: list[float]) -> dict:
    array = np.asarray(values, dtype=np.float64)
    if not len(array):
        return {"n": 0, "mean": None, "median": None, "p90": None, "p95": None}
    return {
        "n": int(len(array)),
        "mean": float(array.mean()),
        "median": float(np.median(array)),
        "p90": float(np.quantile(array, 0.90)),
        "p95": float(np.quantile(array, 0.95)),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True, type=Path)
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument("--pose-crops", required=True, type=Path)
    parser.add_argument("--schema", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--frequency", type=float, default=30.0)
    parser.add_argument("--center-min-cutoff", type=float, default=1.0)
    parser.add_argument("--center-beta", type=float, default=1.5)
    parser.add_argument("--scale-min-cutoff", type=float, default=0.7)
    parser.add_argument("--scale-beta", type=float, default=1.0)
    parser.add_argument("--shape-min-cutoff", type=float, default=0.3)
    parser.add_argument("--shape-beta", type=float, default=0.8)
    parser.add_argument("--derivative-cutoff", type=float, default=1.0)
    parser.add_argument("--center-blend", type=float, default=0.45)
    parser.add_argument("--scale-blend", type=float, default=0.55)
    parser.add_argument("--shape-blend", type=float, default=1.0)
    parser.add_argument(
        "--trusted-update-blend-scale", type=float, default=0.35,
        help=(
            "Relative smoothing strength on frames whose V32 source is a "
            "trusted heatmap update; completion/prior frames remain at 1.0."
        ),
    )
    parser.add_argument("--projective-prior-strength", type=float, default=0.01)
    parser.add_argument(
        "--tag-transition-max-log-scale-step", type=float, default=0.0,
        help=(
            "V36-only causal guard at Tag visibility entry/exit; zero keeps the "
            "original V35 behavior."
        ),
    )
    parser.add_argument(
        "--show-v32-comparison", action="store_true",
        help="Draw the V32 input cuboid in gray behind the V35 result.",
    )
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--no-video", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    rows = [
        json.loads(line)
        for line in args.predictions.read_text(encoding="utf-8").splitlines()
    ]
    crop_rows = json.loads(args.pose_crops.read_text(encoding="utf-8"))
    if args.max_frames > 0:
        rows, crop_rows = rows[:args.max_frames], crop_rows[:args.max_frames]
    corners = np.asarray(
        json.loads(args.schema.read_text(encoding="utf-8"))["corners"],
        dtype=np.float64,
    )
    xyz = corners / max(float(np.abs(corners).max()), 1e-6)

    capture = cv2.VideoCapture(str(args.video))
    if not capture.isOpened():
        raise FileNotFoundError(args.video)
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    capture.release()

    tracks: dict[int, list[tuple[int, int]]] = {}
    initial: dict[tuple[int, int], np.ndarray] = {}
    for row_index, row in enumerate(rows):
        for object_index, obj in enumerate(row.get("objects", [])):
            if not obj.get("accepted", False):
                continue
            item = (row_index, object_index)
            initial[item] = np.asarray(obj["corners_frame"], dtype=np.float64)
            tracks.setdefault(int(obj["wrist_roi_index"]), []).append(item)

    refined: dict[tuple[int, int], np.ndarray] = {}
    tag_anchors = 0
    for items in tracks.values():
        for segment in contiguous_segments(items):
            sequence = np.stack([initial[item] for item in segment])
            anchor = np.asarray([
                bool(rows[row_index]["objects"][object_index].get(
                    "v32_tag_face_applied", False
                ))
                for row_index, object_index in segment
            ])
            blend_weights = np.asarray([
                (
                    args.trusted_update_blend_scale
                    if rows[row_index]["objects"][object_index].get("v32_source")
                    == "trusted_heatmap_update"
                    else 1.0
                )
                for row_index, object_index in segment
            ])
            tag_anchors += int(anchor.sum())
            smoothed = adaptive_structure_smooth(
                sequence, xyz, (width, height), args.frequency,
                args.center_min_cutoff, args.center_beta,
                args.scale_min_cutoff, args.scale_beta,
                args.shape_min_cutoff, args.shape_beta,
                args.derivative_cutoff,
                args.center_blend, args.scale_blend, args.shape_blend,
                args.projective_prior_strength, anchor, blend_weights,
            )
            refined.update(zip(segment, smoothed))

    transition_scale_limited = 0
    if args.tag_transition_max_log_scale_step > 0.0:
        for items in tracks.values():
            previous_item = None
            previous_tag = None
            for item in items:
                if item not in refined:
                    continue
                row_index, object_index = item
                current_tag = bool(rows[row_index]["objects"][object_index].get(
                    "v32_tag_face_applied", False
                ))
                contiguous = (
                    previous_item is not None
                    and int(rows[previous_item[0]]["frame"]) + 1
                    == int(rows[row_index]["frame"])
                )
                if contiguous and current_tag != previous_tag:
                    refined[item] = limit_transition_scale(
                        refined[previous_item], refined[item],
                        args.tag_transition_max_log_scale_step,
                    )
                    transition_scale_limited += 1
                previous_item = item
                previous_tag = current_tag

    normalized_displacement = []
    for item, points in refined.items():
        row_index, object_index = item
        obj = rows[row_index]["objects"][object_index]
        current = initial[item]
        extent = max(float(np.linalg.norm(np.ptp(current, axis=0))), 1e-6)
        normalized_displacement.append(float(
            np.linalg.norm(points - current, axis=1).mean() / extent
        ))
        obj["corners_frame_v35_input"] = obj["corners_frame"]
        obj["corners_frame"] = points.tolist()
        obj["v35_adaptive_smoothed"] = True
        obj["v35_tag_anchor_preserved"] = bool(
            obj.get("v32_tag_face_applied", False)
        )

    args.output.mkdir(parents=True, exist_ok=True)
    prediction_path = args.output / "frame_predictions.jsonl"
    with prediction_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    v36_transition_guard = args.tag_transition_max_log_scale_step > 0.0
    version_label = (
        "V36 stateful Tag + adaptive smoothing"
        if v36_transition_guard else "V35 adaptive structure smoothing"
    )
    video_name = "v36_2d_corners.mp4" if v36_transition_guard else "v35_2d_corners.mp4"
    raw_video_path = args.output / "temporal_2d_corners_mp4v.tmp.mp4"
    writer = None
    if not args.no_video:
        writer = cv2.VideoWriter(
            str(raw_video_path), cv2.VideoWriter_fourcc(*"mp4v"),
            fps, (width, height),
        )
        if not writer.isOpened():
            raise RuntimeError("cannot create V35 video")
        capture = cv2.VideoCapture(str(args.video))
        colors = {0: (255, 180, 0), 1: (255, 0, 220)}
        for row, crop_row in zip(rows, crop_rows):
            ok, frame = capture.read()
            if not ok:
                raise RuntimeError(f"video ended at frame {row['frame']}")
            display = frame.copy()
            for box in crop_row.get("boxes", []):
                if box.get("detector_xyxy") is not None:
                    x1, y1, x2, y2 = np.rint(box["detector_xyxy"]).astype(int)
                    cv2.rectangle(display, (x1, y1), (x2, y2), (40, 40, 255), 2)
                x1, y1, x2, y2 = np.rint(box["xyxy"]).astype(int)
                cv2.rectangle(display, (x1, y1), (x2, y2), (40, 220, 40), 1)
            for obj in row.get("objects", []):
                if not obj.get("accepted", False) or not obj.get(
                    "v35_adaptive_smoothed", False
                ):
                    continue
                wrist = int(obj["wrist_roi_index"])
                color = colors.get(wrist, (0, 200, 255))
                points = np.asarray(obj["corners_frame"], dtype=np.float64)
                old_points = np.asarray(
                    obj["corners_frame_v35_input"], dtype=np.float64
                )
                if args.show_v32_comparison:
                    for first, second in EDGES:
                        cv2.line(
                            display,
                            tuple(np.rint(old_points[first]).astype(int)),
                            tuple(np.rint(old_points[second]).astype(int)),
                            (100, 100, 100), 1, cv2.LINE_AA,
                        )
                for first, second in EDGES:
                    cv2.line(
                        display,
                        tuple(np.rint(points[first]).astype(int)),
                        tuple(np.rint(points[second]).astype(int)),
                        color, 2, cv2.LINE_AA,
                    )
                for corner_id, point in enumerate(points):
                    x, y = np.rint(point).astype(int)
                    cv2.circle(display, (x, y), 3, color, -1, cv2.LINE_AA)
                    cv2.putText(
                        display, str(corner_id), (x + 4, y - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, color, 1, cv2.LINE_AA,
                    )
            cv2.rectangle(display, (0, 0), (width, 30), (0, 0, 0), -1)
            cv2.putText(
                display,
                (
                    "red=YOLO green=crop "
                    + ("gray=V32 | " if args.show_v32_comparison else "")
                    + f"{version_label} | frame {row['frame']}/{len(rows)-1}"
                ),
                (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.52,
                (255, 255, 255), 1, cv2.LINE_AA,
            )
            writer.write(display)
        capture.release()
        writer.release()
        subprocess.run(
            h264_transcode_command(raw_video_path, args.output / video_name),
            check=True,
        )
        raw_video_path.unlink()

    summary = {
        "version": (
            "V36_stateful_tag_plus_adaptive_smoothing"
            if v36_transition_guard else "V35_adaptive_structure_smoothing"
        ),
        "frames": len(rows),
        "accepted_objects": len(refined),
        "tag_anchors_preserved": tag_anchors,
        "normalized_displacement_from_v32": distribution(normalized_displacement),
        "config": {
            "frequency": args.frequency,
            "center_min_cutoff": args.center_min_cutoff,
            "center_beta": args.center_beta,
            "scale_min_cutoff": args.scale_min_cutoff,
            "scale_beta": args.scale_beta,
            "shape_min_cutoff": args.shape_min_cutoff,
            "shape_beta": args.shape_beta,
            "derivative_cutoff": args.derivative_cutoff,
            "center_blend": args.center_blend,
            "scale_blend": args.scale_blend,
            "shape_blend": args.shape_blend,
            "trusted_update_blend_scale": args.trusted_update_blend_scale,
            "projective_prior_strength": args.projective_prior_strength,
            "tag_transition_max_log_scale_step": args.tag_transition_max_log_scale_step,
            "tag_transition_scale_limited": transition_scale_limited,
            "real_data_training": False,
        },
    }
    (args.output / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
