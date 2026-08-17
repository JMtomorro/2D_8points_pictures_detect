#!/usr/bin/env python3
"""V29 offline visual refinement: detector anchoring + zero-phase short smoothing."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


EDGES = (
    (0, 1), (1, 2), (2, 3), (3, 0),
    (4, 5), (5, 6), (6, 7), (7, 4),
    (0, 4), (1, 5), (2, 6), (3, 7),
)


def anchor_to_detector(
    points: np.ndarray,
    detector_box: np.ndarray,
    center_strength: float,
    size_strength: float,
    max_log_scale: float = np.log(2.0),
) -> np.ndarray:
    """Apply one global image affine so a cuboid agrees partly with a detector box."""
    points = np.asarray(points, dtype=np.float64)
    detector_box = np.asarray(detector_box, dtype=np.float64)
    lower, upper = points.min(axis=0), points.max(axis=0)
    center = (lower + upper) * 0.5
    size = np.maximum(upper - lower, 1e-6)
    detector_center = (detector_box[:2] + detector_box[2:]) * 0.5
    detector_size = np.maximum(detector_box[2:] - detector_box[:2], 1e-6)
    target_center = center + center_strength * (detector_center - center)
    log_scale = np.clip(np.log(detector_size / size), -max_log_scale, max_log_scale)
    scale = np.exp(size_strength * log_scale)
    return (points - center) * scale + target_center


def smooth_segment(points: np.ndarray, radius: int, blend: float) -> np.ndarray:
    """Symmetric triangular smoothing; an interior constant-velocity path is unchanged."""
    points = np.asarray(points, dtype=np.float64)
    if radius <= 0 or blend <= 0 or len(points) < 3:
        return points.copy()
    output = points.copy()
    for index in range(len(points)):
        lo, hi = max(0, index - radius), min(len(points), index + radius + 1)
        offsets = np.arange(lo, hi) - index
        weights = (radius + 1 - np.abs(offsets)).astype(np.float64)
        filtered = np.average(points[lo:hi], axis=0, weights=weights)
        output[index] = points[index] + blend * (filtered - points[index])
    return output


def design_matrix(points: np.ndarray, xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    rows, values = [], []
    for (u, v), (x, y, z) in zip(points, xyz):
        rows.append([x, y, z, 1, 0, 0, 0, 0, -u*x, -u*y, -u*z])
        values.append(u)
        rows.append([0, 0, 0, 0, x, y, z, 1, -v*x, -v*y, -v*z])
        values.append(v)
    return np.asarray(rows), np.asarray(values)


def project_theta(theta: np.ndarray, xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    denominator = 1.0 + xyz @ theta[8:11]
    u = (xyz @ theta[0:3] + theta[3]) / denominator
    v = (xyz @ theta[4:7] + theta[7]) / denominator
    return np.stack([u, v], axis=1), denominator


def refit_projective(
    smoothed: np.ndarray,
    current: np.ndarray,
    xyz: np.ndarray,
    prior_strength: float,
) -> np.ndarray:
    """Return the closest stable finite projective cuboid to smoothed observations."""
    current_design, current_values = design_matrix(current, xyz)
    prior, *_ = np.linalg.lstsq(current_design, current_values, rcond=None)
    design, values = design_matrix(smoothed, xyz)
    normal = design.T @ design + prior_strength * np.eye(11)
    vector = design.T @ values + prior_strength * prior
    theta = np.linalg.solve(normal, vector)
    points, denominator = project_theta(theta, xyz)
    if (
        not np.isfinite(points).all()
        or denominator.min() <= 0.05
        or denominator.max() >= 20.0
    ):
        return current.copy()
    return points


def contiguous_segments(items: list[tuple[int, int]]) -> list[list[tuple[int, int]]]:
    segments = []
    for item in items:
        if not segments or item[0] != segments[-1][-1][0] + 1:
            segments.append([item])
        else:
            segments[-1].append(item)
    return segments


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True, type=Path)
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument("--pose-crops", required=True, type=Path)
    parser.add_argument("--schema", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--center-strength", type=float, default=0.5)
    parser.add_argument("--size-strength", type=float, default=0.5)
    parser.add_argument("--smooth-radius", type=int, default=2)
    parser.add_argument("--smooth-blend", type=float, default=0.6)
    parser.add_argument("--projective-prior-strength", type=float, default=0.01)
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
        rows = rows[:args.max_frames]
        crop_rows = crop_rows[:args.max_frames]
    detector_boxes = {
        (int(row["frame"]), int(box["wrist_roi_index"])): np.asarray(
            box["detector_xyxy"], dtype=np.float64
        )
        for row in crop_rows
        for box in row.get("boxes", [])
        if box.get("detector_xyxy") is not None
    }

    tracks: dict[int, list[tuple[int, int]]] = {}
    anchored = {}
    for row_index, row in enumerate(rows):
        for object_index, obj in enumerate(row.get("objects", [])):
            if not obj.get("accepted", False):
                continue
            key = (int(row["frame"]), int(obj["wrist_roi_index"]))
            if key not in detector_boxes:
                continue
            points = anchor_to_detector(
                np.asarray(obj["corners_frame"], dtype=np.float64),
                detector_boxes[key],
                args.center_strength,
                args.size_strength,
            )
            anchored[(row_index, object_index)] = points
            tracks.setdefault(key[1], []).append((row_index, object_index))

    height, width = 976, 1280
    scale = np.asarray([width - 1, height - 1], dtype=np.float64)
    corners = np.asarray(
        json.loads(args.schema.read_text(encoding="utf-8"))["corners"],
        dtype=np.float64,
    )
    xyz = corners / max(float(np.abs(corners).max()), 1e-6)
    refined = {}
    for items in tracks.values():
        for segment in contiguous_segments(items):
            sequence = np.stack([anchored[item] for item in segment])
            smoothed = smooth_segment(
                sequence, args.smooth_radius, args.smooth_blend
            )
            for item, current, target in zip(segment, sequence, smoothed):
                refined[item] = refit_projective(
                    target / scale,
                    current / scale,
                    xyz,
                    args.projective_prior_strength,
                ) * scale

    for row_index, row in enumerate(rows):
        for object_index, obj in enumerate(row.get("objects", [])):
            item = (row_index, object_index)
            if item in refined:
                obj["corners_frame_v28"] = obj["corners_frame"]
                obj["corners_frame"] = refined[item].tolist()
                obj["v29_detector_anchor_applied"] = True
            else:
                obj["v29_detector_anchor_applied"] = False

    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "frame_predictions.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    capture = cv2.VideoCapture(str(args.video))
    if not capture.isOpened():
        raise FileNotFoundError(args.video)
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = None
    if not args.no_video:
        writer = cv2.VideoWriter(
            str(args.output / "v29_2d_corners.mp4"),
            cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height),
        )
        if not writer.isOpened():
            raise RuntimeError("cannot create V29 video")
    colors = {0: (255, 180, 0), 1: (255, 0, 220)}
    for row, crop_row in zip(rows, crop_rows):
        ok, frame = capture.read()
        if not ok:
            raise RuntimeError(f"video ended at frame {row['frame']}")
        if writer is None:
            continue
        display = frame.copy()
        crop_by_wrist = {
            int(box["wrist_roi_index"]): box for box in crop_row.get("boxes", [])
        }
        for wrist, item in crop_by_wrist.items():
            if item.get("detector_xyxy") is not None:
                x1, y1, x2, y2 = np.rint(item["detector_xyxy"]).astype(int)
                cv2.rectangle(display, (x1, y1), (x2, y2), (40, 40, 255), 2)
            x1, y1, x2, y2 = np.rint(item["xyxy"]).astype(int)
            cv2.rectangle(display, (x1, y1), (x2, y2), (40, 220, 40), 1)
        for obj in row.get("objects", []):
            if not obj.get("accepted", False):
                continue
            wrist = int(obj["wrist_roi_index"])
            points = np.asarray(obj["corners_frame"], dtype=np.float64)
            color = colors.get(wrist, (0, 200, 255))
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
                    display, str(corner_id), (x + 3, y - 3),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1,
                    cv2.LINE_AA,
                )
        cv2.rectangle(display, (0, 0), (width, 28), (0, 0, 0), -1)
        cv2.putText(
            display,
            f"red=YOLO green=V16 crop | V29 fit+stability | frame {row['frame']}/{len(rows)-1}",
            (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1,
            cv2.LINE_AA,
        )
        writer.write(display)
    capture.release()
    if writer is not None:
        writer.release()

    summary = {
        "version": "V29_candidate",
        "frames": len(rows),
        "accepted_tracks": sum(len(segment) for values in tracks.values()
                               for segment in contiguous_segments(values)),
        "config": {
            "center_strength": args.center_strength,
            "size_strength": args.size_strength,
            "smooth_radius": args.smooth_radius,
            "smooth_blend": args.smooth_blend,
            "projective_prior_strength": args.projective_prior_strength,
        },
        "claim_limit": "Detector agreement and temporal smoothness are proxies, not real corner GT.",
    }
    (args.output / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
