#!/usr/bin/env python3
"""Evaluate cuboid deformation and motion proxies from video corner predictions."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


EDGES = (
    (0, 1), (1, 2), (2, 3), (3, 0),
    (4, 5), (5, 6), (6, 7), (7, 4),
    (0, 4), (1, 5), (2, 6), (3, 7),
)


def similarity_deformation(previous: np.ndarray, current: np.ndarray) -> float:
    """RMS residual after the best proper 2D similarity, normalized by object RMS."""
    previous_centered = previous - previous.mean(axis=0, keepdims=True)
    current_centered = current - current.mean(axis=0, keepdims=True)
    covariance = previous_centered.T @ current_centered
    u, singular, vt = np.linalg.svd(covariance)
    rotation = vt.T @ u.T
    if np.linalg.det(rotation) < 0:
        vt[-1] *= -1
        rotation = vt.T @ u.T
    scale = float(singular.sum() / max(np.square(previous_centered).sum(), 1e-12))
    fitted = scale * (previous_centered @ rotation.T)
    residual = np.sqrt(np.square(fitted - current_centered).sum(axis=1).mean())
    object_rms = np.sqrt(np.square(current_centered).sum(axis=1).mean())
    return float(residual / max(object_rms, 1e-12))


def edge_signature(points: np.ndarray) -> np.ndarray:
    lengths = np.asarray([
        np.linalg.norm(points[a] - points[b]) for a, b in EDGES
    ], dtype=np.float64)
    return lengths / max(float(np.median(lengths)), 1e-12)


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


def evaluate(path: Path, width: int, height: int, max_frames: int = 0) -> dict:
    previous = {}
    deformation, edge_change, centroid_motion, corner_motion = [], [], [], []
    centroid_acceleration = []
    lagged_centroid_motion = {5: [], 10: []}
    center_history: dict[int, dict[int, np.ndarray]] = {}
    with path.open(encoding="utf-8") as handle:
        for row_index, line in enumerate(handle):
            if max_frames > 0 and row_index >= max_frames:
                break
            row = json.loads(line)
            frame = int(row["frame"])
            for item in row.get("objects", []):
                if not item.get("accepted", False):
                    continue
                wrist = int(item["wrist_roi_index"])
                points = np.asarray(item["corners_frame"], dtype=np.float64)
                points_norm = points / np.asarray([width - 1, height - 1])
                center = points_norm.mean(axis=0)
                history = center_history.setdefault(wrist, {})
                for lag, values in lagged_centroid_motion.items():
                    if frame - lag in history:
                        values.append(float(np.linalg.norm(center - history[frame - lag])))
                history[frame] = center
                for old_frame in [key for key in history if key < frame - 10]:
                    del history[old_frame]
                if wrist in previous and previous[wrist]["frame"] == frame - 1:
                    old = previous[wrist]["points"]
                    deformation.append(similarity_deformation(old, points_norm))
                    edge_change.append(float(np.abs(
                        edge_signature(points_norm) - edge_signature(old)
                    ).mean()))
                    centroid_motion.append(float(np.linalg.norm(
                        center - old.mean(axis=0)
                    )))
                    corner_motion.append(float(np.linalg.norm(
                        points_norm - old, axis=1
                    ).mean()))
                    older = previous[wrist].get("previous_points")
                    if older is not None:
                        centroid_acceleration.append(float(np.linalg.norm(
                            center
                            - 2.0 * old.mean(axis=0)
                            + older.mean(axis=0)
                        )))
                previous[wrist] = {
                    "frame": frame,
                    "points": points_norm,
                    "previous_points": (
                        previous[wrist]["points"]
                        if wrist in previous and previous[wrist]["frame"] == frame - 1
                        else None
                    ),
                }
    return {
        "prediction_file": str(path),
        "pair_count": len(deformation),
        "similarity_deformation": distribution(deformation),
        "normalized_edge_signature_change": distribution(edge_change),
        "normalized_centroid_motion": distribution(centroid_motion),
        "normalized_centroid_acceleration": distribution(centroid_acceleration),
        "normalized_centroid_motion_lag5": distribution(lagged_centroid_motion[5]),
        "normalized_centroid_motion_lag10": distribution(lagged_centroid_motion[10]),
        "normalized_corner_motion": distribution(corner_motion),
        "interpretation": (
            "Deformation removes best 2D translation/rotation/uniform scale; lower is less "
            "frame-to-frame cuboid pulling. Motion includes true movement and is not accuracy."
        ),
    }


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=976)
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    report = evaluate(args.predictions, args.width, args.height, args.max_frames)
    payload = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload, encoding="utf-8")
    print(payload, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
