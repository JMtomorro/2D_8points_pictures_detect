#!/usr/bin/env python3
"""Evaluate eight-corner predictions with a crop-aware PnP pose solve."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--predictions",
        type=Path,
        default=Path(
            "data/04_train/pilot_corner_heatmap/val_predictions.jsonl"
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/05_test/pilot_pnp_metrics.json"),
    )
    return parser.parse_args()


def rotation_error_degrees(predicted: np.ndarray, target: np.ndarray) -> float:
    cosine = (np.trace(predicted @ target.T) - 1.0) / 2.0
    return math.degrees(math.acos(float(np.clip(cosine, -1.0, 1.0))))


def solve_pose(
    corners_3d: np.ndarray,
    corners_2d: np.ndarray,
    K_crop: np.ndarray,
) -> tuple[bool, np.ndarray, np.ndarray]:
    success, rvec, translation = cv2.solvePnP(
        corners_3d,
        corners_2d,
        K_crop,
        np.zeros(5, dtype=np.float64),
        flags=cv2.SOLVEPNP_EPNP,
    )
    if not success:
        return False, np.eye(3), np.zeros(3)
    success, rvec, translation = cv2.solvePnP(
        corners_3d,
        corners_2d,
        K_crop,
        np.zeros(5, dtype=np.float64),
        rvec,
        translation,
        True,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    rotation, _ = cv2.Rodrigues(rvec)
    return success, rotation, translation.reshape(3)


def metrics_for(record: dict, corners_key: str) -> dict:
    corners_3d = np.asarray(record["corners_3d_mm"], dtype=np.float64)
    corners_2d = np.asarray(record[corners_key], dtype=np.float64)
    K = np.asarray(record["K"], dtype=np.float64)
    affine = np.asarray(
        record["crop"]["original_to_crop_affine"], dtype=np.float64
    )
    affine_3x3 = np.vstack([affine, [0.0, 0.0, 1.0]])
    K_crop = affine_3x3 @ K
    success, rotation, translation = solve_pose(corners_3d, corners_2d, K_crop)
    rotation_gt = np.asarray(record["rotation_gt"], dtype=np.float64)
    translation_gt = np.asarray(record["translation_mm_gt"], dtype=np.float64)
    rvec, _ = cv2.Rodrigues(rotation)
    projected, _ = cv2.projectPoints(
        corners_3d,
        rvec,
        translation,
        K_crop,
        np.zeros(5, dtype=np.float64),
    )
    reprojection = np.linalg.norm(
        projected.reshape(-1, 2) - corners_2d, axis=1
    )
    return {
        "success": bool(success),
        "rotation_error_deg": rotation_error_degrees(rotation, rotation_gt),
        "translation_error_mm": float(
            np.linalg.norm(translation - translation_gt)
        ),
        "reprojection_error_px": float(np.mean(reprojection)),
    }


def aggregate(rows: list[dict]) -> dict:
    valid = [row for row in rows if row["success"]]
    if not valid:
        return {"success_count": 0, "sample_count": len(rows)}
    return {
        "success_count": len(valid),
        "sample_count": len(rows),
        "mean_rotation_error_deg": float(
            np.mean([row["rotation_error_deg"] for row in valid])
        ),
        "median_rotation_error_deg": float(
            np.median([row["rotation_error_deg"] for row in valid])
        ),
        "mean_translation_error_mm": float(
            np.mean([row["translation_error_mm"] for row in valid])
        ),
        "mean_reprojection_error_px": float(
            np.mean([row["reprojection_error_px"] for row in valid])
        ),
    }


def main() -> int:
    args = parse_args()
    with args.predictions.open("r", encoding="utf-8") as handle:
        records = [json.loads(line) for line in handle if line.strip()]
    gt_rows = [metrics_for(record, "corners_2d_crop_gt") for record in records]
    prediction_rows = [
        metrics_for(record, "corners_2d_crop_pred") for record in records
    ]
    report = {
        "purpose": (
            "Crop-intrinsics/PnP pipeline check. GT-corner results validate "
            "geometry wiring; predicted-corner results measure the pilot network."
        ),
        "ground_truth_corner_sanity": aggregate(gt_rows),
        "pilot_network_prediction": aggregate(prediction_rows),
        "samples": [
            {
                "sample_id": record["sample_id"],
                "ground_truth_corners": gt_row,
                "predicted_corners": prediction_row,
            }
            for record, gt_row, prediction_row in zip(
                records, gt_rows, prediction_rows
            )
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
