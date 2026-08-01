#!/usr/bin/env python3
"""Recover corner identity by searching 2D↔3D permutations that minimize PnP residual.

Uses existing heatmap argmax points (channel order may be wrong). Enumerates
all 8! assignments of predicted 2D points to the fixed 3D BB8 corners and keeps
the PnP solution with lowest reprojection error. Feasible: 40320 per sample.
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import cv2
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--predictions",
        type=Path,
        default=Path(
            "data/04_train/corner_heatmap_structured_v3/val_predictions.jsonl"
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/05_test/pnp_metrics_structured_v3_perm.json"),
    )
    parser.add_argument("--max-samples", type=int, default=0, help="0 = all")
    return parser.parse_args()


def rotation_error_deg(r_pred: np.ndarray, r_gt: np.ndarray) -> float:
    relative = r_pred @ r_gt.T
    cos_theta = (np.trace(relative) - 1.0) * 0.5
    cos_theta = float(np.clip(cos_theta, -1.0, 1.0))
    return float(np.degrees(np.arccos(cos_theta)))


def solve_pnp(object_points, image_points, K):
    ok, rvec, tvec = cv2.solvePnP(
        object_points.astype(np.float64),
        image_points.astype(np.float64),
        K.astype(np.float64),
        np.zeros(5, dtype=np.float64),
        flags=cv2.SOLVEPNP_EPNP,
    )
    if not ok:
        return None
    ok, rvec, tvec = cv2.solvePnP(
        object_points.astype(np.float64),
        image_points.astype(np.float64),
        K.astype(np.float64),
        np.zeros(5, dtype=np.float64),
        rvec=rvec,
        tvec=tvec,
        useExtrinsicGuess=True,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not ok:
        return None
    rotation, _ = cv2.Rodrigues(rvec)
    projected, _ = cv2.projectPoints(
        object_points.astype(np.float64),
        rvec,
        tvec,
        K.astype(np.float64),
        np.zeros(5, dtype=np.float64),
    )
    reproj = float(
        np.linalg.norm(
            projected.reshape(-1, 2) - image_points.astype(np.float64), axis=1
        ).mean()
    )
    return {
        "rotation": rotation,
        "translation_mm": tvec.reshape(3),
        "reprojection_error_px": reproj,
    }


def crop_intrinsics(row: dict) -> np.ndarray:
    K = np.asarray(row["K"], dtype=np.float64)
    affine = np.asarray(row["crop"]["original_to_crop_affine"], dtype=np.float64)
    return np.vstack([affine, [0.0, 0.0, 1.0]]) @ K


def best_permutation_pnp(corners_3d, pred_2d, K):
    best = None
    best_perm = None
    # Pred points are in channel order; we permute which 3D corner each maps to
    # by permuting the 3D points (equiv. permuting assignment).
    for perm in itertools.permutations(range(8)):
        object_points = corners_3d[list(perm)]
        result = solve_pnp(object_points, pred_2d, K)
        if result is None:
            continue
        if best is None or result["reprojection_error_px"] < best["reprojection_error_px"]:
            best = result
            best_perm = perm
    return best, best_perm


def main() -> int:
    args = parse_args()
    rows = [
        json.loads(line)
        for line in args.predictions.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if args.max_samples > 0:
        rows = rows[: args.max_samples]

    channel_rot, channel_t, channel_reproj = [], [], []
    perm_rot, perm_t, perm_reproj = [], [], []
    identity_count = 0
    success = 0

    for row in rows:
        corners_3d = np.asarray(row["corners_3d_mm"], dtype=np.float64)
        pred = np.asarray(row["corners_2d_crop_pred"], dtype=np.float64)
        K = crop_intrinsics(row)
        r_gt = np.asarray(row["rotation_gt"], dtype=np.float64)
        t_gt = np.asarray(row["translation_mm_gt"], dtype=np.float64)

        naive = solve_pnp(corners_3d, pred, K)
        if naive is not None:
            channel_rot.append(rotation_error_deg(naive["rotation"], r_gt))
            channel_t.append(float(np.linalg.norm(naive["translation_mm"] - t_gt)))
            channel_reproj.append(naive["reprojection_error_px"])

        best, perm = best_permutation_pnp(corners_3d, pred, K)
        if best is None:
            continue
        success += 1
        if perm == tuple(range(8)):
            identity_count += 1
        # best used object_points = corners_3d[perm], image_points = pred (channel order)
        # Recover camera pose of the object: R,t maps object to camera.
        # But we permuted object points: equivalent to applying perm to 3D indices.
        # solvePnP returns pose for the permuted object frame correspondence.
        # For metric vs GT we need pose of the *canonical* object.
        # If image point i corresponds to 3D corner perm[i], then
        # R,t from solvePnP satisfies x_i = pi(K(R * G_{perm[i]} + t)).
        # Canonical pose is the same R,t — GT uses canonical G_i with correct 2D.
        # Here R,t is correct for the physical object iff assignment is right.
        perm_rot.append(rotation_error_deg(best["rotation"], r_gt))
        perm_t.append(float(np.linalg.norm(best["translation_mm"] - t_gt)))
        perm_reproj.append(best["reprojection_error_px"])

    summary = {
        "purpose": "Identity recovery via 8! PnP permutation search on predicted points.",
        "predictions": str(args.predictions),
        "sample_count": len(rows),
        "perm_success_count": success,
        "channel_order_pnp": {
            "mean_rotation_error_deg": float(np.mean(channel_rot)) if channel_rot else None,
            "median_rotation_error_deg": float(np.median(channel_rot)) if channel_rot else None,
            "mean_translation_error_mm": float(np.mean(channel_t)) if channel_t else None,
            "mean_reprojection_error_px": float(np.mean(channel_reproj)) if channel_reproj else None,
        },
        "permutation_search_pnp": {
            "mean_rotation_error_deg": float(np.mean(perm_rot)) if perm_rot else None,
            "median_rotation_error_deg": float(np.median(perm_rot)) if perm_rot else None,
            "mean_translation_error_mm": float(np.mean(perm_t)) if perm_t else None,
            "median_translation_error_mm": float(np.median(perm_t)) if perm_t else None,
            "mean_reprojection_error_px": float(np.mean(perm_reproj)) if perm_reproj else None,
            "identity_perm_ratio": float(identity_count / max(success, 1)),
            "rotation_under_20deg_ratio": float(np.mean(np.asarray(perm_rot) < 20)) if perm_rot else None,
            "rotation_under_10deg_ratio": float(np.mean(np.asarray(perm_rot) < 10)) if perm_rot else None,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
