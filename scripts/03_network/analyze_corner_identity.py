#!/usr/bin/env python3
"""Fixed corner-identity + PnP report for a val_predictions.jsonl."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tag", type=str, default="")
    return parser.parse_args()


def rot_err(rp: np.ndarray, rg: np.ndarray) -> float:
    c = float(np.clip((np.trace(rp @ rg.T) - 1.0) * 0.5, -1.0, 1.0))
    return float(np.degrees(np.arccos(c)))


def k_crop(row: dict) -> np.ndarray:
    k = np.asarray(row["K"], dtype=np.float64)
    a = np.asarray(row["crop"]["original_to_crop_affine"], dtype=np.float64)
    return np.vstack([a, [0.0, 0.0, 1.0]]) @ k


def solve(obj: np.ndarray, img: np.ndarray, k: np.ndarray):
    ok, rvec, tvec = cv2.solvePnP(
        obj, img, k, np.zeros(5), flags=cv2.SOLVEPNP_EPNP
    )
    if not ok:
        return None
    ok, rvec, tvec = cv2.solvePnP(
        obj, img, k, np.zeros(5), rvec, tvec, True, flags=cv2.SOLVEPNP_ITERATIVE
    )
    if not ok:
        return None
    r, _ = cv2.Rodrigues(rvec)
    proj, _ = cv2.projectPoints(obj, rvec, tvec, k, np.zeros(5))
    reproj = float(np.linalg.norm(proj.reshape(-1, 2) - img, axis=1).mean())
    return r, tvec.reshape(3), reproj


def hungarian(gt: np.ndarray, pred: np.ndarray) -> list[int]:
    cost = np.linalg.norm(gt[:, None, :] - pred[None, :, :], axis=2)
    used: set[int] = set()
    assign: list[int] = []
    for i in range(8):
        for j in np.argsort(cost[i]):
            jj = int(j)
            if jj not in used:
                used.add(jj)
                assign.append(jj)
                break
    return assign


def main() -> int:
    args = parse_args()
    rows = [
        json.loads(line)
        for line in args.predictions.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    same, reassign = [], []
    non_id = 0
    ch_r, ch_t, ch_re = [], [], []
    or_r, or_t, or_re = [], [], []
    gt_r = []

    for row in rows:
        gt = np.asarray(row["corners_2d_crop_gt"], dtype=np.float64)
        pr = np.asarray(row["corners_2d_crop_pred"], dtype=np.float64)
        g3 = np.asarray(row["corners_3d_mm"], dtype=np.float64)
        k = k_crop(row)
        rg = np.asarray(row["rotation_gt"], dtype=np.float64)
        tg = np.asarray(row["translation_mm_gt"], dtype=np.float64)

        same.append(float(np.linalg.norm(gt - pr, axis=1).mean()))
        assign = hungarian(gt, pr)
        reassign.append(
            float(np.mean([np.linalg.norm(gt[i] - pr[assign[i]]) for i in range(8)]))
        )
        if assign != list(range(8)):
            non_id += 1

        a = solve(g3, pr, k)
        if a:
            ch_r.append(rot_err(a[0], rg))
            ch_t.append(float(np.linalg.norm(a[1] - tg)))
            ch_re.append(a[2])
        pr_ord = np.asarray([pr[assign[i]] for i in range(8)], dtype=np.float64)
        b = solve(g3, pr_ord, k)
        if b:
            or_r.append(rot_err(b[0], rg))
            or_t.append(float(np.linalg.norm(b[1] - tg)))
            or_re.append(b[2])
        c = solve(g3, gt, k)
        if c:
            gt_r.append(rot_err(c[0], rg))

    n = len(rows)
    report = {
        "tag": args.tag or str(args.predictions),
        "predictions": str(args.predictions),
        "n": n,
        "corner": {
            "same_id_mean_px": float(np.mean(same)),
            "same_id_median_px": float(np.median(same)),
            "reassign_mean_px": float(np.mean(reassign)),
            "same_minus_reassign_px": float(np.mean(same) - np.mean(reassign)),
            "non_identity_ratio": float(non_id / max(n, 1)),
            "pck_0.1_256": float(np.mean(np.asarray(same) <= 25.6)),
        },
        "pnp_channel_order": {
            "rot_mean_deg": float(np.mean(ch_r)) if ch_r else None,
            "rot_median_deg": float(np.median(ch_r)) if ch_r else None,
            "rot_under_20deg": float(np.mean(np.asarray(ch_r) < 20)) if ch_r else None,
            "t_mean_mm": float(np.mean(ch_t)) if ch_t else None,
            "reproj_mean_px": float(np.mean(ch_re)) if ch_re else None,
        },
        "pnp_oracle_identity": {
            "rot_mean_deg": float(np.mean(or_r)) if or_r else None,
            "rot_median_deg": float(np.median(or_r)) if or_r else None,
            "rot_under_20deg": float(np.mean(np.asarray(or_r) < 20)) if or_r else None,
            "t_mean_mm": float(np.mean(or_t)) if or_t else None,
            "reproj_mean_px": float(np.mean(or_re)) if or_re else None,
        },
        "pnp_gt_corners": {
            "rot_mean_deg": float(np.mean(gt_r)) if gt_r else None,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
