#!/usr/bin/env python3
"""Calibrate per-corner reliability on real crops (frame-grouped 5-fold)."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from infer_crop_pose import load_corner_model
from run_video_cube_overlay import run_corners
from soft_face_temporal_v2 import rule_reliability


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--manifest",
        type=Path,
        default=Path("data/03_network/bb8_b9_label_contract_v1/real_only_manifest.jsonl"),
    )
    p.add_argument(
        "--corner-ckpt",
        type=Path,
        default=Path("data/04_train/corner_heatmap_v3_b8_12a_from11a/best.pt"),
    )
    p.add_argument(
        "--output",
        type=Path,
        default=Path("data/05_test/stages/STAGE-B9_1_temporal_trial/reliability_calibration.json"),
    )
    p.add_argument("--device", type=str, default="0")
    return p.parse_args()


def load_records(path: Path):
    rows = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        rows.append(json.loads(line))
    return rows


def main():
    args = parse_args()
    records = load_records(args.manifest)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ckpt, has_vis = load_corner_model(str(args.corner_ckpt), device)
    decoder = "local_softargmax"

    X, y, groups = [], [], []
    for r in records:
        img_path = Path(r.get("crop_image") or r.get("image") or r.get("crop") or r.get("path") or "")
        if not img_path.is_absolute():
            cand = Path(img_path)
            if not cand.exists():
                continue
            img_path = cand
        if not img_path.exists():
            continue
        gt = r.get("corners_2d_crop") or r.get("corners_2d") or r.get("corners")
        valid = r.get("supervision_mask") or r.get("corner_valid") or r.get("visibility")
        if gt is None:
            continue
        gt = np.asarray(gt, dtype=np.float64).reshape(-1, 2)
        if len(gt) < 8:
            continue
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        if img.shape[0] != 256 or img.shape[1] != 256:
            img = cv2.resize(img, (256, 256))
        c256, peak, conf, vis, margin, ent = run_corners(
            model, device, img, decoder=decoder, has_vis=has_vis, return_hm_feats=True
        )
        vis8 = vis if vis is not None else np.ones(8)
        if valid is None:
            valid = [1] * 8
        valid = np.asarray(valid, dtype=np.float64).reshape(-1)[:8]
        frame_id = str(r.get("frame_id") or r.get("frame") or img_path.stem)
        for i in range(8):
            if valid[i] < 0.5 or not np.isfinite(gt[i]).all():
                continue
            err = float(np.linalg.norm(c256[i] - gt[i]))
            label = 1 if err <= 10.0 else 0
            border = min(c256[i, 0], c256[i, 1], 255 - c256[i, 0], 255 - c256[i, 1]) / 128.0
            feat = [
                float(conf[i]),
                float(vis8[i]),
                float(margin[i]),
                float(ent[i]),
                float(np.clip(border, 0, 1)),
                float(min(conf[i], vis8[i])),
            ]
            X.append(feat)
            y.append(label)
            groups.append(frame_id)

    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.int64)
    groups = np.asarray(groups)
    out = {
        "n_samples": int(len(y)),
        "n_frames": int(len(set(groups.tolist()))),
        "pos_rate": float(y.mean()) if len(y) else None,
        "enabled": False,
        "auroc_mean": None,
        "feature_names": ["peak", "vis", "top2_margin", "entropy", "border", "min_peak_vis"],
    }
    if len(y) < 40 or len(set(groups.tolist())) < 5:
        out["reason"] = "too_few_samples"
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(out, indent=2) + "\n")
        print(json.dumps(out, indent=2))
        return 0

    gkf = GroupKFold(n_splits=5)
    aucs = []
    oof = np.zeros(len(y), dtype=np.float64)
    for tr, te in gkf.split(X, y, groups):
        clf = LogisticRegression(max_iter=200, class_weight="balanced")
        clf.fit(X[tr], y[tr])
        prob = clf.predict_proba(X[te])[:, 1]
        oof[te] = prob
        if len(np.unique(y[te])) > 1:
            aucs.append(float(roc_auc_score(y[te], prob)))
    auroc = float(np.mean(aucs)) if aucs else 0.0
    out["auroc_mean"] = auroc
    out["auroc_folds"] = aucs
    # top 20% reliability bucket PCK
    thr = np.percentile(oof, 80)
    top = oof >= thr
    out["top20_pck"] = float(y[top].mean()) if top.any() else None
    out["overall_pck"] = float(y.mean())
    # fit final on all
    clf = LogisticRegression(max_iter=200, class_weight="balanced")
    clf.fit(X, y)
    out["coef"] = clf.coef_[0].tolist()
    out["intercept"] = float(clf.intercept_[0])
    out["enabled"] = bool(auroc >= 0.65 and out["top20_pck"] is not None and out["top20_pck"] > out["overall_pck"])
    out["reason"] = "pass" if out["enabled"] else "auroc_or_top20_gate_fail_use_rule_scores"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2) + "\n")
    # simple plot
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(1, 1, figsize=(5, 4))
        ax.hist(oof[y == 1], bins=20, alpha=0.6, label="reliable")
        ax.hist(oof[y == 0], bins=20, alpha=0.6, label="unreliable")
        ax.set_title(f"reliability oof AUROC={auroc:.3f} enabled={out['enabled']}")
        ax.legend()
        fig.tight_layout()
        fig.savefig(args.output.with_name("VIEW_reliability_calibration.jpg"), dpi=120)
        plt.close(fig)
    except Exception as exc:  # noqa: BLE001
        out["plot_error"] = str(exc)
        args.output.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
