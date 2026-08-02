#!/usr/bin/env python3
"""Compare B8.12a raw vs soft face completion on real crops + short video stats."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/05_test"))

from infer_crop_pose import decode_local_softargmax, load_corner_model
from soft_face_complete import count_collapses, count_crossings, soft_face_complete


def run_net(model, device, crop_bgr, hm_size, has_vis):
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(3, 1, 1)
    rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    t = torch.from_numpy(rgb.transpose(2, 0, 1)).float().to(device) / 255.0
    t = (t - mean) / std
    with torch.no_grad():
        pred = model(t.unsqueeze(0))
        if isinstance(pred, tuple):
            logits, vis_logits = pred
            vis = torch.sigmoid(vis_logits)[0].cpu().numpy()
        else:
            logits = pred
            vis = np.ones(8, dtype=np.float64)
        corners_hm = decode_local_softargmax(logits)[0].cpu().numpy()
        peak = torch.sigmoid(logits)[0].amax(dim=(-1, -2)).cpu().numpy()
    h, w = crop_bgr.shape[:2]
    sx = (w - 1) / max(hm_size - 1, 1)
    sy = (h - 1) / max(hm_size - 1, 1)
    xy = np.stack([corners_hm[:, 0] * sx, corners_hm[:, 1] * sy], axis=1)
    return xy, peak.astype(np.float64), vis.astype(np.float64)


def visible_err(pred, gt, sup):
    errs = []
    for i in range(8):
        if int(sup[i]) != 1:
            continue
        if not np.isfinite(gt[i]).all():
            continue
        errs.append(float(np.linalg.norm(pred[i] - gt[i])))
    return errs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--manifest",
        type=Path,
        default=ROOT / "data/03_network/bb8_b9_label_contract_v1/real_only_manifest.jsonl",
    )
    ap.add_argument(
        "--ckpt",
        type=Path,
        default=ROOT / "data/04_train/corner_heatmap_v3_b8_12a_from11a/best.pt",
    )
    ap.add_argument("--device", default="cuda")
    ap.add_argument(
        "--out",
        type=Path,
        default=ROOT / "data/05_test/result/metrics/COMPARE_B9_soft_face_vs_raw.json",
    )
    args = ap.parse_args()

    device = args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu"
    model, ckpt, has_vis = load_corner_model(str(args.ckpt), device)
    hm = int(ckpt.get("model_config", {}).get("heatmap_size", 64))
    rows = [json.loads(l) for l in args.manifest.read_text().splitlines() if l.strip()]

    by = {}
    for domain in sorted({r["domain"] for r in rows}):
        by[domain] = {
            "raw": {"errs": [], "cross": 0, "collapse": 0, "n": 0},
            "soft": {"errs": [], "cross": 0, "collapse": 0, "n": 0, "applied": 0},
        }

    for r in rows:
        img = cv2.imread(r["crop_image"], cv2.IMREAD_COLOR)
        if img is None:
            continue
        xy, peak, vis = run_net(model, device, img, hm, has_vis)
        gt = np.full((8, 2), np.nan)
        am = r.get("corners_2d_amodal") or r.get("corners_2d_crop")
        for i in range(8):
            if am[i][0] is None:
                continue
            try:
                x, y = float(am[i][0]), float(am[i][1])
                if np.isfinite(x) and np.isfinite(y):
                    gt[i] = [x, y]
            except Exception:
                pass
        sup = r.get("supervision_mask") or r.get("corner_valid") or [1] * 8
        soft = soft_face_complete(xy, peak, vis)

        d = by[r["domain"]]
        d["raw"]["n"] += 1
        d["soft"]["n"] += 1
        d["raw"]["errs"].extend(visible_err(xy, gt, sup))
        d["soft"]["errs"].extend(visible_err(soft.corners, gt, sup))
        d["raw"]["cross"] += count_crossings(xy)
        d["soft"]["cross"] += count_crossings(soft.corners)
        d["raw"]["collapse"] += count_collapses(xy)
        d["soft"]["collapse"] += count_collapses(soft.corners)
        if soft.reason == "applied":
            d["soft"]["applied"] += 1

    def pack(bucket):
        e = np.asarray(bucket["errs"], dtype=np.float64)
        return {
            "n": bucket["n"],
            "vis_mean": float(e.mean()) if e.size else None,
            "vis_median": float(np.median(e)) if e.size else None,
            "pck@10": float((e <= 10).mean()) if e.size else None,
            "cross_sum": bucket["cross"],
            "collapse_sum": bucket["collapse"],
            "cross_per_inst": bucket["cross"] / max(bucket["n"], 1),
            "collapse_per_inst": bucket["collapse"] / max(bucket["n"], 1),
            **({"applied": bucket["applied"]} if "applied" in bucket else {}),
        }

    report = {
        "purpose": "B9 lite: soft face completion vs B8.12a raw on real crops",
        "ckpt": str(args.ckpt),
        "domains": {d: {"raw": pack(v["raw"]), "soft": pack(v["soft"])} for d, v in by.items()},
    }
    # overall real
    all_raw_e, all_soft_e = [], []
    raw_cross = soft_cross = raw_col = soft_col = n = applied = 0
    for v in by.values():
        all_raw_e.extend(v["raw"]["errs"])
        all_soft_e.extend(v["soft"]["errs"])
        raw_cross += v["raw"]["cross"]
        soft_cross += v["soft"]["cross"]
        raw_col += v["raw"]["collapse"]
        soft_col += v["soft"]["collapse"]
        n += v["raw"]["n"]
        applied += v["soft"]["applied"]
    ra, sa = np.asarray(all_raw_e), np.asarray(all_soft_e)
    report["overall_real"] = {
        "n": n,
        "applied": applied,
        "applied_ratio": applied / max(n, 1),
        "raw_vis_mean": float(ra.mean()) if ra.size else None,
        "soft_vis_mean": float(sa.mean()) if sa.size else None,
        "raw_pck10": float((ra <= 10).mean()) if ra.size else None,
        "soft_pck10": float((sa <= 10).mean()) if sa.size else None,
        "raw_cross_per": raw_cross / max(n, 1),
        "soft_cross_per": soft_cross / max(n, 1),
        "raw_collapse_per": raw_col / max(n, 1),
        "soft_collapse_per": soft_col / max(n, 1),
        "delta_vis_mean": float(sa.mean() - ra.mean()) if ra.size and sa.size else None,
        "delta_cross_per": (soft_cross - raw_cross) / max(n, 1),
        "delta_collapse_per": (soft_col - raw_col) / max(n, 1),
    }
    ov = report["overall_real"]
    if (
        ov["delta_vis_mean"] is not None
        and ov["delta_vis_mean"] <= 1.0
        and ov["delta_cross_per"] < 0
        and ov["delta_collapse_per"] <= 0
    ):
        report["verdict"] = "SOFT_FACE_HELPFUL"
    elif ov["delta_vis_mean"] is not None and ov["delta_vis_mean"] > 2.0:
        report["verdict"] = "SOFT_FACE_HURTS_VISIBLE"
    else:
        report["verdict"] = "SOFT_FACE_MIXED_OR_WEAK"
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({"out": str(args.out), "verdict": report["verdict"], "overall": report["overall_real"]}, indent=2))


if __name__ == "__main__":
    main()
