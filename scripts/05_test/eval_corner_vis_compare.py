#!/usr/bin/env python3
"""Compare plain / visibility corner checkpoints on real_only_manifest."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(Path(__file__).resolve().parent))
from infer_crop_pose import decode_local_softargmax, load_corner_model


def metrics_for(gt, pr, valid):
    mask = valid.astype(bool) & np.isfinite(gt).all(1)
    if not mask.any():
        return None
    d = np.linalg.norm(gt[mask] - pr[mask], axis=1)
    cost = np.linalg.norm(gt[:, None, :] - pr[None, :, :], axis=2)
    vi = np.where(mask)[0]
    sub = cost[np.ix_(vi, vi)]
    ri, ci = linear_sum_assignment(sub)
    return {
        "same": float(d.mean()),
        "hung": float(sub[ri, ci].mean()),
        "non": 0.0 if np.array_equal(ri, ci) else 1.0,
        "p10": float((d < 10).mean()),
        "n_valid": int(mask.sum()),
    }


def eval_ckpt(path: Path, rows: list[dict], vis_thresh: float = 0.5):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ckpt, has_vis = load_corner_model(str(path), device)
    hm = int(ckpt.get("model_config", {}).get("heatmap_size", 64))
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(3, 1, 1)
    by = {}
    vis_stats = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
    for r in rows:
        img = cv2.imread(str(r["crop_image"]))
        if img is None:
            continue
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        if rgb.shape[:2] != (256, 256):
            rgb = cv2.resize(rgb, (256, 256))
        t = ((torch.from_numpy(rgb.transpose(2, 0, 1)).float().to(device) / 255 - mean) / std).unsqueeze(0)
        with torch.no_grad():
            out = model(t)
            if has_vis:
                logits, vis_logits = out
                vis_prob = torch.sigmoid(vis_logits)[0].cpu().numpy()
            else:
                logits = out
                vis_prob = None
            peaks = decode_local_softargmax(logits)[0].cpu().numpy() * ((256 - 1) / (hm - 1))
        gt = np.asarray(r["corners_2d_crop"], float)
        valid = np.asarray(r.get("corner_valid", [1] * 8), int)
        m = metrics_for(gt, peaks, valid)
        if m is None:
            continue
        dom = r.get("domain", "?")
        by.setdefault(dom, []).append(m)
        if vis_prob is not None:
            gt_v = valid.astype(bool) & np.isfinite(gt).all(1)
            # For visibility GT: use corner_valid as labeled visibility.
            pr_v = vis_prob >= vis_thresh
            # Align length
            for j in range(8):
                g = bool(valid[j])
                p = bool(pr_v[j])
                if g and p:
                    vis_stats["tp"] += 1
                elif (not g) and p:
                    vis_stats["fp"] += 1
                elif g and (not p):
                    vis_stats["fn"] += 1
                else:
                    vis_stats["tn"] += 1
    out = {}
    for d, items in by.items():
        out[d] = {
            "n": len(items),
            "mean": float(np.mean([x["same"] for x in items])),
            "hung": float(np.mean([x["hung"] for x in items])),
            "non": float(np.mean([x["non"] for x in items])),
            "pck10": float(np.mean([x["p10"] for x in items])),
        }
    tot = sum(vis_stats.values())
    if tot:
        out["_visibility"] = {
            **vis_stats,
            "acc": (vis_stats["tp"] + vis_stats["tn"]) / tot,
            "precision": vis_stats["tp"] / max(vis_stats["tp"] + vis_stats["fp"], 1),
            "recall": vis_stats["tp"] / max(vis_stats["tp"] + vis_stats["fn"], 1),
            "has_vis": has_vis,
        }
    else:
        out["_visibility"] = {"has_vis": has_vis}
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--ckpts", nargs="+", required=True, help="name=path pairs")
    args = p.parse_args()
    rows = [
        json.loads(l)
        for l in args.manifest.read_text().splitlines()
        if l.strip()
    ]
    result = {}
    print(f"{'ckpt':12} {'domain':22} {'mean':>7} {'nonid':>7} {'pck10':>7}")
    for item in args.ckpts:
        name, path = item.split("=", 1)
        m = eval_ckpt(Path(path), rows)
        result[name] = m
        for d, v in sorted(m.items()):
            if d.startswith("_"):
                continue
            if not str(d).startswith("real"):
                continue
            print(
                f"{name:12} {d:22} {v['mean']:7.1f} {v['non']*100:6.1f}% {v['pck10']*100:6.1f}%"
            )
        vis = m.get("_visibility", {})
        if vis.get("has_vis"):
            print(
                f"{name:12} {'VIS':22} acc={vis['acc']*100:5.1f}% "
                f"P={vis['precision']*100:5.1f}% R={vis['recall']*100:5.1f}%"
            )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print("wrote", args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
