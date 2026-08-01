#!/usr/bin/env python3
"""Evaluate Plan A geometric identity assignment vs raw heatmap peaks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from geo_assign_corners import geo_assign_corners
from infer_crop_pose import ResNetFPNCornerNet, decode_argmax, decode_local_softargmax


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument(
        "--corners-3d",
        type=Path,
        default=Path(
            "data/02_synthetic/train_structured_action4_v5_dual/models/bbox_corners_mm.json"
        ),
    )
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--decoder", default="local_softargmax")
    p.add_argument("--geo-conf-thresh", type=float, default=0.35)
    p.add_argument("--device", default="cuda")
    return p.parse_args()


def metrics(rows):
    if not rows:
        return {"n": 0}
    same, hung, non, p10, p25 = [], [], [], [], []
    for r in rows:
        gt = np.asarray(r["gt"], float)
        pr = np.asarray(r["pred"], float)
        valid = np.asarray(r["valid"], bool) & np.isfinite(gt).all(axis=1)
        if valid.sum() == 0:
            continue
        d = np.linalg.norm(gt[valid] - pr[valid], axis=1)
        same.append(float(d.mean()))
        p10.extend((d < 10).tolist())
        p25.extend((d < 25).tolist())
        cost = np.linalg.norm(gt[:, None, :] - pr[None, :, :], axis=2)
        vi = np.where(valid)[0]
        sub = cost[np.ix_(vi, vi)]
        ri, ci = linear_sum_assignment(sub)
        hung.append(float(sub[ri, ci].mean()))
        non.append(0.0 if np.array_equal(ri, ci) else 1.0)
    return {
        "n": len(same),
        "same_id_mean_px": float(np.mean(same)) if same else None,
        "hungarian_mean_px": float(np.mean(hung)) if hung else None,
        "non_id": float(np.mean(non)) if non else None,
        "pck@10": float(np.mean(p10)) if p10 else None,
        "pck@25": float(np.mean(p25)) if p25 else None,
    }


def main():
    args = parse_args()
    device = torch.device(
        args.device if args.device != "cpu" and torch.cuda.is_available() else "cpu"
    )
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    hm = int(ckpt.get("model_config", {}).get("heatmap_size", 64))
    model = ResNetFPNCornerNet(hm).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    corners_3d = np.asarray(json.loads(args.corners_3d.read_text())["corners"], float)
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(3, 1, 1)

    rows = [json.loads(l) for l in args.manifest.read_text().splitlines() if l.strip()]
    buckets = {
        "raw": [],
        "geo_reorder": [],
        "geo_rigid": [],
        "geo_snap": [],
        "geo_hybrid": [],
    }
    by_domain = {k: {} for k in buckets}

    for r in rows:
        img = cv2.imread(str(r["crop_image"]), cv2.IMREAD_COLOR)
        if img is None:
            continue
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        if rgb.shape[:2] != (256, 256):
            rgb = cv2.resize(rgb, (256, 256))
        tensor = torch.from_numpy(rgb.transpose(2, 0, 1)).float().to(device) / 255.0
        tensor = ((tensor - mean) / std).unsqueeze(0)
        with torch.no_grad():
            logits = model(tensor)
            decode = (
                decode_local_softargmax
                if args.decoder.startswith("local_softargmax")
                else decode_argmax
            )
            peaks = decode(logits)[0].cpu().numpy() * ((256 - 1) / (hm - 1))
            conf = torch.sigmoid(logits).amax(dim=(-1, -2))[0].cpu().numpy()
        gt = np.asarray(r["corners_2d_crop"], float)
        valid = np.asarray(r.get("corner_valid", [1] * 8), int)
        domain = r.get("domain", "unknown")
        preds = {"raw": peaks}
        for mode in ("reorder", "rigid", "snap", "hybrid"):
            ga = geo_assign_corners(
                peaks, conf, corners_3d, conf_thresh=args.geo_conf_thresh, mode=mode
            )
            preds[f"geo_{mode}"] = ga.corners_2d
        for name, pred in preds.items():
            item = {
                "domain": domain,
                "gt": gt.tolist(),
                "pred": np.asarray(pred).tolist(),
                "valid": valid.tolist(),
            }
            buckets[name].append(item)

    out = {"checkpoint": str(args.checkpoint), "methods": {}}
    for name, items in buckets.items():
        out["methods"][name] = {"all": metrics(items), "by_domain": {}}
        domains = sorted({i["domain"] for i in items})
        for d in domains:
            out["methods"][name]["by_domain"][d] = metrics(
                [i for i in items if i["domain"] == d]
            )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n")
    # compact print
    print(f"{'method':12} {'domain':18} {'mean':>8} {'pck10':>8} {'nonid':>8}")
    for name in buckets:
        for d, m in out["methods"][name]["by_domain"].items():
            if not str(d).startswith("real"):
                continue
            print(
                f"{name:12} {d:18} {m.get('same_id_mean_px') or 0:8.2f} "
                f"{(m.get('pck@10') or 0)*100:7.1f}% {(m.get('non_id') or 0)*100:7.1f}%"
            )
    print("wrote", args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
