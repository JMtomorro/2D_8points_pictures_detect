#!/usr/bin/env python3
"""Fixed-protocol 2D corner compare across models (B8 iteration harness).

Always reports the same domains so each training change has an apples-to-apples
before/after table for the iteration log.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from infer_manifest_corners import main as _unused  # noqa: F401
from infer_crop_pose import ResNetFPNCornerNet, decode_argmax, decode_local_softargmax

import cv2
import torch


DOMAINS = [
    "real_adapt",
    "real_val",
    "real_final",
    "real_hard_b8",
    "real_hard_holdout",
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--tag", type=str, required=True)
    p.add_argument("--decoder", default="local_softargmax")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    return p.parse_args()


def metrics_for(rows: list[dict]) -> dict:
    if not rows:
        return {"n": 0}
    same, hung, non, p10, p25 = [], [], [], [], []
    n_valid = 0
    for r in rows:
        gt = np.asarray(r["gt"], dtype=np.float64)
        pr = np.asarray(r["pred"], dtype=np.float64)
        valid = np.asarray(r["valid"], dtype=bool) & np.isfinite(gt).all(axis=1)
        if valid.sum() == 0:
            continue
        d = np.linalg.norm(gt[valid] - pr[valid], axis=1)
        same.append(float(d.mean()))
        p10.extend((d < 10).tolist())
        p25.extend((d < 25).tolist())
        n_valid += int(valid.sum())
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
        "valid_corners": n_valid,
    }


def main() -> int:
    args = parse_args()
    device = torch.device(
        args.device if args.device != "cpu" and torch.cuda.is_available() else "cpu"
    )
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    cfg = ckpt.get("model_config", {}) if isinstance(ckpt, dict) else {}
    hm = int(cfg.get("heatmap_size", 64))
    decoder = args.decoder
    model = ResNetFPNCornerNet(hm).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(3, 1, 1)

    rows = [json.loads(l) for l in args.manifest.read_text().splitlines() if l.strip()]
    preds = []
    for r in rows:
        img = cv2.imread(str(r["crop_image"]), cv2.IMREAD_COLOR)
        if img is None:
            continue
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        if rgb.shape[0] != 256 or rgb.shape[1] != 256:
            rgb = cv2.resize(rgb, (256, 256))
        tensor = torch.from_numpy(rgb.transpose(2, 0, 1)).float().to(device) / 255.0
        tensor = ((tensor - mean) / std).unsqueeze(0)
        with torch.no_grad():
            logits = model(tensor)
            decode = (
                decode_local_softargmax
                if decoder.startswith("local_softargmax")
                else decode_argmax
            )
            pred = decode(logits)[0].cpu().numpy() * ((256 - 1) / (hm - 1))
        gt = np.asarray(r["corners_2d_crop"], dtype=np.float64)
        valid = np.asarray(r.get("corner_valid", [1] * 8), dtype=int)
        preds.append(
            {
                "sample_id": r.get("sample_id"),
                "domain": r.get("domain"),
                "gt": gt.tolist(),
                "pred": pred.tolist(),
                "valid": valid.tolist(),
            }
        )

    by_domain = {d: metrics_for([p for p in preds if p["domain"] == d]) for d in DOMAINS}
    by_domain["all_old"] = metrics_for(
        [p for p in preds if p["domain"] in ("real_adapt", "real_val", "real_final")]
    )
    out = {
        "tag": args.tag,
        "checkpoint": str(args.checkpoint),
        "manifest": str(args.manifest),
        "decoder": decoder,
        "by_domain": by_domain,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
