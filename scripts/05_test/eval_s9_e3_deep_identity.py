#!/usr/bin/env python3
"""Deep-line identity + short-video compare for locked E3 knife only.

Reports same-id PCK (priority-1) then short-segment structure (gate only).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "03_network"))
sys.path.insert(0, str(ROOT / "scripts" / "05_test"))

from s9_temporal_model import (  # noqa: E402
    TemporalCornerNet,
    decode_center_offset,
    decode_heatmap_peaks,
)


def load_jsonl(p: Path):
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]


def render_prior16(corners, amps, size=64):
    hm = np.zeros((8, size, size), dtype=np.float32)
    scale = size / 256.0
    yy, xx = np.mgrid[0:size, 0:size]
    corners = np.asarray(corners, dtype=np.float64)
    amps = np.asarray(amps, dtype=np.float64)
    for i in range(8):
        a = float(amps[i])
        if a <= 1e-6:
            continue
        x, y = float(corners[i, 0]) * scale, float(corners[i, 1]) * scale
        hm[i] = a * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * 2.4**2))
    rel = np.stack([np.full((size, size), float(a), np.float32) for a in amps], 0)
    return np.concatenate([hm, rel], 0)


def to_rgb_tensor(path, device):
    im = cv2.imread(path)
    im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
    im = cv2.resize(im, (256, 256))
    x = torch.from_numpy(im).permute(2, 0, 1).float()[None].to(device) / 255.0
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    return (x - mean) / std


def load_s9(ckpt: Path, device):
    model = TemporalCornerNet().to(device)
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(ck["model"] if isinstance(ck, dict) and "model" in ck else ck, strict=False)
    model.eval()
    return model


def eval_identity(model, rows, device, mode_prior="val"):
    errs_hm, errs_off = [], []
    p5 = p10 = p20 = 0
    p5o = p10o = p20o = 0
    n = 0
    per_corner = {i: [] for i in range(8)}
    with torch.no_grad():
        for r in rows:
            if not Path(r["abs_path"]).exists():
                continue
            rgb = to_rgb_tensor(r["abs_path"], device)
            corners = np.nan_to_num(np.asarray(r["corners_2d"], np.float64), nan=128.0)
            mask = np.asarray(r.get("supervision_mask") or [1] * 8, np.float64)
            vis = np.asarray(r.get("visibility") or [1] * 8, np.float64)
            if r.get("prev_corners_2d") is not None:
                prior = render_prior16(r["prev_corners_2d"], r.get("prev_visibility") or vis)
            else:
                prior = np.zeros((16, 64, 64), np.float32)
            prior_t = torch.from_numpy(prior)[None].to(device)
            out = model(rgb, prior_t)
            pred_hm = decode_heatmap_peaks(out["heatmap"])[0].cpu().numpy()
            pred_off = decode_center_offset(out["center"], out["offset"])[0].cpu().numpy()
            for i in range(8):
                if mask[i] < 0.5:
                    continue
                d1 = float(np.linalg.norm(pred_hm[i] - corners[i]))
                d2 = float(np.linalg.norm(pred_off[i] - corners[i]))
                errs_hm.append(d1)
                errs_off.append(d2)
                per_corner[i].append(d1)
                p5 += int(d1 <= 5)
                p10 += int(d1 <= 10)
                p20 += int(d1 <= 20)
                p5o += int(d2 <= 5)
                p10o += int(d2 <= 10)
                p20o += int(d2 <= 20)
                n += 1
    if n == 0:
        return {}
    return {
        "n": n,
        "hm": {
            "mean": float(np.mean(errs_hm)),
            "median": float(np.median(errs_hm)),
            "pck5": p5 / n,
            "pck10": p10 / n,
            "pck20": p20 / n,
        },
        "off": {
            "mean": float(np.mean(errs_off)),
            "median": float(np.median(errs_off)),
            "pck5": p5o / n,
            "pck10": p10o / n,
            "pck20": p20o / n,
        },
        "per_corner_hm_mean": {str(i): float(np.mean(v)) if v else None for i, v in per_corner.items()},
    }


def eval_b812a_heatmap(ckpt: Path, rows, device):
    """Legacy B8.12a heatmap-only same-id on crops (no PriorEncoder path)."""
    model = TemporalCornerNet().to(device)
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    state = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
    model.load_backbone_from_b812a(state)
    model.eval()
    errs = []
    p5 = p10 = p20 = n = 0
    with torch.no_grad():
        for r in rows:
            if not Path(r["abs_path"]).exists():
                continue
            rgb = to_rgb_tensor(r["abs_path"], device)
            # IMPORTANT: bypass PriorEncoder AND randomly-init fuse; B8 head sat on FPN feat
            feat = model.backbone(rgb)
            hm = model.head_corner(feat)
            hm = torch.nn.functional.interpolate(hm, size=(64, 64), mode="bilinear", align_corners=True)
            pred = decode_heatmap_peaks(hm)[0].cpu().numpy()
            corners = np.nan_to_num(np.asarray(r["corners_2d"], np.float64), nan=128.0)
            mask = np.asarray(r.get("supervision_mask") or [1] * 8, np.float64)
            for i in range(8):
                if mask[i] < 0.5:
                    continue
                d = float(np.linalg.norm(pred[i] - corners[i]))
                errs.append(d)
                p5 += int(d <= 5)
                p10 += int(d <= 10)
                p20 += int(d <= 20)
                n += 1
    if n == 0:
        return {}
    return {
        "n": n,
        "mean": float(np.mean(errs)),
        "median": float(np.median(errs)),
        "pck5": p5 / n,
        "pck10": p10 / n,
        "pck20": p20 / n,
        "note": "backbone+head_corner only; PriorEncoder bypassed",
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--val", type=Path, required=True)
    ap.add_argument("--e3-ckpt", type=Path, required=True)
    ap.add_argument("--prev-e3-ckpt", type=Path, default=None)
    ap.add_argument("--b812a", type=Path, default=Path("data/04_train/corner_heatmap_v3_b8_12a_from11a/best.pt"))
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = load_jsonl(args.val)
    # amodal-only subset for honest identity
    amo = [r for r in rows if r.get("source") in {"amodal_v1", "amodal"} or "amodal" in str(r.get("source", ""))]
    if not amo:
        amo = rows

    out = {
        "protocol": "priority-1 same-id on val (prefer amodal)",
        "val_n_all": len(rows),
        "val_n_eval": len(amo),
        "B8.12a_heatmap": eval_b812a_heatmap(args.b812a, amo, device),
        "E3_deep": eval_identity(load_s9(args.e3_ckpt, device), amo, device),
    }
    if args.prev_e3_ckpt and args.prev_e3_ckpt.exists():
        out["E3_prev_thick_offfocus"] = eval_identity(load_s9(args.prev_e3_ckpt, device), amo, device)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
