#!/usr/bin/env python3
"""S10 Phase0: zero-prior / GT-prior / causal closed-loop same-ID on amodal sequences.

Uses amodal_v1 rows with sequence_id + frame_idx + xyxy_frame.
Causal mode feeds the model's own previous prediction (mapped crop→full→crop).
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "03_network"))

from s9_temporal_model import TemporalCornerNet, decode_heatmap_peaks  # noqa: E402


def load_jsonl(p: Path):
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]


def crop_to_full(corners_256, xyxy):
    xa, ya, xb, yb = [float(v) for v in xyxy]
    w = max(xb - xa, 1.0)
    h = max(yb - ya, 1.0)
    c = np.asarray(corners_256, dtype=np.float64)
    full = np.empty_like(c)
    full[:, 0] = xa + c[:, 0] / 256.0 * w
    full[:, 1] = ya + c[:, 1] / 256.0 * h
    return full


def full_to_crop(corners_full, xyxy):
    xa, ya, xb, yb = [float(v) for v in xyxy]
    w = max(xb - xa, 1.0)
    h = max(yb - ya, 1.0)
    c = np.asarray(corners_full, dtype=np.float64)
    out = np.empty_like(c)
    out[:, 0] = (c[:, 0] - xa) / w * 256.0
    out[:, 1] = (c[:, 1] - ya) / h * 256.0
    return out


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
    if im is None:
        raise FileNotFoundError(path)
    im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
    im = cv2.resize(im, (256, 256))
    x = torch.from_numpy(im).permute(2, 0, 1).float()[None].to(device) / 255.0
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    return (x - mean) / std


def load_model(ckpt: Path, device):
    model = TemporalCornerNet().to(device)
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(ck["model"] if isinstance(ck, dict) and "model" in ck else ck, strict=False)
    model.eval()
    return model


def summarize(errs):
    if not errs:
        return {}
    a = np.asarray(errs, dtype=np.float64)
    return {
        "n": int(len(a)),
        "mean": float(a.mean()),
        "median": float(np.median(a)),
        "pck5": float(np.mean(a <= 5)),
        "pck10": float(np.mean(a <= 10)),
        "pck20": float(np.mean(a <= 20)),
    }


def eval_mode(model, rows_by_seq, device, mode: str):
    """mode: zero | gt | causal"""
    errs = []
    with torch.no_grad():
        for seq_id, items in rows_by_seq.items():
            items = sorted(items, key=lambda r: int(r["frame_idx"]))
            prev_pred_full = None
            prev_xyxy = None
            prev_vis = None
            for r in items:
                path = r.get("abs_path") or r.get("crop_image")
                if not path or not Path(path).exists():
                    continue
                gt = np.asarray(r.get("corners_2d_amodal") or r.get("corners_2d"), dtype=np.float64)
                mask = np.asarray(r.get("supervision_mask") or [1] * 8, dtype=np.float64)
                vis = np.asarray(r.get("visibility") or [1] * 8, dtype=np.float64)
                xyxy = r.get("xyxy_frame")

                if mode == "zero":
                    prior = np.zeros((16, 64, 64), np.float32)
                elif mode == "gt":
                    # nearest previous GT mapped into current crop
                    # find previous item in sequence
                    idx = items.index(r)
                    if idx == 0 or xyxy is None:
                        prior = np.zeros((16, 64, 64), np.float32)
                    else:
                        prev = items[idx - 1]
                        prev_c = np.asarray(prev.get("corners_2d_amodal") or prev.get("corners_2d"), dtype=np.float64)
                        prev_box = prev.get("xyxy_frame")
                        if prev_box is None:
                            prior = np.zeros((16, 64, 64), np.float32)
                        else:
                            mapped = full_to_crop(crop_to_full(prev_c, prev_box), xyxy)
                            prior = render_prior16(mapped, prev.get("visibility") or vis)
                else:  # causal
                    if prev_pred_full is None or xyxy is None or prev_xyxy is None:
                        prior = np.zeros((16, 64, 64), np.float32)
                    else:
                        mapped = full_to_crop(prev_pred_full, xyxy)
                        prior = render_prior16(mapped, prev_vis if prev_vis is not None else vis)

                rgb = to_rgb_tensor(path, device)
                prior_t = torch.from_numpy(prior)[None].to(device)
                out = model(rgb, prior_t)
                pred = decode_heatmap_peaks(out["heatmap"])[0].cpu().numpy()
                for i in range(8):
                    if mask[i] < 0.5:
                        continue
                    errs.append(float(np.linalg.norm(pred[i] - gt[i])))

                if xyxy is not None:
                    prev_pred_full = crop_to_full(pred, xyxy)
                    prev_xyxy = xyxy
                    prev_vis = vis
    return summarize(errs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--amodal", type=Path, default=Path("data/03_network/bb8_s9_amodal_sequence_v1/amodal_v1/all.jsonl"))
    ap.add_argument("--val-manifest", type=Path, default=Path("data/03_network/bb8_s9_amodal_sequence_v1/s9_3_manifest/val_with_seq_prior.jsonl"))
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--tag", type=str, default="model")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--split", choices=["val_seqs", "all_amodal"], default="val_seqs")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(args.ckpt, device)
    amodal = load_jsonl(args.amodal)

    if args.split == "val_seqs":
        val = load_jsonl(args.val_manifest)
        val_paths = {r["abs_path"] for r in val}
        # also match by sequence frames present in val
        val_sf = {
            (str(r["sequence_id"]), int(r["frame_idx"]))
            for r in val
            if r.get("sequence_id") is not None and r.get("frame_idx") is not None
        }
        rows = []
        for r in amodal:
            path = r.get("abs_path") or r.get("crop_image")
            sf = (str(r.get("sequence_id")), int(r["frame_idx"])) if r.get("frame_idx") is not None else None
            if path in val_paths or (sf is not None and sf in val_sf):
                rr = dict(r)
                rr["abs_path"] = path
                rows.append(rr)
    else:
        rows = []
        for r in amodal:
            rr = dict(r)
            rr["abs_path"] = r.get("abs_path") or r.get("crop_image")
            rows.append(rr)

    by_seq = defaultdict(list)
    for r in rows:
        if r.get("sequence_id") is None or r.get("frame_idx") is None:
            continue
        if not r.get("xyxy_frame"):
            continue
        by_seq[str(r["sequence_id"])].append(r)

    report = {
        "tag": args.tag,
        "ckpt": str(args.ckpt),
        "device": str(device),
        "split": args.split,
        "n_rows": len(rows),
        "n_sequences": len(by_seq),
        "seq_lengths": {k: len(v) for k, v in by_seq.items()},
        "modes": {},
    }
    for mode in ("zero", "gt", "causal"):
        report["modes"][mode] = eval_mode(model, by_seq, device, mode)

    z = report["modes"].get("zero") or {}
    g = report["modes"].get("gt") or {}
    c = report["modes"].get("causal") or {}
    report["deltas"] = {
        "gt_minus_zero_mean": (g.get("mean") - z.get("mean")) if g and z else None,
        "causal_minus_gt_mean": (c.get("mean") - g.get("mean")) if c and g else None,
        "gt_minus_zero_pck10": (g.get("pck10") - z.get("pck10")) if g and z else None,
        "causal_minus_gt_pck10": (c.get("pck10") - g.get("pck10")) if c and g else None,
    }
    report["readout"] = {
        "prior_helps_if_gt_better_than_zero": bool(g and z and (g.get("mean", 9e9) < z.get("mean", 0))),
        "exposure_gap_if_causal_worse_than_gt": bool(c and g and (c.get("mean", 0) > g.get("mean", 9e9) + 0.5)),
        "note": "Large causal−GT gap ⇒ need scheduled sampling / wrong-prior (G2). Small GT−zero gap ⇒ prior underused.",
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({"tag": args.tag, "modes": report["modes"], "deltas": report["deltas"]}, indent=2))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
