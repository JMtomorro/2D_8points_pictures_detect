#!/usr/bin/env python3
"""Fair shell: same H1-accepted boxes; compare B8.12a(+soft-face) vs G1_vis(+optional gate).

No EMA. Uses FINAL_H1_hyst.jsonl draw=True instances as the shared acceptance set.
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

from s9_temporal_model import TemporalCornerNet, decode_heatmap_peaks  # noqa: E402
from soft_face_complete import count_collapses, count_crossings, soft_face_complete  # noqa: E402
from infer_crop_pose import decode_local_softargmax, load_corner_model  # noqa: E402


def crop_pad(frame, xyxy, pad=1.20):
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = map(float, xyxy)
    bw, bh = max(x2 - x1, 1.0), max(y2 - y1, 1.0)
    cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    side = max(bw, bh) * pad
    xa, ya = int(cx - 0.5 * side), int(cy - 0.5 * side)
    xb, yb = int(cx + 0.5 * side), int(cy + 0.5 * side)
    xa, ya = max(0, xa), max(0, ya)
    xb, yb = min(w, xb), min(h, yb)
    crop = cv2.resize(frame[ya:yb, xa:xb], (256, 256))
    return crop, [xa, ya, xb, yb]


def to_tensor(crop_bgr, device):
    im = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    x = torch.from_numpy(im).permute(2, 0, 1).float()[None].to(device) / 255.0
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    return (x - mean) / std


def render_prior16(corners, amps, device, size=64):
    hm = np.zeros((8, size, size), dtype=np.float32)
    scale = size / 256.0
    yy, xx = np.mgrid[0:size, 0:size]
    corners = np.asarray(corners, dtype=np.float64)
    amps = np.asarray(amps, dtype=np.float64)
    for i in range(8):
        a = float(amps[i])
        if a <= 1e-6:
            continue
        x = float(corners[i, 0]) * scale
        y = float(corners[i, 1]) * scale
        hm[i] = a * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * 2.4**2))
    rel = np.stack([np.full((size, size), float(a), np.float32) for a in amps], 0)
    return torch.from_numpy(np.concatenate([hm, rel], 0)[None]).to(device)


def corners_to_full(c256, box):
    xa, ya, xb, yb = box
    w, h = max(xb - xa, 1), max(yb - ya, 1)
    c = np.asarray(c256, dtype=np.float64)
    out = np.empty_like(c)
    out[:, 0] = xa + c[:, 0] / 256.0 * w
    out[:, 1] = ya + c[:, 1] / 256.0 * h
    return out


def summarize(stats):
    n = max(stats["n"], 1)
    steps = stats["step"]
    return {
        "n": stats["n"],
        "cross_per_inst": stats["cross"] / n,
        "collapse_per_inst": stats["collapse"] / n,
        "step_mean": float(np.mean(steps)) if steps else None,
        "step_p95": float(np.percentile(steps, 95)) if steps else None,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", type=Path, default=Path("data/00_raw/test_video/head_left_rgb_raw.mp4"))
    ap.add_argument(
        "--h1-telemetry",
        type=Path,
        default=Path(
            "data/05_test/stages/STAGE-B9_1_temporal_trial/S9_0_family_hyst/H1_hyst/FINAL_H1_hyst.jsonl"
        ),
    )
    ap.add_argument("--s9-ckpt", type=Path, required=True)
    ap.add_argument(
        "--b812a",
        type=Path,
        default=Path("data/04_train/corner_heatmap_v3_b8_12a_from11a/best.pt"),
    )
    ap.add_argument("--start-frame", type=int, default=1139)
    ap.add_argument("--max-frames", type=int, default=120)
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--learned-gate", action="store_true")
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # H1 accepted boxes in segment
    rows = []
    for line in args.h1_telemetry.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if not r.get("draw"):
            continue
        fi = int(r["frame_idx"])
        if fi < args.start_frame or fi >= args.start_frame + args.max_frames:
            continue
        rows.append(r)
    rows.sort(key=lambda r: (int(r["frame_idx"]), int(r.get("track_id") or 0)))
    # subsample by stride on unique frames (not start_frame parity — H1 may only draw even/odd)
    if args.stride > 1:
        kept_fi = set()
        uniq = []
        for r in rows:
            fi = int(r["frame_idx"])
            if fi not in kept_fi:
                uniq.append(fi)
                kept_fi.add(fi)
        keep = set(uniq[:: args.stride])
        rows = [r for r in rows if int(r["frame_idx"]) in keep]

    s9 = TemporalCornerNet(64).to(device)
    ck = torch.load(args.s9_ckpt, map_location="cpu", weights_only=False)
    s9.load_state_dict(ck["model"] if isinstance(ck, dict) and "model" in ck else ck, strict=False)
    s9.eval()

    b8, _, _ = load_corner_model(args.b812a, device)

    cap = cv2.VideoCapture(str(args.video))
    stats = {
        "b8_raw": {"cross": 0, "collapse": 0, "n": 0, "step": []},
        "b8_softface": {"cross": 0, "collapse": 0, "n": 0, "step": []},
        "s9": {"cross": 0, "collapse": 0, "n": 0, "step": []},
    }
    prev_full = {"b8_raw": {}, "b8_softface": {}, "s9": {}}
    prior_by_track = {}
    prior_amp = {}

    for r in rows:
        fi = int(r["frame_idx"])
        tid = int(r.get("track_id") or 0)
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ok, frame = cap.read()
        if not ok:
            continue
        crop, box = crop_pad(frame, r["xyxy"])
        rgb = to_tensor(crop, device)

        # B8.12a
        with torch.no_grad():
            out_b8 = b8(rgb)
            logits = out_b8[0] if isinstance(out_b8, (tuple, list)) else out_b8
            if isinstance(logits, dict):
                logits = logits["heatmap"]
            c_b8 = decode_local_softargmax(logits)[0].cpu().numpy()
            _, _, hh, ww = logits.shape
            c_b8 = c_b8 * np.array([256.0 / ww, 256.0 / hh], dtype=np.float64)
        sf_out = soft_face_complete(c_b8.copy(), e_temporal=0.0, version="v1")
        c_sf = np.asarray(sf_out.corners, dtype=np.float64)

        # S9 / G1_vis
        prev = prior_by_track.get(tid)
        if prev is None:
            prior = torch.zeros(1, 16, 64, 64, device=device)
            mapped = None
        else:
            xa, ya, xb, yb = box
            w, h = max(xb - xa, 1.0), max(yb - ya, 1.0)
            mapped = np.empty_like(prev)
            mapped[:, 0] = (prev[:, 0] - xa) / w * 256.0
            mapped[:, 1] = (prev[:, 1] - ya) / h * 256.0
            prior = render_prior16(mapped, prior_amp.get(tid, np.ones(8)), device)
        with torch.no_grad():
            out = s9(rgb, prior)
            hm = decode_heatmap_peaks(out["heatmap"])[0].cpu().numpy()
            vis = torch.sigmoid(out["visibility"])[0].cpu().numpy()
            if args.learned_gate and mapped is not None and hasattr(s9, "gate_logits"):
                peak = torch.sigmoid(out["heatmap"]).amax(dim=(-1, -2))
                dist_px = np.linalg.norm(hm - mapped, axis=1).astype(np.float32)
                dist = torch.from_numpy((dist_px / 256.0).astype(np.float32)).to(device)[None]
                k = torch.sigmoid(s9.gate_logits(out["g"], peak, dist))[0].cpu().numpy()
                k = np.where(dist_px > 35.0, 1.0, k)
                k = np.clip(k, 0.05, 0.98)[:, None]
                hm = k * hm + (1.0 - k) * mapped
        prior_by_track[tid] = corners_to_full(hm, box)
        prior_amp[tid] = np.clip(vis, 0.05, 1.0)

        for name, c256 in [("b8_raw", c_b8), ("b8_softface", c_sf), ("s9", hm)]:
            full = corners_to_full(c256, box)
            stats[name]["cross"] += count_crossings(c256)
            stats[name]["collapse"] += count_collapses(c256, thr=8.0)
            stats[name]["n"] += 1
            key = (fi, tid)
            # step vs previous frame same track
            prevs = prev_full[name]
            # find last for tid
            last = None
            for (pf, pt), arr in prevs.items():
                if pt == tid and pf < fi:
                    if last is None or pf > last[0]:
                        last = (pf, arr)
            if last is not None:
                stats[name]["step"].append(float(np.linalg.norm(full - last[1], axis=1).mean()))
            prev_full[name][(fi, tid)] = full

    report = {
        "segment": {
            "start_frame": args.start_frame,
            "max_frames": args.max_frames,
            "stride": args.stride,
        },
        "n_h1_accepted": len(rows),
        "s9_ckpt": str(args.s9_ckpt),
        "learned_gate": bool(args.learned_gate),
        "note": "Shared H1 draw boxes; B8.12a local_softargmax ± soft-face vs S9 measurement. No EMA.",
        "metrics": {k: summarize(v) for k, v in stats.items()},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
