#!/usr/bin/env python3
"""Short-segment S9.3 video eval: p_heatmap vs p_offset vs T3.4 metrics file.

Does not promote. Writes COMPARE JSON + optional overlay mp4.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "03_network"))
sys.path.insert(0, str(ROOT / "scripts" / "05_test"))

from s9_temporal_model import (  # noqa: E402
    TemporalCornerNet,
    decode_center_offset,
    decode_heatmap_peaks,
)
from soft_face_complete import count_collapses, count_crossings  # noqa: E402

# BB8 topology (same as run_video_cube_overlay / schema 0–7)
EDGES = [
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 0),
    (4, 5),
    (5, 6),
    (6, 7),
    (7, 4),
    (0, 4),
    (1, 5),
    (2, 6),
    (3, 7),
]
CORNER_COLORS = [
    (0, 255, 255),
    (0, 200, 255),
    (0, 140, 255),
    (0, 80, 255),
    (80, 255, 80),
    (40, 220, 40),
    (255, 180, 0),
    (255, 80, 80),
]


def draw_bb8(vis, corners_full, edge_color, thickness=2, draw_ids=True):
    pts = np.asarray(corners_full, dtype=np.float64)
    for a, b in EDGES:
        pa = tuple(np.round(pts[a]).astype(int))
        pb = tuple(np.round(pts[b]).astype(int))
        cv2.line(vis, pa, pb, edge_color, thickness, cv2.LINE_AA)
    for i in range(8):
        p = tuple(np.round(pts[i]).astype(int))
        cv2.circle(vis, p, 5, CORNER_COLORS[i], -1, cv2.LINE_AA)
        cv2.circle(vis, p, 6, (0, 0, 0), 1, cv2.LINE_AA)
        if draw_ids:
            cv2.putText(
                vis,
                str(i),
                (p[0] + 6, p[1] - 6),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                CORNER_COLORS[i],
                1,
                cv2.LINE_AA,
            )


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--video", type=Path, default=Path("data/00_raw/test_video/head_left_rgb_raw.mp4"))
    p.add_argument("--detector", type=Path, default=Path("data/04_train/yolo_action4_b1c_mix/weights/best.pt"))
    p.add_argument("--s9-ckpt", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--start-frame", type=int, default=1139)
    p.add_argument("--max-frames", type=int, default=120)
    p.add_argument("--stride", type=int, default=2)
    p.add_argument("--t34-json", type=Path, default=None, help="Optional T3.4 VIEW_button_A.json for compare")
    p.add_argument("--write-video", action="store_true")
    p.add_argument(
        "--viz-mode",
        choices=["side_by_side", "heatmap", "offset", "both_overlay"],
        default="heatmap",
        help="Video layout. Default heatmap-only (currently stronger visually).",
    )
    p.add_argument("--corner-ema", type=float, default=0.0, help="0=off; else blend with prev corners in full frame")
    p.add_argument("--track-iou", action="store_true", help="Match detections to tracks by IoU instead of conf rank")
    p.add_argument("--draw-det", action="store_true", help="Draw YOLO xyxy boxes (pipeline still uses YOLO even if off)")
    p.add_argument(
        "--ema-adapt",
        action="store_true",
        help="Adaptive EMA: higher peak confidence → more weight on new frame (less lag)",
    )
    p.add_argument(
        "--fuse-prior",
        action="store_true",
        help="Plan §9.2 p_temporal: visibility-gated fuse of heatmap with mapped prior",
    )
    p.add_argument(
        "--adapt-alpha",
        action="store_true",
        help="Label-free: α from heatmap peak (+ prior disagreement), not visibility. Use with --fuse-prior.",
    )
    p.add_argument(
        "--no-label-gate-preset",
        action="store_true",
        help="REJECTED preset (lag). Kept for repro only.",
    )
    p.add_argument(
        "--learned-gate",
        action="store_true",
        help="S10 G2-lite: per-corner K from gate_mlp; fuse z with mapped prior. No EMA.",
    )
    return p.parse_args()


def box_iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    return inter / max(area_a + area_b - inter, 1e-6)


def assign_tracks(xyxys, confs, prev_boxes, use_iou=False, iou_thr=0.25):
    """Return list of (track_id, det_index). Prefer IoU to previous boxes when enabled."""
    if len(xyxys) == 0:
        return []
    order = list(np.argsort(-confs)[:2])
    if (not use_iou) or prev_boxes is None or all(b is None for b in prev_boxes):
        return [(ti, int(bi)) for ti, bi in enumerate(order)]

    used = set()
    assign = {}
    for ti, pb in enumerate(prev_boxes):
        if pb is None:
            continue
        best_j, best_iou = None, iou_thr
        for j in order:
            if j in used:
                continue
            iou = box_iou(pb, xyxys[j])
            if iou > best_iou:
                best_iou, best_j = iou, j
        if best_j is not None:
            assign[ti] = best_j
            used.add(best_j)
    free_slots = [ti for ti in range(2) if ti not in assign]
    free_dets = [j for j in order if j not in used]
    for ti, j in zip(free_slots, free_dets):
        assign[ti] = j
    return sorted([(ti, int(j)) for ti, j in assign.items()], key=lambda x: x[0])


# removed placeholder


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
    prior = np.concatenate([hm, rel], 0)[None]
    return torch.from_numpy(prior).to(device)


def corners_to_full(c256, box):
    xa, ya, xb, yb = box
    w, h = max(xb - xa, 1), max(yb - ya, 1)
    c = np.asarray(c256, dtype=np.float64)
    out = np.empty_like(c)
    out[:, 0] = xa + c[:, 0] / 256.0 * w
    out[:, 1] = ya + c[:, 1] / 256.0 * h
    return out


def main():
    args = parse_args()
    if args.no_label_gate_preset:
        args.fuse_prior = True
        args.adapt_alpha = True
        args.track_iou = True
        if float(args.corner_ema) <= 0:
            args.corner_ema = 0.25
        args.ema_adapt = True
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = TemporalCornerNet(64).to(device)
    ckpt = torch.load(args.s9_ckpt, map_location=device, weights_only=False)
    # strict=False: G1_vis ckpts lack gate_mlp; G2-lite has it
    missing, unexpected = model.load_state_dict(ckpt["model"], strict=False)
    if missing or unexpected:
        print("load_state_dict missing=", [m for m in missing if "gate" in m], "unexpected=", unexpected[:4])
    model.eval()
    mode = ckpt.get("mode", "unknown")

    det = YOLO(str(args.detector))
    cap = cv2.VideoCapture(str(args.video))
    writer = None
    stats = {
        "hm": {"cross": 0, "collapse": 0, "n": 0, "step": []},
        "off": {"cross": 0, "collapse": 0, "n": 0, "step": []},
    }
    prev_full = {"hm": [None, None], "off": [None, None]}
    prior_by_track = {0: None, 1: None}  # each hand keeps its own previous posterior
    prior_amp_by_track = {0: np.zeros(8), 1: np.zeros(8)}
    prev_boxes = [None, None]
    ema_corners = {"hm": [None, None], "off": [None, None]}

    fi = args.start_frame
    processed = 0
    while processed < args.max_frames:
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ok, frame = cap.read()
        if not ok:
            break
        results = det.predict(frame, verbose=False, conf=0.25, iou=0.5)
        boxes = results[0].boxes
        panel_hm = frame.copy() if args.write_video else None
        panel_off = frame.copy() if args.write_video else None
        if boxes is not None and len(boxes):
            confs = boxes.conf.cpu().numpy()
            xyxys = boxes.xyxy.cpu().numpy()
            pairs = assign_tracks(xyxys, confs, prev_boxes, use_iou=bool(args.track_iou))
            for ti, bi in pairs:
                crop, box = crop_pad(frame, xyxys[bi])
                rgb = to_tensor(crop, device)
                prior_corners = prior_by_track.get(ti)
                prior_amps = prior_amp_by_track.get(ti, np.zeros(8))
                if prior_corners is None:
                    prior = torch.zeros(1, 16, 64, 64, device=device)
                else:
                    xa, ya, xb, yb = box
                    w, h = max(xb - xa, 1), max(yb - ya, 1)
                    mapped = np.empty_like(prior_corners)
                    mapped[:, 0] = (prior_corners[:, 0] - xa) / w * 256.0
                    mapped[:, 1] = (prior_corners[:, 1] - ya) / h * 256.0
                    prior = render_prior16(mapped, prior_amps, device)
                with torch.no_grad():
                    outp = model(rgb, prior)
                hm = decode_heatmap_peaks(outp["heatmap"])[0].cpu().numpy()
                off = decode_center_offset(outp["center"], outp["offset"])[0].cpu().numpy()
                vis = torch.sigmoid(outp["visibility"])[0].cpu().numpy()

                # plan §9.2 / S10 G2-lite learned gate (no EMA)
                if (args.fuse_prior or args.learned_gate) and prior_corners is not None:
                    xa, ya, xb, yb = box
                    w, h = max(xb - xa, 1.0), max(yb - ya, 1.0)
                    mapped = np.empty_like(hm)
                    mapped[:, 0] = (prior_corners[:, 0] - xa) / w * 256.0
                    mapped[:, 1] = (prior_corners[:, 1] - ya) / h * 256.0
                    if args.learned_gate and hasattr(model, "gate_logits") and "g" in outp:
                        peak = torch.sigmoid(outp["heatmap"]).amax(dim=(-1, -2))[0]
                        dist_px = np.linalg.norm(hm - mapped, axis=1).astype(np.float32)
                        dist = torch.from_numpy(dist_px / 256.0).to(device)
                        k = torch.sigmoid(model.gate_logits(outp["g"], peak.unsqueeze(0), dist.unsqueeze(0)))[
                            0
                        ].detach().cpu().numpy()
                        # large jump → trust measurement (matches train dm>40 → K*)
                        k = np.where(dist_px > 35.0, 1.0, k)
                        k = np.clip(k, 0.05, 0.98)[:, None]
                        hm = k * hm + (1.0 - k) * mapped
                    elif args.adapt_alpha:
                        pk = torch.sigmoid(outp["heatmap"]).amax(dim=(-1, -2))[0].cpu().numpy()
                        dist = np.linalg.norm(hm - mapped, axis=1)
                        alpha = 0.15 + 0.80 * np.clip((pk - 0.20) / 0.55, 0.0, 1.0)
                        snap = (pk > 0.45) & (dist > 18.0)
                        alpha = np.where(snap, np.maximum(alpha, 0.85), alpha)
                        weak = pk < 0.25
                        alpha = np.where(weak, np.minimum(alpha, 0.35), alpha)
                        alpha = np.clip(alpha, 0.05, 0.95)[:, None]
                        hm = alpha * hm + (1.0 - alpha) * mapped
                    elif args.fuse_prior:
                        alpha = np.clip(vis, 0.05, 0.95)[:, None]
                        hm = alpha * hm + (1.0 - alpha) * mapped

                for name, c256 in [("hm", hm), ("off", off)]:
                    full = corners_to_full(c256, box)
                    # EMA in full-frame coordinates to reduce flicker
                    a = float(args.corner_ema)
                    if args.ema_adapt and a > 0:
                        # peak confidence proxy from visibility + heatmap peak mass
                        pk = float(torch.sigmoid(outp["heatmap"]).amax(dim=(-1, -2)).mean().cpu())
                        # map pk~0.2..0.8 → blend toward new (less lag when confident)
                        a = float(np.clip(a + 0.35 * (pk - 0.35), 0.20, 0.75))
                    if a > 0 and ema_corners[name][ti] is not None:
                        full = a * full + (1.0 - a) * ema_corners[name][ti]
                    ema_corners[name][ti] = full
                    # map smoothed full back to crop for metrics/draw consistency
                    xa, ya, xb, yb = box
                    w, h = max(xb - xa, 1.0), max(yb - ya, 1.0)
                    c_smooth = np.empty_like(c256)
                    c_smooth[:, 0] = (full[:, 0] - xa) / w * 256.0
                    c_smooth[:, 1] = (full[:, 1] - ya) / h * 256.0
                    if name == "hm":
                        hm = c_smooth
                    else:
                        off = c_smooth

                    stats[name]["cross"] += count_crossings(c_smooth)
                    stats[name]["collapse"] += count_collapses(c_smooth, thr=8.0)
                    stats[name]["n"] += 1
                    prev = prev_full[name][ti] if ti < len(prev_full[name]) else None
                    if prev is not None and prev.shape == full.shape:
                        step = np.linalg.norm(full - prev, axis=1).mean()
                        stats[name]["step"].append(float(step))
                    prev_full[name][ti] = full

                if args.viz_mode == "offset":
                    prior_by_track[ti] = corners_to_full(off, box)
                else:
                    prior_by_track[ti] = corners_to_full(hm, box)
                prior_amp_by_track[ti] = np.clip(vis, 0.05, 1.0)
                prev_boxes[ti] = [float(v) for v in xyxys[bi]]

                if panel_hm is not None:
                    if args.draw_det:
                        x1, y1, x2, y2 = [int(v) for v in xyxys[bi]]
                        cv2.rectangle(panel_hm, (x1, y1), (x2, y2), (255, 255, 0), 2)
                        cv2.rectangle(panel_off, (x1, y1), (x2, y2), (255, 255, 0), 2)
                        cv2.putText(
                            panel_hm,
                            f"YOLO t{ti} {float(confs[bi]):.2f}",
                            (x1, max(20, y1 - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.7,
                            (255, 255, 0),
                            2,
                            cv2.LINE_AA,
                        )
                    draw_bb8(panel_hm, corners_to_full(hm, box), edge_color=(0, 220, 0), thickness=2)
                    draw_bb8(panel_off, corners_to_full(off, box), edge_color=(0, 140, 255), thickness=2)

        if args.write_video:
            def _scale(im, max_w=1600):
                h, w = im.shape[:2]
                if w <= max_w:
                    return im
                s = max_w / float(w)
                return cv2.resize(im, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)

            def _label(panel, title, col):
                cv2.putText(
                    panel,
                    title,
                    (24, 48),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.4,
                    col,
                    3,
                    cv2.LINE_AA,
                )
                return panel

            mode = args.viz_mode
            if mode == "heatmap":
                title = "p_temporal BB8" if args.fuse_prior else "heatmap BB8"
                visf = _scale(_label(panel_hm, title, (0, 220, 0)))
            elif mode == "offset":
                visf = _scale(_label(panel_off, "offset BB8", (0, 140, 255)))
            elif mode == "both_overlay":
                vis = frame.copy()
                # redraw overlay on one panel for optional compare
                # (panels already have draws; re-copy from labeled panels is messy — use hm as base)
                visf = _scale(_label(panel_hm, "hm(green)+off(orange)", (255, 255, 255)))
                # note: both already drawn only on their panels; for true overlay regenerate below if needed
            else:
                _label(panel_hm, "heatmap BB8", (0, 220, 0))
                _label(panel_off, "offset BB8", (0, 140, 255))
                visf = np.hstack([_scale(panel_hm, 1280), _scale(panel_off, 1280)])

            hh, ww = visf.shape[:2]
            if hh % 2 or ww % 2:
                visf = visf[: hh - (hh % 2), : ww - (ww % 2)]
            if writer is None:
                h, w = visf.shape[:2]
                writer = cv2.VideoWriter(
                    str(out / "VIEW_s9_short.mp4"),
                    cv2.VideoWriter_fourcc(*"mp4v"),
                    15.0,
                    (w, h),
                )
            writer.write(visf)

        fi += args.stride
        processed += 1

    cap.release()
    if writer is not None:
        writer.release()
        # Remux to H.264 so Cursor / browsers can play (OpenCV mp4v often fails in IDE).
        raw = out / "VIEW_s9_short.mp4"
        tmp = out / "VIEW_s9_short.h264.tmp.mp4"
        import subprocess

        try:
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-i",
                    str(raw),
                    "-c:v",
                    "libx264",
                    "-pix_fmt",
                    "yuv420p",
                    "-preset",
                    "fast",
                    "-crf",
                    "23",
                    "-movflags",
                    "+faststart",
                    "-an",
                    str(tmp),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            tmp.replace(raw)
        except Exception:
            if tmp.exists():
                tmp.unlink()

    def pack(s):
        n = max(s["n"], 1)
        steps = np.asarray(s["step"], dtype=np.float64) if s["step"] else np.array([0.0])
        return {
            "n": s["n"],
            "cross_per_inst": s["cross"] / n,
            "collapse_per_inst": s["collapse"] / n,
            "step_mean": float(steps.mean()),
            "step_p95": float(np.percentile(steps, 95)) if len(steps) else None,
        }

    compare = {
        "mode": ckpt.get("mode", "unknown"),
        "viz_mode": args.viz_mode,
        "corner_ema": args.corner_ema,
        "ema_adapt": bool(args.ema_adapt),
        "fuse_prior": bool(args.fuse_prior),
        "adapt_alpha": bool(args.adapt_alpha),
        "learned_gate": bool(args.learned_gate),
        "no_label_gate_preset": bool(args.no_label_gate_preset),
        "track_iou": bool(args.track_iou),
        "draw_det": bool(args.draw_det),
        "s9_ckpt": str(args.s9_ckpt),
        "segment": {
            "start_frame": args.start_frame,
            "max_frames": args.max_frames,
            "stride": args.stride,
        },
        "p_heatmap": pack(stats["hm"]),
        "p_offset": pack(stats["off"]),
    }
    if args.t34_json and args.t34_json.exists():
        t = json.loads(args.t34_json.read_text())
        compare["p_T34"] = {
            k: t.get(k)
            for k in [
                "cross_per_inst",
                "collapse_per_inst",
                "step_norm_p95",
                "corner_step_mean",
                "meshes_drawn",
            ]
        }
    (out / "COMPARE_s9_short.json").write_text(json.dumps(compare, indent=2) + "\n")
    print(json.dumps(compare, indent=2))


if __name__ == "__main__":
    main()
