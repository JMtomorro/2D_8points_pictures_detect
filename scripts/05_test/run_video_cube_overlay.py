#!/usr/bin/env python3
"""Dual-hand video overlay: detect → 2D corners → BB8 wireframe (+ light temporal EMA).

Primary acceptance (STAGE-B8 / teacher freeze): 2D corner detection only.
PnP / reproj-gate is optional diagnostic — not required for main delivery.

Usage:
  source scripts/activate_hccepose.sh
  python scripts/05_test/run_video_cube_overlay.py \
    --video data/00_raw/test_video/head_left_rgb_raw.mp4 \
    --detector data/04_train/yolo_action4_b1c_mix/weights/best.pt \
    --corner-ckpt data/04_train/corner_heatmap_v2_resnet_b3b_geo/best.pt \
    --corner-decoder local_softargmax \
    --crop-padding 1.20 \
    --draw-mode corners \
    --output data/05_test/result/video/VIEW_B8_corners_2d_full.mp4 \
    --stride 2 --max-frames 2000 --ema 0.55
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault(
    "YOLO_CONFIG_DIR",
    str(Path(__file__).resolve().parents[2] / "data" / "05_test" / "_runtime" / "ultralytics"),
)

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from infer_crop_pose import (
    ResNetFPNCornerNet,
    ResNetFPNCornerVisNet,
    decode_argmax,
    decode_local_softargmax,
    load_corner_model,
)
from geo_assign_corners import geo_assign_corners
from soft_face_complete import count_collapses, count_crossings, soft_face_complete
from soft_face_temporal_v2 import (
    TrackTemporalState,
    fuse_temporal_v2,
    heatmap_features,
)
from ref_shape_prior import RefShapeBank


EDGES = [
    (0, 1), (1, 2), (2, 3), (3, 0),
    (4, 5), (5, 6), (6, 7), (7, 4),
    (0, 4), (1, 5), (2, 6), (3, 7),
]
COLORS = [
    (0, 255, 255),
    (0, 200, 255),
    (0, 140, 255),
    (0, 80, 255),
    (80, 255, 80),
    (40, 220, 40),
    (255, 180, 0),
    (255, 80, 80),
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--video", type=Path, required=True)
    p.add_argument("--detector", type=Path, required=True)
    p.add_argument("--corner-ckpt", type=Path, required=True)
    p.add_argument(
        "--corners-3d",
        type=Path,
        default=Path(
            "data/02_synthetic/train_structured_action4_v5_dual/models/bbox_corners_mm.json"
        ),
        help="Object-frame BB8 corners; required for geo_* draw modes",
    )
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--crop-padding", type=float, default=1.20)
    p.add_argument("--device", type=str, default="0")
    p.add_argument("--stride", type=int, default=2, help="Process every Nth frame")
    p.add_argument("--max-frames", type=int, default=240, help="Processed-frame budget")
    p.add_argument("--start-frame", type=int, default=0)
    p.add_argument("--ema", type=float, default=0.55, help="0=off, else blend corners with prev")
    p.add_argument(
        "--box-ema",
        type=float,
        default=0.0,
        help="EMA on detector xyxy before crop (0=off). Stabilizes float without corner EMA.",
    )
    p.add_argument(
        "--corner-decoder",
        choices=["checkpoint", "argmax", "local_softargmax"],
        default="local_softargmax",
    )
    p.add_argument(
        "--draw-mode",
        choices=["corners", "pnp_gate", "geo_rigid", "geo_reorder", "geo_snap", "geo_hybrid"],
        default="corners",
        help="corners=raw peaks; geo_*=Plan A geometric identity assignment",
    )
    p.add_argument("--geo-conf-thresh", type=float, default=0.35)
    p.add_argument("--reproj-gate", type=float, default=45.0, help="Only for draw-mode=pnp_gate")
    p.add_argument(
        "--vis-thresh",
        type=float,
        default=0.5,
        help="Visibility threshold used by --vis-draw-mode gate/soft",
    )
    p.add_argument(
        "--soft-face",
        action="store_true",
        help="B9 soft-face (default version v1 frozen delivery)",
    )
    p.add_argument(
        "--soft-face-version",
        choices=["v1", "v1.1", "v1.2", "v1.3", "v1.4"],
        default="v1.4",
        help="v1.4=current delivery; v1=previous freeze; others=failed candidates",
    )
    p.add_argument(
        "--soft-face-e-temporal",
        type=float,
        default=0.0,
        help="Blend factor for previous stretch e (v1 freeze used 0)",
    )
    p.add_argument(
        "--temporal-structure",
        choices=["off", "t2", "t3", "t3.1", "t3.2", "t3.3", "t3.4", "causal_v2", "offline_v2"],
        default="off",
        help="B9.1 selective temporal fusion; t3.4=t3.3+fixed ref shape prior",
    )
    p.add_argument(
        "--telemetry-jsonl",
        type=Path,
        default=None,
        help="Optional per-instance JSONL telemetry (does not change coords by itself)",
    )
    p.add_argument(
        "--save-raw-corners",
        action="store_true",
        help="Include raw crop corners in telemetry rows",
    )
    p.add_argument(
        "--reliability-calib",
        type=Path,
        default=None,
        help="Optional reliability_calibration.json (logistic weights)",
    )
    p.add_argument(
        "--det-evidence-gate",
        action="store_true",
        help="Re-rank/filter YOLO boxes by corner heatmap evidence (anti-tablecloth)",
    )
    p.add_argument(
        "--det-evidence-topk",
        type=int,
        default=5,
        help="YOLO candidates to score when --det-evidence-gate is on",
    )
    p.add_argument(
        "--det-evidence-min-peak",
        type=float,
        default=0.40,
        help="Reject det if mean corner peak below this (after crop)",
    )
    p.add_argument(
        "--det-evidence-min-score",
        type=float,
        default=0.18,
        help="Reject det if 0.45*det_conf+0.55*peak_mean below this",
    )
    p.add_argument(
        "--ref-bank",
        type=Path,
        default=None,
        help="Fixed numbered reference bank JSON (required for t3.4)",
    )
    p.add_argument(
        "--family-hysteresis",
        choices=["off", "h1", "h2"],
        default="off",
        help="S9.0 candidate-family hysteresis: h1=0.03/0.06/2, h2=0.03/0.08/2",
    )
    p.add_argument(
        "--vis-draw-mode",
        choices=["gate", "all", "soft"],
        default="all",
        help=(
            "gate=hide low-vis corners (demo only); "
            "all=always draw 8 peaks (assessment default); "
            "soft=draw all 8, dim low-vis"
        ),
    )
    p.add_argument("--out-width", type=int, default=1280, help="0 keeps native width")
    return p.parse_args()


def _box_area_ok(xyxy, frame_hw, min_side=48.0, max_frac=0.55) -> bool:
    h, w = frame_hw
    x1, y1, x2, y2 = [float(v) for v in xyxy]
    bw, bh = max(x2 - x1, 1.0), max(y2 - y1, 1.0)
    if min(bw, bh) < min_side:
        return False
    if bw * bh > max_frac * float(w * h):
        return False
    ar = bw / bh
    if ar < 0.35 or ar > 2.8:
        return False
    return True


def rank_dets_by_corner_evidence(
    frame,
    dets: list[dict],
    corner_net,
    device,
    *,
    crop_padding: float,
    decoder: str,
    has_vis: bool,
    min_peak: float,
    min_score: float,
    keep_n: int = 2,
) -> tuple[list[dict], int]:
    """Score YOLO boxes with a cheap corner forward; drop cloth-like FPs."""
    h, w = frame.shape[:2]
    scored = []
    rejected = 0
    for d in dets:
        xyxy = d["xyxy"]
        if not _box_area_ok(xyxy, (h, w)):
            rejected += 1
            continue
        crop, _meta = square_crop_from_xyxy(frame, xyxy, crop_padding)
        _c, peak, conf, vis, top2_m, ent = run_corners(
            corner_net,
            device,
            crop,
            decoder=decoder,
            has_vis=has_vis,
            return_hm_feats=True,
        )
        peak_mean = float(np.mean(conf))
        det_conf = float(d["conf"])
        score = 0.45 * det_conf + 0.55 * peak_mean
        if peak_mean < min_peak or score < min_score:
            rejected += 1
            continue
        nd = dict(d)
        nd["peak_mean"] = peak_mean
        nd["evidence_score"] = score
        nd["cached_corners"] = np.asarray(_c, dtype=np.float64)
        nd["cached_peak"] = float(peak)
        nd["cached_conf"] = np.asarray(conf, dtype=np.float64)
        nd["cached_vis"] = None if vis is None else np.asarray(vis, dtype=np.float64)
        nd["cached_top2_m"] = None if top2_m is None else np.asarray(top2_m, dtype=np.float64)
        nd["cached_ent"] = None if ent is None else np.asarray(ent, dtype=np.float64)
        scored.append(nd)
    scored.sort(key=lambda x: -float(x["evidence_score"]))
    return scored[:keep_n], rejected


def square_crop_from_xyxy(image, xyxy, padding, out_size=256):
    h, w = image.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in xyxy]
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    side = max(max(x2 - x1, y2 - y1) * padding, 8.0)
    x0 = int(round(cx - side / 2))
    y0 = int(round(cy - side / 2))
    x1i = x0 + int(round(side))
    y1i = y0 + int(round(side))
    pad_l, pad_t = max(0, -x0), max(0, -y0)
    pad_r, pad_b = max(0, x1i - w), max(0, y1i - h)
    work = image
    if any(v > 0 for v in (pad_l, pad_t, pad_r, pad_b)):
        work = cv2.copyMakeBorder(
            image, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_CONSTANT, value=(0, 0, 0)
        )
        x0 += pad_l
        y0 += pad_t
        x1i += pad_l
        y1i += pad_t
    crop = cv2.resize(work[y0:y1i, x0:x1i], (out_size, out_size))
    origin_x = float(x0 - pad_l)
    origin_y = float(y0 - pad_t)
    scale = out_size / side
    meta = {
        "xyxy": [x1, y1, x2, y2],
        "origin_xy": [origin_x, origin_y],
        "side": side,
        "scale_to_256": scale,
    }
    return crop, meta


def crop_to_full(corners_256: np.ndarray, meta: dict) -> np.ndarray:
    scale = float(meta["scale_to_256"])
    ox, oy = meta["origin_xy"]
    out = corners_256.astype(np.float64).copy()
    out[:, 0] = out[:, 0] / scale + ox
    out[:, 1] = out[:, 1] / scale + oy
    return out


def run_corners(
    model,
    device,
    crop_bgr,
    decoder="local_softargmax",
    has_vis=False,
    return_hm_feats: bool = False,
):
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(3, 1, 1)
    rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    tensor = torch.from_numpy(rgb.transpose(2, 0, 1)).float().to(device) / 255.0
    tensor = ((tensor - mean) / std).unsqueeze(0)
    with torch.no_grad():
        out = model(tensor)
        if has_vis or isinstance(out, tuple):
            logits, vis_logits = out
            vis_prob = torch.sigmoid(vis_logits)[0].cpu().numpy()
        else:
            logits = out
            vis_prob = None
        decode = (
            decode_local_softargmax
            if decoder.startswith("local_softargmax")
            else decode_argmax
        )
        corners_hm = decode(logits)[0].cpu().numpy()
        prob = torch.sigmoid(logits)[0]
        conf = prob.amax(dim=(-1, -2)).cpu().numpy()
        peak = float(conf.mean())
        margin = entropy = None
        if return_hm_feats:
            margin, entropy = heatmap_features(prob.cpu().numpy())
    hm = int(logits.shape[-1])
    corners_256 = corners_hm * ((256 - 1) / max(hm - 1, 1))
    base = (
        corners_256,
        peak,
        conf.astype(np.float64),
        None if vis_prob is None else vis_prob.astype(np.float64),
    )
    if return_hm_feats:
        return (*base, margin, entropy)
    return base


def _load_reliability_calib(path: Path | None):
    if path is None or not path.exists():
        return None
    data = json.loads(path.read_text())
    if not data.get("enabled", False):
        return None
    return data


def _calibrated_reliability(calib: dict | None, peaks, vis, margin, entropy, corners) -> np.ndarray | None:
    if calib is None:
        return None
    coef = np.asarray(calib.get("coef"), dtype=np.float64)
    intercept = float(calib.get("intercept", 0.0))
    if coef.shape[0] < 6:
        return None
    peaks = np.asarray(peaks, dtype=np.float64)
    vis = np.asarray(vis, dtype=np.float64)
    margin = np.asarray(margin if margin is not None else np.zeros(8), dtype=np.float64)
    entropy = np.asarray(entropy if entropy is not None else np.zeros(8), dtype=np.float64)
    corners = np.asarray(corners, dtype=np.float64)
    out = np.zeros(8, dtype=np.float64)
    for i in range(8):
        border = min(corners[i, 0], corners[i, 1], 255 - corners[i, 0], 255 - corners[i, 1]) / 128.0
        feat = np.array(
            [
                peaks[i],
                vis[i],
                margin[i],
                entropy[i],
                float(np.clip(border, 0, 1)),
                float(min(peaks[i], vis[i])),
            ],
            dtype=np.float64,
        )
        z = float(intercept + coef @ feat)
        out[i] = 1.0 / (1.0 + np.exp(-z))
    return out


def solve_pnp(corners_2d, corners_3d, crop_size=256):
    fx = 600.0 * crop_size / 640.0
    fy = 600.0 * crop_size / 480.0
    c = (crop_size - 1) / 2.0
    K = np.array([[fx, 0, c], [0, fy, c], [0, 0, 1]], dtype=np.float64)
    ok, rvec, tvec = cv2.solvePnP(
        corners_3d, corners_2d, K, np.zeros(5), flags=cv2.SOLVEPNP_EPNP
    )
    if not ok:
        return False, None, None, 1e9
    ok, rvec, tvec = cv2.solvePnP(
        corners_3d, corners_2d, K, np.zeros(5), rvec, tvec, True, flags=cv2.SOLVEPNP_ITERATIVE
    )
    proj, _ = cv2.projectPoints(corners_3d, rvec, tvec, K, np.zeros(5))
    reproj = float(np.linalg.norm(proj.reshape(-1, 2) - corners_2d, axis=1).mean())
    return True, rvec, tvec, reproj


def _blend_color(color, alpha: float):
    a = float(np.clip(alpha, 0.0, 1.0))
    return tuple(int(round(c * a + 40 * (1.0 - a))) for c in color)


def draw_wireframe(
    vis,
    corners_full,
    color=(0, 255, 255),
    thickness=2,
    draw_ids=True,
    visible=None,
    soft_alpha=None,
):
    pts = np.asarray(corners_full, dtype=np.float64)
    if soft_alpha is not None:
        alpha = np.asarray(soft_alpha, dtype=np.float64)
        for a, b in EDGES:
            ea = float(min(alpha[a], alpha[b]))
            if ea < 0.15:
                continue
            pa = (int(round(pts[a, 0])), int(round(pts[a, 1])))
            pb = (int(round(pts[b, 0])), int(round(pts[b, 1])))
            cv2.line(
                vis,
                pa,
                pb,
                _blend_color(color, 0.35 + 0.65 * ea),
                max(1, thickness - (0 if ea >= 0.5 else 1)),
                cv2.LINE_AA,
            )
        for i, (x, y) in enumerate(pts):
            a = float(alpha[i])
            if a < 0.12:
                continue
            c = _blend_color(COLORS[i % 8], 0.35 + 0.65 * a)
            cv2.circle(vis, (int(round(x)), int(round(y))), 4, c, -1, cv2.LINE_AA)
            if draw_ids:
                cv2.putText(
                    vis,
                    str(i),
                    (int(round(x)) + 3, int(round(y)) - 3),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.4,
                    c,
                    1,
                    cv2.LINE_AA,
                )
        return

    if visible is None:
        visible = np.ones(len(pts), dtype=bool)
    else:
        visible = np.asarray(visible, dtype=bool)
    for a, b in EDGES:
        if not (visible[a] and visible[b]):
            continue
        pa = (int(round(pts[a, 0])), int(round(pts[a, 1])))
        pb = (int(round(pts[b, 0])), int(round(pts[b, 1])))
        cv2.line(vis, pa, pb, color, thickness, cv2.LINE_AA)
    for i, (x, y) in enumerate(pts):
        if not visible[i]:
            continue
        c = COLORS[i % 8]
        cv2.circle(vis, (int(round(x)), int(round(y))), 4, c, -1, cv2.LINE_AA)
        if draw_ids:
            cv2.putText(
                vis,
                str(i),
                (int(round(x)) + 3, int(round(y)) - 3),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                c,
                1,
                cv2.LINE_AA,
            )


class TrackEMA:
    """Up to 2 tracks with center-distance association + optional corner EMA.

    Association avoids the old failure mode where a lone right-hand detection is
    forced into the left slot by x-sorting and inherits the wrong history.
    """

    def __init__(
        self,
        alpha: float,
        max_center_dist: float = 280.0,
        box_alpha: float = 0.0,
    ):
        self.alpha = float(alpha)
        self.box_alpha = float(box_alpha)
        self.max_center_dist = float(max_center_dist)
        self.prev_corners: list[np.ndarray | None] = [None, None]
        self.prev_centers: list[np.ndarray | None] = [None, None]
        self.prev_xyxy: list[np.ndarray | None] = [None, None]

    @staticmethod
    def _center(corners: np.ndarray) -> np.ndarray:
        return np.asarray(corners, dtype=np.float64).mean(axis=0)

    @staticmethod
    def _box_center(xyxy: np.ndarray) -> np.ndarray:
        xyxy = np.asarray(xyxy, dtype=np.float64)
        return 0.5 * (xyxy[:2] + xyxy[2:])

    def associate_boxes(self, dets: list[dict]) -> list[dict | None]:
        """Associate raw detections into 2 tracks using box centers."""
        slots: list[dict | None] = [None, None]
        used: set[int] = set()
        for ti in range(2):
            pc = self.prev_centers[ti]
            if pc is None and self.prev_xyxy[ti] is not None:
                pc = self._box_center(self.prev_xyxy[ti])
            if pc is None:
                continue
            best_j, best_d = None, 1e18
            for j, d in enumerate(dets):
                if j in used:
                    continue
                c = self._box_center(d["xyxy"])
                dist = float(np.linalg.norm(c - pc))
                if dist < best_d:
                    best_d, best_j = dist, j
            if best_j is not None and best_d <= self.max_center_dist:
                slots[ti] = dets[best_j]
                used.add(best_j)
        leftovers = [d for j, d in enumerate(dets) if j not in used]
        leftovers.sort(key=lambda d: 0.5 * (d["xyxy"][0] + d["xyxy"][2]))
        for d in leftovers:
            for ti in range(2):
                if slots[ti] is None:
                    slots[ti] = d
                    break
        return slots

    def associate_boxes_strict(self, dets: list[dict]) -> list[dict | None]:
        """T3.1: adaptive jump gate to reduce tablecloth teleports."""
        slots: list[dict | None] = [None, None]
        used: set[int] = set()
        for ti in range(2):
            pc = self.prev_centers[ti]
            prev = self.prev_xyxy[ti]
            if pc is None and prev is not None:
                pc = self._box_center(prev)
            if pc is None:
                continue
            if prev is not None:
                diag = float(np.hypot(prev[2] - prev[0], prev[3] - prev[1]))
                max_d = max(120.0, min(self.max_center_dist, 0.65 * diag))
            else:
                max_d = self.max_center_dist
            best_j, best_d = None, 1e18
            for j, d in enumerate(dets):
                if j in used:
                    continue
                c = self._box_center(d["xyxy"])
                dist = float(np.linalg.norm(c - pc))
                if dist < best_d:
                    best_d, best_j = dist, j
            if best_j is not None and best_d <= max_d:
                slots[ti] = dets[best_j]
                used.add(best_j)
        leftovers = [d for j, d in enumerate(dets) if j not in used]
        leftovers.sort(key=lambda d: 0.5 * (d["xyxy"][0] + d["xyxy"][2]))
        for d in leftovers:
            for ti in range(2):
                if slots[ti] is not None:
                    continue
                pc = self.prev_centers[ti]
                if pc is not None:
                    c = self._box_center(d["xyxy"])
                    dist = float(np.linalg.norm(c - pc))
                    prev = self.prev_xyxy[ti]
                    diag = (
                        float(np.hypot(prev[2] - prev[0], prev[3] - prev[1]))
                        if prev is not None
                        else 400.0
                    )
                    if dist > 0.85 * diag and float(d.get("conf", 0)) < 0.55:
                        continue
                slots[ti] = d
                break
        return slots

    def smooth_xyxy(self, slots: list[dict | None]) -> list[dict | None]:
        """EMA on detection boxes before cropping (stabilizes float from det jitter)."""
        out: list[dict | None] = [None, None]
        for i, d in enumerate(slots):
            if d is None:
                self.prev_xyxy[i] = None
                if self.prev_corners[i] is None:
                    self.prev_centers[i] = None
                out[i] = None
                continue
            xyxy = np.asarray(d["xyxy"], dtype=np.float64)
            if self.box_alpha <= 0 or self.prev_xyxy[i] is None:
                sm = xyxy.copy()
            else:
                sm = self.box_alpha * xyxy + (1.0 - self.box_alpha) * self.prev_xyxy[i]
            self.prev_xyxy[i] = sm
            self.prev_centers[i] = self._box_center(sm)
            nd = dict(d)
            nd["xyxy"] = sm
            out[i] = nd
        return out

    def associate_dets(self, dets: list[dict]) -> list[dict | None]:
        """Map current detections into 2 track slots by nearest previous center."""
        return self.associate_boxes(dets)

    def associate(self, dets: list[dict]) -> list[np.ndarray | None]:
        """Backward-compatible: return associated corners_full slots."""
        return [
            (d["corners_full"] if d is not None and "corners_full" in d else None)
            for d in self.associate_dets(dets)
        ]

    def update(self, slots: list[np.ndarray | None]) -> list[np.ndarray | None]:
        out: list[np.ndarray | None] = [None, None]
        for i, cur in enumerate(slots):
            if cur is None:
                self.prev_corners[i] = None
                self.prev_centers[i] = None
                out[i] = None
                continue
            if self.alpha <= 0 or self.prev_corners[i] is None:
                sm = cur.copy()
            else:
                sm = self.alpha * cur + (1.0 - self.alpha) * self.prev_corners[i]
            self.prev_corners[i] = sm
            self.prev_centers[i] = self._center(sm)
            out[i] = sm
        return out


def main() -> int:
    args = parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)

    need_3d = args.draw_mode in (
        "pnp_gate",
        "geo_rigid",
        "geo_reorder",
        "geo_snap",
        "geo_hybrid",
    )
    if need_3d:
        if args.corners_3d is None or not args.corners_3d.exists():
            raise SystemExit(f"--draw-mode {args.draw_mode} requires --corners-3d")
        corners_3d = np.asarray(
            json.loads(args.corners_3d.read_text())["corners"], dtype=np.float64
        )
    else:
        corners_3d = None
    geo_mode = {
        "geo_rigid": "rigid",
        "geo_reorder": "reorder",
        "geo_snap": "snap",
        "geo_hybrid": "hybrid",
    }.get(args.draw_mode)

    det = YOLO(str(args.detector))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    corner_net, ckpt, has_vis = load_corner_model(str(args.corner_ckpt), device)
    model_cfg = ckpt.get("model_config", {}) if isinstance(ckpt, dict) else {}
    heatmap_size = int(model_cfg.get("heatmap_size", 64))
    decoder = args.corner_decoder
    if decoder == "checkpoint":
        decoder = str(model_cfg.get("corner_decoder", "local_softargmax"))

    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        raise FileNotFoundError(args.video)
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out_w = args.out_width if args.out_width > 0 else src_w
    out_h = int(round(src_h * (out_w / src_w)))
    out_fps = max(src_fps / max(args.stride, 1), 1.0)

    tmp_out = args.output.with_suffix(".tmp_mp4v.mp4")
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(tmp_out), fourcc, out_fps, (out_w, out_h))
    if not writer.isOpened():
        raise RuntimeError(f"cannot open writer: {tmp_out}")

    ema = TrackEMA(args.ema, box_alpha=args.box_ema)
    # Per-track geometric pose lock (Plan A temporal prior).
    geo_prev = [
        {"rvec": None, "tvec": None, "perm": None},
        {"rvec": None, "tvec": None, "perm": None},
    ]
    # Per-track soft-face stretch prior (B9 lite temporal e).
    soft_prev = [
        {"e": None, "face": None},
        {"e": None, "face": None},
    ]
    temporal_tracks = [TrackTemporalState(), TrackTemporalState()]
    need_hm_feats = bool(args.telemetry_jsonl) or args.temporal_structure != "off"
    calib = _load_reliability_calib(args.reliability_calib)
    ref_bank = None
    if args.ref_bank is not None:
        ref_bank = RefShapeBank.from_json(args.ref_bank)
    elif args.temporal_structure == "t3.4":
        default_bank = Path(
            "data/05_test/stages/STAGE-B9_1_temporal_trial/ref_bank_v1.json"
        )
        if default_bank.exists():
            ref_bank = RefShapeBank.from_json(default_bank)
            args.ref_bank = default_bank
    telemetry_f = None
    if args.telemetry_jsonl is not None:
        args.telemetry_jsonl.parent.mkdir(parents=True, exist_ok=True)
        telemetry_f = args.telemetry_jsonl.open("w", encoding="utf-8")
    # Extra B9.1 metrics
    stats = {
        "processed": 0,
        "with_det": 0,
        "meshes_drawn": 0,
        "gated": 0,
        "peak": [],
        "reproj": [],
        "geo_ok": 0,
        "soft_face_applied": 0,
        "soft_face_tried": 0,
        "soft_face_skip_ok": 0,
        "soft_face_revert": 0,
        "soft_disp_sum": 0.0,
        "soft_disp_n": 0,
        "cross_sum": 0,
        "collapse_sum": 0,
        "inst_drawn": 0,
        "corner_step_sum": 0.0,
        "corner_step_n": 0,
        "step_norm": [],
        "single_outlier_n": 0,
        "high_rel_move_n": 0,
        "inst_total": 0,
        "held_n": 0,
        "lost_false_draw": 0,
        "face_switches": 0,
        "source_switches": 0,
        "prev_face": [None, None],
        "prev_source": [None, None],
        "det_evidence_rejected": 0,
    }
    prev_full_corners: list[np.ndarray | None] = [None, None]
    prev_norm_corners: list[np.ndarray | None] = [None, None]

    frame_idx = -1
    if args.start_frame > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, args.start_frame)
        frame_idx = args.start_frame - 1

    while stats["processed"] < args.max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        frame_idx += 1
        if (frame_idx - args.start_frame) % max(args.stride, 1) != 0:
            continue

        results = det.predict(
            source=frame, conf=args.conf, device=args.device, verbose=False
        )[0]
        vis = frame.copy()
        slots: list[np.ndarray | None] = [None, None]
        slot_meta: list[dict | None] = [None, None]

        if results.boxes is not None and len(results.boxes) > 0:
            stats["with_det"] += 1
            boxes = results.boxes.xyxy.cpu().numpy()
            confs = results.boxes.conf.cpu().numpy()
            topk = max(2, int(args.det_evidence_topk)) if args.det_evidence_gate else 2
            order = np.argsort(-confs)[:topk]
            raw_dets = [
                {"xyxy": boxes[idx], "conf": float(confs[idx])} for idx in order
            ]
            if args.det_evidence_gate:
                raw_dets, n_rej = rank_dets_by_corner_evidence(
                    frame,
                    raw_dets,
                    corner_net,
                    device,
                    crop_padding=args.crop_padding,
                    decoder=decoder,
                    has_vis=has_vis,
                    min_peak=args.det_evidence_min_peak,
                    min_score=args.det_evidence_min_score,
                    keep_n=2,
                )
                stats["det_evidence_rejected"] += int(n_rej)
            # 1) associate  2) smooth box  3) crop+corners on stabilized box
            if args.temporal_structure in {"t3.1", "t3.2", "t3.3", "t3.4"}:
                box_slots = ema.smooth_xyxy(ema.associate_boxes_strict(raw_dets))
            else:
                box_slots = ema.smooth_xyxy(ema.associate_boxes(raw_dets))
            slot_meta = [None, None]
            for ti, bd in enumerate(box_slots):
                if bd is None:
                    geo_prev[ti] = {"rvec": None, "tvec": None, "perm": None}
                    soft_prev[ti] = {"e": None, "face": None}
                    temporal_tracks[ti] = TrackTemporalState()
                    prev_full_corners[ti] = None
                    prev_norm_corners[ti] = None
                    continue
                xyxy = bd["xyxy"]
                crop, meta = square_crop_from_xyxy(frame, xyxy, args.crop_padding)
                # Reuse gate-time forward when box was not EMA-smoothed away.
                use_cache = (
                    bd.get("cached_corners") is not None
                    and float(args.box_ema) <= 0.0
                )
                if use_cache:
                    c256 = np.asarray(bd["cached_corners"], dtype=np.float64)
                    peak = float(bd["cached_peak"])
                    corner_conf = np.asarray(bd["cached_conf"], dtype=np.float64)
                    vis_prob = bd.get("cached_vis")
                    top2_m = bd.get("cached_top2_m")
                    ent = bd.get("cached_ent")
                    if need_hm_feats and (top2_m is None or ent is None):
                        c256, peak, corner_conf, vis_prob, top2_m, ent = run_corners(
                            corner_net,
                            device,
                            crop,
                            decoder=decoder,
                            has_vis=has_vis,
                            return_hm_feats=True,
                        )
                elif need_hm_feats:
                    c256, peak, corner_conf, vis_prob, top2_m, ent = run_corners(
                        corner_net,
                        device,
                        crop,
                        decoder=decoder,
                        has_vis=has_vis,
                        return_hm_feats=True,
                    )
                else:
                    c256, peak, corner_conf, vis_prob = run_corners(
                        corner_net, device, crop, decoder=decoder, has_vis=has_vis
                    )
                    top2_m = ent = None
                raw_c256 = np.asarray(c256, dtype=np.float64).copy()
                soft_reason = "off"
                tel = {
                    "state": "MEASURED",
                    "source": "raw",
                    "chosen_candidate": "raw",
                    "chosen_face": None,
                    "changed_corner_ids": [],
                    "reliability8": None,
                    "temporal_residual8": None,
                    "candidate_scores": {},
                    "draw": True,
                }
                peaks8 = np.asarray(corner_conf, dtype=np.float64)
                vis8 = (
                    np.asarray(vis_prob, dtype=np.float64)
                    if vis_prob is not None
                    else np.ones(8, dtype=np.float64)
                )
                if args.temporal_structure != "off":
                    # B9.1 path (explicit); soft-face flag ignored for selection
                    stats["soft_face_tried"] += 1
                    mode = args.temporal_structure
                    if mode == "offline_v2":
                        mode = "causal_v2"  # online causal; offline pass separate
                    if mode in {"t31", "t3_1"}:
                        mode = "t3.1"
                    cal_rel = _calibrated_reliability(
                        calib, peaks8, vis8, top2_m, ent, raw_c256
                    )
                    tf = fuse_temporal_v2(
                        raw_c256,
                        peaks8,
                        vis8,
                        temporal_tracks[ti],
                        mode=mode,
                        top2_margin=top2_m,
                        entropy=ent,
                        calibrated_rel=cal_rel,
                        det_conf=float(bd["conf"]),
                        xyxy=xyxy,
                        ref_bank=ref_bank,
                        family_hysteresis=args.family_hysteresis,
                    )
                    c256 = tf.corners
                    soft_reason = tf.reason
                    tel.update(
                        {
                            "state": tf.state,
                            "source": tf.source,
                            "chosen_candidate": tf.chosen_candidate,
                            "chosen_face": tf.chosen_face,
                            "changed_corner_ids": list(tf.changed_corner_ids),
                            "reliability8": tf.reliability.tolist(),
                            "temporal_residual8": tf.temporal_residual8.tolist(),
                            "candidate_scores": tf.candidate_scores,
                            "draw": bool(tf.draw),
                        }
                    )
                    stats["inst_total"] += 1
                    if tf.single_outlier:
                        stats["single_outlier_n"] += 1
                    if tf.source == "held":
                        stats["held_n"] += 1
                    if tf.source == "bg_suppress":
                        stats["soft_face_skip_ok"] += 1  # reuse: suppressed draws
                    if tf.state == "LOST" and tf.draw:
                        stats["lost_false_draw"] += 1
                    if tf.chosen_candidate not in {
                        "raw",
                        "held",
                        "lost",
                        "reacquire",
                        "bg_suppress",
                    }:
                        stats["soft_face_applied"] += 1
                    if not tf.draw:
                        # Keep detector track (xyxy) so hands don't teleport to cloth.
                        # Only drop corner temporal glue; full reset only on hard t3.1.
                        if args.temporal_structure == "t3.1":
                            temporal_tracks[ti] = TrackTemporalState()
                        else:
                            temporal_tracks[ti].prev_u = None
                            temporal_tracks[ti].prev_corners = None
                            temporal_tracks[ti].prev_family = None
                            temporal_tracks[ti].pending_family = None
                            temporal_tracks[ti].pending_family_frames = 0
                            temporal_tracks[ti].state = "LOST"
                    if stats["prev_face"][ti] is not None and tf.chosen_face != stats["prev_face"][ti]:
                        stats["face_switches"] += 1
                    if stats["prev_source"][ti] is not None and tf.source != stats["prev_source"][ti]:
                        stats["source_switches"] += 1
                    stats["prev_face"][ti] = tf.chosen_face
                    stats["prev_source"][ti] = tf.source
                    # count high-rel moves that still happened
                    if tel["reliability8"] is not None:
                        rel = np.asarray(tel["reliability8"])
                        disp = np.linalg.norm(c256 - raw_c256, axis=1)
                        stats["high_rel_move_n"] += int(((rel >= 0.60) & (disp > 0.025 * 256)).sum())
                elif args.soft_face:
                    stats["soft_face_tried"] += 1
                    sc = soft_face_complete(
                        c256,
                        peaks8,
                        vis8,
                        prev_e=soft_prev[ti]["e"],
                        prev_face=soft_prev[ti]["face"],
                        e_temporal=args.soft_face_e_temporal,
                        version=args.soft_face_version,
                    )
                    c256 = sc.corners
                    soft_reason = sc.reason
                    tel["chosen_candidate"] = "soft_v1" if sc.reason == "applied" else "raw"
                    tel["chosen_face"] = sc.face
                    tel["source"] = "soft" if sc.reason == "applied" else "raw"
                    if sc.reason == "applied":
                        stats["soft_face_applied"] += 1
                        stats["soft_disp_sum"] += float(sc.mean_disp)
                        stats["soft_disp_n"] += 1
                        tel["changed_corner_ids"] = [
                            i
                            for i in range(8)
                            if float(np.linalg.norm(sc.corners[i] - raw_c256[i])) > 0.5
                        ]
                    elif str(sc.reason).startswith("revert"):
                        stats["soft_face_revert"] += 1
                    if sc.e is not None and sc.face is not None and sc.reason == "applied":
                        soft_prev[ti] = {"e": np.asarray(sc.e, dtype=np.float64), "face": sc.face}
                    elif sc.reason in {
                        "no_reliable_face",
                        "revert_crossings",
                        "need_strong_depth_edge",
                        "revert_worse_collapse",
                        "revert_clear_no_gain",
                    }:
                        soft_prev[ti] = {"e": None, "face": None}
                    stats["inst_total"] += 1
                    # high-rel move heuristic for soft-face baseline telemetry
                    disp = np.linalg.norm(np.asarray(c256) - raw_c256, axis=1)
                    evidence = np.minimum(peaks8, vis8)
                    stats["high_rel_move_n"] += int(((evidence >= 0.60) & (disp > 0.025 * 256)).sum())
                else:
                    stats["inst_total"] += 1

                d = {
                    "xyxy": xyxy,
                    "conf": bd["conf"],
                    "crop_meta": meta,
                    "peaks256": c256,
                    "raw_peaks256": raw_c256,
                    "corner_conf": corner_conf,
                    "peak": peak,
                    "vis_prob": vis_prob,
                    "top2_margin": None if top2_m is None else top2_m,
                    "entropy": None if ent is None else ent,
                    "reproj": 0.0,
                    "geo_ok": False,
                    "soft_face_reason": soft_reason,
                    "telemetry": tel,
                }
                reproj = 0.0
                geo_ok = False
                if geo_mode is not None and corners_3d is not None:
                    has_prev = geo_prev[ti]["perm"] is not None
                    ga = geo_assign_corners(
                        c256,
                        d["corner_conf"],
                        corners_3d,
                        conf_thresh=args.geo_conf_thresh,
                        mode=geo_mode,
                        prev_rvec=geo_prev[ti]["rvec"],
                        prev_tvec=geo_prev[ti]["tvec"],
                        prev_perm=geo_prev[ti]["perm"],
                        network_bonus=8.0 if has_prev else 6.0,
                        repair_trigger=35.0 if has_prev else 18.0,
                    )
                    c256 = ga.corners_2d
                    reproj = ga.reproj_err
                    geo_ok = ga.ok
                    if ga.ok and ga.rvec is not None:
                        geo_prev[ti] = {
                            "rvec": ga.rvec,
                            "tvec": ga.tvec,
                            "perm": ga.perm,
                        }
                        stats["geo_ok"] += 1
                    else:
                        geo_prev[ti] = {"rvec": None, "tvec": None, "perm": None}
                elif corners_3d is not None:
                    ok_p, _, _, reproj = solve_pnp(c256.astype(np.float64), corners_3d)
                    if not ok_p:
                        reproj = 1e9
                d["peaks256"] = c256
                d["corners_full"] = crop_to_full(c256, d["crop_meta"])
                d["reproj"] = reproj
                d["geo_ok"] = geo_ok
                slot_meta[ti] = d
                # LOST: do not draw wireframe
                if tel.get("draw", True):
                    slots[ti] = d["corners_full"]
                else:
                    slots[ti] = None
        else:
            for ti in range(2):
                geo_prev[ti] = {"rvec": None, "tvec": None, "perm": None}
                soft_prev[ti] = {"e": None, "face": None}
                temporal_tracks[ti] = TrackTemporalState()
                prev_full_corners[ti] = None
                prev_norm_corners[ti] = None
                ema.prev_xyxy[ti] = None

        smoothed = ema.update(slots)
        for i, (corners, meta) in enumerate(zip(smoothed, slot_meta)):
            if meta is None:
                prev_full_corners[i] = None
                prev_norm_corners[i] = None
                continue
            x1, y1, x2, y2 = map(int, meta["xyxy"])
            cv2.rectangle(vis, (x1, y1), (x2, y2), (40, 220, 40), 2)
            if args.draw_mode.startswith("geo_") or args.draw_mode == "pnp_gate":
                label = f"a4 {meta['conf']:.2f} r{meta['reproj']:.0f}"
            elif meta.get("vis_prob") is not None:
                nvis = int((np.asarray(meta["vis_prob"]) >= args.vis_thresh).sum())
                label = f"a4 {meta['conf']:.2f} v{nvis}/8"
            else:
                label = f"a4 {meta['conf']:.2f} p{meta['peak']:.2f}"
            tel = meta.get("telemetry") or {}
            if tel.get("state"):
                label += f" {tel.get('state','')[:1]}:{tel.get('source','')[:3]}"
            cv2.putText(
                vis,
                label,
                (x1, max(24, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (40, 220, 40),
                2,
                cv2.LINE_AA,
            )
            stats["peak"].append(meta["peak"])

            # telemetry row (even if not drawn)
            if telemetry_f is not None:
                raw_c = meta.get("raw_peaks256")
                fin_c = meta.get("peaks256")
                row = {
                    "frame_idx": int(frame_idx),
                    "time_sec": float(frame_idx) / float(src_fps),
                    "track_id": int(i),
                    "det_conf": float(meta["conf"]),
                    "xyxy": [float(v) for v in meta["xyxy"]],
                    "peak8": [float(v) for v in np.asarray(meta["corner_conf"]).tolist()],
                    "vis8": (
                        [float(v) for v in np.asarray(meta["vis_prob"]).tolist()]
                        if meta.get("vis_prob") is not None
                        else None
                    ),
                    "top2_margin8": (
                        None
                        if meta.get("top2_margin") is None
                        else [float(v) for v in np.asarray(meta["top2_margin"]).tolist()]
                    ),
                    "entropy8": (
                        None
                        if meta.get("entropy") is None
                        else [float(v) for v in np.asarray(meta["entropy"]).tolist()]
                    ),
                    "reliability8": tel.get("reliability8"),
                    "temporal_residual8": tel.get("temporal_residual8"),
                    "candidate_scores": tel.get("candidate_scores"),
                    "chosen_candidate": tel.get("chosen_candidate"),
                    "chosen_face": tel.get("chosen_face"),
                    "changed_corner_ids": tel.get("changed_corner_ids"),
                    "state": tel.get("state"),
                    "source": tel.get("source"),
                    "draw": bool(tel.get("draw", corners is not None)),
                    "cross": int(count_crossings(np.asarray(fin_c))) if fin_c is not None else None,
                    "collapse": int(count_collapses(np.asarray(fin_c), thr=8.0))
                    if fin_c is not None
                    else None,
                    "track_break": False,
                }
                if args.save_raw_corners and raw_c is not None:
                    row["raw_corners_crop"] = np.asarray(raw_c).tolist()
                    row["final_corners_crop"] = np.asarray(fin_c).tolist()
                telemetry_f.write(json.dumps(row, ensure_ascii=False) + "\n")

            if corners is None:
                prev_full_corners[i] = None
                prev_norm_corners[i] = None
                continue
            if args.draw_mode == "pnp_gate":
                stats["reproj"].append(meta["reproj"])
                if meta["reproj"] > args.reproj_gate:
                    stats["gated"] += 1
                    for j, (x, y) in enumerate(corners):
                        cv2.circle(vis, (int(x), int(y)), 3, (80, 80, 80), -1)
                    continue
            visible = None
            soft_alpha = None
            if meta.get("vis_prob") is not None and args.vis_draw_mode == "gate":
                visible = np.asarray(meta["vis_prob"]) >= args.vis_thresh
            elif meta.get("vis_prob") is not None and args.vis_draw_mode == "soft":
                soft_alpha = np.clip(np.asarray(meta["vis_prob"], dtype=np.float64), 0.0, 1.0)
                soft_alpha = np.where(
                    soft_alpha >= args.vis_thresh, soft_alpha, 0.25 + 0.35 * soft_alpha
                )
            draw_wireframe(
                vis,
                corners,
                color=(0, 255, 255),
                thickness=2,
                visible=visible,
                soft_alpha=soft_alpha,
            )
            stats["meshes_drawn"] += 1
            stats["inst_drawn"] += 1
            c8 = np.asarray(corners, dtype=np.float64)
            stats["cross_sum"] += count_crossings(c8)
            stats["collapse_sum"] += count_collapses(c8, thr=12.0)
            if prev_full_corners[i] is not None:
                step = float(np.linalg.norm(c8 - prev_full_corners[i], axis=1).mean())
                stats["corner_step_sum"] += step
                stats["corner_step_n"] += 1
            # box-normalized step
            bw = max(float(meta["xyxy"][2] - meta["xyxy"][0]), 1.0)
            bh = max(float(meta["xyxy"][3] - meta["xyxy"][1]), 1.0)
            diag = float(np.hypot(bw, bh))
            c_norm = c8.copy()
            c_norm[:, 0] = (c8[:, 0] - meta["xyxy"][0]) / bw
            c_norm[:, 1] = (c8[:, 1] - meta["xyxy"][1]) / bh
            if prev_norm_corners[i] is not None:
                sn = float(np.linalg.norm(c_norm - prev_norm_corners[i], axis=1).mean())
                stats["step_norm"].append(sn)
            prev_full_corners[i] = c8.copy()
            prev_norm_corners[i] = c_norm

        ts = args.temporal_structure
        sf = args.soft_face_version if args.soft_face and ts == "off" else ("off" if ts == "off" and not args.soft_face else ts)
        banner = (
            f"B9 2D-corners  f={frame_idx}  pad={args.crop_padding:.2f}  "
            f"dec={decoder}  ema={args.ema:.2f}  softFace={sf}  "
            f"vis={args.vis_draw_mode}"
        )
        cv2.putText(
            vis, banner, (16, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2, cv2.LINE_AA
        )
        if out_w != src_w:
            vis = cv2.resize(vis, (out_w, out_h), interpolation=cv2.INTER_AREA)
        writer.write(vis)
        stats["processed"] += 1

    cap.release()
    writer.release()
    if telemetry_f is not None:
        telemetry_f.close()

    try:
        import imageio_ffmpeg
        import subprocess

        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
        cmd = [
            ffmpeg,
            "-y",
            "-i",
            str(tmp_out),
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
            str(args.output),
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        tmp_out.unlink(missing_ok=True)
        codec = "h264/avc1"
    except Exception as exc:  # noqa: BLE001
        tmp_out.replace(args.output)
        codec = f"mp4v (h264 remux failed: {exc})"

    peaks = np.asarray(stats["peak"], dtype=np.float64) if stats["peak"] else np.array([])
    reproj = np.asarray(stats["reproj"], dtype=np.float64) if stats["reproj"] else np.array([])
    step_norm = np.asarray(stats["step_norm"], dtype=np.float64) if stats["step_norm"] else np.array([])
    n_inst = max(stats["inst_total"], 1)
    n_proc = max(stats["processed"], 1)
    summary = {
        "purpose": "STAGE-B9 dual-hand 2D corner wireframe (teacher freeze: no PnP required)",
        "video": str(args.video),
        "output": str(args.output),
        "codec": codec,
        "detector": str(args.detector),
        "corner_ckpt": str(args.corner_ckpt),
        "corner_decoder": decoder,
        "corner_heatmap_size": heatmap_size,
        "crop_padding": args.crop_padding,
        "draw_mode": args.draw_mode,
        "ema": args.ema,
        "box_ema": args.box_ema,
        "soft_face": bool(args.soft_face),
        "soft_face_version": args.soft_face_version if args.soft_face else "off",
        "soft_face_e_temporal": float(args.soft_face_e_temporal) if args.soft_face else 0.0,
        "temporal_structure": args.temporal_structure,
        "ref_bank": str(args.ref_bank) if args.ref_bank else None,
        "family_hysteresis": args.family_hysteresis,
        "det_evidence_gate": bool(args.det_evidence_gate),
        "det_evidence_topk": int(args.det_evidence_topk) if args.det_evidence_gate else None,
        "det_evidence_min_peak": float(args.det_evidence_min_peak)
        if args.det_evidence_gate
        else None,
        "det_evidence_min_score": float(args.det_evidence_min_score)
        if args.det_evidence_gate
        else None,
        "det_evidence_rejected": int(stats["det_evidence_rejected"]),
        "telemetry_jsonl": str(args.telemetry_jsonl) if args.telemetry_jsonl else None,
        "start_frame": args.start_frame,
        "stride": args.stride,
        "processed_frames": stats["processed"],
        "frames_with_det": stats["with_det"],
        "meshes_drawn": stats["meshes_drawn"],
        "gated_high_reproj": stats["gated"],
        "soft_face_tried": stats["soft_face_tried"],
        "soft_face_applied": stats["soft_face_applied"],
        "soft_face_skip_ok": stats["soft_face_skip_ok"],
        "soft_face_revert": stats["soft_face_revert"],
        "soft_mean_disp_when_applied": (
            stats["soft_disp_sum"] / max(stats["soft_disp_n"], 1)
            if stats["soft_disp_n"]
            else None
        ),
        "cross_per_inst": (
            stats["cross_sum"] / max(stats["inst_drawn"], 1) if stats["inst_drawn"] else None
        ),
        "collapse_per_inst": (
            stats["collapse_sum"] / max(stats["inst_drawn"], 1) if stats["inst_drawn"] else None
        ),
        "corner_step_mean": (
            stats["corner_step_sum"] / max(stats["corner_step_n"], 1)
            if stats["corner_step_n"]
            else None
        ),
        "step_norm_p50": float(np.percentile(step_norm, 50)) if len(step_norm) else None,
        "step_norm_p90": float(np.percentile(step_norm, 90)) if len(step_norm) else None,
        "step_norm_p95": float(np.percentile(step_norm, 95)) if len(step_norm) else None,
        "single_outlier_rate": stats["single_outlier_n"] / n_inst,
        "high_rel_move_rate": stats["high_rel_move_n"] / n_inst,
        "face_switch_per_100f": 100.0 * stats["face_switches"] / n_proc,
        "source_switch_per_100f": 100.0 * stats["source_switches"] / n_proc,
        "held_rate": stats["held_n"] / n_inst,
        "lost_false_draw": int(stats["lost_false_draw"]),
        "peak_mean": float(peaks.mean()) if len(peaks) else None,
        "peak_median": float(np.median(peaks)) if len(peaks) else None,
        "reproj_mean": float(reproj.mean()) if len(reproj) else None,
        "note": "Main metric is 2D corner identity/localization; PnP/reproj only if draw-mode=pnp_gate.",
    }
    summary_path = args.output.with_suffix(".json")
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
