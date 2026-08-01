#!/usr/bin/env python3
"""Stage-2 video: PnP → project rigid BB8 (raw corners only for diagnosis).

Modes:
  raw          — connect network corners (legacy look)
  raw_ema      — raw + 2D EMA
  rigid        — PnP then project 3D box (no temporal)
  rigid_gate   — rigid + quality gate (hide invalid)
  rigid_track  — rigid gate + SE(3) smoothing + short, explicitly marked hold

Without calibrated K, uses diagnostic full-frame pinhole (clearly labeled).
See md记录文档/规划/0730稳定立体八角框攻坚.md §八.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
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
    decode_argmax,
    decode_local_softargmax,
)


EDGES = [
    (0, 1), (1, 2), (2, 3), (3, 0),
    (4, 5), (5, 6), (6, 7), (7, 4),
    (0, 4), (1, 5), (2, 6), (3, 7),
]
COLORS = [
    (0, 255, 255), (0, 200, 255), (0, 140, 255), (0, 80, 255),
    (80, 255, 80), (40, 220, 40), (255, 180, 0), (255, 80, 80),
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--video", type=Path, required=True)
    p.add_argument("--detector", type=Path, required=True)
    p.add_argument("--corner-ckpt", type=Path, required=True)
    p.add_argument(
        "--corner-decoder",
        choices=["checkpoint", "argmax", "local_softargmax"],
        default="checkpoint",
        help="Optional decoder override for inference-only ablations.",
    )
    p.add_argument("--corners-3d", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--mode",
        choices=["raw", "raw_ema", "rigid", "rigid_gate", "rigid_track"],
        default="rigid_gate",
    )
    p.add_argument("--camera-yaml", type=Path, default=None, help="Optional OpenCV YAML with camera_matrix")
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--crop-padding", type=float, default=1.35)
    p.add_argument("--device", type=str, default="0")
    p.add_argument("--stride", type=int, default=2)
    p.add_argument("--max-frames", type=int, default=240)
    p.add_argument("--start-frame", type=int, default=400)
    p.add_argument("--ema", type=float, default=0.55)
    p.add_argument("--reproj-gate", type=float, default=45.0)
    p.add_argument("--pose-ema", type=float, default=0.45, help="rigid_track: current pose weight")
    p.add_argument("--rot-gate", type=float, default=45.0, help="rigid_track: max rotation innovation in degrees")
    p.add_argument("--hold-frames", type=int, default=2, help="rigid_track: max output frames to hold last pose")
    p.add_argument("--out-width", type=int, default=1280)
    return p.parse_args()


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


def run_corners(model, device, crop_bgr, decoder="argmax"):
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(3, 1, 1)
    rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    tensor = torch.from_numpy(rgb.transpose(2, 0, 1)).float().to(device) / 255.0
    tensor = ((tensor - mean) / std).unsqueeze(0)
    with torch.no_grad():
        logits = model(tensor)
        decode = decode_local_softargmax if decoder.startswith("local_softargmax") else decode_argmax
        corners_hm = decode(logits)[0].cpu().numpy()
    return corners_hm * ((256 - 1) / (logits.shape[-1] - 1))


def load_or_diag_K(
    camera_yaml: Path | None, width: int, height: int
) -> tuple[np.ndarray, np.ndarray, str]:
    """Return (K, D, source). D defaults to zeros when missing."""
    D = np.zeros(5, dtype=np.float64)
    if camera_yaml and camera_yaml.exists():
        fs = cv2.FileStorage(str(camera_yaml), cv2.FILE_STORAGE_READ)
        mat = fs.getNode("camera_matrix").mat()
        dist = fs.getNode("distortion_coefficients").mat()
        fs.release()
        if mat is not None and mat.shape == (3, 3):
            if dist is not None:
                D = np.asarray(dist, dtype=np.float64).reshape(-1)
                if D.size < 4:
                    D = np.zeros(5, dtype=np.float64)
                elif D.size < 5:
                    D = np.pad(D, (0, 5 - D.size))
                else:
                    D = D[:5]
            return np.asarray(mat, dtype=np.float64), D, f"yaml:{camera_yaml}"
    # Diagnostic full-frame pinhole (same formula family as old crop-K, scaled to full res).
    fx = 600.0 * width / 640.0
    fy = 600.0 * height / 480.0
    cx = (width - 1) / 2.0
    cy = (height - 1) / 2.0
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)
    return K, D, "diagnostic_fullframe_placeholder"


def solve_pnp_full(corners_full, corners_3d, K, dist=None):
    dist = np.zeros(5, dtype=np.float64) if dist is None else np.asarray(dist, dtype=np.float64).reshape(-1)
    ok, rvec, tvec = cv2.solvePnP(
        corners_3d, corners_full, K, dist, flags=cv2.SOLVEPNP_EPNP
    )
    if not ok:
        return False, None, None, 1e9, None
    ok, rvec, tvec = cv2.solvePnP(
        corners_3d, corners_full, K, dist, rvec, tvec, True, flags=cv2.SOLVEPNP_ITERATIVE
    )
    if not ok:
        return False, None, None, 1e9, None
    # reject behind camera
    if float(tvec.reshape(3)[2]) <= 1.0:
        return False, None, None, 1e9, None
    proj, _ = cv2.projectPoints(corners_3d, rvec, tvec, K, dist)
    proj = proj.reshape(-1, 2)
    err = np.linalg.norm(proj - corners_full, axis=1)
    reproj = float(err.mean())
    return True, rvec, tvec, reproj, proj


def draw_wireframe(vis, corners, color=(0, 255, 255), thickness=2, draw_ids=False):
    pts = np.asarray(corners, dtype=np.float64)
    for a, b in EDGES:
        pa = (int(round(pts[a, 0])), int(round(pts[a, 1])))
        pb = (int(round(pts[b, 0])), int(round(pts[b, 1])))
        cv2.line(vis, pa, pb, color, thickness, cv2.LINE_AA)
    for i, (x, y) in enumerate(pts):
        c = COLORS[i % 8]
        cv2.circle(vis, (int(round(x)), int(round(y))), 3, c, -1, cv2.LINE_AA)
        if draw_ids:
            cv2.putText(vis, str(i), (int(round(x)) + 3, int(round(y)) - 3),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, c, 1, cv2.LINE_AA)


def assign_detection_slots(dets: list[dict], previous_centers: list[float | None]) -> list[dict | None]:
    """Associate up to two detections without collapsing a lone right object into slot 0."""
    slots: list[dict | None] = [None, None]
    if not dets:
        return slots
    if all(center is None for center in previous_centers):
        for i, det in enumerate(sorted(dets, key=lambda d: d["cx"])[:2]):
            slots[i] = det
        return slots
    if len(dets) == 1:
        known = [(abs(dets[0]["cx"] - center), i) for i, center in enumerate(previous_centers) if center is not None]
        slot = min(known)[1] if known else 0
        slots[slot] = dets[0]
        return slots

    pair = dets[:2]
    best = None
    for order in ((0, 1), (1, 0)):
        cost = 0.0
        for slot, det_idx in enumerate(order):
            center = previous_centers[slot]
            if center is not None:
                cost += abs(pair[det_idx]["cx"] - center)
        candidate = (cost, order)
        if best is None or candidate < best:
            best = candidate
    for slot, det_idx in enumerate(best[1]):
        slots[slot] = pair[det_idx]
    return slots


class TrackEMA2D:
    def __init__(self, alpha: float):
        self.alpha = float(alpha)
        self.prev: list[np.ndarray | None] = [None, None]

    def update(self, slots: list[np.ndarray | None]) -> list[np.ndarray | None]:
        if self.alpha <= 0:
            return slots
        out = []
        for i, cur in enumerate(slots):
            if cur is None:
                out.append(None)
                self.prev[i] = None
                continue
            if self.prev[i] is None:
                sm = cur.copy()
            else:
                sm = self.alpha * cur + (1.0 - self.alpha) * self.prev[i]
            self.prev[i] = sm
            out.append(sm)
        return out


class PoseTrackerSE3:
    """Small transparent tracker: gate innovation, smooth valid pose, briefly hold rejects."""

    def __init__(self, alpha: float, rot_gate_deg: float, hold_frames: int):
        self.alpha = float(alpha)
        self.rot_gate_deg = float(rot_gate_deg)
        self.hold_frames = int(hold_frames)
        self.prev_R: list[np.ndarray | None] = [None, None]
        self.prev_t: list[np.ndarray | None] = [None, None]
        self.misses = [0, 0]

    @staticmethod
    def rotation_delta_deg(R_new: np.ndarray, R_old: np.ndarray) -> float:
        c = float(np.clip((np.trace(R_new @ R_old.T) - 1.0) * 0.5, -1.0, 1.0))
        return float(np.degrees(np.arccos(c)))

    def _held(self, slot: int) -> tuple[np.ndarray | None, np.ndarray | None, str]:
        if (
            self.prev_R[slot] is not None
            and self.misses[slot] <= self.hold_frames
        ):
            rvec, _ = cv2.Rodrigues(self.prev_R[slot])
            return rvec, self.prev_t[slot].copy(), "hold"
        if self.misses[slot] > self.hold_frames:
            self.prev_R[slot] = None
            self.prev_t[slot] = None
        return None, None, "missing"

    def update(
        self,
        slot: int,
        rvec: np.ndarray | None,
        tvec: np.ndarray | None,
        valid: bool,
    ) -> tuple[np.ndarray | None, np.ndarray | None, str, float | None]:
        if not valid or rvec is None or tvec is None:
            self.misses[slot] += 1
            held_r, held_t, status = self._held(slot)
            return held_r, held_t, status, None

        R_new, _ = cv2.Rodrigues(rvec)
        innovation = None
        if self.prev_R[slot] is not None:
            innovation = self.rotation_delta_deg(R_new, self.prev_R[slot])
            if innovation > self.rot_gate_deg:
                self.misses[slot] += 1
                held_r, held_t, status = self._held(slot)
                return held_r, held_t, "innovation_hold" if status == "hold" else "innovation_reject", innovation

            delta_R = R_new @ self.prev_R[slot].T
            delta_r, _ = cv2.Rodrigues(delta_R)
            step_R, _ = cv2.Rodrigues(delta_r * self.alpha)
            R_new = step_R @ self.prev_R[slot]
            tvec = self.alpha * tvec + (1.0 - self.alpha) * self.prev_t[slot]

        self.prev_R[slot] = R_new
        self.prev_t[slot] = tvec.copy()
        self.misses[slot] = 0
        smoothed_rvec, _ = cv2.Rodrigues(R_new)
        return smoothed_rvec, tvec.copy(), "accepted", innovation


def remux_h264(tmp_out: Path, final_out: Path) -> str:
    try:
        import imageio_ffmpeg

        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
        cmd = [
            ffmpeg, "-y", "-i", str(tmp_out),
            "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-preset", "fast", "-crf", "23", "-movflags", "+faststart",
            str(final_out),
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        tmp_out.unlink(missing_ok=True)
        return "h264/avc1"
    except Exception as exc:  # noqa: BLE001
        tmp_out.replace(final_out)
        return f"mp4v (h264 remux failed: {exc})"


def main() -> int:
    args = parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)

    det = YOLO(str(args.detector))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.corner_ckpt, map_location=device, weights_only=False)
    model_cfg = ckpt.get("model_config", {}) if isinstance(ckpt, dict) else {}
    heatmap_size = int(model_cfg.get("heatmap_size", 64))
    decoder = str(model_cfg.get("decoder", "argmax"))
    if args.corner_decoder != "checkpoint":
        decoder = args.corner_decoder
    corner_net = ResNetFPNCornerNet(heatmap_size).to(device)
    corner_net.load_state_dict(ckpt["model"])
    corner_net.eval()
    corners_3d = np.asarray(json.loads(args.corners_3d.read_text())["corners"], dtype=np.float64)

    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        raise FileNotFoundError(args.video)
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    K, dist_coeffs, k_source = load_or_diag_K(args.camera_yaml, src_w, src_h)
    out_w = args.out_width if args.out_width > 0 else src_w
    out_h = int(round(src_h * (out_w / src_w)))
    out_fps = max(src_fps / max(args.stride, 1), 1.0)

    tmp_out = args.output.with_suffix(".tmp_mp4v.mp4")
    writer = cv2.VideoWriter(str(tmp_out), cv2.VideoWriter_fourcc(*"mp4v"), out_fps, (out_w, out_h))
    if not writer.isOpened():
        raise RuntimeError(f"cannot open writer: {tmp_out}")

    ema = TrackEMA2D(args.ema if args.mode == "raw_ema" else 0.0)
    stats = {
        "processed": 0,
        "with_det": 0,
        "rigid_drawn": 0,
        "raw_drawn": 0,
        "gated": 0,
        "pnp_fail": 0,
        "held_drawn": 0,
        "innovation_rejected": 0,
        "reproj": [],
        "rot_jump_deg": [],
    }
    prev_rvec = [None, None]
    previous_centers: list[float | None] = [None, None]
    pose_tracker = PoseTrackerSE3(args.pose_ema, args.rot_gate, args.hold_frames)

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

        results = det.predict(source=frame, conf=args.conf, device=args.device, verbose=False)[0]
        vis = frame.copy()
        slots_raw: list[np.ndarray | None] = [None, None]
        slot_info: list[dict | None] = [None, None]

        if results.boxes is not None and len(results.boxes) > 0:
            stats["with_det"] += 1
            boxes = results.boxes.xyxy.cpu().numpy()
            confs = results.boxes.conf.cpu().numpy()
            order = np.argsort(-confs)[:2]
            dets = []
            for idx in order:
                xyxy = boxes[idx]
                conf = float(confs[idx])
                crop, meta = square_crop_from_xyxy(frame, xyxy, args.crop_padding)
                c256 = run_corners(corner_net, device, crop, decoder)
                c_full = crop_to_full(c256, meta)
                ok_p, rvec, tvec, reproj, proj = solve_pnp_full(
                    c_full.astype(np.float64), corners_3d, K, dist_coeffs
                )
                dets.append(
                    {
                        "cx": 0.5 * (xyxy[0] + xyxy[2]),
                        "xyxy": xyxy,
                        "conf": conf,
                        "raw_full": c_full,
                        "ok_p": ok_p,
                        "rvec": rvec,
                        "tvec": tvec,
                        "reproj": reproj if ok_p else 1e9,
                        "proj": proj,
                    }
                )
            if args.mode == "rigid_track":
                assigned = assign_detection_slots(dets, previous_centers)
            else:
                assigned = sorted(dets, key=lambda d: d["cx"])[:2]
            for i, d in enumerate(assigned):
                if d is None:
                    continue
                slots_raw[i] = d["raw_full"]
                slot_info[i] = d
                previous_centers[i] = float(d["cx"])

        smoothed = ema.update(slots_raw)
        for i, (raw, info) in enumerate(zip(smoothed, slot_info)):
            if raw is None or info is None:
                if args.mode == "rigid_track":
                    rvec_draw, tvec_draw, track_status, _ = pose_tracker.update(i, None, None, False)
                    if rvec_draw is not None:
                        proj, _ = cv2.projectPoints(corners_3d, rvec_draw, tvec_draw, K, dist_coeffs)
                        proj = proj.reshape(-1, 2)
                        draw_wireframe(vis, proj, color=(0, 180, 255), thickness=2)
                        x_label, y_label = np.rint(proj.min(axis=0)).astype(int)
                        cv2.putText(
                            vis, "held pose (no detection)",
                            (max(0, x_label), max(24, y_label - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 180, 255), 2, cv2.LINE_AA,
                        )
                        stats["held_drawn"] += 1
                    else:
                        prev_rvec[i] = None
                else:
                    prev_rvec[i] = None
                continue
            x1, y1, x2, y2 = map(int, info["xyxy"])
            cv2.rectangle(vis, (x1, y1), (x2, y2), (40, 220, 40), 2)
            stats["reproj"].append(info["reproj"])

            # raw diagnostic dots always for rigid modes
            if args.mode.startswith("rigid"):
                for j, (x, y) in enumerate(info["raw_full"]):
                    cv2.circle(vis, (int(x), int(y)), 2, (180, 180, 180), -1)

            use_raw = args.mode in ("raw", "raw_ema")
            if use_raw:
                if info["reproj"] > args.reproj_gate and args.mode == "raw_ema":
                    stats["gated"] += 1
                    continue
                draw_wireframe(vis, raw, color=(0, 255, 255), thickness=2)
                stats["raw_drawn"] += 1
                label = f"raw r{info['reproj']:.0f}"
            elif args.mode in ("rigid", "rigid_gate"):
                if not info["ok_p"]:
                    stats["pnp_fail"] += 1
                    cv2.putText(vis, "PnP fail", (x1, max(24, y1 - 8)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2, cv2.LINE_AA)
                    continue
                if args.mode == "rigid_gate" and info["reproj"] > args.reproj_gate:
                    stats["gated"] += 1
                    cv2.putText(vis, f"reject r{info['reproj']:.0f}", (x1, max(24, y1 - 8)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (80, 80, 80), 2, cv2.LINE_AA)
                    continue
                # rotation jump diagnostic
                if prev_rvec[i] is not None:
                    R1, _ = cv2.Rodrigues(prev_rvec[i])
                    R2, _ = cv2.Rodrigues(info["rvec"])
                    c = float(np.clip((np.trace(R2 @ R1.T) - 1.0) * 0.5, -1.0, 1.0))
                    stats["rot_jump_deg"].append(float(np.degrees(np.arccos(c))))
                prev_rvec[i] = info["rvec"]
                draw_wireframe(vis, info["proj"], color=(0, 255, 255), thickness=2)
                # axes
                axis = np.float64([[0, 0, 0], [40, 0, 0], [0, 40, 0], [0, 0, 40]])
                imgpts, _ = cv2.projectPoints(axis, info["rvec"], info["tvec"], K, dist_coeffs)
                o = tuple(np.round(imgpts[0].ravel()).astype(int))
                for pt, col in zip(imgpts[1:], [(0, 0, 255), (0, 255, 0), (255, 0, 0)]):
                    cv2.line(vis, o, tuple(np.round(pt.ravel()).astype(int)), col, 2, cv2.LINE_AA)
                stats["rigid_drawn"] += 1
                label = f"rigid r{info['reproj']:.0f}"
            else:
                measurement_valid = bool(info["ok_p"] and info["reproj"] <= args.reproj_gate)
                if not info["ok_p"]:
                    stats["pnp_fail"] += 1
                if not measurement_valid:
                    stats["gated"] += 1
                rvec_draw, tvec_draw, track_status, innovation = pose_tracker.update(
                    i, info["rvec"], info["tvec"], measurement_valid,
                )
                if track_status.startswith("innovation"):
                    stats["innovation_rejected"] += 1
                if rvec_draw is None:
                    cv2.putText(
                        vis, f"reject r{info['reproj']:.0f}", (x1, max(24, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (80, 80, 80), 2, cv2.LINE_AA,
                    )
                    continue
                proj, _ = cv2.projectPoints(corners_3d, rvec_draw, tvec_draw, K, dist_coeffs)
                proj = proj.reshape(-1, 2)
                is_held = track_status != "accepted"
                color = (0, 180, 255) if is_held else (0, 255, 255)
                draw_wireframe(vis, proj, color=color, thickness=2)
                if is_held:
                    stats["held_drawn"] += 1
                    label = f"held r{info['reproj']:.0f}"
                else:
                    stats["rigid_drawn"] += 1
                    label = f"track r{info['reproj']:.0f}"
                    if innovation is not None:
                        stats["rot_jump_deg"].append(innovation)

            cv2.putText(
                vis, f"a4 {info['conf']:.2f} {label}", (x1, max(24, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (40, 220, 40), 2, cv2.LINE_AA,
            )

        banner = f"{args.mode} f={frame_idx} pad={args.crop_padding:.2f} K={k_source}"
        cv2.putText(vis, banner, (16, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        if out_w != src_w:
            vis = cv2.resize(vis, (out_w, out_h), interpolation=cv2.INTER_AREA)
        writer.write(vis)
        stats["processed"] += 1

    cap.release()
    writer.release()
    codec = remux_h264(tmp_out, args.output)

    reproj = np.asarray(stats["reproj"], dtype=np.float64) if stats["reproj"] else np.array([])
    jumps = np.asarray(stats["rot_jump_deg"], dtype=np.float64) if stats["rot_jump_deg"] else np.array([])
    summary = {
        "purpose": "Stage-2 rigid BB8 projection vs raw-corner wiring",
        "mode": args.mode,
        "video": str(args.video),
        "output": str(args.output),
        "codec": codec,
        "detector": str(args.detector),
        "corner_ckpt": str(args.corner_ckpt),
        "corner_heatmap_size": heatmap_size,
        "corner_decoder": decoder,
        "crop_padding": args.crop_padding,
        "K_source": k_source,
        "K": K.tolist(),
        "D": dist_coeffs.tolist(),
        "processed_frames": stats["processed"],
        "frames_with_det": stats["with_det"],
        "rigid_drawn": stats["rigid_drawn"],
        "raw_drawn": stats["raw_drawn"],
        "gated": stats["gated"],
        "pnp_fail": stats["pnp_fail"],
        "held_drawn": stats["held_drawn"],
        "innovation_rejected": stats["innovation_rejected"],
        "reproj_mean": float(reproj.mean()) if len(reproj) else None,
        "reproj_median": float(np.median(reproj)) if len(reproj) else None,
        "reproj_lt25_rate": float((reproj < 25).mean()) if len(reproj) else None,
        "rot_jump_median_deg": float(np.median(jumps)) if len(jumps) else None,
        "rot_jump_p90_deg": float(np.percentile(jumps, 90)) if len(jumps) else None,
        "pose_ema": args.pose_ema if args.mode == "rigid_track" else None,
        "rot_gate_deg": args.rot_gate if args.mode == "rigid_track" else None,
        "hold_frames": args.hold_frames if args.mode == "rigid_track" else None,
        "warning": (
            "reproj is self-consistency residual under the chosen K/D; "
            "not a metric pose accuracy claim unless K is validated/official."
        ),
    }
    args.output.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
