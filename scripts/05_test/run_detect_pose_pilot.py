#!/usr/bin/env python3
"""Detect Action4 on images, square-crop, run corner+PnP bridge."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

# Keep Ultralytics config inside workspace (no home permission needed).
os.environ.setdefault(
    "YOLO_CONFIG_DIR",
    str(Path(__file__).resolve().parents[2] / "data" / "05_test" / "_runtime" / "ultralytics"),
)

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from infer_crop_pose import ResNetFPNCornerNet, decode_argmax


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--images", type=Path, required=True, help="Dir or glob parent")
    p.add_argument("--pattern", type=str, default="*_full.jpg")
    p.add_argument(
        "--detector",
        type=Path,
        default=Path("data/04_train/yolo_action4_dual_pilot/weights/best.pt"),
    )
    p.add_argument(
        "--corner-ckpt",
        type=Path,
        default=Path("data/04_train/corner_heatmap_v2_resnet_v4_dual/best.pt"),
    )
    p.add_argument(
        "--corners-3d",
        type=Path,
        default=Path(
            "data/02_synthetic/train_structured_action4_v4_dual_pilot/models/bbox_corners_mm.json"
        ),
    )
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--iou", type=float, default=0.5)
    p.add_argument("--device", type=str, default="0")
    p.add_argument("--crop-padding", type=float, default=1.35)
    return p.parse_args()


def square_crop_from_xyxy(image, xyxy, padding, out_size=256):
    h, w = image.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in xyxy]
    bw, bh = x2 - x1, y2 - y1
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    side = max(bw, bh) * padding
    side = max(side, 8.0)
    x0 = int(round(cx - side / 2))
    y0 = int(round(cy - side / 2))
    x1i = x0 + int(round(side))
    y1i = y0 + int(round(side))
    # pad if needed
    pad_l = max(0, -x0)
    pad_t = max(0, -y0)
    pad_r = max(0, x1i - w)
    pad_b = max(0, y1i - h)
    if any(v > 0 for v in (pad_l, pad_t, pad_r, pad_b)):
        image = cv2.copyMakeBorder(
            image, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_CONSTANT, value=(0, 0, 0)
        )
        x0 += pad_l
        y0 += pad_t
        x1i += pad_l
        y1i += pad_t
    crop = image[y0:y1i, x0:x1i]
    crop = cv2.resize(crop, (out_size, out_size))
    # affine: original -> crop(256)
    scale = out_size / max(side, 1e-6)
    # map original full coords: first pad then crop then resize
    # For diagnostic K we only need crop-space corners.
    meta = {
        "xyxy_full": [x1, y1, x2, y2],
        "crop_origin_padded": [x0 - pad_l, y0 - pad_t],
        "side": side,
        "scale_to_256": scale,
    }
    return crop, meta


def run_corners(model, device, crop_bgr):
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(3, 1, 1)
    rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    tensor = torch.from_numpy(rgb.transpose(2, 0, 1)).float().to(device) / 255.0
    tensor = ((tensor - mean) / std).unsqueeze(0)
    with torch.no_grad():
        logits = model(tensor)
        corners_hm = decode_argmax(logits)[0].cpu().numpy()
    scale = (256 - 1) / (64 - 1)
    return corners_hm * scale


def solve_pnp(corners_2d, corners_3d, crop_size=256):
    fx = 600.0 * crop_size / 640.0
    fy = 600.0 * crop_size / 480.0
    cx = cy = (crop_size - 1) / 2.0
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)
    ok, rvec, tvec = cv2.solvePnP(
        corners_3d, corners_2d, K, np.zeros(5), flags=cv2.SOLVEPNP_EPNP
    )
    if not ok:
        return False, None, None, None, None
    ok, rvec, tvec = cv2.solvePnP(
        corners_3d,
        corners_2d,
        K,
        np.zeros(5),
        rvec,
        tvec,
        True,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    R, _ = cv2.Rodrigues(rvec)
    proj, _ = cv2.projectPoints(corners_3d, rvec, tvec, K, np.zeros(5))
    reproj = float(np.linalg.norm(proj.reshape(-1, 2) - corners_2d, axis=1).mean())
    return True, R, tvec.reshape(3), reproj, K


def main() -> int:
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    images = sorted(args.images.glob(args.pattern))
    if not images:
        raise FileNotFoundError(f"no images under {args.images}/{args.pattern}")

    det = YOLO(str(args.detector))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    corner_net = ResNetFPNCornerNet().to(device)
    ckpt = torch.load(args.corner_ckpt, map_location=device, weights_only=False)
    corner_net.load_state_dict(ckpt["model"])
    corner_net.eval()
    corners_3d = np.asarray(
        json.loads(args.corners_3d.read_text())["corners"], dtype=np.float64
    )

    report = {
        "purpose": "STAGE-B1 detect→crop→corner→PnP pilot on real frames",
        "detector": str(args.detector),
        "corner_ckpt": str(args.corner_ckpt),
        "warning": "K is diagnostic placeholder until head_left calibration exists.",
        "frames": [],
    }

    for image_path in images:
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            continue
        results = det.predict(
            source=image,
            conf=args.conf,
            iou=args.iou,
            device=args.device,
            verbose=False,
        )[0]
        vis = image.copy()
        frame_rec = {"image": str(image_path), "detections": []}
        if results.boxes is None or len(results.boxes) == 0:
            out_vis = args.output / f"{image_path.stem}_none.jpg"
            cv2.imwrite(str(out_vis), vis)
            frame_rec["visualization"] = str(out_vis)
            report["frames"].append(frame_rec)
            continue

        boxes = results.boxes.xyxy.cpu().numpy()
        confs = results.boxes.conf.cpu().numpy()
        # keep top-2 by conf for dual Action4
        order = np.argsort(-confs)[:2]
        for rank, idx in enumerate(order):
            xyxy = boxes[idx]
            conf = float(confs[idx])
            x1, y1, x2, y2 = map(int, xyxy)
            cv2.rectangle(vis, (x1, y1), (x2, y2), (40, 220, 40), 3)
            cv2.putText(
                vis,
                f"a4 {conf:.2f}",
                (x1, max(20, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (40, 220, 40),
                2,
            )
            crop, meta = square_crop_from_xyxy(image, xyxy, args.crop_padding)
            corners_2d = run_corners(corner_net, device, crop)
            ok, R, t, reproj, K = solve_pnp(corners_2d, corners_3d)
            crop_vis = crop.copy()
            for i, (x, y) in enumerate(corners_2d):
                cv2.circle(crop_vis, (int(x), int(y)), 4, (0, 255, 255), -1)
                cv2.putText(
                    crop_vis,
                    str(i),
                    (int(x) + 2, int(y) - 2),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.4,
                    (0, 0, 255),
                    1,
                )
            crop_path = args.output / f"{image_path.stem}_det{rank}_crop.jpg"
            cv2.imwrite(str(crop_path), crop_vis)
            det_rec = {
                "rank": rank,
                "conf": conf,
                "xyxy": [float(v) for v in xyxy],
                "crop": str(crop_path),
                "crop_meta": meta,
                "corners_2d_crop": corners_2d.tolist(),
                "pnp_ok": bool(ok),
                "reproj_mean_px": reproj,
                "translation_mm": t.tolist() if ok else None,
            }
            frame_rec["detections"].append(det_rec)
        out_vis = args.output / f"{image_path.stem}_det.jpg"
        cv2.imwrite(str(out_vis), vis)
        frame_rec["visualization"] = str(out_vis)
        report["frames"].append(frame_rec)

    out_json = args.output / "report.json"
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    n_det = sum(len(f["detections"]) for f in report["frames"])
    print(
        json.dumps(
            {
                "frames": len(report["frames"]),
                "detections": n_det,
                "report": str(out_json),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
