#!/usr/bin/env python3
"""Run ResNet18-FPN corner model on one square crop and solve PnP.

Bridge script for real-video pilots: feed a detected/hand crop + camera K.
Architecture must match scripts/03_network/train_corner_heatmap_v2.py.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


class ResNetFPNCornerNet(nn.Module):
    def __init__(self, heatmap_size: int = 64):
        super().__init__()
        self.heatmap_size = int(heatmap_size)
        backbone = models.resnet18(weights=None)
        self.stem = nn.Sequential(
            backbone.conv1, backbone.bn1, backbone.relu, backbone.maxpool
        )
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.layer4 = backbone.layer4
        self.lat4 = nn.Conv2d(512, 128, 1)
        self.lat3 = nn.Conv2d(256, 128, 1)
        self.lat2 = nn.Conv2d(128, 128, 1)
        self.lat1 = nn.Conv2d(64, 128, 1)
        self.smooth = nn.Sequential(
            nn.Conv2d(128, 128, 3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
        )
        self.head = nn.Sequential(
            nn.Conv2d(128, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 8, 1),
        )

    def forward(self, x):
        x = self.stem(x)
        c1 = self.layer1(x)
        c2 = self.layer2(c1)
        c3 = self.layer3(c2)
        c4 = self.layer4(c3)
        p4 = self.lat4(c4)
        p3 = self.lat3(c3) + F.interpolate(p4, size=c3.shape[-2:], mode="nearest")
        p2 = self.lat2(c2) + F.interpolate(p3, size=c2.shape[-2:], mode="nearest")
        p1 = self.lat1(c1) + F.interpolate(p2, size=c1.shape[-2:], mode="nearest")
        feat = self.smooth(p1)
        logits = self.head(feat)
        return F.interpolate(
            logits,
            size=(self.heatmap_size, self.heatmap_size),
            mode="bilinear",
            align_corners=True,
        )


class ResNetFPNCornerVisNet(nn.Module):
    """Heatmap + explicit 8-d visibility logits (B8.7)."""

    def __init__(self, heatmap_size: int = 64):
        super().__init__()
        self.heatmap_size = int(heatmap_size)
        backbone = models.resnet18(weights=None)
        self.stem = nn.Sequential(
            backbone.conv1, backbone.bn1, backbone.relu, backbone.maxpool
        )
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.layer4 = backbone.layer4
        self.lat4 = nn.Conv2d(512, 128, 1)
        self.lat3 = nn.Conv2d(256, 128, 1)
        self.lat2 = nn.Conv2d(128, 128, 1)
        self.lat1 = nn.Conv2d(64, 128, 1)
        self.smooth = nn.Sequential(
            nn.Conv2d(128, 128, 3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
        )
        self.head = nn.Sequential(
            nn.Conv2d(128, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 8, 1),
        )
        self.vis_head = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(64, 8),
        )

    def forward(self, x):
        x = self.stem(x)
        c1 = self.layer1(x)
        c2 = self.layer2(c1)
        c3 = self.layer3(c2)
        c4 = self.layer4(c3)
        p4 = self.lat4(c4)
        p3 = self.lat3(c3) + F.interpolate(p4, size=c3.shape[-2:], mode="nearest")
        p2 = self.lat2(c2) + F.interpolate(p3, size=c2.shape[-2:], mode="nearest")
        p1 = self.lat1(c1) + F.interpolate(p2, size=c1.shape[-2:], mode="nearest")
        feat = self.smooth(p1)
        logits = self.head(feat)
        logits = F.interpolate(
            logits,
            size=(self.heatmap_size, self.heatmap_size),
            mode="bilinear",
            align_corners=True,
        )
        pooled = F.adaptive_avg_pool2d(feat, 1).flatten(1)
        vis_logits = self.vis_head(pooled)
        return logits, vis_logits


def load_corner_model(ckpt_path, device):
    """Load plain or visibility corner net from checkpoint."""
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ckpt.get("model_config", {}) if isinstance(ckpt, dict) else {}
    hm = int(cfg.get("heatmap_size", 64))
    has_vis = bool(cfg.get("has_visibility_head", False))
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    if not has_vis:
        has_vis = any(str(k).startswith("vis_head") for k in state.keys())
    model = (
        ResNetFPNCornerVisNet(hm).to(device)
        if has_vis
        else ResNetFPNCornerNet(hm).to(device)
    )
    model.load_state_dict(state, strict=True)
    model.eval()
    return model, ckpt, has_vis


def decode_argmax(logits: torch.Tensor) -> torch.Tensor:
    b, k, h, w = logits.shape
    idx = logits.reshape(b, k, -1).argmax(-1)
    return torch.stack([idx % w, idx // w], dim=-1).float()


def decode_local_softargmax(logits: torch.Tensor, radius: int = 2) -> torch.Tensor:
    """Sub-pixel heatmap decoding compatible with BB8-v3 checkpoints."""
    b, k, h, w = logits.shape
    idx = logits.reshape(b, k, -1).argmax(-1)
    x0, y0 = idx % w, idx // w
    out = torch.zeros((b, k, 2), device=logits.device, dtype=logits.dtype)
    for bi in range(b):
        for ki in range(k):
            xa, xb = max(0, int(x0[bi, ki]) - radius), min(w, int(x0[bi, ki]) + radius + 1)
            ya, yb = max(0, int(y0[bi, ki]) - radius), min(h, int(y0[bi, ki]) + radius + 1)
            patch = logits[bi, ki, ya:yb, xa:xb]
            weight = torch.softmax((patch - patch.max()).reshape(-1), dim=0)
            gy, gx = torch.meshgrid(
                torch.arange(ya, yb, device=logits.device, dtype=logits.dtype),
                torch.arange(xa, xb, device=logits.device, dtype=logits.dtype),
                indexing="ij",
            )
            out[bi, ki, 0] = (weight * gx.reshape(-1)).sum()
            out[bi, ki, 1] = (weight * gy.reshape(-1)).sum()
    return out


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--crop", type=Path, required=True, help="Square RGB crop image")
    p.add_argument(
        "--checkpoint",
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
    p.add_argument(
        "--K",
        type=str,
        default="",
        help="9 comma-separated K values in crop coordinates; "
        "if empty, use a diagnostic pinhole scaled to crop size",
    )
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", type=str, default="cuda")
    return p.parse_args()


def load_k(args: argparse.Namespace, crop_size: int) -> np.ndarray:
    if args.K:
        vals = [float(x) for x in args.K.split(",")]
        if len(vals) != 9:
            raise ValueError("--K needs 9 values")
        return np.asarray(vals, dtype=np.float64).reshape(3, 3)
    fx = 600.0 * crop_size / 640.0
    fy = 600.0 * crop_size / 480.0
    cx = cy = (crop_size - 1) / 2.0
    return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)


def main() -> int:
    args = parse_args()
    device = torch.device(
        args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu"
    )
    image_bgr = cv2.imread(str(args.crop), cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise FileNotFoundError(args.crop)
    h, w = image_bgr.shape[:2]
    if h != w:
        side = max(h, w)
        canvas = np.zeros((side, side, 3), dtype=np.uint8)
        canvas[:h, :w] = image_bgr
        image_bgr = cv2.resize(canvas, (256, 256))
    elif (h, w) != (256, 256):
        image_bgr = cv2.resize(image_bgr, (256, 256))

    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    tensor = torch.from_numpy(rgb.transpose(2, 0, 1)).float() / 255.0
    tensor = ((tensor - mean) / std).unsqueeze(0).to(device)

    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model_cfg = ckpt.get("model_config", {}) if isinstance(ckpt, dict) else {}
    heatmap_size = int(model_cfg.get("heatmap_size", 64))
    decoder = str(model_cfg.get("decoder", "argmax"))
    model = ResNetFPNCornerNet(heatmap_size).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    with torch.no_grad():
        logits = model(tensor)
        decode = decode_local_softargmax if decoder.startswith("local_softargmax") else decode_argmax
        corners_hm = decode(logits)[0].cpu().numpy()
    scale = (256 - 1) / (heatmap_size - 1)
    corners_2d = corners_hm * scale

    corners_3d = np.asarray(
        json.loads(args.corners_3d.read_text())["corners"], dtype=np.float64
    )
    K = load_k(args, 256)
    ok, rvec, tvec = cv2.solvePnP(
        corners_3d, corners_2d, K, np.zeros(5), flags=cv2.SOLVEPNP_EPNP
    )
    if ok:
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
    R, _ = cv2.Rodrigues(rvec) if ok else (np.eye(3), None)
    proj, _ = cv2.projectPoints(corners_3d, rvec, tvec, K, np.zeros(5))
    reproj = float(np.linalg.norm(proj.reshape(-1, 2) - corners_2d, axis=1).mean())

    vis = image_bgr.copy()
    for i, (x, y) in enumerate(corners_2d):
        cv2.circle(vis, (int(x), int(y)), 4, (0, 255, 255), -1)
        cv2.putText(
            vis,
            str(i),
            (int(x) + 3, int(y) - 3),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (0, 0, 255),
            1,
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    vis_path = args.output.with_suffix(".jpg")
    cv2.imwrite(str(vis_path), vis)
    report = {
        "crop": str(args.crop),
        "checkpoint": str(args.checkpoint),
        "device": str(device),
        "corners_2d_crop": corners_2d.tolist(),
        "K_crop": K.tolist(),
        "pnp_ok": bool(ok),
        "rotation": R.tolist(),
        "translation_mm": tvec.reshape(3).tolist() if ok else None,
        "reproj_mean_px": reproj if ok else None,
        "visualization": str(vis_path),
        "warning": "Without calibrated head_left K, pose is diagnostic only.",
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
