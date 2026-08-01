#!/usr/bin/env python3
"""E2 smoke: finetune B8.12a on amodal same-id labels (heatmap residual path).

Not full temporal E3. Center is derived as mean of supervised corners;
optional 8x2 offset head is trained jointly but heatmap remains primary.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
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

    def forward_feat(self, x):
        x = self.stem(x)
        c1 = self.layer1(x)
        c2 = self.layer2(c1)
        c3 = self.layer3(c2)
        c4 = self.layer4(c3)
        p4 = self.lat4(c4)
        p3 = self.lat3(c3) + F.interpolate(p4, size=c3.shape[-2:], mode="nearest")
        p2 = self.lat2(c2) + F.interpolate(p3, size=c2.shape[-2:], mode="nearest")
        p1 = self.lat1(c1) + F.interpolate(p2, size=c1.shape[-2:], mode="nearest")
        return self.smooth(p1)

    def forward(self, x):
        feat = self.forward_feat(x)
        logits = self.head(feat)
        return F.interpolate(
            logits,
            size=(self.heatmap_size, self.heatmap_size),
            mode="bilinear",
            align_corners=True,
        ), feat


class E2Net(nn.Module):
    def __init__(self, corner: ResNetFPNCornerNet):
        super().__init__()
        self.corner = corner
        self.offset_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 16),  # 8x2 center-offset in crop-norm [-1,1]-ish
        )

    def forward(self, x):
        hm, feat = self.corner(x)
        off = self.offset_head(feat).view(-1, 8, 2)
        return hm, off


def make_heatmap(corners_px, mask, size=64, sigma=2.0):
    hm = np.zeros((8, size, size), dtype=np.float32)
    scale = size / 256.0
    yy, xx = np.mgrid[0:size, 0:size]
    for i in range(8):
        if mask[i] < 0.5:
            continue
        x = float(corners_px[i, 0]) * scale
        y = float(corners_px[i, 1]) * scale
        if not np.isfinite(x) or not np.isfinite(y):
            continue
        g = np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * sigma**2))
        hm[i] = g
    return hm


class AmodalDS(Dataset):
    def __init__(self, rows, aug=False):
        self.rows = rows
        self.aug = aug

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        r = self.rows[idx]
        im = cv2.imread(r["abs_path"])
        im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
        im = cv2.resize(im, (256, 256))
        corners = np.asarray(r["corners_2d_amodal"], dtype=np.float64)
        mask = np.asarray(r.get("supervision_mask") or [1] * 8, dtype=np.float64)
        # No HFlip: absolute BB8 channel IDs are not left-right symmetric under flip.

        hm = make_heatmap(corners, mask, size=64)
        center = corners[mask >= 0.5].mean(axis=0) if (mask >= 0.5).any() else np.array([128.0, 128.0])
        offset = (corners - center[None, :]) / 128.0  # ~[-1,1]
        offset = np.nan_to_num(offset, nan=0.0)

        x = torch.from_numpy(im).permute(2, 0, 1).float() / 255.0
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        x = (x - mean) / std
        return (
            x,
            torch.from_numpy(hm),
            torch.from_numpy(offset.astype(np.float32)),
            torch.from_numpy(mask.astype(np.float32)),
        )


def decode_peaks(logits):
    # argmax peaks in heatmap space -> 256 crop
    b, k, h, w = logits.shape
    flat = logits.reshape(b, k, -1)
    idx = flat.argmax(-1)
    xs = (idx % w).float()
    ys = (idx // w).float()
    # to 256
    xs = xs * (256.0 / w)
    ys = ys * (256.0 / h)
    return torch.stack([xs, ys], dim=-1)


def pck(pred, gt, mask, thr=10.0):
    d = torch.linalg.norm(pred - gt, dim=-1)
    m = mask > 0.5
    if m.sum() == 0:
        return 0.0
    return float((d[m] <= thr).float().mean().item())


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--train",
        type=Path,
        default=Path("data/03_network/bb8_s9_amodal_sequence_v1/amodal_v1/train.jsonl"),
    )
    p.add_argument(
        "--val",
        type=Path,
        default=Path("data/03_network/bb8_s9_amodal_sequence_v1/amodal_v1/val_sequence.jsonl"),
    )
    p.add_argument("--output", type=Path, default=Path("data/04_train/corner_s9_e2_center_offset"))
    p.add_argument(
        "--init-ckpt",
        type=Path,
        default=Path("data/04_train/corner_heatmap_v3_b8_12a_from11a/best.pt"),
    )
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-4)
    return p.parse_args()


def load_jsonl(p: Path):
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]


def main():
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    train_rows = load_jsonl(args.train)
    val_rows = load_jsonl(args.val)
    print("train", len(train_rows), "val", len(val_rows))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    corner = ResNetFPNCornerNet(64)
    ckpt = torch.load(args.init_ckpt, map_location="cpu", weights_only=False)
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    corner.load_state_dict(state, strict=False)
    model = E2Net(corner).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    tr = DataLoader(AmodalDS(train_rows, aug=False), batch_size=args.batch_size, shuffle=True)
    va = DataLoader(AmodalDS(val_rows, aug=False), batch_size=args.batch_size, shuffle=False)

    best = None
    hist = []
    for ep in range(1, args.epochs + 1):
        model.train()
        loss_sum = 0.0
        n = 0
        for x, hm, off, mask in tr:
            x, hm, off, mask = x.to(device), hm.to(device), off.to(device), mask.to(device)
            pred_hm, pred_off = model(x)
            # heatmap: BCE on sigmoid vs gaussian targets (supervised channels)
            m = mask[:, :, None, None]
            bce = F.binary_cross_entropy_with_logits(pred_hm, hm, reduction="none")
            loss_hm = (bce * m).sum() / m.sum().clamp_min(1.0)
            mo = mask[:, :, None]
            loss_off = ((pred_off - off) ** 2 * mo).sum() / mo.sum().clamp_min(1.0)
            loss = loss_hm + 0.1 * loss_off
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            loss_sum += float(loss.item()) * x.size(0)
            n += x.size(0)

        model.eval()
        pck5 = pck10 = 0.0
        nv = 0
        with torch.no_grad():
            for x, hm, off, mask in va:
                x, hm, mask = x.to(device), hm.to(device), mask.to(device)
                pred_hm, _ = model(x)
                pred = decode_peaks(pred_hm)
                # gt from heatmap peaks too for consistent space, better from labels:
                # reconstruct gt peaks from hm argmax
                gt = decode_peaks(hm)
                pck5 += pck(pred, gt, mask, 5.0) * x.size(0)
                pck10 += pck(pred, gt, mask, 10.0) * x.size(0)
                nv += x.size(0)
        row = {
            "epoch": ep,
            "train_loss": loss_sum / max(n, 1),
            "val_pck5": pck5 / max(nv, 1),
            "val_pck10": pck10 / max(nv, 1),
        }
        hist.append(row)
        print(row)
        score = row["val_pck10"]
        if best is None or score >= best["score"]:
            best = {"score": score, "epoch": ep, "metrics": row}
            torch.save(
                {
                    "model": model.state_dict(),
                    "corner_init": str(args.init_ckpt),
                    "epoch": ep,
                    "metrics": row,
                    "note": "E2 amodal finetune smoke; small n — do not promote alone",
                },
                args.output / "best_e2.pt",
            )

    out = {"best": best, "history": hist, "train_n": len(train_rows), "val_n": len(val_rows)}
    (args.output / "TRAIN_SUMMARY.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
