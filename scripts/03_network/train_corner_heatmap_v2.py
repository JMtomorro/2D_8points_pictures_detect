#!/usr/bin/env python3
"""Stronger single-image BB8 heatmap baseline (Round-A2).

ResNet18 ImageNet backbone + light FPN-style decoder, soft-argmax friendly
heatmaps, identity-aware validation metrics.
"""

from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/action4-matplotlib-cache")

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import models


EDGES = [
    (0, 1), (1, 2), (2, 3), (3, 0),
    (4, 5), (5, 6), (6, 7), (7, 4),
    (0, 4), (1, 5), (2, 6), (3, 7),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--backbone-lr", type=float, default=1e-4)
    parser.add_argument("--heatmap-size", type=int, default=64)
    parser.add_argument("--sigma", type=float, default=1.6)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--init-ckpt", type=Path, default=None, help="Warm-start from prior best.pt")
    parser.add_argument(
        "--strong-aug",
        action="store_true",
        help="Heavier blur/noise/brightness to shrink real-video domain gap.",
    )
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def load_records(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


class CornerDataset(Dataset):
    def __init__(self, records, heatmap_size, sigma, augment=False, strong_aug=False):
        self.records = records
        self.heatmap_size = heatmap_size
        self.sigma = sigma
        self.augment = augment
        self.strong_aug = strong_aug
        grid = torch.arange(heatmap_size, dtype=torch.float32)
        self.grid_y, self.grid_x = torch.meshgrid(grid, grid, indexing="ij")
        self.mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        image_bgr = cv2.imread(record["crop_image"], cv2.IMREAD_COLOR)
        if image_bgr is None:
            raise FileNotFoundError(record["crop_image"])
        corners = np.asarray(record["corners_2d_crop"], dtype=np.float32).copy()
        image = image_bgr
        if self.augment:
            # Mild in-plane geometry (corners stay in sync) — critical for real pose diversity.
            h, w = image.shape[:2]
            geo_p = 0.9 if self.strong_aug else 0.65
            if random.random() < geo_p:
                ang = random.uniform(-22.0, 22.0) if self.strong_aug else random.uniform(-12.0, 12.0)
                sc = random.uniform(0.82, 1.18) if self.strong_aug else random.uniform(0.9, 1.1)
                tx = random.uniform(-0.08, 0.08) * w if self.strong_aug else random.uniform(-0.04, 0.04) * w
                ty = random.uniform(-0.08, 0.08) * h if self.strong_aug else random.uniform(-0.04, 0.04) * h
                M = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), ang, sc)
                M[0, 2] += tx
                M[1, 2] += ty
                image = cv2.warpAffine(
                    image, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101
                )
                ones = np.ones((corners.shape[0], 1), dtype=np.float32)
                corners = (M @ np.concatenate([corners, ones], axis=1).T).T.astype(np.float32)
                corners[:, 0] = np.clip(corners[:, 0], 0, w - 1)
                corners[:, 1] = np.clip(corners[:, 1], 0, h - 1)
            hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV).astype(np.float32)
            v_lo, v_hi = (0.45, 1.55) if self.strong_aug else (0.7, 1.3)
            s_lo, s_hi = (0.55, 1.35) if self.strong_aug else (0.8, 1.2)
            hsv[:, :, 2] *= random.uniform(v_lo, v_hi)
            hsv[:, :, 1] *= random.uniform(s_lo, s_hi)
            hsv = np.clip(hsv, 0, 255).astype(np.uint8)
            image = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
            blur_p = 0.55 if self.strong_aug else 0.3
            if random.random() < blur_p:
                k = random.choice([3, 5, 7] if self.strong_aug else [3, 5])
                image = cv2.GaussianBlur(image, (k, k), 0)
            if self.strong_aug and random.random() < 0.35:
                noise = np.random.normal(0, random.uniform(4, 14), image.shape).astype(np.float32)
                image = np.clip(image.astype(np.float32) + noise, 0, 255).astype(np.uint8)
            if self.strong_aug and random.random() < 0.25:
                q = random.randint(35, 75)
                ok, enc = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), q])
                if ok:
                    image = cv2.imdecode(enc, cv2.IMREAD_COLOR)
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        tensor = torch.from_numpy(image_rgb.transpose(2, 0, 1)).float() / 255.0
        tensor = (tensor - self.mean) / self.std
        image_size = image_bgr.shape[0]
        corners_hm = torch.from_numpy(corners) * ((self.heatmap_size - 1) / (image_size - 1))
        dx = self.grid_x.unsqueeze(0) - corners_hm[:, 0, None, None]
        dy = self.grid_y.unsqueeze(0) - corners_hm[:, 1, None, None]
        heatmaps = torch.exp(-(dx**2 + dy**2) / (2.0 * self.sigma**2))
        return {
            "image": tensor,
            "heatmaps": heatmaps,
            "corners_heatmap": corners_hm,
            "corners_image": torch.from_numpy(corners),
            "sample_id": record["sample_id"],
            "crop_image": record["crop_image"],
        }


class ResNetFPNCornerNet(nn.Module):
    def __init__(self):
        super().__init__()
        weights = models.ResNet18_Weights.IMAGENET1K_V1
        backbone = models.resnet18(weights=weights)
        self.stem = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu, backbone.maxpool)
        self.layer1 = backbone.layer1  # 64
        self.layer2 = backbone.layer2  # 128
        self.layer3 = backbone.layer3  # 256
        self.layer4 = backbone.layer4  # 512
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
        return F.interpolate(logits, size=(64, 64), mode="bilinear", align_corners=True)


def soft_coordinates(logits):
    b, k, h, w = logits.shape
    prob = torch.softmax(logits.reshape(b, k, -1), dim=-1)
    gy, gx = torch.meshgrid(
        torch.arange(h, device=logits.device, dtype=logits.dtype),
        torch.arange(w, device=logits.device, dtype=logits.dtype),
        indexing="ij",
    )
    x = (prob * gx.reshape(1, 1, -1)).sum(-1)
    y = (prob * gy.reshape(1, 1, -1)).sum(-1)
    return torch.stack([x, y], dim=-1)


def decode_argmax(logits):
    b, k, h, w = logits.shape
    idx = logits.reshape(b, k, -1).argmax(-1)
    return torch.stack([idx % w, idx // w], dim=-1).float()


def batch_loss(logits, targets, target_xy):
    pw = torch.tensor(12.0, device=logits.device, dtype=logits.dtype)
    hm = F.binary_cross_entropy_with_logits(logits, targets, pos_weight=pw)
    pred = soft_coordinates(logits)
    coord = F.smooth_l1_loss(pred / logits.shape[-1], target_xy / logits.shape[-1])
    # topology: adjacent edge lengths in heatmap space
    edges = torch.tensor(EDGES, device=logits.device)
    pred_len = torch.linalg.norm(pred[:, edges[:, 0]] - pred[:, edges[:, 1]], dim=-1)
    gt_len = torch.linalg.norm(target_xy[:, edges[:, 0]] - target_xy[:, edges[:, 1]], dim=-1)
    topo = F.smooth_l1_loss(pred_len / logits.shape[-1], gt_len / logits.shape[-1])
    return hm + 4.0 * coord + 1.0 * topo


def hungarian_mean(gt, pred):
    cost = np.linalg.norm(gt[:, None, :] - pred[None, :, :], axis=2)
    used, total = set(), 0.0
    for i in range(8):
        for j in np.argsort(cost[i]):
            if int(j) not in used:
                used.add(int(j))
                total += float(cost[i, j])
                break
    return total / 8.0


def is_identity(gt, pred):
    cost = np.linalg.norm(gt[:, None, :] - pred[None, :, :], axis=2)
    used, perm = set(), []
    for i in range(8):
        for j in np.argsort(cost[i]):
            if int(j) not in used:
                used.add(int(j))
                perm.append(int(j))
                break
    return perm == list(range(8))


@torch.no_grad()
def evaluate(model, loader, device, image_size):
    model.eval()
    same, re, losses = [], [], []
    non_id, n = 0, 0
    for batch in loader:
        images = batch["image"].to(device)
        heatmaps = batch["heatmaps"].to(device)
        xy = batch["corners_heatmap"].to(device)
        logits = model(images)
        losses.append(float(batch_loss(logits, heatmaps, xy)))
        pred = decode_argmax(logits)
        scale = (image_size - 1) / (logits.shape[-1] - 1)
        pred_img = (pred * scale).cpu().numpy()
        gt_img = batch["corners_image"].numpy()
        for g, p in zip(gt_img, pred_img):
            same.append(float(np.linalg.norm(g - p, axis=1).mean()))
            re.append(hungarian_mean(g, p))
            if not is_identity(g, p):
                non_id += 1
            n += 1
    return {
        "loss": float(np.mean(losses)),
        "mean_corner_error_px": float(np.mean(same)),
        "median_corner_error_px": float(np.median(same)),
        "reassign_mean_px": float(np.mean(re)),
        "non_identity_ratio": float(non_id / max(n, 1)),
        "pck_0.1": float(np.mean(np.asarray(same) <= image_size * 0.1)),
        "n": n,
    }


def draw_prediction(image, gt, pred):
    canvas = image.copy()
    for points, color, prefix in ((gt, (40, 220, 40), "g"), (pred, (30, 40, 240), "p")):
        pts = np.round(points).astype(int)
        for a, b in EDGES:
            cv2.line(canvas, tuple(pts[a]), tuple(pts[b]), color, 2, cv2.LINE_AA)
        for i, p in enumerate(pts):
            cv2.circle(canvas, tuple(p), 3, color, -1, cv2.LINE_AA)
            cv2.putText(
                canvas, f"{prefix}{i}", tuple(p + np.array([3, -3])),
                cv2.FONT_HERSHEY_SIMPLEX, 0.32, color, 1, cv2.LINE_AA,
            )
    return canvas


@torch.no_grad()
def save_val_predictions(model, dataset, output, device):
    output.mkdir(parents=True, exist_ok=True)
    model.eval()
    rows = []
    for index, record in enumerate(dataset.records):
        image_bgr = cv2.imread(record["crop_image"], cv2.IMREAD_COLOR)
        item = dataset[index]
        logits = model(item["image"].unsqueeze(0).to(device))
        pred_hm = decode_argmax(logits)[0].cpu().numpy()
        pred = pred_hm * ((image_bgr.shape[0] - 1) / (logits.shape[-1] - 1))
        gt = np.asarray(record["corners_2d_crop"], dtype=np.float32)
        cv2.imwrite(str(output / f"{record['sample_id']}_prediction.jpg"), draw_prediction(image_bgr, gt, pred))
        rows.append({
            "sample_id": record["sample_id"],
            "crop_image": record["crop_image"],
            "K": record["K"],
            "crop": record["crop"],
            "corners_3d_mm": record["corners_3d_mm"],
            "corners_2d_crop_gt": record["corners_2d_crop"],
            "corners_2d_crop_pred": pred.astype(float).tolist(),
            "rotation_gt": record["rotation"],
            "translation_mm_gt": record["translation_mm"],
        })
    with (output.parent / "val_predictions.jsonl").open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def save_history_plot(history, path):
    epochs = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), dpi=140)
    axes[0].plot(epochs, [h["train_loss"] for h in history], label="train")
    axes[0].plot(epochs, [h["val_loss"] for h in history], label="val")
    axes[0].legend(); axes[0].set_title("Loss")
    axes[1].plot(epochs, [h["val_mean_corner_error_px"] for h in history], label="same-id")
    axes[1].plot(epochs, [h["val_reassign_mean_px"] for h in history], label="reassign")
    axes[1].legend(); axes[1].set_title("Corner error")
    axes[2].plot(epochs, [h["val_non_identity_ratio"] for h in history], label="non-id")
    axes[2].set_ylim(0, 1); axes[2].legend(); axes[2].set_title("Non-identity")
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def main() -> int:
    args = parse_args()
    if args.output.exists() and any(args.output.iterdir()) and not args.force:
        raise FileExistsError(f"{args.output} exists; pass --force")
    args.output.mkdir(parents=True, exist_ok=True)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(min(8, os.cpu_count() or 1))

    records = load_records(args.manifest)
    train_records = [r for r in records if r["split"] == "train"]
    val_records = [r for r in records if r["split"] == "val"]
    train_ds = CornerDataset(
        train_records, args.heatmap_size, args.sigma, augment=True, strong_aug=args.strong_aug
    )
    val_ds = CornerDataset(val_records, args.heatmap_size, args.sigma, augment=False)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ResNetFPNCornerNet().to(device)
    if args.init_ckpt is not None:
        ckpt = torch.load(args.init_ckpt, map_location=device, weights_only=True)
        state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
        model.load_state_dict(state, strict=True)
        print(json.dumps({"init_ckpt": str(args.init_ckpt)}), flush=True)
    backbone_params, head_params = [], []
    for name, p in model.named_parameters():
        if name.startswith(("stem", "layer")):
            backbone_params.append(p)
        else:
            head_params.append(p)
    opt = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": args.backbone_lr},
            {"params": head_params, "lr": args.learning_rate},
        ],
        weight_decay=1e-4,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    image_size = cv2.imread(train_records[0]["crop_image"]).shape[0]
    history, best = [], float("inf")

    print(json.dumps({
        "device": str(device), "train": len(train_records), "val": len(val_records),
        "model": "ResNet18-FPN", "params": sum(p.numel() for p in model.parameters()),
    }), flush=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for batch in train_loader:
            opt.zero_grad(set_to_none=True)
            logits = model(batch["image"].to(device))
            loss = batch_loss(
                logits, batch["heatmaps"].to(device), batch["corners_heatmap"].to(device)
            )
            loss.backward()
            opt.step()
            losses.append(float(loss.detach()))
        sched.step()
        metrics = evaluate(model, val_loader, device, image_size)
        row = {
            "epoch": epoch,
            "train_loss": float(np.mean(losses)),
            "val_loss": metrics["loss"],
            "val_mean_corner_error_px": metrics["mean_corner_error_px"],
            "val_median_corner_error_px": metrics["median_corner_error_px"],
            "val_reassign_mean_px": metrics["reassign_mean_px"],
            "val_non_identity_ratio": metrics["non_identity_ratio"],
            "val_pck_0.1": metrics["pck_0.1"],
        }
        history.append(row)
        print(json.dumps(row), flush=True)
        payload = {"model": model.state_dict(), "epoch": epoch, "metrics": metrics}
        torch.save(payload, args.output / "last.pt")
        # select by mean error + soft identity penalty
        score = metrics["mean_corner_error_px"] + 40.0 * metrics["non_identity_ratio"]
        if score < best:
            best = score
            torch.save(payload, args.output / "best.pt")

    ckpt = torch.load(args.output / "best.pt", map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model"])
    final = evaluate(model, val_loader, device, image_size)
    summary = {
        "purpose": "Round-A2 ResNet18-FPN single-image corner baseline.",
        "device": str(device),
        "train_samples": len(train_ds),
        "val_samples": len(val_ds),
        "epochs": args.epochs,
        "best_epoch": int(ckpt["epoch"]),
        "best_metrics": final,
        "model": "ResNet18-FPN",
        "model_parameters": sum(p.numel() for p in model.parameters()),
    }
    (args.output / "history.json").write_text(json.dumps(history, indent=2) + "\n")
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    save_history_plot(history, args.output / "training_curves.png")
    save_val_predictions(model, val_ds, args.output / "val_predictions", device)
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
