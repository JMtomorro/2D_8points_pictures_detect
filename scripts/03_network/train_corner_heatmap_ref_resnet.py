#!/usr/bin/env python3
"""BoxDreamer-lite + ResNet18-FPN (STAGE-A5).

Query RGB goes through ResNet18-FPN.
Reference RGB + 8-ch Gaussian heatmaps (numbered corner demo) → identity vector → FiLM on query features.
Then decode 8 query heatmaps → PnP-ready corners.

Previous lite refs (small CNN) failed; this pairs the paper's reference-heatmap idea
with the A2 backbone that already unlocked synth PnP.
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
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=35)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--learning-rate", type=float, default=1e-3)
    p.add_argument("--backbone-lr", type=float, default=1e-4)
    p.add_argument("--heatmap-size", type=int, default=64)
    p.add_argument("--sigma", type=float, default=1.6)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--force", action="store_true")
    return p.parse_args()


def load_records(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def make_heatmaps(corners_hm, heatmap_size, sigma, grid_x, grid_y):
    dx = grid_x.unsqueeze(0) - corners_hm[:, 0, None, None]
    dy = grid_y.unsqueeze(0) - corners_hm[:, 1, None, None]
    return torch.exp(-(dx**2 + dy**2) / (2.0 * sigma**2))


class RefCornerDataset(Dataset):
    def __init__(self, records, ref_pool, heatmap_size, sigma, augment=False):
        self.records = records
        self.ref_pool = ref_pool
        self.heatmap_size = heatmap_size
        self.sigma = sigma
        self.augment = augment
        grid = torch.arange(heatmap_size, dtype=torch.float32)
        self.grid_y, self.grid_x = torch.meshgrid(grid, grid, indexing="ij")
        self.mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

    def __len__(self):
        return len(self.records)

    def _load_rgb(self, path: str, augment: bool):
        image_bgr = cv2.imread(path, cv2.IMREAD_COLOR)
        if image_bgr is None:
            raise FileNotFoundError(path)
        image = image_bgr
        if augment:
            hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV).astype(np.float32)
            hsv[:, :, 2] *= random.uniform(0.7, 1.3)
            hsv[:, :, 1] *= random.uniform(0.8, 1.2)
            hsv = np.clip(hsv, 0, 255).astype(np.uint8)
            image = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
            if random.random() < 0.25:
                image = cv2.GaussianBlur(image, (3, 3), 0)
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        tensor = torch.from_numpy(image_rgb.transpose(2, 0, 1)).float() / 255.0
        tensor = (tensor - self.mean) / self.std
        return tensor, image_bgr.shape[0]

    def _pick_ref(self, query_id: str, index: int) -> dict:
        # Prefer a different crop; fall back to any other sample.
        for _ in range(16):
            ref = self.ref_pool[random.randrange(len(self.ref_pool))]
            if ref["sample_id"] != query_id:
                return ref
        return self.ref_pool[(index + 1) % len(self.ref_pool)]

    def __getitem__(self, index: int) -> dict:
        q = self.records[index]
        r = self._pick_ref(q["sample_id"], index)
        q_img, q_size = self._load_rgb(q["crop_image"], self.augment)
        r_img, r_size = self._load_rgb(r["crop_image"], False)
        q_corners = np.asarray(q["corners_2d_crop"], dtype=np.float32)
        r_corners = np.asarray(r["corners_2d_crop"], dtype=np.float32)
        q_hm = torch.from_numpy(q_corners) * ((self.heatmap_size - 1) / (q_size - 1))
        r_hm = torch.from_numpy(r_corners) * ((self.heatmap_size - 1) / (r_size - 1))
        target = make_heatmaps(q_hm, self.heatmap_size, self.sigma, self.grid_x, self.grid_y)
        ref_hm = make_heatmaps(r_hm, self.heatmap_size, self.sigma, self.grid_x, self.grid_y)
        # Upsample ref heatmaps to RGB size for concat with ref RGB.
        ref_hm_rgb = F.interpolate(
            ref_hm.unsqueeze(0), size=r_img.shape[-2:], mode="bilinear", align_corners=False
        )[0]
        ref_input = torch.cat([r_img, ref_hm_rgb], dim=0)  # 11 ch
        return {
            "image": q_img,
            "ref_input": ref_input,
            "heatmaps": target,
            "corners_heatmap": q_hm,
            "corners_image": torch.from_numpy(q_corners),
            "sample_id": q["sample_id"],
            "crop_image": q["crop_image"],
        }


class ResNetFPNQuery(nn.Module):
    def __init__(self):
        super().__init__()
        weights = models.ResNet18_Weights.IMAGENET1K_V1
        backbone = models.resnet18(weights=weights)
        self.stem = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu, backbone.maxpool)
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
        return self.smooth(p1)


class RefEncoder(nn.Module):
    """Light encoder for ref RGB(3)+HM(8)=11 channels → identity vector."""

    def __init__(self, out_dim=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(11, 64, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 256, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.fc = nn.Linear(256, out_dim)

    def forward(self, x):
        h = self.net(x).flatten(1)
        return self.fc(h)


class RefResNetCornerNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.query = ResNetFPNQuery()
        self.ref = RefEncoder(256)
        self.film = nn.Linear(256, 128 * 2)
        self.head = nn.Sequential(
            nn.Conv2d(128, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 8, 1),
        )

    def forward(self, query_rgb, ref_input):
        feat = self.query(query_rgb)
        ident = self.ref(ref_input)
        gamma, beta = self.film(ident).chunk(2, dim=-1)
        gamma = gamma.unsqueeze(-1).unsqueeze(-1)
        beta = beta.unsqueeze(-1).unsqueeze(-1)
        feat = feat * (1.0 + gamma) + beta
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
        logits = model(batch["image"].to(device), batch["ref_input"].to(device))
        losses.append(
            float(
                batch_loss(
                    logits,
                    batch["heatmaps"].to(device),
                    batch["corners_heatmap"].to(device),
                )
            )
        )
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
                canvas,
                f"{prefix}{i}",
                tuple(p + np.array([3, -3])),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.32,
                color,
                1,
                cv2.LINE_AA,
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
        logits = model(
            item["image"].unsqueeze(0).to(device),
            item["ref_input"].unsqueeze(0).to(device),
        )
        pred_hm = decode_argmax(logits)[0].cpu().numpy()
        pred = pred_hm * ((image_bgr.shape[0] - 1) / (logits.shape[-1] - 1))
        gt = np.asarray(record["corners_2d_crop"], dtype=np.float32)
        cv2.imwrite(
            str(output / f"{record['sample_id']}_prediction.jpg"),
            draw_prediction(image_bgr, gt, pred),
        )
        rows.append(
            {
                "sample_id": record["sample_id"],
                "crop_image": record["crop_image"],
                "K": record["K"],
                "crop": record["crop"],
                "corners_3d_mm": record["corners_3d_mm"],
                "corners_2d_crop_gt": record["corners_2d_crop"],
                "corners_2d_crop_pred": pred.astype(float).tolist(),
                "rotation_gt": record["rotation"],
                "translation_mm_gt": record["translation_mm"],
            }
        )
    with (output.parent / "val_predictions.jsonl").open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def save_history_plot(history, path):
    epochs = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), dpi=140)
    axes[0].plot(epochs, [h["train_loss"] for h in history], label="train")
    axes[0].plot(epochs, [h["val_loss"] for h in history], label="val")
    axes[0].legend()
    axes[0].set_title("Loss")
    axes[1].plot(epochs, [h["val_mean_corner_error_px"] for h in history], label="same-id")
    axes[1].plot(epochs, [h["val_reassign_mean_px"] for h in history], label="reassign")
    axes[1].legend()
    axes[1].set_title("Corner error")
    axes[2].plot(epochs, [h["val_non_identity_ratio"] for h in history], label="non-id")
    axes[2].set_ylim(0, 1)
    axes[2].legend()
    axes[2].set_title("Non-identity")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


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
    train_ds = RefCornerDataset(
        train_records, train_records, args.heatmap_size, args.sigma, augment=True
    )
    val_ds = RefCornerDataset(
        val_records, train_records, args.heatmap_size, args.sigma, augment=False
    )
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = RefResNetCornerNet().to(device)
    backbone_params, head_params = [], []
    for name, p in model.named_parameters():
        if name.startswith("query.stem") or name.startswith("query.layer"):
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

    print(
        json.dumps(
            {
                "device": str(device),
                "train": len(train_records),
                "val": len(val_records),
                "model": "RefResNet18-FPN-FiLM",
                "params": sum(p.numel() for p in model.parameters()),
            }
        ),
        flush=True,
    )

    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for batch in train_loader:
            opt.zero_grad(set_to_none=True)
            logits = model(batch["image"].to(device), batch["ref_input"].to(device))
            loss = batch_loss(
                logits,
                batch["heatmaps"].to(device),
                batch["corners_heatmap"].to(device),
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
        score = metrics["mean_corner_error_px"] + 40.0 * metrics["non_identity_ratio"]
        if score < best:
            best = score
            torch.save(payload, args.output / "best.pt")

    ckpt = torch.load(args.output / "best.pt", map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model"])
    final = evaluate(model, val_loader, device, image_size)
    summary = {
        "purpose": "STAGE-A5 BoxDreamer-lite ref heatmaps + ResNet18-FPN FiLM.",
        "device": str(device),
        "train_samples": len(train_ds),
        "val_samples": len(val_ds),
        "epochs": args.epochs,
        "best_epoch": int(ckpt["epoch"]),
        "best_metrics": final,
        "model": "RefResNet18-FPN-FiLM",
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
