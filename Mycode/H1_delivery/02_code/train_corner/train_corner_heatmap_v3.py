#!/usr/bin/env python3
"""BB8-v3 target-domain corner training.

Focused overnight upgrade over ``train_corner_heatmap_v2.py``:

* dynamic 64/128 heatmaps (the v2 flag was ignored by the model);
* local soft-argmax sub-pixel decoding;
* out-of-frame/invalid corner masking instead of edge clipping supervision;
* true Hungarian diagnostics;
* real-domain weighted sampling;
* real_val-led checkpoint selection with a separate synth guardrail;
* ``final`` samples are never loaded during training or selection.
"""

from __future__ import annotations

import argparse
import json
import os
import random
from collections import Counter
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
from scipy.optimize import linear_sum_assignment
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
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
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--learning-rate", type=float, default=5e-4)
    p.add_argument("--backbone-lr", type=float, default=5e-5)
    p.add_argument("--heatmap-size", type=int, choices=[64, 128], default=128)
    p.add_argument("--sigma", type=float, default=2.4)
    p.add_argument("--seed", type=int, default=20260731)
    p.add_argument("--init-ckpt", type=Path, default=None)
    p.add_argument("--real-sample-weight", type=float, default=12.0)
    p.add_argument(
        "--hard-sample-weight",
        type=float,
        default=0.0,
        help="Extra sampler weight for domains containing 'hard' (0=disabled).",
    )
    p.add_argument("--coord-weight", type=float, default=5.0)
    p.add_argument("--topo-weight", type=float, default=0.75)
    p.add_argument(
        "--repulsion-weight",
        type=float,
        default=0.0,
        help="Penalize two valid channels collapsing to the same peak (Plan A identity).",
    )
    p.add_argument("--strong-aug", action="store_true")
    p.add_argument(
        "--freeze-backbone",
        action="store_true",
        help="Freeze ResNet weights and BatchNorm statistics; train only FPN/head.",
    )
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument(
        "--selection-mode",
        choices=["real_val", "fixed"],
        default="real_val",
        help="fixed: use exactly N epochs and publish the last epoch; for final fit after hyperparameters are frozen.",
    )
    p.add_argument("--force", action="store_true")
    return p.parse_args()


def load_records(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


class CornerDataset(Dataset):
    def __init__(
        self,
        records: list[dict],
        heatmap_size: int,
        sigma: float,
        augment: bool = False,
        strong_aug: bool = False,
    ):
        self.records = records
        self.heatmap_size = heatmap_size
        self.sigma = sigma
        self.augment = augment
        self.strong_aug = strong_aug
        grid = torch.arange(heatmap_size, dtype=torch.float32)
        self.grid_y, self.grid_x = torch.meshgrid(grid, grid, indexing="ij")
        self.mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict:
        record = self.records[index]
        image = cv2.imread(record["crop_image"], cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(record["crop_image"])
        h, w = image.shape[:2]
        corners = np.asarray(record["corners_2d_crop"], dtype=np.float32).copy()
        valid = np.asarray(record.get("corner_valid", [1] * 8), dtype=np.float32)
        # Visible-only labels store NaN for invisible corners; keep them out of geometry.
        bad = ~np.isfinite(corners).all(axis=1)
        valid[bad] = 0.0
        corners[bad] = 0.0

        if self.augment:
            # Moderate target-domain DZI-like affine. Crucially, transformed
            # out-of-frame corners are masked, never clipped into fake border peaks.
            geo_p = 0.75 if self.strong_aug else 0.60
            if random.random() < geo_p:
                if self.strong_aug:
                    ang, scale_lim, trans_lim = 16.0, (0.86, 1.14), 0.06
                else:
                    ang, scale_lim, trans_lim = 9.0, (0.92, 1.08), 0.035
                angle = random.uniform(-ang, ang)
                scale = random.uniform(*scale_lim)
                tx = random.uniform(-trans_lim, trans_lim) * w
                ty = random.uniform(-trans_lim, trans_lim) * h
                mat = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), angle, scale)
                mat[0, 2] += tx
                mat[1, 2] += ty
                image = cv2.warpAffine(
                    image,
                    mat,
                    (w, h),
                    flags=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_REFLECT_101,
                )
                ones = np.ones((8, 1), dtype=np.float32)
                corners = (
                    mat @ np.concatenate([corners, ones], axis=1).T
                ).T.astype(np.float32)
                inside = (
                    (corners[:, 0] >= 0)
                    & (corners[:, 0] <= w - 1)
                    & (corners[:, 1] >= 0)
                    & (corners[:, 1] <= h - 1)
                )
                valid *= inside.astype(np.float32)

            hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV).astype(np.float32)
            if self.strong_aug:
                vlo, vhi, slo, shi = 0.60, 1.40, 0.70, 1.25
            else:
                vlo, vhi, slo, shi = 0.75, 1.25, 0.85, 1.15
            hsv[:, :, 2] *= random.uniform(vlo, vhi)
            hsv[:, :, 1] *= random.uniform(slo, shi)
            image = cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR)
            if random.random() < (0.45 if self.strong_aug else 0.25):
                k = random.choice([3, 5] if self.strong_aug else [3])
                image = cv2.GaussianBlur(image, (k, k), 0)
            if random.random() < (0.30 if self.strong_aug else 0.15):
                sigma_n = random.uniform(3, 10 if self.strong_aug else 6)
                noise = np.random.normal(0, sigma_n, image.shape).astype(np.float32)
                image = np.clip(image.astype(np.float32) + noise, 0, 255).astype(np.uint8)
            if random.random() < (0.25 if self.strong_aug else 0.10):
                quality = random.randint(45, 80)
                ok, enc = cv2.imencode(
                    ".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), quality]
                )
                if ok:
                    image = cv2.imdecode(enc, cv2.IMREAD_COLOR)

        safe = corners.copy()
        safe[:, 0] = np.clip(safe[:, 0], 0, w - 1)
        safe[:, 1] = np.clip(safe[:, 1], 0, h - 1)
        hm_xy = torch.from_numpy(safe) * ((self.heatmap_size - 1) / (w - 1))
        dx = self.grid_x.unsqueeze(0) - hm_xy[:, 0, None, None]
        dy = self.grid_y.unsqueeze(0) - hm_xy[:, 1, None, None]
        heatmaps = torch.exp(-(dx.square() + dy.square()) / (2 * self.sigma**2))
        heatmaps *= torch.from_numpy(valid)[:, None, None]

        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        tensor = torch.from_numpy(rgb.transpose(2, 0, 1)).float() / 255.0
        tensor = (tensor - self.mean) / self.std
        return {
            "image": tensor,
            "heatmaps": heatmaps,
            "corners_heatmap": hm_xy,
            "corners_image": torch.from_numpy(corners),
            "corner_valid": torch.from_numpy(valid),
            "sample_id": record["sample_id"],
            "crop_image": record["crop_image"],
            "domain": record.get("domain", "unknown"),
        }


class ResNetFPNCornerNet(nn.Module):
    def __init__(self, heatmap_size: int = 128):
        super().__init__()
        self.heatmap_size = int(heatmap_size)
        backbone = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        c1 = self.layer1(x)
        c2 = self.layer2(c1)
        c3 = self.layer3(c2)
        c4 = self.layer4(c3)
        p4 = self.lat4(c4)
        p3 = self.lat3(c3) + F.interpolate(p4, size=c3.shape[-2:], mode="nearest")
        p2 = self.lat2(c2) + F.interpolate(p3, size=c2.shape[-2:], mode="nearest")
        p1 = self.lat1(c1) + F.interpolate(p2, size=c1.shape[-2:], mode="nearest")
        logits = self.head(self.smooth(p1))
        return F.interpolate(
            logits,
            size=(self.heatmap_size, self.heatmap_size),
            mode="bilinear",
            align_corners=True,
        )


def soft_coordinates(logits: torch.Tensor) -> torch.Tensor:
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


def decode_local_softargmax(logits: torch.Tensor, radius: int = 2) -> torch.Tensor:
    """Sub-pixel decode inside a small window around each heatmap maximum."""
    b, k, h, w = logits.shape
    flat_idx = logits.reshape(b, k, -1).argmax(-1)
    x0, y0 = flat_idx % w, flat_idx // w
    out = torch.zeros((b, k, 2), dtype=logits.dtype, device=logits.device)
    for bi in range(b):
        for ki in range(k):
            xa = max(0, int(x0[bi, ki]) - radius)
            xb = min(w, int(x0[bi, ki]) + radius + 1)
            ya = max(0, int(y0[bi, ki]) - radius)
            yb = min(h, int(y0[bi, ki]) + radius + 1)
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


def masked_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    target_xy: torch.Tensor,
    valid: torch.Tensor,
    coord_weight: float = 5.0,
    topo_weight: float = 0.75,
    repulsion_weight: float = 0.0,
    repulsion_margin: float = 0.08,
) -> tuple[torch.Tensor, dict]:
    valid = valid.float()
    channel_weight = valid[:, :, None, None]
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    pos_weight = 10.0
    bce = bce * (1.0 + (pos_weight - 1.0) * targets)
    hm = (bce * channel_weight).sum() / (
        channel_weight.sum().clamp_min(1.0) * logits.shape[-1] * logits.shape[-2]
    )
    pred = soft_coordinates(logits)
    coord_raw = F.smooth_l1_loss(
        pred / logits.shape[-1],
        target_xy / logits.shape[-1],
        reduction="none",
    ).mean(-1)
    coord = (coord_raw * valid).sum() / valid.sum().clamp_min(1.0)

    topo_terms = []
    for a, b in EDGES:
        edge_valid = valid[:, a] * valid[:, b]
        pred_len = torch.linalg.norm(pred[:, a] - pred[:, b], dim=-1)
        gt_len = torch.linalg.norm(target_xy[:, a] - target_xy[:, b], dim=-1)
        raw = F.smooth_l1_loss(
            pred_len / logits.shape[-1],
            gt_len / logits.shape[-1],
            reduction="none",
        )
        topo_terms.append((raw * edge_valid, edge_valid))
    topo_num = sum(x.sum() for x, _ in topo_terms)
    topo_den = sum(v.sum() for _, v in topo_terms).clamp_min(1.0)
    topo = topo_num / topo_den

    repulsion = logits.new_zeros(())
    if repulsion_weight > 0:
        # Softmin hinge: valid channel pairs should not collapse in normalized xy.
        pn = pred / logits.shape[-1]
        d = torch.linalg.norm(pn[:, :, None, :] - pn[:, None, :, :], dim=-1)
        eye = torch.eye(d.shape[-1], device=d.device, dtype=d.dtype)[None]
        pair = valid[:, :, None] * valid[:, None, :] * (1.0 - eye)
        hinge = F.relu(repulsion_margin - d) * pair
        repulsion = hinge.sum() / pair.sum().clamp_min(1.0)

    total = hm + coord_weight * coord + topo_weight * topo + repulsion_weight * repulsion
    return total, {
        "hm": float(hm.detach()),
        "coord": float(coord.detach()),
        "topo": float(topo.detach()),
        "repulsion": float(repulsion.detach()),
    }


def sample_metrics(gt: np.ndarray, pred: np.ndarray, valid: np.ndarray) -> dict:
    mask = valid.astype(bool)
    gt, pred = gt[mask], pred[mask]
    if len(gt) == 0:
        return {}
    same = np.linalg.norm(gt - pred, axis=1)
    cost = np.linalg.norm(gt[:, None, :] - pred[None, :, :], axis=2)
    ri, ci = linear_sum_assignment(cost)
    identity = len(gt) == 8 and np.array_equal(ci, np.arange(8))
    return {
        "same_mean": float(same.mean()),
        "same_all": same.tolist(),
        "hungarian_mean": float(cost[ri, ci].mean()),
        "identity": bool(identity),
        "n_valid": int(len(gt)),
    }


def summarize(items: list[dict]) -> dict:
    items = [x for x in items if x]
    if not items:
        return {"n": 0}
    same_all = np.asarray([v for x in items for v in x["same_all"]], dtype=np.float64)
    same_mean = np.asarray([x["same_mean"] for x in items], dtype=np.float64)
    hung = np.asarray([x["hungarian_mean"] for x in items], dtype=np.float64)
    full = [x for x in items if x["n_valid"] == 8]
    return {
        "n": len(items),
        "same_id_mean_px": float(same_mean.mean()),
        "same_id_median_px": float(np.median(same_mean)),
        "true_hungarian_mean_px": float(hung.mean()),
        "same_minus_hungarian_px": float(same_mean.mean() - hung.mean()),
        "non_identity_ratio": float(
            np.mean([not x["identity"] for x in full])
        ) if full else None,
        **{
            f"pck@{t}px_per_corner": float((same_all <= t).mean())
            for t in (5, 10, 15, 25)
        },
        "valid_corners": int(len(same_all)),
    }


@torch.no_grad()
def evaluate(model, loader, device, image_size: int) -> tuple[dict, list[dict]]:
    model.eval()
    by_domain: dict[str, list[dict]] = {}
    predictions: list[dict] = []
    for batch in loader:
        logits = model(batch["image"].to(device))
        pred_hm = decode_local_softargmax(logits)
        scale = (image_size - 1) / (logits.shape[-1] - 1)
        pred_img = (pred_hm * scale).cpu().numpy()
        gt_img = batch["corners_image"].numpy()
        valid = batch["corner_valid"].numpy()
        for i in range(len(pred_img)):
            domain = batch["domain"][i]
            metric = sample_metrics(gt_img[i], pred_img[i], valid[i])
            by_domain.setdefault(domain, []).append(metric)
            predictions.append(
                {
                    "sample_id": batch["sample_id"][i],
                    "crop_image": batch["crop_image"][i],
                    "domain": domain,
                    "corners_2d_crop_gt": gt_img[i].astype(float).tolist(),
                    "corners_2d_crop_pred": pred_img[i].astype(float).tolist(),
                    "corner_valid": valid[i].astype(int).tolist(),
                }
            )
    report = {domain: summarize(items) for domain, items in sorted(by_domain.items())}
    report["all"] = summarize([x for items in by_domain.values() for x in items])
    return report, predictions


def selection_score(report: dict) -> float:
    real = report.get("real_val", {"n": 0})
    if real.get("n", 0) == 0:
        raise RuntimeError("real_val is required for BB8-v3 checkpoint selection")
    non_id = real.get("non_identity_ratio")
    score = real["same_id_mean_px"] + 40.0 * (non_id if non_id is not None else 1.0)
    synth = next(
        (metrics for domain, metrics in report.items() if domain.startswith("synth")),
        {"n": 0},
    )
    if synth.get("n", 0):
        score += 0.10 * synth["same_id_mean_px"]
    return float(score)


def plot_history(history: list[dict], path: Path) -> None:
    epochs = [x["epoch"] for x in history]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), dpi=140)
    axes[0].plot(epochs, [x["train_loss"] for x in history])
    axes[0].set_title("Train loss")
    if history[0]["real_mean"] is not None:
        axes[1].plot(epochs, [x["real_mean"] for x in history], label="real same-id")
        axes[1].plot(epochs, [x["real_hungarian"] for x in history], label="real rematched")
        axes[1].legend()
        axes[2].plot(epochs, [x["real_non_id"] for x in history], label="real non-id")
    else:
        axes[1].text(0.5, 0.5, "fixed final-fit\\n(no real validation)", ha="center")
    axes[2].plot(epochs, [x["score"] / 50.0 for x in history], label="score/50")
    axes[2].set_ylim(0, 1.2)
    axes[2].legend()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def save_predictions(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> int:
    args = parse_args()
    if args.output.exists() and any(args.output.iterdir()) and not args.force:
        raise FileExistsError(f"{args.output} exists; use --force")
    args.output.mkdir(parents=True, exist_ok=True)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = True

    records = load_records(args.manifest)
    train_records = [r for r in records if r["split"] == "train"]
    val_records = [r for r in records if r["split"] in ("val", "synth_val")]
    forbidden = [r for r in records if r["split"] == "final"]
    if not train_records or not val_records:
        raise RuntimeError("empty train or val set")

    train_ds = CornerDataset(
        train_records, args.heatmap_size, args.sigma, True, args.strong_aug
    )
    val_ds = CornerDataset(val_records, args.heatmap_size, args.sigma, False, False)
    weights = []
    for r in train_records:
        dom = str(r.get("domain", ""))
        w = 1.0
        if dom.startswith("real"):
            w = float(args.real_sample_weight)
            if args.hard_sample_weight > 0 and (
                "hard" in dom or "spaced" in dom
            ):
                w *= float(args.hard_sample_weight)
        weights.append(w)
    sampler = WeightedRandomSampler(weights, num_samples=len(train_records), replacement=True)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ResNetFPNCornerNet(args.heatmap_size).to(device)
    if args.init_ckpt:
        ckpt = torch.load(args.init_ckpt, map_location=device, weights_only=False)
        state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
        model.load_state_dict(state, strict=True)
    if args.freeze_backbone:
        for name, param in model.named_parameters():
            if name.startswith(("stem", "layer")):
                param.requires_grad_(False)

    backbone, head = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        (backbone if name.startswith(("stem", "layer")) else head).append(param)
    groups = [{"params": head, "lr": args.learning_rate}]
    if backbone:
        groups.insert(0, {"params": backbone, "lr": args.backbone_lr})
    optimizer = torch.optim.AdamW(groups, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    image_size = cv2.imread(train_records[0]["crop_image"]).shape[0]

    run_config = {
        "manifest": str(args.manifest),
        "output": str(args.output),
        "device": str(device),
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "args": vars(args) | {
            "manifest": str(args.manifest),
            "output": str(args.output),
            "init_ckpt": str(args.init_ckpt) if args.init_ckpt else None,
        },
        "counts": dict(Counter(r["domain"] + ":" + r["split"] for r in records)),
        "final_excluded_count": len(forbidden),
        "model_parameters": sum(p.numel() for p in model.parameters()),
        "selection": (
            "real_val same-id + 40*non-id + 0.1*synth mean"
            if args.selection_mode == "real_val"
            else "fixed epoch count chosen before merging adapt+val; last epoch is published"
        ),
    }
    (args.output / "run_config.json").write_text(
        json.dumps(run_config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    history, best_score = [], float("inf")
    for epoch in range(1, args.epochs + 1):
        model.train()
        if args.freeze_backbone:
            model.stem.eval()
            model.layer1.eval()
            model.layer2.eval()
            model.layer3.eval()
            model.layer4.eval()
        losses = []
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                logits = model(batch["image"].to(device, non_blocking=True))
                loss, _ = masked_loss(
                    logits,
                    batch["heatmaps"].to(device, non_blocking=True),
                    batch["corners_heatmap"].to(device, non_blocking=True),
                    batch["corner_valid"].to(device, non_blocking=True),
                    coord_weight=args.coord_weight,
                    topo_weight=args.topo_weight,
                    repulsion_weight=args.repulsion_weight,
                )
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            losses.append(float(loss.detach()))
        scheduler.step()
        report, _ = evaluate(model, val_loader, device, image_size)
        real = report.get("real_val")
        score = selection_score(report) if args.selection_mode == "real_val" else float(epoch)
        row = {
            "epoch": epoch,
            "train_loss": float(np.mean(losses)),
            "real_mean": real["same_id_mean_px"] if real else None,
            "real_median": real["same_id_median_px"] if real else None,
            "real_hungarian": real["true_hungarian_mean_px"] if real else None,
            "real_non_id": real["non_identity_ratio"] if real else None,
            "real_pck10": real["pck@10px_per_corner"] if real else None,
            "real_pck25": real["pck@25px_per_corner"] if real else None,
            "synth_mean": next(
                (
                    metrics.get("same_id_mean_px")
                    for domain, metrics in report.items()
                    if domain.startswith("synth")
                ),
                None,
            ),
            "score": score,
        }
        history.append(row)
        payload = {
            "model": model.state_dict(),
            "epoch": epoch,
            "metrics": report,
            "model_config": {
                "architecture": "ResNet18-FPN-BB8-v3",
                "heatmap_size": args.heatmap_size,
                "decoder": "local_softargmax_r2",
            },
        }
        torch.save(payload, args.output / "last.pt")
        if args.selection_mode == "fixed" or score < best_score:
            best_score = score
            torch.save(payload, args.output / "best.pt")
        print(json.dumps(row), flush=True)

    best = torch.load(args.output / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(best["model"])
    report, predictions = evaluate(model, val_loader, device, image_size)
    summary = {
        "purpose": "BB8-v3 leakage-free target-domain training",
        "best_epoch": best["epoch"],
        "best_score": (
            selection_score(report) if args.selection_mode == "real_val" else None
        ),
        "selection_mode": args.selection_mode,
        "metrics_by_domain": report,
        "final_samples_never_loaded": len(forbidden),
        "limitations": [
            "real_val is small and occluded corners are manually inferred",
            "pose accuracy still needs calibrated camera and metric GT",
        ],
    }
    (args.output / "history.json").write_text(
        json.dumps(history, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (args.output / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    save_predictions(args.output / "val_predictions.jsonl", predictions)
    plot_history(history, args.output / "training_curves.png")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
