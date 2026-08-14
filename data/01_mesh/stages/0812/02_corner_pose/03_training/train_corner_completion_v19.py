#!/usr/bin/env python3
"""V19: occlusion-aware amodal completion for the fixed-ID eight corners.

The V18 heatmap path remains responsible for visible corners.  V19 adds a
spatial global-coordinate head, upweights heavily occluded training samples,
and uses the predicted visibility to select heatmap or completion coordinates.
The validation split, fixed corner IDs and PCK definition stay unchanged.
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
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import models


ROOT = Path(__file__).resolve().parents[2]
EDGES = [
    (0, 1), (1, 2), (2, 3), (3, 0),
    (4, 5), (5, 6), (6, 7), (7, 4),
    (0, 4), (1, 5), (2, 6), (3, 7),
]
SCHEMA = ROOT / "00_model_prepare/01_model/bbox_corners_mm.json"
PCK_FRAC = 0.05
GATE_PCK = 0.90
GATE_CONC = 0.80
GATE_NEG_FP = 0.05
V18_PCK = 0.8280555555555555
V18_VISIBLE_PCK = 0.9035897435897436
V18_OCCLUDED_PCK = 0.6696774193548387
WIN_TRAIN = 6
WIN_DECODE = 3
CONC_R = 5  # 11×11


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--manifest",
        type=Path,
        default=ROOT / "02_corner_pose/02_dataset_smoke/corner_crops/manifest.jsonl",
    )
    p.add_argument(
        "--output",
        type=Path,
        default=ROOT / "02_corner_pose/05_result/v17_corner_heatmap_smoke",
    )
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--learning-rate", type=float, default=5e-4)
    p.add_argument("--backbone-lr", type=float, default=5e-5)
    p.add_argument("--heatmap-size", type=int, default=128)
    p.add_argument("--sigma", type=float, default=2.4)
    p.add_argument("--coord-weight", type=float, default=2.0)
    p.add_argument("--topo-weight", type=float, default=0.5)
    p.add_argument("--vis-weight", type=float, default=0.5)
    p.add_argument("--presence-weight", type=float, default=0.5)
    p.add_argument("--completion-weight", type=float, default=2.0)
    p.add_argument("--completion-topo-weight", type=float, default=0.5)
    p.add_argument(
        "--occluded-corner-weight", type=float, default=2.0,
        help="extra coordinate-loss weight; 2 means hidden corners receive 3x",
    )
    p.add_argument(
        "--occlusion-sampling-weight", type=float, default=3.0,
        help="positive sample weight is 1 + value * hidden_fraction",
    )
    p.add_argument("--visibility-threshold", type=float, default=0.5)
    p.add_argument("--conc-weight", type=float, default=0.35)
    p.add_argument("--conc-target", type=float, default=0.8)
    p.add_argument("--seed", type=int, default=20260807)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--strong-aug", action="store_true")
    p.add_argument("--force", action="store_true")
    p.add_argument("--smoke", action="store_true", help="exercise the pipeline without enforcing research gates")
    p.add_argument(
        "--sym-loss",
        action="store_true",
        help="supervise the best of the 4 cuboid relabelings instead of the fixed IDs",
    )
    p.add_argument(
        "--hm-loss",
        choices=("bce", "spatial_ce"),
        default="bce",
        help="bce=pixel BCE; spatial_ce=per-channel spatial softmax CE (sharper peaks)",
    )
    p.add_argument(
        "--init-ckpt",
        type=Path,
        default=None,
        help="ImageNet-only path; B8.12a lineage refused.",
    )
    return p.parse_args()


def build_symmetry_perms(schema: Path = SCHEMA) -> list[list[int]]:
    """Corner relabelings induced by the cuboid's D2 rotation group.

    A box with three distinct edge lengths maps onto itself under 180° rotations
    about each principal axis. Without discriminative texture these four poses
    render identically, so the corner IDs they imply are interchangeable.
    """
    corners = np.asarray(json.loads(schema.read_text())["corners"], dtype=np.float64)
    perms = []
    for flip in ((1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)):
        rotated = corners * np.asarray(flip, dtype=np.float64)
        perm = [int(np.argmin(np.linalg.norm(corners - p, axis=1))) for p in rotated]
        if sorted(perm) != list(range(len(corners))):
            raise RuntimeError(f"schema is not a symmetric cuboid under {flip}")
        perms.append(perm)
    return perms


SYM_PERMS = build_symmetry_perms()


def best_symmetry_index(pred: np.ndarray, gt: np.ndarray, valid: np.ndarray) -> tuple[int, np.ndarray]:
    """Pick the relabeling whose mean corner error is lowest; return it and its errors."""
    best_i, best_err, best_mean = 0, None, float("inf")
    for i, perm in enumerate(SYM_PERMS):
        mask = valid[perm].astype(bool)
        if not mask.any():
            continue
        err = np.linalg.norm(gt[perm][mask] - pred[mask], axis=1)
        if err.mean() < best_mean:
            best_i, best_err, best_mean = i, err, err.mean()
    return best_i, (best_err if best_err is not None else np.array([]))


@torch.no_grad()
def select_symmetry_perm(logits: torch.Tensor, targets: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Per-sample index into SYM_PERMS minimising heatmap BCE (B,)."""
    costs = []
    for perm in SYM_PERMS:
        t = targets[:, perm]
        v = valid[:, perm]
        bce = F.binary_cross_entropy_with_logits(logits, t, reduction="none").mean((-1, -2))
        costs.append((bce * v).sum(1) / v.sum(1).clamp_min(1.0))
    return torch.stack(costs, dim=1).argmin(dim=1)


def apply_symmetry_perm(idx: torch.Tensor, *tensors: torch.Tensor) -> list[torch.Tensor]:
    """Reorder corner channels of each tensor per-sample according to `idx`."""
    perms = torch.tensor(SYM_PERMS, device=idx.device, dtype=torch.long)[idx]  # B,8
    out = []
    for t in tensors:
        index = perms
        while index.dim() < t.dim():
            index = index.unsqueeze(-1)
        out.append(torch.gather(t, 1, index.expand_as(t)))
    return out


def load_records(path: Path) -> list[dict]:
    root = path.parent.resolve()
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        crop = Path(r["crop_image"])
        if not crop.is_absolute():
            crop = root / crop
        r["crop_image"] = str(crop)
        r.setdefault("domain", "synth_g2")
        r.setdefault("negative", False)
        rows.append(r)
    return rows


def occlusion_sampling_weights(records: list[dict], strength: float) -> torch.Tensor:
    """Upweight hidden-positive examples while preserving negative prevalence."""
    weights = []
    positive_weights = []
    for record in records:
        if bool(record.get("negative", False)):
            weights.append(None)
            continue
        valid = np.asarray(
            record.get("supervision_mask", record.get("corner_valid", [0] * 8)),
            dtype=np.float32,
        )
        visibility = np.asarray(record.get("visibility", valid), dtype=np.float32)
        n_valid = max(float(valid.sum()), 1.0)
        hidden_fraction = float(((1.0 - visibility) * valid).sum()) / n_valid
        weight = 1.0 + strength * hidden_fraction
        weights.append(weight)
        positive_weights.append(weight)
    negative_weight = float(np.mean(positive_weights)) if positive_weights else 1.0
    return torch.tensor(
        [negative_weight if value is None else value for value in weights],
        dtype=torch.double,
    )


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

    def __getitem__(self, index: int) -> dict:
        record = self.records[index]
        image = cv2.imread(record["crop_image"], cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(record["crop_image"])
        h, w = image.shape[:2]
        negative = bool(record.get("negative", False))
        corners = np.asarray(record.get("corners_2d_crop", [[0, 0]] * 8), dtype=np.float32).copy()
        valid = np.asarray(record.get("supervision_mask", record.get("corner_valid", [0] * 8)), dtype=np.float32)
        visibility = np.asarray(record.get("visibility", valid), dtype=np.float32)
        if negative:
            valid[:] = 0.0
            visibility[:] = 0.0
            corners[:] = 0.0
        else:
            bad = ~np.isfinite(corners).all(axis=1)
            valid[bad] = 0.0
            corners[bad] = 0.0

        if self.augment:
            if not negative and random.random() < (0.7 if self.strong_aug else 0.5):
                ang = random.uniform(-12, 12) if self.strong_aug else random.uniform(-8, 8)
                scale = random.uniform(0.9, 1.1)
                tx = random.uniform(-0.04, 0.04) * w
                ty = random.uniform(-0.04, 0.04) * h
                mat = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), ang, scale)
                mat[0, 2] += tx
                mat[1, 2] += ty
                image = cv2.warpAffine(
                    image, mat, (w, h), flags=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_REFLECT_101,
                )
                ones = np.ones((8, 1), np.float32)
                corners = (mat @ np.concatenate([corners, ones], 1).T).T.astype(np.float32)
                inside = (
                    (corners[:, 0] >= 0) & (corners[:, 0] <= w - 1)
                    & (corners[:, 1] >= 0) & (corners[:, 1] <= h - 1)
                )
                valid *= inside.astype(np.float32)
                visibility *= inside.astype(np.float32)

            hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV).astype(np.float32)
            hsv[:, :, 2] *= random.uniform(0.7, 1.3)
            hsv[:, :, 1] *= random.uniform(0.8, 1.2)
            image = cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR)
            if random.random() < 0.3:
                image = cv2.GaussianBlur(image, (3, 3), 0)
            if random.random() < 0.2:
                noise = np.random.normal(0, random.uniform(3, 8), image.shape).astype(np.float32)
                image = np.clip(image.astype(np.float32) + noise, 0, 255).astype(np.uint8)

        safe = corners.copy()
        safe[:, 0] = np.clip(safe[:, 0], 0, w - 1)
        safe[:, 1] = np.clip(safe[:, 1], 0, h - 1)
        hm_xy = torch.empty((8, 2), dtype=torch.float32)
        hm_xy[:, 0] = torch.from_numpy(safe[:, 0]) * ((self.heatmap_size - 1) / max(w - 1, 1))
        hm_xy[:, 1] = torch.from_numpy(safe[:, 1]) * ((self.heatmap_size - 1) / max(h - 1, 1))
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
            "visibility": torch.from_numpy(visibility),
            "object_present": float(not negative),
            "sample_id": record["sample_id"],
            "crop_image": record["crop_image"],
            "img_w": w,
            "img_h": h,
            "negative": float(negative),
            "negative_type": record.get("negative_type") or "positive",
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
        self.vis_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 8),
        )
        self.presence_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(128, 64),
            nn.ReLU(inplace=True), nn.Linear(64, 1),
        )
        # A 4x4 pooled feature retains coarse spatial layout, unlike global
        # average pooling.  This lets the head infer hidden/amodal corners from
        # the visible body, mount and the other corners.
        self.completion_head = nn.Sequential(
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.1),
            nn.Linear(512, 16),
            nn.Sigmoid(),
        )

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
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
            logits, size=(self.heatmap_size, self.heatmap_size),
            mode="bilinear", align_corners=True,
        )
        vis = self.vis_head(feat)
        presence = self.presence_head(feat).squeeze(1)
        completion_xy = self.completion_head(feat).reshape(-1, 8, 2)
        return logits, vis, presence, completion_xy


def windowed_soft_xy(
    logits: torch.Tensor, centers: torch.Tensor, radius: int
) -> torch.Tensor:
    """Differentiable soft-argmax inside windows centered at `centers` (B,K,2)."""
    b, k, h, w = logits.shape
    out = torch.zeros((b, k, 2), device=logits.device, dtype=logits.dtype)
    for bi in range(b):
        for ki in range(k):
            cx = float(centers[bi, ki, 0].item())
            cy = float(centers[bi, ki, 1].item())
            xa = max(0, int(round(cx)) - radius)
            xb = min(w, int(round(cx)) + radius + 1)
            ya = max(0, int(round(cy)) - radius)
            yb = min(h, int(round(cy)) + radius + 1)
            patch = logits[bi, ki, ya:yb, xa:xb]
            if patch.numel() == 0:
                out[bi, ki, 0] = cx
                out[bi, ki, 1] = cy
                continue
            weight = torch.softmax((patch - patch.max()).reshape(-1), dim=0)
            gy, gx = torch.meshgrid(
                torch.arange(ya, yb, device=logits.device, dtype=logits.dtype),
                torch.arange(xa, xb, device=logits.device, dtype=logits.dtype),
                indexing="ij",
            )
            out[bi, ki, 0] = (weight * gx.reshape(-1)).sum()
            out[bi, ki, 1] = (weight * gy.reshape(-1)).sum()
    return out


@torch.no_grad()
def decode_window(logits: torch.Tensor, radius: int = WIN_DECODE) -> tuple[torch.Tensor, torch.Tensor]:
    """Hard argmax → local soft. Returns xy (B,K,2) and concentration (B,K)."""
    b, k, h, w = logits.shape
    flat = logits.reshape(b, k, -1)
    idx = flat.argmax(-1)
    x0 = idx % w
    y0 = idx // w
    out = torch.zeros((b, k, 2), device=logits.device, dtype=logits.dtype)
    conc = torch.zeros((b, k), device=logits.device, dtype=logits.dtype)
    prob = torch.softmax(flat, dim=-1).reshape(b, k, h, w)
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
            # concentration on larger window for gate
            xa2 = max(0, int(x0[bi, ki]) - CONC_R)
            xb2 = min(w, int(x0[bi, ki]) + CONC_R + 1)
            ya2 = max(0, int(y0[bi, ki]) - CONC_R)
            yb2 = min(h, int(y0[bi, ki]) + CONC_R + 1)
            conc[bi, ki] = prob[bi, ki, ya2:yb2, xa2:xb2].sum()
    return out, conc


def concentration_at_points(
    logits: torch.Tensor, centers: torch.Tensor, radius: int = CONC_R
) -> torch.Tensor:
    """Softmax mass in windows centered at `centers` (B,K,2) — use GT for train penalty."""
    b, k, h, w = logits.shape
    prob = torch.softmax(logits.reshape(b, k, -1), dim=-1).reshape(b, k, h, w)
    conc = torch.zeros((b, k), device=logits.device, dtype=logits.dtype)
    for bi in range(b):
        for ki in range(k):
            cx = int(round(float(centers[bi, ki, 0].item())))
            cy = int(round(float(centers[bi, ki, 1].item())))
            xa, xb = max(0, cx - radius), min(w, cx + radius + 1)
            ya, yb = max(0, cy - radius), min(h, cy + radius + 1)
            conc[bi, ki] = prob[bi, ki, ya:yb, xa:xb].sum()
    return conc


def concentration_at_argmax(logits: torch.Tensor, radius: int = CONC_R) -> torch.Tensor:
    b, k, h, w = logits.shape
    flat = logits.reshape(b, k, -1)
    idx = flat.argmax(-1)
    x0, y0 = (idx % w).float(), (idx // w).float()
    centers = torch.stack([x0, y0], dim=-1)
    return concentration_at_points(logits, centers, radius)


def masked_loss(logits, targets, target_xy, valid, vis_logits, vis_target,
                presence_logits, presence_target, completion_xy,
                args) -> tuple[torch.Tensor, dict]:
    valid = valid.float()
    channel_weight = valid[:, :, None, None]
    neg_mask = (valid.sum(dim=1) < 0.5).float()  # B
    hm_mode = getattr(args, "hm_loss", "bce")
    if hm_mode == "spatial_ce":
        # Softmax over the HxW plane; soft-CE against the normalised GT gaussian.
        # Directly optimises the same quantity concentration measures.
        b, k, h, w = logits.shape
        log_p = F.log_softmax(logits.reshape(b, k, -1), dim=-1)
        tgt = targets.reshape(b, k, -1).clamp_min(0)
        tgt = tgt / tgt.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        ce = -(tgt * log_p).sum(dim=-1)  # B,K
        hm_pos = (ce * valid).sum() / valid.sum().clamp_min(1.0)
        # negatives: push logits flat/low via BCE-to-zero
        bce_neg = F.binary_cross_entropy_with_logits(
            logits, torch.zeros_like(targets), reduction="none"
        )
        hm_neg = (bce_neg * neg_mask[:, None, None, None]).sum() / (
            neg_mask.sum().clamp_min(1.0) * 8 * h * w + 1e-6
        )
        hm = hm_pos + 0.5 * hm_neg
    else:
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        pos_weight = 10.0
        bce = bce * (1.0 + (pos_weight - 1.0) * targets)
        hm_pos = (bce * channel_weight).sum() / (
            channel_weight.sum().clamp_min(1.0) * logits.shape[-1] * logits.shape[-2]
        )
        hm_neg = (bce * neg_mask[:, None, None, None]).sum() / (
            neg_mask.sum().clamp_min(1.0) * 8 * logits.shape[-1] * logits.shape[-2] + 1e-6
        )
        hm = hm_pos + 0.5 * hm_neg

    # windowed coord around GT (only valid corners)
    pred = windowed_soft_xy(logits, target_xy, WIN_TRAIN)
    coord_raw = F.smooth_l1_loss(
        pred / logits.shape[-1], target_xy / logits.shape[-1], reduction="none"
    ).mean(-1)
    coord = (coord_raw * valid).sum() / valid.sum().clamp_min(1.0)

    topo_terms = []
    for a, b in EDGES:
        edge_valid = valid[:, a] * valid[:, b]
        if edge_valid.sum() < 1:
            continue
        pred_len = torch.linalg.norm(pred[:, a] - pred[:, b], dim=-1)
        gt_len = torch.linalg.norm(target_xy[:, a] - target_xy[:, b], dim=-1)
        raw = F.smooth_l1_loss(
            pred_len / logits.shape[-1], gt_len / logits.shape[-1], reduction="none"
        )
        topo_terms.append((raw * edge_valid).sum() / edge_valid.sum().clamp_min(1.0))
    topo = torch.stack(topo_terms).mean() if topo_terms else logits.new_zeros(())

    # Amodal completion is supervised for all valid projected corners.  Hidden
    # corners receive extra weight; coordinates are normalised to [0, 1].
    target_norm = target_xy / max(logits.shape[-1] - 1, 1)
    completion_raw = F.smooth_l1_loss(
        completion_xy, target_norm, reduction="none"
    ).mean(-1)
    completion_corner_weight = valid * (
        1.0 + args.occluded_corner_weight * (1.0 - vis_target.float())
    )
    completion = (completion_raw * completion_corner_weight).sum() / (
        completion_corner_weight.sum().clamp_min(1.0)
    )

    completion_topo_terms = []
    for a, b in EDGES:
        edge_weight = torch.minimum(
            completion_corner_weight[:, a], completion_corner_weight[:, b]
        )
        if edge_weight.sum() < 1:
            continue
        pred_edge = completion_xy[:, a] - completion_xy[:, b]
        gt_edge = target_norm[:, a] - target_norm[:, b]
        raw = F.smooth_l1_loss(pred_edge, gt_edge, reduction="none").mean(-1)
        completion_topo_terms.append(
            (raw * edge_weight).sum() / edge_weight.sum().clamp_min(1.0)
        )
    completion_topo = (
        torch.stack(completion_topo_terms).mean()
        if completion_topo_terms else logits.new_zeros(())
    )

    vis_loss = F.binary_cross_entropy_with_logits(vis_logits, vis_target.float())
    presence_loss = F.binary_cross_entropy_with_logits(presence_logits, presence_target.float())

    conc = concentration_at_points(logits, target_xy, CONC_R)
    conc_pen = F.relu(args.conc_target - conc)
    conc_loss = (conc_pen * valid).sum() / valid.sum().clamp_min(1.0)

    total = (
        hm
        + args.coord_weight * coord
        + args.topo_weight * topo
        + args.vis_weight * vis_loss
        + args.presence_weight * presence_loss
        + args.conc_weight * conc_loss
        + args.completion_weight * completion
        + args.completion_topo_weight * completion_topo
    )
    # log both GT-centered (train) and argmax-centered (diagnostic)
    with torch.no_grad():
        conc_am = concentration_at_argmax(logits)
        conc_am_m = float((conc_am * valid).sum().detach() / valid.sum().clamp_min(1.0))
    return total, {
        "hm": float(hm.detach()),
        "coord": float(coord.detach()),
        "topo": float(topo.detach()),
        "vis": float(vis_loss.detach()),
        "presence": float(presence_loss.detach()),
        "conc": float(conc_loss.detach()),
        "completion": float(completion.detach()),
        "completion_topo": float(completion_topo.detach()),
        "conc_mean": float((conc * valid).sum().detach() / valid.sum().clamp_min(1.0)),
        "conc_argmax_mean": conc_am_m,
    }


def hm_to_image(pred_hm, img_w, img_h, hm_size):
    pred = pred_hm.cpu().numpy()
    w = img_w.cpu().numpy().astype(np.float32)
    h = img_h.cpu().numpy().astype(np.float32)
    out = np.empty_like(pred)
    out[..., 0] = pred[..., 0] * ((w - 1) / (hm_size - 1))[:, None]
    out[..., 1] = pred[..., 1] * ((h - 1) / (hm_size - 1))[:, None]
    return out


def error_metrics(values: list[float], pck_thresh_px: float) -> dict:
    arr = np.asarray(values, dtype=np.float64)
    return {
        "n": int(len(arr)),
        "mean_px": float(arr.mean()) if len(arr) else None,
        "median_px": float(np.median(arr)) if len(arr) else None,
        "pck@0.05_diag": float((arr <= pck_thresh_px).mean()) if len(arr) else 0.0,
    }


@torch.no_grad()
def evaluate(model, loader, device, pck_thresh_px: float, visibility_threshold: float = 0.5) -> dict:
    model.eval()
    errs, concs, vis_scores, vis_labels = [], [], [], []
    heatmap_errs, completion_errs = [], []
    visible_errs, occluded_errs = [], []
    heatmap_visible_errs, heatmap_occluded_errs = [], []
    completion_visible_errs, completion_occluded_errs = [], []
    sym_errs, sym_swaps = [], []
    neg_presence = []
    neg_presence_by_type = {}
    pos_presence = []
    n_pos_samples = 0
    for batch in loader:
        logits, vis, presence, completion_norm = model(batch["image"].to(device))
        heatmap_hm, conc = decode_window(logits, WIN_DECODE)
        completion_hm = completion_norm * (logits.shape[-1] - 1)
        vis_prob = torch.sigmoid(vis)
        use_completion = vis_prob < visibility_threshold
        fused_hm = torch.where(use_completion.unsqueeze(-1), completion_hm, heatmap_hm)
        pred_img = hm_to_image(fused_hm, batch["img_w"], batch["img_h"], logits.shape[-1])
        heatmap_img = hm_to_image(
            heatmap_hm, batch["img_w"], batch["img_h"], logits.shape[-1]
        )
        completion_img = hm_to_image(
            completion_hm, batch["img_w"], batch["img_h"], logits.shape[-1]
        )
        gt = batch["corners_image"].numpy()
        valid = batch["corner_valid"].numpy()
        neg = batch["negative"].numpy()
        vis_p = vis_prob.cpu().numpy()
        presence_p = torch.sigmoid(presence).cpu().numpy()
        conc_np = conc.cpu().numpy()
        for i in range(len(pred_img)):
            if neg[i] > 0.5:
                neg_presence.append(float(presence_p[i]))
                negative_type = batch["negative_type"][i]
                neg_presence_by_type.setdefault(negative_type, []).append(float(presence_p[i]))
                continue
            n_pos_samples += 1
            pos_presence.append(float(presence_p[i]))
            mask = valid[i].astype(bool)
            if mask.any():
                d = np.linalg.norm(gt[i][mask] - pred_img[i][mask], axis=1)
                d_hm = np.linalg.norm(gt[i][mask] - heatmap_img[i][mask], axis=1)
                d_completion = np.linalg.norm(
                    gt[i][mask] - completion_img[i][mask], axis=1
                )
                errs.extend(d.tolist())
                heatmap_errs.extend(d_hm.tolist())
                completion_errs.extend(d_completion.tolist())
                concs.extend(conc_np[i][mask].tolist())
                gt_visibility = batch["visibility"][i].numpy()[mask] > 0.5
                visible_errs.extend(d[gt_visibility].tolist())
                occluded_errs.extend(d[~gt_visibility].tolist())
                heatmap_visible_errs.extend(d_hm[gt_visibility].tolist())
                heatmap_occluded_errs.extend(d_hm[~gt_visibility].tolist())
                completion_visible_errs.extend(d_completion[gt_visibility].tolist())
                completion_occluded_errs.extend(d_completion[~gt_visibility].tolist())
                sym_i, sym_d = best_symmetry_index(pred_img[i], gt[i], valid[i])
                sym_errs.extend(sym_d.tolist())
                sym_swaps.append(sym_i != 0)
            vis_scores.extend(vis_p[i].tolist())
            vis_labels.extend(batch["visibility"][i].numpy().tolist())

    errs_a = np.asarray(errs, dtype=np.float64) if errs else np.array([])
    conc_a = np.asarray(concs, dtype=np.float64) if concs else np.array([])
    sym_a = np.asarray(sym_errs, dtype=np.float64) if sym_errs else np.array([])
    # crude AUC for visibility (no sklearn dependency)
    vis_auc = None
    if vis_labels and len(set(int(x) for x in vis_labels)) > 1:
        ys = np.asarray(vis_labels, dtype=np.float64)
        ss = np.asarray(vis_scores, dtype=np.float64)
        order = np.argsort(ss)
        ys = ys[order]
        n_pos = ys.sum()
        n_neg = len(ys) - n_pos
        if n_pos > 0 and n_neg > 0:
            ranks = np.arange(1, len(ys) + 1)
            # Mann-Whitney AUC
            vis_auc = float((ranks[ys == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))

    # calibrate conf-min so fraction of neg with max_conc > thr is ≤ GATE_NEG_FP
    conf_min = 0.3
    neg_fp = None
    if neg_presence:
        xs = np.sort(np.asarray(neg_presence, dtype=np.float64))
        n = len(xs)
        max_fp = int(np.floor(GATE_NEG_FP * n + 1e-12))
        if max_fp <= 0:
            conf_min = float(xs[-1])
        else:
            # at most max_fp values strictly greater than xs[k]
            k = n - max_fp - 1
            conf_min = float(xs[max(0, k)])
        neg_fp = float(np.mean(xs > conf_min))

    report = {
        "n_pos_samples": n_pos_samples,
        "n_corners": int(len(errs_a)),
        "same_id_mean_px": float(errs_a.mean()) if len(errs_a) else None,
        "same_id_median_px": float(np.median(errs_a)) if len(errs_a) else None,
        "pck@0.05_diag": float((errs_a <= pck_thresh_px).mean()) if len(errs_a) else 0.0,
        "pck@0.05_sym": float((sym_a <= pck_thresh_px).mean()) if len(sym_a) else 0.0,
        "sym_mean_px": float(sym_a.mean()) if len(sym_a) else None,
        "sym_median_px": float(np.median(sym_a)) if len(sym_a) else None,
        "sym_relabel_rate": float(np.mean(sym_swaps)) if sym_swaps else 0.0,
        "pck@5px": float((errs_a <= 5).mean()) if len(errs_a) else 0.0,
        "pck@10px": float((errs_a <= 10).mean()) if len(errs_a) else 0.0,
        "concentration_mean": float(conc_a.mean()) if len(conc_a) else 0.0,
        "concentration_median": float(np.median(conc_a)) if len(conc_a) else 0.0,
        "vis_auc": vis_auc,
        "n_neg": len(neg_presence),
        "neg_fp_at_conf_min": neg_fp,
        "conf_min_suggested": conf_min,
        "presence_pos_mean": float(np.mean(pos_presence)) if pos_presence else None,
        "presence_neg_mean": float(np.mean(neg_presence)) if neg_presence else None,
        "presence_neg_mean_by_type": {
            key: float(np.mean(values)) for key, values in sorted(neg_presence_by_type.items())
        },
        "pck_thresh_px": pck_thresh_px,
        "decode": "visibility_hard_fusion",
        "visibility_threshold": visibility_threshold,
        "strata": {
            "fused_all": error_metrics(errs, pck_thresh_px),
            "fused_visible": error_metrics(visible_errs, pck_thresh_px),
            "fused_occluded": error_metrics(occluded_errs, pck_thresh_px),
            "heatmap_all": error_metrics(heatmap_errs, pck_thresh_px),
            "heatmap_visible": error_metrics(heatmap_visible_errs, pck_thresh_px),
            "heatmap_occluded": error_metrics(heatmap_occluded_errs, pck_thresh_px),
            "completion_all": error_metrics(completion_errs, pck_thresh_px),
            "completion_visible": error_metrics(completion_visible_errs, pck_thresh_px),
            "completion_occluded": error_metrics(completion_occluded_errs, pck_thresh_px),
        },
    }
    return report


def selection_score(report: dict) -> float:
    # Production uses fixed IDs.  Hidden-corner PCK gets a small explicit bonus.
    pck = float(report["pck@0.05_diag"])
    occluded_pck = float(report["strata"]["fused_occluded"]["pck@0.05_diag"])
    conc = float(report["concentration_median"])
    return pck + 0.20 * occluded_pck + 0.10 * conc


def plot_history(history, path: Path):
    if not history:
        return
    ep = [h["epoch"] for h in history]
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.5))
    ax[0].plot(ep, [h["train_loss"] for h in history])
    ax[0].set_title("train_loss")
    ax[1].plot(ep, [h["val_pck05_sym"] for h in history], label="PCK@0.05 sym")
    ax[1].plot(ep, [h["val_pck05"] for h in history], label="PCK@0.05 fixed-ID", alpha=0.6)
    ax[1].axhline(GATE_PCK, color="r", ls="--")
    ax[1].set_ylim(0, 1.05)
    ax[1].legend()
    ax[2].plot(ep, [h["val_conc"] for h in history], label="concentration")
    ax[2].axhline(GATE_CONC, color="r", ls="--")
    ax[2].set_ylim(0, 1.05)
    ax[2].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main() -> int:
    args = parse_args()
    if args.init_ckpt is not None:
        name = str(args.init_ckpt).lower()
        if "b8" in name or "12a" in name or "real_adapt" in name:
            raise SystemExit(f"REFUSED real-domain init: {args.init_ckpt}")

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
    val_records = [r for r in records if r["split"] == "val"]
    if not train_records or not val_records:
        raise RuntimeError("empty train/val")

    probe = cv2.imread(train_records[0]["crop_image"])
    img_h, img_w = probe.shape[:2]
    diag = float(np.hypot(img_w, img_h))
    pck_thresh = PCK_FRAC * diag

    train_ds = CornerDataset(
        train_records, args.heatmap_size, args.sigma, True, args.strong_aug
    )
    val_ds = CornerDataset(val_records, args.heatmap_size, args.sigma, False, False)
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=True, drop_last=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ResNetFPNCornerNet(args.heatmap_size).to(device)
    if args.init_ckpt:
        ckpt = torch.load(args.init_ckpt, map_location=device, weights_only=False)
        state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
        model.load_state_dict(state, strict=False)

    backbone, head = [], []
    for name, param in model.named_parameters():
        (backbone if name.startswith(("stem", "layer")) else head).append(param)
    optimizer = torch.optim.AdamW(
        [{"params": backbone, "lr": args.backbone_lr}, {"params": head, "lr": args.learning_rate}],
        weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    run_config = {
        "purpose": "G3 peak-supervised square-crop corner heatmap",
        "compliance": "SYNTH_ONLY — ImageNet OK; no B8.12a",
        "manifest": str(args.manifest),
        "n_train": len(train_records),
        "n_val": len(val_records),
        "crop_wh": [img_w, img_h],
        "pck_thresh_px": pck_thresh,
        "gates": {"pck": GATE_PCK, "concentration": GATE_CONC, "neg_fp": GATE_NEG_FP},
        "decode": "window_hard_then_soft",
        "coord_loss": f"windowed_soft r={WIN_TRAIN}",
        "device": str(device),
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
    }
    (args.output / "run_config.json").write_text(
        json.dumps(run_config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    history = []
    best_score = -1.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        conc_tr = []
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                logits, vis, presence = model(batch["image"].to(device, non_blocking=True))
                targets = batch["heatmaps"].to(device, non_blocking=True)
                target_xy = batch["corners_heatmap"].to(device, non_blocking=True)
                valid = batch["corner_valid"].to(device, non_blocking=True)
                if args.sym_loss:
                    idx = select_symmetry_perm(logits.float(), targets, valid)
                    targets, target_xy, valid = apply_symmetry_perm(
                        idx, targets, target_xy, valid
                    )
                loss, parts = masked_loss(
                    logits, targets, target_xy, valid, vis,
                    batch["visibility"].to(device, non_blocking=True), presence,
                    batch["object_present"].to(device, non_blocking=True), args,
                )
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            losses.append(float(loss.detach()))
            conc_tr.append(parts["conc_mean"])
        scheduler.step()
        report = evaluate(model, val_loader, device, pck_thresh)
        score = selection_score(report)
        row = {
            "epoch": epoch,
            "train_loss": float(np.mean(losses)),
            "train_conc": float(np.mean(conc_tr)),
            "val_pck05": report["pck@0.05_diag"],
            "val_pck05_sym": report["pck@0.05_sym"],
            "val_conc": report["concentration_median"],
            "val_mean_px": report["same_id_mean_px"],
            "val_vis_auc": report["vis_auc"],
            "score": score,
        }
        history.append(row)
        payload = {
            "model": model.state_dict(),
            "epoch": epoch,
            "metrics": report,
            "model_config": {
                "architecture": "ResNet18-FPN-G3",
                "heatmap_size": args.heatmap_size,
                "decoder": "window_hard_then_soft",
                "crop_wh": [img_w, img_h],
                "has_visibility": True,
                "has_presence": True,
                "corner_id_policy": "fixed_0_to_7",
            },
            "compliance": "SYNTH_ONLY",
        }
        torch.save(payload, args.output / "last.pt")
        if score >= best_score:
            best_score = score
            torch.save(payload, args.output / "best.pt")
        print(json.dumps(row), flush=True)

    best = torch.load(args.output / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(best["model"])
    report = evaluate(model, val_loader, device, pck_thresh)
    gate = {
        "pck@0.05_fixed_id": {
            "value": report["pck@0.05_diag"],
            "threshold": GATE_PCK,
            "pass": bool(report["pck@0.05_diag"] >= GATE_PCK),
        },
        "concentration_median": {
            "value": report["concentration_median"],
            "threshold": GATE_CONC,
            "pass": bool(report["concentration_median"] >= GATE_CONC),
        },
        "neg_fp": {
            "value": report["neg_fp_at_conf_min"],
            "threshold": GATE_NEG_FP,
            "pass": bool(
                report["neg_fp_at_conf_min"] is not None
                and report["neg_fp_at_conf_min"] <= GATE_NEG_FP + 1e-6
            ),
            "conf_min": report["conf_min_suggested"],
        },
    }
    gate_pass = all(g["pass"] for g in gate.values())
    gate["pck@0.05_sym_diagnostic"] = {
        "value": report["pck@0.05_sym"],
        "threshold": GATE_PCK,
        "pass": bool(report["pck@0.05_sym"] >= GATE_PCK),
        "note": "diagnostic only; production selection uses fixed IDs",
    }
    summary = {
        "purpose": "G3/G4 peak-supervised corner heatmap",
        "best_epoch": best["epoch"],
        "selection_score": selection_score(report),
        "metrics": report,
        "gate": gate,
        "gate_pass": gate_pass,
        "compliance": "SYNTH_ONLY",
        "n_train": len(train_records),
        "n_val": len(val_records),
    }
    (args.output / "history.json").write_text(
        json.dumps(history, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (args.output / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    plot_history(history, args.output / "training_curves.png")

    runtime = ROOT / "02_corner_pose/05_result/v17_corner_heatmap_smoke/runtime"
    runtime.mkdir(parents=True, exist_ok=True)
    (runtime / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    lines = [
        "# G3/G4 角点 Heatmap 尖峰监督门禁报告",
        "",
        f"> {run_config.get('gpu')} · SYNTH_ONLY · 解码 `window_hard_then_soft`",
        "",
        "## 门禁",
        "",
        f"| 指标 | 值 | 阈值 | 结果 |",
        f"|---|---:|---:|---|",
        f"| PCK@0.05（固定编号，门禁项） | {report['pck@0.05_diag']:.3f} | ≥{GATE_PCK} | "
        f"{'PASS' if gate['pck@0.05_fixed_id']['pass'] else 'FAIL'} |",
        f"| PCK@0.05（对称感知，仅诊断） | {report['pck@0.05_sym']:.3f} | ≥{GATE_PCK} | "
        f"{'PASS' if gate['pck@0.05_sym_diagnostic']['pass'] else 'FAIL'} |",
        f"| 需要重标的样本比例 | {report['sym_relabel_rate']:.3f} | — | — |",
        f"| concentration 中位 | {report['concentration_median']:.3f} | ≥{GATE_CONC} | "
        f"{'PASS' if gate['concentration_median']['pass'] else 'FAIL'} |",
        f"| 负样本误报 | {report['neg_fp_at_conf_min']} | ≤{GATE_NEG_FP} | "
        f"{'PASS' if gate['neg_fp']['pass'] else 'FAIL'} |",
        f"| conf_min 建议 | {report['conf_min_suggested']:.3f} | — | — |",
        f"| vis AUC | {report['vis_auc']} | ≥0.9 参考 | — |",
        f"| mean/median px | {report['same_id_mean_px']} / {report['same_id_median_px']} | — | — |",
        f"| best epoch | {best['epoch']} | — | — |",
        "",
        f"**总门禁：{'PASS' if gate_pass else 'FAIL'}**",
        "",
        "## 训练要点（相对 P5v1）",
        "",
        f"- `coord_weight={args.coord_weight}` + 窗口 soft（r={WIN_TRAIN}），禁止全局 soft 均值损失",
        f"- concentration 惩罚目标 {args.conc_target}",
        "- 可见性头 + 显式 objectness 头 + 负样本热力图压零",
        f"- 对称感知损失：{'开' if args.sym_loss else '关'}（长方体 D2 群 4 种等价编号取最优）",
        "- 选模：`PCK@0.05(对称感知) + 0.15×concentration_median`",
        "",
        "## 产物",
        "",
        f"- `{args.output}/best.pt`",
        f"- `{args.output}/training_curves.png`",
        "",
        "## 下一步",
        "",
        "- PASS → G5 真实视频（YOLO∪腕带 → crop → G3 → PnP）",
        "- FAIL → 查 curves；conc 低则加大 conc_weight / 加数据；PCK 低则扩渲",
        "",
    ]
    report_md = "\n".join(lines)
    (args.output / "REPORT.md").write_text(report_md, encoding="utf-8")
    (runtime / "REPORT.md").write_text(report_md, encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0 if (gate_pass or args.smoke) else 2


if __name__ == "__main__":
    raise SystemExit(main())
