#!/usr/bin/env python3
"""Reference-conditioned BB8 via cross-view correlation (BoxDreamer-lite v3).

For each numbered reference corner, sample a descriptor from the reference
feature map and correlate it against the query feature map. Channel i is
literally \"where does corner-i look like\", so identity is structural.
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


EDGES = [
    (0, 1), (1, 2), (2, 3), (3, 0),
    (4, 5), (5, 6), (6, 7), (7, 4),
    (0, 4), (1, 5), (2, 6), (3, 7),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path(
            "data/03_network/train_structured_action4_v3_corners/manifest.jsonl"
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/04_train/corner_heatmap_ref_v3c"),
    )
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=10)
    parser.add_argument("--learning-rate", type=float, default=1.5e-3)
    parser.add_argument("--heatmap-size", type=int, default=64)
    parser.add_argument("--sigma", type=float, default=1.6)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--shuffle-ref-channels", action="store_true")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def load_records(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def make_heatmaps(corners_hm, heatmap_size, sigma, grid_x, grid_y):
    dx = grid_x.unsqueeze(0) - corners_hm[:, 0, None, None]
    dy = grid_y.unsqueeze(0) - corners_hm[:, 1, None, None]
    return torch.exp(-(dx**2 + dy**2) / (2.0 * sigma**2))


class RefCornerDataset(Dataset):
    def __init__(
        self, records, ref_pool, heatmap_size, sigma,
        shuffle_ref_channels=False, deterministic=False,
    ):
        self.records = records
        self.ref_pool = ref_pool
        self.heatmap_size = heatmap_size
        self.sigma = sigma
        self.shuffle_ref_channels = shuffle_ref_channels
        self.deterministic = deterministic
        grid = torch.arange(heatmap_size, dtype=torch.float32)
        self.grid_y, self.grid_x = torch.meshgrid(grid, grid, indexing="ij")
        self.mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

    def __len__(self):
        return len(self.records)

    def _load_rgb(self, path):
        image_bgr = cv2.imread(path, cv2.IMREAD_COLOR)
        if image_bgr is None:
            raise FileNotFoundError(path)
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        image = torch.from_numpy(image_rgb.transpose(2, 0, 1)).float() / 255.0
        return (image - self.mean) / self.std, image_bgr.shape[0]

    def _pick_ref(self, query_id, query_index):
        if self.deterministic:
            offset = 1 + (abs(hash(query_id)) % (len(self.ref_pool) - 1))
            ref = self.ref_pool[(query_index + offset) % len(self.ref_pool)]
            if ref["sample_id"] == query_id:
                ref = self.ref_pool[(query_index + offset + 1) % len(self.ref_pool)]
            return ref
        for _ in range(16):
            ref = random.choice(self.ref_pool)
            if ref["sample_id"] != query_id:
                return ref
        return self.ref_pool[(query_index + 1) % len(self.ref_pool)]

    def __getitem__(self, index):
        record = self.records[index]
        ref = self._pick_ref(record["sample_id"], index)
        query, q_size = self._load_rgb(record["crop_image"])
        ref_rgb, r_size = self._load_rgb(ref["crop_image"])

        q_corners = torch.tensor(record["corners_2d_crop"], dtype=torch.float32)
        r_corners = torch.tensor(ref["corners_2d_crop"], dtype=torch.float32)
        # Normalized to [-1,1] for grid_sample
        r_norm = torch.stack(
            [
                r_corners[:, 0] / (r_size - 1) * 2 - 1,
                r_corners[:, 1] / (r_size - 1) * 2 - 1,
            ],
            dim=-1,
        )
        if self.shuffle_ref_channels:
            perm = torch.randperm(8)
            r_norm = r_norm[perm]
            # Keep query targets in true order; shuffled refs should hurt identity.

        q_hm_xy = q_corners * ((self.heatmap_size - 1) / (q_size - 1))
        target = make_heatmaps(
            q_hm_xy, self.heatmap_size, self.sigma, self.grid_x, self.grid_y
        )
        return {
            "query": query,
            "ref": ref_rgb,
            "ref_corners_norm": r_norm,  # [8,2] in [-1,1]
            "heatmaps": target,
            "corners_heatmap": q_hm_xy,
            "corners_image": q_corners,
            "sample_id": record["sample_id"],
            "ref_sample_id": ref["sample_id"],
            "crop_image": record["crop_image"],
        }


class ResidualBlock(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        if stride != 1 or in_ch != out_ch:
            self.skip = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )
        else:
            self.skip = nn.Identity()

    def forward(self, x):
        residual = self.skip(x)
        y = F.relu(self.bn1(self.conv1(x)), inplace=True)
        y = self.bn2(self.conv2(y))
        return F.relu(y + residual, inplace=True)


class SharedEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, 7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(3, stride=2, padding=1),
            ResidualBlock(32, 32),
            ResidualBlock(32, 64, stride=2),
            ResidualBlock(64, 128, stride=2),
            ResidualBlock(128, 128, stride=1),
        )
        self.proj = nn.Conv2d(128, 64, 1)

    def forward(self, x):
        return self.proj(self.net(x))


class CorrRefCornerNet(nn.Module):
    def __init__(self, out_size: int = 64):
        super().__init__()
        self.encoder = SharedEncoder()
        self.out_size = out_size
        # Small residual decoder from correlation + query feats.
        self.fuse = nn.Sequential(
            nn.Conv2d(64 + 8, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 8, 1),
        )

    def forward(self, query, ref, ref_corners_norm):
        # query/ref: [B,3,H,W]; ref_corners_norm: [B,8,2]
        q_feat = self.encoder(query)  # [B,64,h,w]
        r_feat = self.encoder(ref)
        b, c, h, w = q_feat.shape
        grid = ref_corners_norm.view(b, 8, 1, 2)
        # Sample descriptors at 8 numbered ref corners: [B,64,8,1]
        descriptors = F.grid_sample(
            r_feat, grid, mode="bilinear", align_corners=True, padding_mode="border"
        )
        descriptors = descriptors.squeeze(-1)  # [B,64,8]
        descriptors = F.normalize(descriptors, dim=1)
        q_n = F.normalize(q_feat, dim=1)
        # Correlation: [B,8,h,w]
        corr = torch.einsum("bchw,bcn->bnhw", q_n, descriptors)
        corr_up = F.interpolate(
            corr, size=(self.out_size, self.out_size), mode="bilinear", align_corners=True
        )
        q_up = F.interpolate(
            q_feat, size=(self.out_size, self.out_size), mode="bilinear", align_corners=True
        )
        return self.fuse(torch.cat([q_up, corr_up], dim=1))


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
    return hm + 4.0 * coord


def hungarian_mean_error(gt, pred):
    cost = np.linalg.norm(gt[:, None, :] - pred[None, :, :], axis=2)
    used, total = set(), 0.0
    for i in range(8):
        for j in np.argsort(cost[i]):
            if int(j) not in used:
                used.add(int(j))
                total += float(cost[i, j])
                break
    return total / 8.0


def permutation_is_identity(gt, pred):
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
        q = batch["query"].to(device)
        r = batch["ref"].to(device)
        rn = batch["ref_corners_norm"].to(device)
        hm = batch["heatmaps"].to(device)
        xy = batch["corners_heatmap"].to(device)
        logits = model(q, r, rn)
        losses.append(float(batch_loss(logits, hm, xy)))
        pred = decode_argmax(logits)
        scale = (image_size - 1) / (logits.shape[-1] - 1)
        pred_img = (pred * scale).cpu().numpy()
        gt_img = batch["corners_image"].numpy()
        for g, p in zip(gt_img, pred_img):
            same.append(float(np.linalg.norm(g - p, axis=1).mean()))
            re.append(hungarian_mean_error(g, p))
            if not permutation_is_identity(g, p):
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
        logits = model(
            item["query"].unsqueeze(0).to(device),
            item["ref"].unsqueeze(0).to(device),
            item["ref_corners_norm"].unsqueeze(0).to(device),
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
                "ref_sample_id": item["ref_sample_id"],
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
        raise FileExistsError(f"{args.output} is not empty; pass --force")
    args.output.mkdir(parents=True, exist_ok=True)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(min(8, os.cpu_count() or 1))

    records = load_records(args.manifest)
    train_records = [r for r in records if r["split"] == "train"]
    val_records = [r for r in records if r["split"] == "val"]
    train_ds = RefCornerDataset(
        train_records, train_records, args.heatmap_size, args.sigma,
        args.shuffle_ref_channels, False,
    )
    val_ds = RefCornerDataset(
        val_records, train_records, args.heatmap_size, args.sigma,
        args.shuffle_ref_channels, True,
    )
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CorrRefCornerNet(out_size=args.heatmap_size).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    image_size = cv2.imread(train_records[0]["crop_image"]).shape[0]
    history, best_err = [], float("inf")

    print(json.dumps({
        "device": str(device), "train": len(train_records), "val": len(val_records),
        "fusion": "cross-view corner descriptor correlation",
        "shuffle_ref_channels": args.shuffle_ref_channels,
    }), flush=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for batch in train_loader:
            opt.zero_grad(set_to_none=True)
            logits = model(
                batch["query"].to(device),
                batch["ref"].to(device),
                batch["ref_corners_norm"].to(device),
            )
            loss = batch_loss(
                logits, batch["heatmaps"].to(device), batch["corners_heatmap"].to(device)
            )
            loss.backward()
            opt.step()
            losses.append(float(loss.detach()))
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
        if metrics["mean_corner_error_px"] < best_err:
            best_err = metrics["mean_corner_error_px"]
            torch.save(payload, args.output / "best.pt")

    best = torch.load(args.output / "best.pt", map_location=device, weights_only=True)
    model.load_state_dict(best["model"])
    final = evaluate(model, val_loader, device, image_size)
    summary = {
        "purpose": "BoxDreamer-lite v3 correlation reference corners on Action4 v3.",
        "device": str(device),
        "train_samples": len(train_ds),
        "val_samples": len(val_ds),
        "epochs": args.epochs,
        "best_epoch": int(best["epoch"]),
        "best_metrics": final,
        "shuffle_ref_channels": args.shuffle_ref_channels,
        "model_parameters": sum(p.numel() for p in model.parameters()),
        "fusion": "shared encoder + numbered ref descriptors → query correlation",
    }
    (args.output / "history.json").write_text(json.dumps(history, indent=2) + "\n")
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    save_history_plot(history, args.output / "training_curves.png")
    save_val_predictions(model, val_ds, args.output / "val_predictions", device)
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
