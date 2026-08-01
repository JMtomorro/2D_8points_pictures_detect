#!/usr/bin/env python3
"""Train a compact residual BB8 heatmap baseline for pipeline validation."""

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
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 0),
    (4, 5),
    (5, 6),
    (6, 7),
    (7, 4),
    (0, 4),
    (1, 5),
    (2, 6),
    (3, 7),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("data/03_network/pilot_action4_corners/manifest.jsonl"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/04_train/pilot_corner_heatmap"),
    )
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=2e-3)
    parser.add_argument("--heatmap-size", type=int, default=64)
    parser.add_argument("--sigma", type=float, default=1.6)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


class CornerDataset(Dataset):
    def __init__(
        self,
        records: list[dict],
        heatmap_size: int,
        sigma: float,
    ) -> None:
        self.records = records
        self.heatmap_size = heatmap_size
        self.sigma = sigma
        grid = torch.arange(heatmap_size, dtype=torch.float32)
        self.grid_y, self.grid_x = torch.meshgrid(grid, grid, indexing="ij")
        self.mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict:
        record = self.records[index]
        image_bgr = cv2.imread(record["crop_image"], cv2.IMREAD_COLOR)
        if image_bgr is None:
            raise FileNotFoundError(record["crop_image"])
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        image = torch.from_numpy(image_rgb.transpose(2, 0, 1)).float() / 255.0
        image = (image - self.mean) / self.std

        image_size = image_bgr.shape[0]
        corners_image = torch.tensor(
            record["corners_2d_crop"], dtype=torch.float32
        )
        corners_heatmap = corners_image * (
            (self.heatmap_size - 1) / (image_size - 1)
        )
        dx = self.grid_x.unsqueeze(0) - corners_heatmap[:, 0, None, None]
        dy = self.grid_y.unsqueeze(0) - corners_heatmap[:, 1, None, None]
        heatmaps = torch.exp(-(dx**2 + dy**2) / (2.0 * self.sigma**2))
        return {
            "image": image,
            "heatmaps": heatmaps,
            "corners_heatmap": corners_heatmap,
            "corners_image": corners_image,
            "sample_id": record["sample_id"],
            "crop_image": record["crop_image"],
        }


class ResidualBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels, out_channels, 3, stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(
            out_channels, out_channels, 3, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(out_channels)
        if stride != 1 or in_channels != out_channels:
            self.skip = nn.Sequential(
                nn.Conv2d(
                    in_channels, out_channels, 1, stride=stride, bias=False
                ),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.skip = nn.Identity()

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        residual = self.skip(inputs)
        output = F.relu(self.bn1(self.conv1(inputs)), inplace=True)
        output = self.bn2(self.conv2(output))
        return F.relu(output + residual, inplace=True)


class PilotCornerNet(nn.Module):
    """Small ResNet-style encoder with an 8-channel spatial decoder."""

    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, 7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(3, stride=2, padding=1),
        )
        self.encoder = nn.Sequential(
            ResidualBlock(32, 32),
            ResidualBlock(32, 64, stride=2),
            ResidualBlock(64, 128, stride=2),
            ResidualBlock(128, 256, stride=2),
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(256, 128, 4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 8, 1),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(self.stem(inputs)))


def load_records(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def soft_coordinates(logits: torch.Tensor) -> torch.Tensor:
    batch, corners, height, width = logits.shape
    probability = torch.softmax(logits.reshape(batch, corners, -1), dim=-1)
    grid_y, grid_x = torch.meshgrid(
        torch.arange(height, device=logits.device, dtype=logits.dtype),
        torch.arange(width, device=logits.device, dtype=logits.dtype),
        indexing="ij",
    )
    x = (probability * grid_x.reshape(1, 1, -1)).sum(dim=-1)
    y = (probability * grid_y.reshape(1, 1, -1)).sum(dim=-1)
    return torch.stack([x, y], dim=-1)


def decode_argmax(logits: torch.Tensor) -> torch.Tensor:
    batch, corners, height, width = logits.shape
    indices = logits.reshape(batch, corners, -1).argmax(dim=-1)
    x = indices % width
    y = indices // width
    return torch.stack([x, y], dim=-1).float()


def batch_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    target_coordinates: torch.Tensor,
) -> tuple[torch.Tensor, dict]:
    positive_weight = torch.tensor(
        12.0, device=logits.device, dtype=logits.dtype
    )
    heatmap_loss = F.binary_cross_entropy_with_logits(
        logits, targets, pos_weight=positive_weight
    )
    predicted_coordinates = soft_coordinates(logits)
    coordinate_loss = F.smooth_l1_loss(
        predicted_coordinates / logits.shape[-1],
        target_coordinates / logits.shape[-1],
    )
    total = heatmap_loss + 4.0 * coordinate_loss
    return total, {
        "heatmap_loss": float(heatmap_loss.detach()),
        "coordinate_loss": float(coordinate_loss.detach()),
    }


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    image_size: int,
) -> dict:
    model.eval()
    errors = []
    losses = []
    for batch in loader:
        images = batch["image"].to(device)
        heatmaps = batch["heatmaps"].to(device)
        target_coordinates = batch["corners_heatmap"].to(device)
        logits = model(images)
        loss, _ = batch_loss(logits, heatmaps, target_coordinates)
        predicted = decode_argmax(logits)
        scale = (image_size - 1) / (logits.shape[-1] - 1)
        error = torch.linalg.norm(
            (predicted - target_coordinates) * scale, dim=-1
        )
        errors.extend(error.cpu().reshape(-1).tolist())
        losses.append(float(loss))
    return {
        "loss": float(np.mean(losses)),
        "mean_corner_error_px": float(np.mean(errors)),
        "median_corner_error_px": float(np.median(errors)),
        "pck_0.1": float(np.mean(np.asarray(errors) <= image_size * 0.1)),
    }


def draw_prediction(
    image: np.ndarray,
    ground_truth: np.ndarray,
    prediction: np.ndarray,
) -> np.ndarray:
    canvas = image.copy()
    for points, color, prefix in (
        (ground_truth, (40, 220, 40), "g"),
        (prediction, (30, 40, 240), "p"),
    ):
        points_int = np.round(points).astype(int)
        for start, end in EDGES:
            cv2.line(
                canvas,
                tuple(points_int[start]),
                tuple(points_int[end]),
                color,
                2,
                cv2.LINE_AA,
            )
        for index, point in enumerate(points_int):
            cv2.circle(canvas, tuple(point), 3, color, -1, cv2.LINE_AA)
            cv2.putText(
                canvas,
                f"{prefix}{index}",
                tuple(point + np.array([3, -3])),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.32,
                color,
                1,
                cv2.LINE_AA,
            )
    return canvas


@torch.no_grad()
def save_val_predictions(
    model: nn.Module,
    dataset: CornerDataset,
    output: Path,
    device: torch.device,
) -> None:
    output.mkdir(parents=True, exist_ok=True)
    model.eval()
    predictions = []
    for index, record in enumerate(dataset.records):
        image_bgr = cv2.imread(record["crop_image"], cv2.IMREAD_COLOR)
        item = dataset[index]
        logits = model(item["image"].unsqueeze(0).to(device))
        predicted_heatmap = decode_argmax(logits)[0].cpu().numpy()
        predicted_image = predicted_heatmap * (
            (image_bgr.shape[0] - 1) / (logits.shape[-1] - 1)
        )
        ground_truth = np.asarray(record["corners_2d_crop"], dtype=np.float32)
        overlay = draw_prediction(image_bgr, ground_truth, predicted_image)
        cv2.imwrite(str(output / f"{record['sample_id']}_prediction.jpg"), overlay)
        predictions.append(
            {
                "sample_id": record["sample_id"],
                "crop_image": record["crop_image"],
                "K": record["K"],
                "crop": record["crop"],
                "corners_3d_mm": record["corners_3d_mm"],
                "corners_2d_crop_gt": record["corners_2d_crop"],
                "corners_2d_crop_pred": predicted_image.astype(float).tolist(),
                "rotation_gt": record["rotation"],
                "translation_mm_gt": record["translation_mm"],
            }
        )
    with (output.parent / "val_predictions.jsonl").open(
        "w", encoding="utf-8"
    ) as handle:
        for prediction in predictions:
            handle.write(json.dumps(prediction) + "\n")


def save_history_plot(history: list[dict], path: Path) -> None:
    epochs = [item["epoch"] for item in history]
    figure, axes = plt.subplots(1, 2, figsize=(10, 4), dpi=140)
    axes[0].plot(epochs, [item["train_loss"] for item in history], label="train")
    axes[0].plot(epochs, [item["val_loss"] for item in history], label="val")
    axes[0].set_title("Loss")
    axes[0].legend()
    axes[1].plot(
        epochs,
        [item["val_mean_corner_error_px"] for item in history],
        label="mean error",
    )
    axes[1].set_title("Validation corner error (crop px)")
    axes[1].legend()
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)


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
    train_records = [record for record in records if record["split"] == "train"]
    val_records = [record for record in records if record["split"] == "val"]
    train_dataset = CornerDataset(train_records, args.heatmap_size, args.sigma)
    val_dataset = CornerDataset(val_records, args.heatmap_size, args.sigma)
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=0
    )
    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = PilotCornerNet().to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=1e-4
    )
    image_size = cv2.imread(train_records[0]["crop_image"]).shape[0]
    history = []
    best_error = float("inf")

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_losses = []
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            images = batch["image"].to(device)
            heatmaps = batch["heatmaps"].to(device)
            target_coordinates = batch["corners_heatmap"].to(device)
            logits = model(images)
            loss, _ = batch_loss(logits, heatmaps, target_coordinates)
            loss.backward()
            optimizer.step()
            train_losses.append(float(loss.detach()))

        metrics = evaluate(model, val_loader, device, image_size)
        row = {
            "epoch": epoch,
            "train_loss": float(np.mean(train_losses)),
            "val_loss": metrics["loss"],
            "val_mean_corner_error_px": metrics["mean_corner_error_px"],
            "val_median_corner_error_px": metrics["median_corner_error_px"],
            "val_pck_0.1": metrics["pck_0.1"],
        }
        history.append(row)
        print(json.dumps(row))
        torch.save(
            {"model": model.state_dict(), "epoch": epoch, "metrics": metrics},
            args.output / "last.pt",
        )
        if metrics["mean_corner_error_px"] < best_error:
            best_error = metrics["mean_corner_error_px"]
            torch.save(
                {"model": model.state_dict(), "epoch": epoch, "metrics": metrics},
                args.output / "best.pt",
            )

    best = torch.load(args.output / "best.pt", map_location=device, weights_only=True)
    model.load_state_dict(best["model"])
    final_metrics = evaluate(model, val_loader, device, image_size)
    summary = {
        "purpose": "Pipeline smoke training only; not a final benchmark.",
        "device": str(device),
        "train_samples": len(train_dataset),
        "val_samples": len(val_dataset),
        "epochs": args.epochs,
        "best_epoch": int(best["epoch"]),
        "best_metrics": final_metrics,
        "model_parameters": sum(parameter.numel() for parameter in model.parameters()),
    }
    (args.output / "history.json").write_text(
        json.dumps(history, indent=2) + "\n", encoding="utf-8"
    )
    (args.output / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    save_history_plot(history, args.output / "training_curves.png")
    save_val_predictions(
        model, val_dataset, args.output / "val_predictions", device
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
