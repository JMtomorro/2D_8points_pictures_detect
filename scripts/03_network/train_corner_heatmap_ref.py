#!/usr/bin/env python3
"""Reference-conditioned BB8 heatmap trainer (BoxDreamer-lite for Action4).

Query RGB is concatenated with one reference RGB and the reference's 8-channel
Gaussian heatmaps (identity demonstration). 3D corners still come from the
instance mesh / corner dataset — no DUSt3R required.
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
        default=Path(
            "data/03_network/train_structured_action4_v3_corners/manifest.jsonl"
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/04_train/corner_heatmap_ref_v3"),
    )
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--learning-rate", type=float, default=1.5e-3)
    parser.add_argument("--heatmap-size", type=int, default=64)
    parser.add_argument("--sigma", type=float, default=1.6)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--shuffle-ref-channels",
        action="store_true",
        help="Ablation: permute reference heatmap channels (identity should break).",
    )
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def load_records(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def make_heatmaps(
    corners_heatmap: torch.Tensor,
    heatmap_size: int,
    sigma: float,
    grid_x: torch.Tensor,
    grid_y: torch.Tensor,
) -> torch.Tensor:
    dx = grid_x.unsqueeze(0) - corners_heatmap[:, 0, None, None]
    dy = grid_y.unsqueeze(0) - corners_heatmap[:, 1, None, None]
    return torch.exp(-(dx**2 + dy**2) / (2.0 * sigma**2))


class RefCornerDataset(Dataset):
    """Query crop + one reference crop whose GT heatmaps carry corner IDs."""

    def __init__(
        self,
        records: list[dict],
        ref_pool: list[dict],
        heatmap_size: int,
        sigma: float,
        shuffle_ref_channels: bool = False,
        deterministic: bool = False,
    ) -> None:
        if len(ref_pool) < 2:
            raise ValueError("ref_pool needs at least 2 samples")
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
        self._id_to_index = {
            record["sample_id"]: index for index, record in enumerate(ref_pool)
        }

    def __len__(self) -> int:
        return len(self.records)

    def _load_rgb(self, path: str) -> torch.Tensor:
        image_bgr = cv2.imread(path, cv2.IMREAD_COLOR)
        if image_bgr is None:
            raise FileNotFoundError(path)
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        image = torch.from_numpy(image_rgb.transpose(2, 0, 1)).float() / 255.0
        return (image - self.mean) / self.std

    def _corners_to_heatmap_coords(
        self, corners_2d_crop: list, image_size: int
    ) -> torch.Tensor:
        corners_image = torch.tensor(corners_2d_crop, dtype=torch.float32)
        return corners_image * ((self.heatmap_size - 1) / (image_size - 1))

    def _pick_ref(self, query_id: str, query_index: int) -> dict:
        if self.deterministic:
            # Stable but different sample from the pool.
            offset = 1 + (hash(query_id) % (len(self.ref_pool) - 1))
            ref = self.ref_pool[(query_index + offset) % len(self.ref_pool)]
            if ref["sample_id"] == query_id:
                ref = self.ref_pool[(query_index + offset + 1) % len(self.ref_pool)]
            return ref
        for _ in range(16):
            ref = random.choice(self.ref_pool)
            if ref["sample_id"] != query_id:
                return ref
        return self.ref_pool[(self._id_to_index.get(query_id, 0) + 1) % len(self.ref_pool)]

    def __getitem__(self, index: int) -> dict:
        record = self.records[index]
        ref = self._pick_ref(record["sample_id"], index)

        query_bgr = cv2.imread(record["crop_image"], cv2.IMREAD_COLOR)
        ref_bgr = cv2.imread(ref["crop_image"], cv2.IMREAD_COLOR)
        if query_bgr is None or ref_bgr is None:
            raise FileNotFoundError(record["crop_image"] if query_bgr is None else ref["crop_image"])
        image_size = query_bgr.shape[0]

        query = self._load_rgb(record["crop_image"])
        ref_rgb = self._load_rgb(ref["crop_image"])

        corners_heatmap = self._corners_to_heatmap_coords(
            record["corners_2d_crop"], image_size
        )
        ref_corners_heatmap = self._corners_to_heatmap_coords(
            ref["corners_2d_crop"], ref_bgr.shape[0]
        )
        target_heatmaps = make_heatmaps(
            corners_heatmap, self.heatmap_size, self.sigma, self.grid_x, self.grid_y
        )
        ref_heatmaps = make_heatmaps(
            ref_corners_heatmap, self.heatmap_size, self.sigma, self.grid_x, self.grid_y
        )
        if self.shuffle_ref_channels:
            perm = torch.randperm(8)
            ref_heatmaps = ref_heatmaps[perm]

        # Upsample ref heatmaps to RGB resolution and concat as identity prior.
        ref_hm_full = F.interpolate(
            ref_heatmaps.unsqueeze(0),
            size=(image_size, image_size),
            mode="bilinear",
            align_corners=True,
        ).squeeze(0)
        model_input = torch.cat([query, ref_rgb, ref_hm_full], dim=0)

        return {
            "input": model_input,
            "heatmaps": target_heatmaps,
            "corners_heatmap": corners_heatmap,
            "corners_image": torch.tensor(
                record["corners_2d_crop"], dtype=torch.float32
            ),
            "sample_id": record["sample_id"],
            "ref_sample_id": ref["sample_id"],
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


class RefCornerNet(nn.Module):
    """Same capacity as PilotCornerNet, but stem accepts 3+3+8 channels."""

    def __init__(self, in_channels: int = 14):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, 7, stride=2, padding=3, bias=False),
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
) -> torch.Tensor:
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
    return heatmap_loss + 4.0 * coordinate_loss


def hungarian_mean_error(gt: np.ndarray, pred: np.ndarray) -> float:
    # Greedy matching is enough for diagnostics; SciPy optional.
    cost = np.linalg.norm(gt[:, None, :] - pred[None, :, :], axis=2)
    used = set()
    total = 0.0
    for i in range(8):
        order = np.argsort(cost[i])
        for j in order:
            if int(j) not in used:
                used.add(int(j))
                total += float(cost[i, j])
                break
    return total / 8.0


def permutation_is_identity(gt: np.ndarray, pred: np.ndarray) -> bool:
    cost = np.linalg.norm(gt[:, None, :] - pred[None, :, :], axis=2)
    used = set()
    perm = []
    for i in range(8):
        order = np.argsort(cost[i])
        for j in order:
            if int(j) not in used:
                used.add(int(j))
                perm.append(int(j))
                break
    return perm == list(range(8))


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    image_size: int,
) -> dict:
    model.eval()
    same_errors = []
    re_errors = []
    non_identity = 0
    losses = []
    n = 0
    for batch in loader:
        inputs = batch["input"].to(device)
        heatmaps = batch["heatmaps"].to(device)
        target_coordinates = batch["corners_heatmap"].to(device)
        logits = model(inputs)
        loss = batch_loss(logits, heatmaps, target_coordinates)
        predicted = decode_argmax(logits)
        scale = (image_size - 1) / (logits.shape[-1] - 1)
        pred_img = (predicted * scale).cpu().numpy()
        gt_img = batch["corners_image"].numpy()
        for gt, pred in zip(gt_img, pred_img):
            same_errors.append(float(np.linalg.norm(gt - pred, axis=1).mean()))
            re_errors.append(hungarian_mean_error(gt, pred))
            if not permutation_is_identity(gt, pred):
                non_identity += 1
            n += 1
        losses.append(float(loss))
    return {
        "loss": float(np.mean(losses)),
        "mean_corner_error_px": float(np.mean(same_errors)),
        "median_corner_error_px": float(np.median(same_errors)),
        "reassign_mean_px": float(np.mean(re_errors)),
        "non_identity_ratio": float(non_identity / max(n, 1)),
        "pck_0.1": float(np.mean(np.asarray(same_errors) <= image_size * 0.1)),
        "n": n,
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
    dataset: RefCornerDataset,
    output: Path,
    device: torch.device,
) -> None:
    output.mkdir(parents=True, exist_ok=True)
    model.eval()
    predictions = []
    for index, record in enumerate(dataset.records):
        image_bgr = cv2.imread(record["crop_image"], cv2.IMREAD_COLOR)
        item = dataset[index]
        logits = model(item["input"].unsqueeze(0).to(device))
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
                "ref_sample_id": item["ref_sample_id"],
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
    figure, axes = plt.subplots(1, 3, figsize=(14, 4), dpi=140)
    axes[0].plot(epochs, [item["train_loss"] for item in history], label="train")
    axes[0].plot(epochs, [item["val_loss"] for item in history], label="val")
    axes[0].set_title("Loss")
    axes[0].legend()
    axes[1].plot(
        epochs,
        [item["val_mean_corner_error_px"] for item in history],
        label="same-id mean",
    )
    axes[1].plot(
        epochs,
        [item["val_reassign_mean_px"] for item in history],
        label="reassign mean",
    )
    axes[1].set_title("Corner error (crop px)")
    axes[1].legend()
    axes[2].plot(
        epochs,
        [item["val_non_identity_ratio"] for item in history],
        label="non-id ratio",
    )
    axes[2].set_title("Non-identity permutation ratio")
    axes[2].set_ylim(0, 1)
    axes[2].legend()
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
    # Instance-level gallery: train refs for both train and val (known-object setting).
    train_dataset = RefCornerDataset(
        train_records,
        train_records,
        args.heatmap_size,
        args.sigma,
        shuffle_ref_channels=args.shuffle_ref_channels,
        deterministic=False,
    )
    val_dataset = RefCornerDataset(
        val_records,
        train_records,
        args.heatmap_size,
        args.sigma,
        shuffle_ref_channels=args.shuffle_ref_channels,
        deterministic=True,
    )
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=0
    )
    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = RefCornerNet(in_channels=14).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=1e-4
    )
    image_size = cv2.imread(train_records[0]["crop_image"]).shape[0]
    history = []
    best_error = float("inf")

    print(
        json.dumps(
            {
                "device": str(device),
                "train": len(train_records),
                "val": len(val_records),
                "in_channels": 14,
                "shuffle_ref_channels": args.shuffle_ref_channels,
            }
        ),
        flush=True,
    )

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_losses = []
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            inputs = batch["input"].to(device)
            heatmaps = batch["heatmaps"].to(device)
            target_coordinates = batch["corners_heatmap"].to(device)
            logits = model(inputs)
            loss = batch_loss(logits, heatmaps, target_coordinates)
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
            "val_reassign_mean_px": metrics["reassign_mean_px"],
            "val_non_identity_ratio": metrics["non_identity_ratio"],
            "val_pck_0.1": metrics["pck_0.1"],
        }
        history.append(row)
        print(json.dumps(row), flush=True)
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
        "purpose": "BoxDreamer-lite reference-conditioned corners on Action4 v3.",
        "device": str(device),
        "train_samples": len(train_dataset),
        "val_samples": len(val_dataset),
        "epochs": args.epochs,
        "best_epoch": int(best["epoch"]),
        "best_metrics": final_metrics,
        "shuffle_ref_channels": args.shuffle_ref_channels,
        "model_parameters": sum(parameter.numel() for parameter in model.parameters()),
        "input": "query_rgb(3)+ref_rgb(3)+ref_heatmaps(8)",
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
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
