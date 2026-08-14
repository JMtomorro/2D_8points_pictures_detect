#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
from crop_verifier_model import CropVerifier, image_to_tensor


def augment(im: np.ndarray, rng: random.Random) -> np.ndarray:
    h, w = im.shape[:2]
    if rng.random() < .5:
        im = cv2.flip(im, 1)
    if rng.random() < .65:
        angle, scale = rng.uniform(-12, 12), rng.uniform(.88, 1.12)
        m = cv2.getRotationMatrix2D((w/2, h/2), angle, scale)
        im = cv2.warpAffine(im, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    if rng.random() < .9:
        alpha, beta = rng.uniform(.65, 1.35), rng.uniform(-28, 28)
        im = cv2.convertScaleAbs(im, alpha=alpha, beta=beta)
    if rng.random() < .55:
        hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[..., 0] = (hsv[..., 0] + rng.uniform(-9, 9)) % 180
        hsv[..., 1] *= rng.uniform(.55, 1.35)
        hsv[..., 2] *= rng.uniform(.70, 1.20)
        im = cv2.cvtColor(np.uint8(np.clip(hsv, 0, 255)), cv2.COLOR_HSV2BGR)
    if rng.random() < .28:
        k = rng.choice((3, 5, 7))
        im = cv2.GaussianBlur(im, (k, k), rng.uniform(.1, 1.8))
    if rng.random() < .32:
        noise = np.random.default_rng(rng.randrange(1 << 30)).normal(0, rng.uniform(2, 13), im.shape)
        im = np.uint8(np.clip(im.astype(np.float32)+noise, 0, 255))
    if rng.random() < .10:
        gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        im = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    if rng.random() < .18:
        ok, enc = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, rng.randint(45, 85)])
        if ok:
            im = cv2.imdecode(enc, cv2.IMREAD_COLOR)
    if rng.random() < .18:
        side = rng.randint(5, 18); x = rng.randint(0, w-side); y = rng.randint(0, h-side)
        im[y:y+side, x:x+side] = int(np.mean(im[y:y+side, x:x+side]))
    return im


class CropDataset(Dataset):
    def __init__(self, records: list[dict], root: Path, train: bool, seed: int):
        self.records, self.root, self.train, self.seed = records, root, train, seed
        self.epoch = 0

    def __len__(self): return len(self.records)

    def __getitem__(self, idx):
        r = self.records[idx]
        path = self.root / r["crop_relative"]
        im = cv2.imread(str(path))
        if im is None: raise RuntimeError(f"cannot read {path}")
        if self.train:
            im = augment(im, random.Random(self.seed + self.epoch*1000003 + idx))
        return image_to_tensor(im), torch.tensor(float(r["label"])), idx


def auc_rank(labels: np.ndarray, probs: np.ndarray) -> float:
    pos, neg = probs[labels == 1], probs[labels == 0]
    if not len(pos) or not len(neg): return float("nan")
    return float((pos[:, None] > neg[None, :]).mean() + .5*(pos[:, None] == neg[None, :]).mean())


def threshold_metrics(labels: np.ndarray, probs: np.ndarray, min_recall: float = .98) -> dict:
    candidates = []
    for threshold in np.linspace(.01, .99, 197):
        pred = probs >= threshold
        tp = int(((labels == 1) & pred).sum()); fn = int(((labels == 1) & ~pred).sum())
        fp = int(((labels == 0) & pred).sum()); tn = int(((labels == 0) & ~pred).sum())
        recall = tp / max(tp+fn, 1); fpr = fp / max(fp+tn, 1)
        precision = tp / max(tp+fp, 1); f1 = 2*precision*recall/max(precision+recall, 1e-9)
        candidates.append({"threshold": float(threshold), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
                           "recall": recall, "negative_fpr": fpr, "precision": precision, "f1": f1})
    valid = [x for x in candidates if x["recall"] >= min_recall]
    chosen = min(valid, key=lambda x: (x["negative_fpr"], -x["threshold"])) if valid else max(candidates, key=lambda x: (x["recall"], -x["negative_fpr"]))
    return chosen


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval(); losses, labels, probs, indices = [], [], [], []
    for x, y, idx in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        logits = model(x); losses.append(float(criterion(logits, y)) * len(y))
        labels.extend(y.cpu().numpy().tolist()); probs.extend(torch.sigmoid(logits).cpu().numpy().tolist()); indices.extend(idx.tolist())
    labels_np, probs_np = np.asarray(labels, int), np.asarray(probs, float)
    tm = threshold_metrics(labels_np, probs_np)
    return sum(losses)/len(labels), auc_rank(labels_np, probs_np), tm, labels_np, probs_np, indices


def plot_history(history: list[dict], output: Path):
    epochs = [r["epoch"] for r in history]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    axes[0].plot(epochs, [r["train_loss"] for r in history], label="train")
    axes[0].plot(epochs, [r["val_loss"] for r in history], label="val"); axes[0].set_title("BCE loss"); axes[0].legend()
    axes[1].plot(epochs, [r["val_auc"] for r in history]); axes[1].set_ylim(0, 1.01); axes[1].set_title("Synthetic val AUC")
    axes[2].plot(epochs, [r["val_recall"] for r in history], label="positive recall")
    axes[2].plot(epochs, [r["val_negative_fpr"] for r in history], label="negative FPR")
    axes[2].set_ylim(0, 1.01); axes[2].set_title("At selected threshold"); axes[2].legend()
    fig.tight_layout(); fig.savefig(output, dpi=180); plt.close(fig)


def make_prediction_sheet(records, root, labels, probs, threshold, output):
    order = np.argsort(np.abs(probs-threshold))[:64]
    sheet = np.full((8*144, 8*144, 3), 235, np.uint8)
    for n, i in enumerate(order):
        im = cv2.imread(str(root / records[int(i)]["crop_relative"]))
        im = cv2.resize(im, (144, 144))
        correct = (probs[i] >= threshold) == bool(labels[i])
        color = (30, 190, 30) if correct else (30, 30, 230)
        cv2.rectangle(im, (0, 0), (143, 143), color, 3)
        cv2.putText(im, f"y{labels[i]} p{probs[i]:.2f}", (5, 18), cv2.FONT_HERSHEY_SIMPLEX, .48, color, 1, cv2.LINE_AA)
        sheet[(n//8)*144:(n//8+1)*144, (n%8)*144:(n%8+1)*144] = im
    cv2.imwrite(str(output), sheet, [cv2.IMWRITE_JPEG_QUALITY, 94])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--epochs", type=int, default=45)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=1508)
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    manifest = json.loads((args.dataset / "manifest.json").read_text())
    train_r = [r for r in manifest["records"] if r["split"] == "train"]
    val_r = [r for r in manifest["records"] if r["split"] == "val"]
    train_ds = CropDataset(train_r, args.dataset, True, args.seed); val_ds = CropDataset(val_r, args.dataset, False, args.seed)
    train_dl = DataLoader(train_ds, batch_size=args.batch, shuffle=True, num_workers=6, pin_memory=True, persistent_workers=False)
    val_dl = DataLoader(val_ds, batch_size=args.batch*2, shuffle=False, num_workers=4, pin_memory=True)
    model = CropVerifier().to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=2e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=args.lr*.03)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    history, best_auc = [], -math.inf
    best_path = args.output / "v15_crop_verifier_best.pt"
    for epoch in range(1, args.epochs+1):
        train_ds.epoch = epoch; model.train(); total_loss = 0.0
        for x, y, _ in train_dl:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                logits = model(x); loss = criterion(logits, y)
            scaler.scale(loss).backward(); scaler.step(optimizer); scaler.update()
            total_loss += float(loss) * len(y)
        scheduler.step()
        val_loss, val_auc, tm, labels, probs, indices = evaluate(model, val_dl, criterion, device)
        row = {"epoch": epoch, "train_loss": total_loss/len(train_ds), "val_loss": val_loss, "val_auc": val_auc,
               "val_recall": tm["recall"], "val_negative_fpr": tm["negative_fpr"], "val_threshold": tm["threshold"],
               "lr": optimizer.param_groups[0]["lr"]}
        history.append(row)
        if val_auc > best_auc:
            best_auc = val_auc
            torch.save({"model": model.state_dict(), "epoch": epoch, "val_auc": val_auc,
                        "threshold": tm["threshold"], "threshold_metrics": tm, "crop_size": 128,
                        "context": 1.25, "dropout": .25, "random_init": True,
                        "pretrained_weights": None, "synthetic_only": True}, best_path)
        print(json.dumps(row))
    # Reload the AUC-best epoch and make all final artifacts from it.
    checkpoint = torch.load(best_path, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model"]); model.to(device)
    val_loss, val_auc, tm, labels, probs, indices = evaluate(model, val_dl, criterion, device)
    checkpoint["threshold"] = tm["threshold"]; checkpoint["threshold_metrics"] = tm
    torch.save(checkpoint, best_path)
    with (args.output / "training_history.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=history[0].keys()); writer.writeheader(); writer.writerows(history)
    with (args.output / "val_predictions.csv").open("w", newline="") as f:
        writer = csv.writer(f); writer.writerow(["crop_relative", "label", "probability"])
        for idx, label, prob in zip(indices, labels, probs): writer.writerow([val_r[idx]["crop_relative"], label, prob])
    summary = {"best_epoch": checkpoint["epoch"], "val_auc": val_auc, "val_loss": val_loss,
               "selected_threshold_policy": "minimum synthetic negative FPR subject to synthetic positive recall >= 0.98",
               "selected": tm, "train_count": len(train_r), "val_count": len(val_r), "device": str(device),
               "random_init": True, "pretrained_weights": None, "synthetic_only": True,
               "parameter_count": sum(p.numel() for p in model.parameters())}
    (args.output / "training_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    plot_history(history, args.output / "training_curves.jpg")
    make_prediction_sheet(val_r, args.dataset, labels, probs, tm["threshold"], args.output / "val_threshold_cases.jpg")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__": main()
