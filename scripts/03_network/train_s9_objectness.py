#!/usr/bin/env python3
"""S9.2 E1 objectness head: freeze B8.12a backbone+heatmap, train 3-class GAP+MLP.

Labels: PRESENT_CLEAR / PRESENT_PARTIAL / ABSENT
Input manifest: objectness mine jsonl (weak) or audited jsonl.
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import models


LABEL2ID = {"ABSENT": 0, "PRESENT_PARTIAL": 1, "PRESENT_CLEAR": 2}
ID2LABEL = {v: k for k, v in LABEL2ID.items()}


class ResNetFPNCornerNet(nn.Module):
    """Match train_corner_heatmap_v3 architecture for weight load."""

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

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.forward_features(x)
        logits = self.head(feat)
        return F.interpolate(
            logits,
            size=(self.heatmap_size, self.heatmap_size),
            mode="bilinear",
            align_corners=True,
        )


class ObjectnessNet(nn.Module):
    def __init__(self, corner: ResNetFPNCornerNet, n_classes: int = 3):
        super().__init__()
        self.corner = corner
        self.obj_head = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(64, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.corner.forward_features(x)  # B,128,H,W
        g = feat.mean(dim=(2, 3))
        return self.obj_head(g)


class ObjDataset(Dataset):
    def __init__(self, records: list[dict], strong_aug: bool = False):
        self.records = records
        self.strong_aug = strong_aug

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int):
        r = self.records[idx]
        path = r.get("abs_path") or r.get("path")
        if not Path(path).is_absolute():
            # relative to manifest parent if needed
            path = r.get("abs_path") or path
        im = cv2.imread(str(path))
        if im is None:
            raise FileNotFoundError(path)
        im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
        im = cv2.resize(im, (256, 256))
        if self.strong_aug and random.random() < 0.5:
            im = np.ascontiguousarray(im[:, ::-1])
        if self.strong_aug and random.random() < 0.25:
            k = random.choice([3, 5])
            im = cv2.GaussianBlur(im, (k, k), 0)
        # light scale jitter
        if self.strong_aug:
            s = random.uniform(0.92, 1.08)
            nh = max(8, int(256 * s))
            tmp = cv2.resize(im, (nh, nh))
            canvas = np.zeros((256, 256, 3), dtype=np.uint8)
            y0 = (256 - nh) // 2
            x0 = (256 - nh) // 2
            if nh <= 256:
                canvas[y0 : y0 + nh, x0 : x0 + nh] = tmp
                im = canvas
            else:
                c = (nh - 256) // 2
                im = tmp[c : c + 256, c : c + 256]
        x = torch.from_numpy(im).permute(2, 0, 1).float() / 255.0
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        x = (x - mean) / std
        y = LABEL2ID[r["label"]]
        return x, y, r.get("bucket", "na")


def load_manifest(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        rows.append(json.loads(line))
    return rows


def split_by_sequence(rows: list[dict], val_frac: float = 0.2):
    """Hold out by time buckets / frame bands, not random adjacent frames."""
    by_bucket: dict[str, list] = {}
    for r in rows:
        by_bucket.setdefault(r.get("bucket", "other"), []).append(r)
    train, val = [], []
    for b, items in by_bucket.items():
        items = sorted(items, key=lambda r: int(r.get("frame_idx") or 0))
        n_val = max(1, int(round(len(items) * val_frac))) if len(items) >= 5 else max(0, len(items) // 5)
        # take last chunk as val within bucket
        val.extend(items[-n_val:] if n_val else [])
        train.extend(items[:-n_val] if n_val else items)
    return train, val


def metrics(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    out = {}
    for lab, i in LABEL2ID.items():
        tp = int(((y_pred == i) & (y_true == i)).sum())
        fp = int(((y_pred == i) & (y_true != i)).sum())
        fn = int(((y_pred != i) & (y_true == i)).sum())
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        out[lab] = {"precision": prec, "recall": rec, "support": int((y_true == i).sum())}
    out["accuracy"] = float((y_true == y_pred).mean()) if len(y_true) else 0.0
    return out


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--init-ckpt",
        type=Path,
        default=Path("data/04_train/corner_heatmap_v3_b8_12a_from11a/best.pt"),
    )
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--heatmap-size", type=int, default=64)
    p.add_argument("--seed", type=int, default=20260801)
    p.add_argument("--label-smoothing", type=float, default=0.05)
    return p.parse_args()


def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    args.output.mkdir(parents=True, exist_ok=True)

    rows = load_manifest(args.manifest)
    # resolve abs paths
    base = args.manifest.parent
    for r in rows:
        ap = r.get("abs_path")
        if ap and Path(ap).exists():
            continue
        rel = r.get("path")
        if rel:
            cand = base / rel
            if cand.exists():
                r["abs_path"] = str(cand)
    rows = [r for r in rows if r.get("label") in LABEL2ID and Path(r.get("abs_path", "")).exists()]
    train_rows, val_rows = split_by_sequence(rows)
    print("train", Counter(r["label"] for r in train_rows))
    print("val", Counter(r["label"] for r in val_rows))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    corner = ResNetFPNCornerNet(args.heatmap_size)
    ckpt = torch.load(args.init_ckpt, map_location="cpu", weights_only=False)
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    # heatmap size may differ; ignore head spatial mismatch by loading non-strict on head only if needed
    missing, unexpected = corner.load_state_dict(state, strict=False)
    print("load missing", len(missing), "unexpected", len(unexpected))
    model = ObjectnessNet(corner).to(device)

    # freeze entire corner net; train objectness head only
    for p in model.corner.parameters():
        p.requires_grad_(False)
    model.corner.eval()

    ds_tr = ObjDataset(train_rows, strong_aug=True)
    ds_va = ObjDataset(val_rows, strong_aug=False)
    # class-balanced sampler
    counts = Counter(r["label"] for r in train_rows)
    wmap = {lab: 1.0 / max(counts[lab], 1) for lab in LABEL2ID}
    weights = [wmap[r["label"]] for r in train_rows]
    sampler = WeightedRandomSampler(weights, num_samples=len(train_rows), replacement=True)
    tr = DataLoader(ds_tr, batch_size=args.batch_size, sampler=sampler, num_workers=2)
    va = DataLoader(ds_va, batch_size=args.batch_size, shuffle=False, num_workers=2)

    opt = torch.optim.AdamW(model.obj_head.parameters(), lr=args.lr, weight_decay=1e-4)
    best = None
    history = []
    for ep in range(1, args.epochs + 1):
        model.obj_head.train()
        model.corner.eval()
        loss_sum = 0.0
        n = 0
        for x, y, _ in tr:
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            logits = model(x)
            loss = F.cross_entropy(logits, y, label_smoothing=args.label_smoothing)
            loss.backward()
            opt.step()
            loss_sum += float(loss.item()) * x.size(0)
            n += x.size(0)
        # val
        model.eval()
        yt, yp = [], []
        with torch.no_grad():
            for x, y, _ in va:
                x = x.to(device)
                pred = model(x).argmax(-1).cpu().numpy().tolist()
                yt.extend(y.numpy().tolist())
                yp.extend(pred)
        m = metrics(yt, yp)
        row = {"epoch": ep, "train_loss": loss_sum / max(n, 1), "val": m}
        history.append(row)
        print(json.dumps(row, indent=2))
        score = m["ABSENT"]["precision"] + m["PRESENT_PARTIAL"]["recall"] + m["PRESENT_CLEAR"]["recall"]
        if best is None or score > best["score"]:
            best = {"score": score, "epoch": ep, "metrics": m}
            torch.save(
                {
                    "model_obj_head": model.obj_head.state_dict(),
                    "corner_ckpt": str(args.init_ckpt),
                    "label2id": LABEL2ID,
                    "metrics": m,
                    "epoch": ep,
                    "note": "WEAK-label pilot; do not promote without human audit",
                },
                args.output / "best_objectness.pt",
            )

    # gate check vs plan (informational on weak labels)
    g = best["metrics"] if best else {}
    gates = {
        "ABSENT_precision_ge_95": (g.get("ABSENT", {}).get("precision") or 0) >= 0.95,
        "PARTIAL_recall_ge_90": (g.get("PRESENT_PARTIAL", {}).get("recall") or 0) >= 0.90,
        "CLEAR_recall_ge_97": (g.get("PRESENT_CLEAR", {}).get("recall") or 0) >= 0.97,
        "pass_numeric_weak": False,
    }
    gates["pass_numeric_weak"] = all(
        [
            gates["ABSENT_precision_ge_95"],
            gates["PARTIAL_recall_ge_90"],
            gates["CLEAR_recall_ge_97"],
        ]
    )
    out = {
        "best": best,
        "gates_on_weak_val": gates,
        "history": history,
        "train_n": len(train_rows),
        "val_n": len(val_rows),
        "warning": "Train/val are WEAK auto labels from telemetry heuristics — FAIL promotion until human audit",
    }
    (args.output / "TRAIN_SUMMARY.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
