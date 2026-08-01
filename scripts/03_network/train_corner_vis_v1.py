#!/usr/bin/env python3
"""BB8 corner net with explicit visibility head (B8.7).

Outputs
-------
* 8-channel heatmap logits (same as v3)
* 8 visibility logits (GAP → MLP)

Training only supervises coordinates / topology on ``corner_valid==1``.
Invisible channels still get empty heatmap targets + visibility BCE.

Compatible init: load v3 ``best.pt`` with ``strict=False`` (vis head random).
"""

from __future__ import annotations

import argparse
import json
import os
import random
from collections import Counter
from datetime import datetime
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

# Reuse dataset / helpers from v3 where possible.
from train_corner_heatmap_v3 import (
    EDGES,
    CornerDataset,
    decode_local_softargmax,
    load_records,
    sample_metrics,
    soft_coordinates,
    summarize,
)


class CornerVisDataset(CornerDataset):
    """Optional random visible-corner dropout to create synthetic invisibles."""

    def __init__(
        self,
        records,
        heatmap_size: int,
        sigma: float,
        augment: bool,
        strong_aug: bool,
        drop_vis_p: float = 0.0,
    ):
        super().__init__(records, heatmap_size, sigma, augment, strong_aug)
        self.drop_vis_p = float(drop_vis_p)

    def __getitem__(self, index: int) -> dict:
        item = super().__getitem__(index)
        if (
            self.augment
            and self.drop_vis_p > 0
            and random.random() < self.drop_vis_p
        ):
            valid = item["corner_valid"].numpy().copy()
            vis_idx = np.where(valid > 0.5)[0]
            if len(vis_idx) >= 3:
                n_drop = random.randint(1, min(2, len(vis_idx) - 2))
                drop = np.random.choice(vis_idx, size=n_drop, replace=False)
                valid[drop] = 0.0
                item["corner_valid"] = torch.from_numpy(valid.astype(np.float32))
                hm = item["heatmaps"].clone()
                hm[drop] = 0.0
                item["heatmaps"] = hm
        return item


LAB_LOG = Path("data/05_test/LAB_B8.7_visibility.jsonl")


class ResNetFPNCornerVisNet(nn.Module):
    def __init__(self, heatmap_size: int = 64):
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
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(64, 8),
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

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        feat = self.forward_features(x)
        logits = self.head(feat)
        logits = F.interpolate(
            logits,
            size=(self.heatmap_size, self.heatmap_size),
            mode="bilinear",
            align_corners=True,
        )
        pooled = F.adaptive_avg_pool2d(feat, 1).flatten(1)
        vis_logits = self.vis_head(pooled)
        return logits, vis_logits


def exclusivity_loss(logits: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Penalize overlapping high responses between different corner channels."""
    p = torch.sigmoid(logits)
    valid = valid.float()
    terms = []
    weights = []
    c = logits.shape[1]
    for i in range(c):
        for j in range(i + 1, c):
            w = valid[:, i] * valid[:, j]
            overlap = (p[:, i] * p[:, j]).mean(dim=(-1, -2))
            terms.append(overlap * w)
            weights.append(w)
    num = torch.stack(terms, dim=0).sum()
    den = torch.stack(weights, dim=0).sum().clamp_min(1.0)
    return num / den


def masked_loss_vis(
    logits: torch.Tensor,
    vis_logits: torch.Tensor,
    targets: torch.Tensor,
    target_xy: torch.Tensor,
    valid: torch.Tensor,
    coord_weight: float = 5.0,
    topo_weight: float = 0.75,
    vis_weight: float = 1.0,
    invis_hm_weight: float = 0.25,
    excl_weight: float = 0.0,
    vis_sample_weight: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict]:
    valid = valid.float()
    channel_weight = valid[:, :, None, None]
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    pos_weight = 10.0
    bce = bce * (1.0 + (pos_weight - 1.0) * targets)
    # Visible channels: normal positive heatmap loss.
    hm_vis = (bce * channel_weight).sum() / (
        channel_weight.sum().clamp_min(1.0) * logits.shape[-1] * logits.shape[-2]
    )
    # Invisible: push entire channel toward empty (targets already 0).
    invis = (1.0 - valid)[:, :, None, None]
    hm_invis = (bce * invis).sum() / (
        invis.sum().clamp_min(1.0) * logits.shape[-1] * logits.shape[-2]
    )
    hm = hm_vis + invis_hm_weight * hm_invis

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
    topo = sum(x.sum() for x, _ in topo_terms) / sum(
        v.sum() for _, v in topo_terms
    ).clamp_min(1.0)

    # Per-sample vis BCE; synth can be zeroed via vis_sample_weight.
    vis_raw = F.binary_cross_entropy_with_logits(
        vis_logits, valid, reduction="none"
    ).mean(-1)
    if vis_sample_weight is None:
        vis_loss = vis_raw.mean()
    else:
        w = vis_sample_weight.float()
        vis_loss = (vis_raw * w).sum() / w.sum().clamp_min(1.0)

    excl = exclusivity_loss(logits, valid) if excl_weight > 0 else logits.new_zeros(())

    total = (
        hm
        + coord_weight * coord
        + topo_weight * topo
        + vis_weight * vis_loss
        + excl_weight * excl
    )
    with torch.no_grad():
        pred_v = (vis_logits.sigmoid() >= 0.5).float()
        if vis_sample_weight is None:
            vis_acc = (pred_v == valid).float().mean()
        else:
            m = (vis_sample_weight > 0).float()[:, None]
            vis_acc = (
                ((pred_v == valid).float() * m).sum()
                / m.sum().clamp_min(1.0)
                / 8.0
            )
    return total, {
        "hm": float(hm.detach()),
        "coord": float(coord.detach()),
        "topo": float(topo.detach()),
        "vis": float(vis_loss.detach()),
        "excl": float(excl.detach()) if excl_weight > 0 else 0.0,
        "vis_acc": float(vis_acc.detach()),
    }


@torch.no_grad()
def evaluate(model, loader, device, image_size: int, vis_thresh: float = 0.5):
    model.eval()
    by_domain: dict[str, list] = {}
    predictions = []
    vis_stats = []
    for batch in loader:
        logits, vis_logits = model(batch["image"].to(device))
        pred_hm = decode_local_softargmax(logits)
        scale = (image_size - 1) / (logits.shape[-1] - 1)
        pred_img = (pred_hm * scale).cpu().numpy()
        gt_img = batch["corners_image"].numpy()
        valid = batch["corner_valid"].numpy()
        vis_prob = vis_logits.sigmoid().cpu().numpy()
        for i in range(len(pred_img)):
            domain = batch["domain"][i]
            metric = sample_metrics(gt_img[i], pred_img[i], valid[i])
            by_domain.setdefault(domain, []).append(metric)
            # visibility classification vs GT valid
            gt_v = valid[i] > 0.5
            pr_v = vis_prob[i] >= vis_thresh
            tp = int((gt_v & pr_v).sum())
            fp = int((~gt_v & pr_v).sum())
            fn = int((gt_v & ~pr_v).sum())
            tn = int((~gt_v & ~pr_v).sum())
            vis_stats.append({"tp": tp, "fp": fp, "fn": fn, "tn": tn})
            predictions.append(
                {
                    "sample_id": batch["sample_id"][i],
                    "crop_image": batch["crop_image"][i],
                    "domain": domain,
                    "corners_2d_crop_gt": gt_img[i].astype(float).tolist(),
                    "corners_2d_crop_pred": pred_img[i].astype(float).tolist(),
                    "corner_valid": valid[i].astype(int).tolist(),
                    "vis_prob": vis_prob[i].astype(float).tolist(),
                }
            )
    report = {d: summarize(items) for d, items in sorted(by_domain.items())}
    report["all"] = summarize([x for items in by_domain.values() for x in items])
    tp = sum(x["tp"] for x in vis_stats)
    fp = sum(x["fp"] for x in vis_stats)
    fn = sum(x["fn"] for x in vis_stats)
    tn = sum(x["tn"] for x in vis_stats)
    report["visibility"] = {
        "acc": (tp + tn) / max(tp + tn + fp + fn, 1),
        "precision": tp / max(tp + fp, 1),
        "recall": tp / max(tp + fn, 1),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "thresh": vis_thresh,
    }
    # Real-only visibility (exclude synth all-visible bias).
    real_vis = [s for s, p in zip(vis_stats, predictions) if str(p["domain"]).startswith("real")]
    if real_vis:
        rtp = sum(x["tp"] for x in real_vis)
        rfp = sum(x["fp"] for x in real_vis)
        rfn = sum(x["fn"] for x in real_vis)
        rtn = sum(x["tn"] for x in real_vis)
        report["visibility_real"] = {
            "acc": (rtp + rtn) / max(rtp + rtn + rfp + rfn, 1),
            "precision": rtp / max(rtp + rfp, 1),
            "recall": rtp / max(rtp + rfn, 1),
            "tp": rtp,
            "fp": rfp,
            "fn": rfn,
            "tn": rtn,
            "thresh": vis_thresh,
        }
    return report, predictions


def _domain_term(m: dict | None, mean_w: float = 1.0, non_w: float = 40.0) -> float:
    if not m or not m.get("n", 0):
        return 0.0
    non_id = m.get("non_identity_ratio")
    return mean_w * float(m["same_id_mean_px"]) + non_w * float(
        non_id if non_id is not None else 1.0
    )


def selection_score(report: dict, mode: str = "real_val") -> float:
    """Model selection. Modes:
    - real_val: legacy (easy to game; little invis)
    - holdout_mix: spaced_holdout + hard_holdout + real_val (B8.8+)
    """
    if mode == "holdout_mix":
        score = (
            _domain_term(report.get("real_spaced_holdout"), 1.2, 50.0)
            + _domain_term(report.get("real_hard_holdout"), 1.2, 50.0)
            + _domain_term(report.get("real_val"), 0.6, 30.0)
        )
        vis_real = report.get("visibility_real", {})
        if vis_real and (vis_real.get("tp", 0) + vis_real.get("tn", 0) + vis_real.get("fp", 0) + vis_real.get("fn", 0)) > 0:
            # Prefer calibrated invisibles (tn) without killing recall.
            tot = vis_real["tp"] + vis_real["tn"] + vis_real["fp"] + vis_real["fn"]
            tn_rate = vis_real["tn"] / max(tot, 1)
            score += 15.0 * (1.0 - float(vis_real.get("acc", 0.0)))
            score -= 8.0 * tn_rate  # reward true negatives
        return float(score)

    if mode == "hard_focus":
        # Push hard_holdout identity first (B8.9).
        score = (
            _domain_term(report.get("real_hard_holdout"), 2.0, 80.0)
            + _domain_term(report.get("real_spaced_holdout"), 0.8, 40.0)
            + _domain_term(report.get("real_val"), 0.4, 20.0)
        )
        return float(score)

    real = report.get("real_val", {"n": 0})
    if real.get("n", 0) == 0:
        raise RuntimeError("real_val is required")
    score = _domain_term(real, 1.0, 40.0)
    synth = next(
        (m for d, m in report.items() if str(d).startswith("synth")),
        {"n": 0},
    )
    if synth.get("n", 0):
        score += 0.10 * synth["same_id_mean_px"]
    vis = report.get("visibility", {})
    if vis:
        score += 5.0 * (1.0 - float(vis.get("acc", 0.0)))
    return float(score)


def append_lab(entry: dict) -> None:
    LAB_LOG.parent.mkdir(parents=True, exist_ok=True)
    with LAB_LOG.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--learning-rate", type=float, default=3e-4)
    p.add_argument("--backbone-lr", type=float, default=3e-5)
    p.add_argument("--heatmap-size", type=int, choices=[64, 128], default=64)
    p.add_argument("--sigma", type=float, default=2.4)
    p.add_argument("--seed", type=int, default=20260731)
    p.add_argument("--init-ckpt", type=Path, default=None)
    p.add_argument("--real-sample-weight", type=float, default=16.0)
    p.add_argument("--hard-sample-weight", type=float, default=2.5)
    p.add_argument("--coord-weight", type=float, default=5.0)
    p.add_argument("--topo-weight", type=float, default=0.75)
    p.add_argument("--vis-weight", type=float, default=1.0)
    p.add_argument("--invis-hm-weight", type=float, default=0.25)
    p.add_argument(
        "--excl-weight",
        type=float,
        default=0.0,
        help="Channel exclusivity loss weight (discourage overlapping peaks).",
    )
    p.add_argument(
        "--synth-vis-weight",
        type=float,
        default=1.0,
        help="Multiply vis BCE for synth samples (0=disable synth vis supervision).",
    )
    p.add_argument(
        "--select-mode",
        type=str,
        default="real_val",
        choices=["real_val", "holdout_mix", "hard_focus"],
    )
    p.add_argument(
        "--drop-vis-p",
        type=float,
        default=0.0,
        help="Train aug: probability to randomly drop 1-2 visible corners as invisible.",
    )
    p.add_argument("--vis-thresh", type=float, default=0.5)
    p.add_argument("--strong-aug", action="store_true")
    p.add_argument("--freeze-backbone", action="store_true")
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--exp-name", type=str, default="B8.7")
    p.add_argument("--hypothesis", type=str, default="")
    p.add_argument("--force", action="store_true")
    return p.parse_args()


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
    # Include final holdouts in EVAL only (never train) so holdout_mix selection works.
    val_records = [
        r for r in records if r["split"] in ("val", "synth_val", "final")
    ]
    forbidden_train = [r for r in records if r["split"] == "final"]
    if not train_records or not val_records:
        raise RuntimeError("empty train/val")
    # Leakage guard: final must not appear in train.
    assert not any(r["split"] == "final" for r in train_records)

    train_ds = CornerVisDataset(
        train_records,
        args.heatmap_size,
        args.sigma,
        True,
        args.strong_aug,
        drop_vis_p=args.drop_vis_p,
    )
    val_ds = CornerVisDataset(
        val_records, args.heatmap_size, args.sigma, False, False, drop_vis_p=0.0
    )
    weights = []
    for r in train_records:
        dom = str(r.get("domain", ""))
        w = 1.0
        if dom.startswith("real"):
            w = float(args.real_sample_weight)
            if args.hard_sample_weight > 0 and ("hard" in dom or "spaced" in dom):
                w *= float(args.hard_sample_weight)
            valid = r.get("corner_valid") or [1] * 8
            if any(float(x) < 0.5 for x in valid):
                w *= 2.0  # prefer samples with explicit invisibles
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
    model = ResNetFPNCornerVisNet(args.heatmap_size).to(device)
    if args.init_ckpt:
        ckpt = torch.load(args.init_ckpt, map_location=device, weights_only=False)
        state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
        missing, unexpected = model.load_state_dict(state, strict=False)
        print(
            "init_ckpt load strict=False;",
            "missing",
            len(missing),
            "unexpected",
            len(unexpected),
        )
        print("missing_sample", missing[:8])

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
        "exp_name": args.exp_name,
        "hypothesis": args.hypothesis,
        "manifest": str(args.manifest),
        "output": str(args.output),
        "args": {
            k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()
        },
        "counts": dict(Counter(r["domain"] + ":" + r["split"] for r in records)),
        "final_excluded_from_train": len(forbidden_train),
        "model": "ResNetFPNCornerVisNet",
        "started_at": datetime.now().isoformat(timespec="seconds"),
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
        vis_accs = []
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            domains = batch["domain"]
            vis_sw = torch.tensor(
                [
                    (
                        float(args.synth_vis_weight)
                        if str(d).startswith("synth")
                        else 1.0
                    )
                    for d in domains
                ],
                device=device,
            )
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                logits, vis_logits = model(batch["image"].to(device, non_blocking=True))
                loss, parts = masked_loss_vis(
                    logits,
                    vis_logits,
                    batch["heatmaps"].to(device, non_blocking=True),
                    batch["corners_heatmap"].to(device, non_blocking=True),
                    batch["corner_valid"].to(device, non_blocking=True),
                    coord_weight=args.coord_weight,
                    topo_weight=args.topo_weight,
                    vis_weight=args.vis_weight,
                    invis_hm_weight=args.invis_hm_weight,
                    excl_weight=args.excl_weight,
                    vis_sample_weight=vis_sw,
                )
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            losses.append(float(loss.detach()))
            vis_accs.append(parts["vis_acc"])
        scheduler.step()
        report, _ = evaluate(
            model, val_loader, device, image_size, vis_thresh=args.vis_thresh
        )
        real = report.get("real_val")
        score = selection_score(report, mode=args.select_mode)
        row = {
            "epoch": epoch,
            "train_loss": float(np.mean(losses)),
            "train_vis_acc": float(np.mean(vis_accs)),
            "real_mean": real["same_id_mean_px"] if real else None,
            "real_hungarian": real["true_hungarian_mean_px"] if real else None,
            "real_non_id": real["non_identity_ratio"] if real else None,
            "real_pck10": real["pck@10px_per_corner"] if real else None,
            "spaced_hold_mean": (report.get("real_spaced_holdout") or {}).get(
                "same_id_mean_px"
            ),
            "hard_hold_mean": (report.get("real_hard_holdout") or {}).get(
                "same_id_mean_px"
            ),
            "vis_acc": report.get("visibility", {}).get("acc"),
            "vis_real_acc": (report.get("visibility_real") or {}).get("acc"),
            "vis_real_tn": (report.get("visibility_real") or {}).get("tn"),
            "vis_prec": report.get("visibility", {}).get("precision"),
            "vis_rec": report.get("visibility", {}).get("recall"),
            "synth_mean": next(
                (
                    m.get("same_id_mean_px")
                    for d, m in report.items()
                    if str(d).startswith("synth")
                ),
                None,
            ),
            "score": score,
            "select_mode": args.select_mode,
        }
        history.append(row)
        payload = {
            "model": model.state_dict(),
            "epoch": epoch,
            "metrics": report,
            "model_config": {
                "architecture": "ResNet18-FPN-BB8-vis",
                "heatmap_size": args.heatmap_size,
                "decoder": "local_softargmax_r2",
                "has_visibility_head": True,
                "vis_thresh_default": args.vis_thresh,
            },
        }
        torch.save(payload, args.output / "last.pt")
        if score < best_score:
            best_score = score
            torch.save(payload, args.output / "best.pt")
        print(json.dumps(row), flush=True)

    best = torch.load(args.output / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(best["model"])
    report, predictions = evaluate(
        model, val_loader, device, image_size, vis_thresh=args.vis_thresh
    )
    summary = {
        "exp_name": args.exp_name,
        "hypothesis": args.hypothesis,
        "best_epoch": int(best["epoch"]),
        "best_score": float(best_score),
        "metrics_by_domain": report,
        "final_samples_never_trained": len(forbidden_train),
        "verdict": "pending_compare",
    }
    (args.output / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (args.output / "history.json").write_text(
        json.dumps(history, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    with (args.output / "val_predictions.jsonl").open("w", encoding="utf-8") as f:
        for row in predictions:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    # curves
    epochs = [x["epoch"] for x in history]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), dpi=140)
    axes[0].plot(epochs, [x["train_loss"] for x in history])
    axes[0].set_title("train loss")
    axes[1].plot(epochs, [x["real_mean"] for x in history], label="same-id")
    axes[1].plot(epochs, [x["real_hungarian"] for x in history], label="hung")
    axes[1].legend()
    axes[1].set_title("real_val")
    axes[2].plot(epochs, [x["real_non_id"] for x in history], label="non-id")
    axes[2].plot(epochs, [x["vis_acc"] for x in history], label="vis_acc")
    axes[2].legend()
    axes[2].set_title("identity / visibility")
    fig.tight_layout()
    fig.savefig(args.output / "training_curves.png")
    plt.close(fig)

    append_lab(
        {
            "ts": datetime.now().isoformat(timespec="seconds"),
            "exp": args.exp_name,
            "hypothesis": args.hypothesis,
            "output": str(args.output),
            "best_epoch": int(best["epoch"]),
            "best_score": float(best_score),
            "real_val": report.get("real_val"),
            "visibility": report.get("visibility"),
            "args": {
                "vis_weight": args.vis_weight,
                "invis_hm_weight": args.invis_hm_weight,
                "freeze_backbone": args.freeze_backbone,
                "init_ckpt": str(args.init_ckpt) if args.init_ckpt else None,
            },
        }
    )
    print("wrote", args.output / "summary.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
