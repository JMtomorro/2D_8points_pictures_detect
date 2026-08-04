#!/usr/bin/env python3
"""Train S9.3 temporal corner net.

Modes (one main variable):
  e2 — prior always zero (single-frame center-offset + residual heads)
  e3 — previous-posterior conditioning with plan §9.4 mixing

Stage A (default): freeze backbone stem/layer1-3, train prior+heads (+layer4 optional freeze).
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from s9_temporal_model import (
    TemporalCornerNet,
    decode_center_offset,
    decode_heatmap_peaks,
    decode_heatmap_softargmax,
)

OBJ2ID = {"ABSENT": 0, "PRESENT_PARTIAL": 1, "PRESENT_CLEAR": 2}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--train", type=Path, required=True)
    p.add_argument("--val", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--init-ckpt",
        type=Path,
        default=Path("data/04_train/corner_heatmap_v3_b8_12a_from11a/best.pt"),
    )
    p.add_argument("--mode", choices=["e2", "e3"], default="e2")
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--heatmap-size", type=int, default=64)
    p.add_argument("--seed", type=int, default=20260801)
    p.add_argument("--unfreeze-layer4", action="store_true")
    p.add_argument("--resume", type=Path, default=None, help="Resume full TemporalCornerNet state")
    p.add_argument("--backbone-lr", type=float, default=1e-5, help="lr for unfrozen backbone")
    p.add_argument("--stage", choices=["A", "B"], default="A")
    p.add_argument("--w-hm", type=float, default=1.0)
    p.add_argument("--w-ctr", type=float, default=1.0)
    p.add_argument("--w-off", type=float, default=5.0)
    p.add_argument("--w-vis", type=float, default=0.5)
    p.add_argument("--w-obj", type=float, default=0.5)
    p.add_argument(
        "--select-metric",
        choices=["combo", "off_pck10", "hm_pck10", "hm_mean"],
        default="combo",
        help="checkpoint selection metric",
    )
    p.add_argument("--focus-offset", action="store_true", help="preset: boost offset / lower hm")
    p.add_argument("--w-temp", type=float, default=0.0, help="temporal consistency weight (plan §9.6)")
    p.add_argument("--w-struct", type=float, default=0.0, help="soft edge-length structure weight")
    p.add_argument(
        "--stable-preset",
        action="store_true",
        help="E3 stability knife: w_temp=0.25 w_struct=0.15 select hm_pck10",
    )
    p.add_argument(
        "--stable2-preset",
        action="store_true",
        help="Stronger temporal knife: w_temp=0.45 w_struct=0.20, mild off, select hm_pck10",
    )
    p.add_argument("--w-fuse", type=float, default=0.0, help="uncertainty fuse loss weight (plan §9.2)")
    p.add_argument("--prior-dropout", type=float, default=0.25)
    p.add_argument(
        "--fuse-preset",
        action="store_true",
        help="Plan §9.2 p_temporal knife: train visibility-gated hm↔prior fusion",
    )
    p.add_argument(
        "--g1-preset",
        action="store_true",
        help="S10 G1: soft-argmax decode for temp/struct/fuse + spatial hm norm + L_coord",
    )
    p.add_argument("--w-coord", type=float, default=0.0, help="differentiable coord L2 weight (S10 G1)")
    p.add_argument(
        "--diff-decode",
        choices=["hard", "soft"],
        default="hard",
        help="training decode for temp/struct/fuse/coord; eval still uses hard argmax",
    )
    p.add_argument("--softargmax-tau", type=float, default=1.0, help="soft-argmax temperature")
    p.add_argument(
        "--spatial-hm-norm",
        action="store_true",
        help="divide heatmap BCE by H*W so aux losses are not buried",
    )
    return p.parse_args()


def load_jsonl(p: Path):
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]


def render_gauss(corners, amps, size=64, sigma=2.4):
    hm = np.zeros((8, size, size), dtype=np.float32)
    scale = size / 256.0
    yy, xx = np.mgrid[0:size, 0:size]
    for i in range(8):
        a = float(amps[i])
        if a <= 1e-6:
            continue
        x = float(corners[i, 0]) * scale
        y = float(corners[i, 1]) * scale
        if not np.isfinite(x) or not np.isfinite(y):
            continue
        hm[i] = a * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * sigma**2))
    return hm


def make_center_hm(corners, mask, size=64, sigma=2.4):
    m = mask >= 0.5
    if not np.any(m):
        return np.zeros((1, size, size), dtype=np.float32)
    c = corners[m].mean(axis=0)
    scale = size / 256.0
    yy, xx = np.mgrid[0:size, 0:size]
    x, y = float(c[0]) * scale, float(c[1]) * scale
    g = np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * sigma**2))
    return g[None].astype(np.float32)


def build_prior16(corners, vis, mode: str, rng: random.Random, hm_size=64, prior_dropout=0.25):
    """Return prior16 = concat(8 hm, 8 rel maps)."""
    corners = np.asarray(corners, dtype=np.float64).copy()
    vis = np.asarray(vis, dtype=np.float64).copy()
    amps = vis.copy()

    if mode == "zero":
        return np.zeros((16, hm_size, hm_size), dtype=np.float32), False

    # jitter (skip for clean seq_prev; mild for seq_prev_jitter)
    if mode in {"gt_jitter", "wrong", "pred_like", "seq_prev_jitter"}:
        j = 0.04 * 256.0 if mode != "seq_prev_jitter" else 0.02 * 256.0
        corners = corners + np.asarray(
            [[rng.uniform(-j, j), rng.uniform(-j, j)] for _ in range(8)], dtype=np.float64
        )

    if mode == "wrong":
        # corrupt 1-2 corners
        n_bad = rng.randint(1, 2)
        for i in rng.sample(range(8), n_bad):
            corners[i] = [rng.uniform(0, 255), rng.uniform(0, 255)]
            amps[i] = rng.uniform(0.3, 0.9)

    if mode in {"pred_like", "seq_prev_jitter"}:
        # drop 0-3 corners (simulate uncertain history)
        n_drop = rng.randint(0, 3)
        for i in rng.sample(range(8), n_drop):
            amps[i] = 0.0

    # prior dropout whole
    if rng.random() < float(prior_dropout) and mode not in {"zero", "seq_prev"}:
        return np.zeros((16, hm_size, hm_size), dtype=np.float32), False

    hm = render_gauss(corners, amps, size=hm_size)
    rel = np.stack([np.full((hm_size, hm_size), float(a), dtype=np.float32) for a in amps], 0)
    return np.concatenate([hm, rel], axis=0), True


class S9Dataset(Dataset):
    def __init__(self, rows, mode: str, hm_size=64, train=True, prior_dropout=0.25, occ_prob=0.35):
        self.rows = rows
        self.mode = mode
        self.hm_size = hm_size
        self.train = train
        self.prior_dropout = float(prior_dropout)
        self.occ_prob = float(occ_prob)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        r = self.rows[idx]
        rng = random.Random((hash(r["abs_path"]) + idx) & 0xFFFFFFFF)
        im = cv2.imread(r["abs_path"])
        im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
        im = cv2.resize(im, (256, 256))
        corners = np.asarray(r["corners_2d"], dtype=np.float64)
        # replace nan
        corners = np.nan_to_num(corners, nan=128.0)
        mask = np.asarray(r.get("supervision_mask") or [1] * 8, dtype=np.float64)
        vis = np.asarray(r.get("visibility") or [1] * 8, dtype=np.float64)
        state = r.get("object_state") or "PRESENT_CLEAR"
        obj = OBJ2ID.get(state, 2)

        # synthetic occlusion patches (plan §9.5)
        if self.train and rng.random() < self.occ_prob and state != "ABSENT":
            x0, y0 = rng.randint(0, 180), rng.randint(0, 180)
            w, h = rng.randint(40, 90), rng.randint(40, 90)
            color = tuple(int(v) for v in rng.sample(range(40, 200), 3))
            im[y0 : y0 + h, x0 : x0 + w] = color
            # mark corners inside patch as invisible but keep supervision
            for i in range(8):
                if mask[i] < 0.5:
                    continue
                if x0 <= corners[i, 0] <= x0 + w and y0 <= corners[i, 1] <= y0 + h:
                    vis[i] = 0.0

        if self.mode == "e2":
            prior_mode = "zero"
            prior_corners, prior_vis = corners, vis
        elif not self.train:
            # val: use true seq prior when present, else zero (no teacher GT prior leakage)
            if r.get("prev_corners_2d") is not None:
                prior_mode = "seq_prev"
                prior_corners = np.asarray(r["prev_corners_2d"], dtype=np.float64)
                prior_vis = np.asarray(r.get("prev_visibility") or vis, dtype=np.float64)
            else:
                prior_mode = "zero"
                prior_corners, prior_vis = corners, vis
        else:
            has_seq = r.get("prev_corners_2d") is not None
            u = rng.random()
            if has_seq and u < 0.70:
                # prefer true/thickened temporal prior; optionally pick alt hop
                pool = r.get("prev_pool") or [
                    {
                        "prev_corners_2d": r["prev_corners_2d"],
                        "prev_visibility": r.get("prev_visibility") or vis,
                    }
                ]
                pick = pool[0] if rng.random() < 0.7 or len(pool) == 1 else pool[min(1, len(pool) - 1)]
                prior_mode = "seq_prev" if rng.random() < 0.55 else "seq_prev_jitter"
                # synth motion priors get mild jitter always
                if r.get("prior_source") == "synth_motion":
                    prior_mode = "seq_prev_jitter"
                prior_corners = np.asarray(pick["prev_corners_2d"], dtype=np.float64)
                prior_vis = np.asarray(pick.get("prev_visibility") or vis, dtype=np.float64)
            elif u < 0.12:
                prior_mode = "zero"
                prior_corners, prior_vis = corners, vis
            elif u < 0.22:
                prior_mode = "wrong"
                prior_corners, prior_vis = corners, vis
            elif u < 0.45:
                prior_mode = "pred_like"
                prior_corners, prior_vis = corners, vis
            else:
                prior_mode = "gt_jitter"
                prior_corners, prior_vis = corners, vis

        prior16, prior_ok = build_prior16(
            prior_corners,
            prior_vis,
            prior_mode,
            rng,
            self.hm_size,
            prior_dropout=self.prior_dropout,
        )
        hm = render_gauss(corners, np.where(mask >= 0.5, 1.0, 0.0), size=self.hm_size)
        ctr = make_center_hm(corners, mask, size=self.hm_size)
        center = corners[mask >= 0.5].mean(0) if (mask >= 0.5).any() else np.array([128.0, 128.0])
        offset = (corners - center[None, :]) / 128.0
        offset = np.nan_to_num(offset, nan=0.0).astype(np.float32)

        x = torch.from_numpy(im).permute(2, 0, 1).float() / 255.0
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        x = (x - mean) / std
        # true previous corners in current crop (for temporal consistency); zeros if absent
        if r.get("prev_corners_2d") is not None and r.get("prior_source") != "synth_motion":
            prev_c = np.nan_to_num(
                np.asarray(r["prev_corners_2d"], dtype=np.float64), nan=128.0
            ).astype(np.float32)
            has_prev = 1.0
        else:
            prev_c = corners.astype(np.float32)
            has_prev = 0.0
        prior_xy = np.nan_to_num(np.asarray(prior_corners, dtype=np.float64), nan=128.0).astype(
            np.float32
        )
        return {
            "rgb": x,
            "prior": torch.from_numpy(prior16),
            "hm": torch.from_numpy(hm),
            "center": torch.from_numpy(ctr),
            "offset": torch.from_numpy(offset),
            "mask": torch.from_numpy(mask.astype(np.float32)),
            "vis": torch.from_numpy(vis.astype(np.float32)),
            "obj": torch.tensor(obj, dtype=torch.long),
            "corners": torch.from_numpy(corners.astype(np.float32)),
            "prev_corners": torch.from_numpy(prev_c),
            "has_prev": torch.tensor(has_prev, dtype=torch.float32),
            "prior_xy": torch.from_numpy(prior_xy),
            "prior_ok": torch.tensor(1.0 if prior_ok else 0.0, dtype=torch.float32),
            "weight": torch.tensor(float(r.get("weight") or 1.0), dtype=torch.float32),
        }


def collate(batch):
    out = {}
    for k in batch[0]:
        out[k] = torch.stack([b[k] for b in batch], 0)
    return out


def soft_structure_loss(pred_corners, gt_corners, mask, edges=None):
    """Soft edge-length consistency (plan §9.6), not hard projection."""
    if edges is None:
        edges = [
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
    losses = []
    for a, b in edges:
        ma = mask[:, a] * mask[:, b]
        if float(ma.sum()) < 1e-6:
            continue
        pred_len = torch.linalg.norm(pred_corners[:, a] - pred_corners[:, b], dim=-1)
        gt_len = torch.linalg.norm(gt_corners[:, a] - gt_corners[:, b], dim=-1)
        # relative length error; ignore tiny edges
        denom = gt_len.clamp_min(8.0)
        err = ((pred_len - gt_len) / denom).abs()
        losses.append((err * ma).sum() / ma.sum().clamp_min(1.0))
    if not losses:
        return pred_corners.new_tensor(0.0)
    return torch.stack(losses).mean()


def temporal_consistency_loss(pred_corners, prev_corners, gt_corners, mask, has_prev, crop: float = 256.0):
    """Only when true seq prev exists and motion is not huge (plan §9.6)."""
    scale = max(float(crop), 1.0)
    # per-sample gate
    with torch.no_grad():
        m = mask  # B,8
        # mean motion of supervised corners
        d = torch.linalg.norm(gt_corners - prev_corners, dim=-1)  # B,8
        motion = (d * m).sum(dim=1) / m.sum(dim=1).clamp_min(1.0)  # B
        # allow mild motion; cut large jumps so we don't punish real fast moves
        gate = ((has_prev > 0.5) & (motion < 40.0)).float()  # B
    if float(gate.sum()) < 1e-6:
        return pred_corners.new_tensor(0.0)
    # pull prediction toward previous when motion small; residual freedom via GT still main loss
    err = torch.linalg.norm(pred_corners - prev_corners, dim=-1) / scale  # B,8
    err = (err * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
    return (err * gate).sum() / gate.sum().clamp_min(1.0)


def uncertainty_fuse_loss(pred_hm, prior_xy, prior_ok, vis_logits, gt, mask, crop: float = 256.0):
    """Plan §9.2: p_temporal = α·hm + (1-α)·prior, α=sigmoid(visibility)."""
    scale = max(float(crop), 1.0)
    alpha = torch.sigmoid(vis_logits).clamp(0.05, 0.95)  # B,8 trust current observation
    # if prior dropped/zero, force α=1
    ok = prior_ok.view(-1, 1)
    alpha = torch.where(ok > 0.5, alpha, torch.ones_like(alpha))
    fused = alpha.unsqueeze(-1) * pred_hm + (1.0 - alpha).unsqueeze(-1) * prior_xy
    err = ((fused - gt) / scale) ** 2
    err = err.sum(dim=-1)  # B,8
    return (err * mask).sum() / mask.sum().clamp_min(1.0)


def coord_loss(pred_hm, gt, mask, crop: float = 256.0):
    """Normalized L2 on differentiable coords (S10 G1)."""
    scale = max(float(crop), 1.0)
    err = ((pred_hm - gt) / scale) ** 2
    err = err.sum(dim=-1)
    return (err * mask).sum() / mask.sum().clamp_min(1.0)


def decode_train_corners(logits, mode: str, tau: float):
    if mode == "soft":
        return decode_heatmap_softargmax(logits, temperature=tau)
    return decode_heatmap_peaks(logits)


def eval_same_id(model, loader, device):
    model.eval()
    errs_hm, errs_off = [], []
    p10_hm = p10_off = 0
    n = 0
    with torch.no_grad():
        for batch in loader:
            rgb = batch["rgb"].to(device)
            prior = batch["prior"].to(device)
            mask = batch["mask"]
            gt = batch["corners"]
            out = model(rgb, prior)
            pred_hm = decode_heatmap_peaks(out["heatmap"]).cpu()
            pred_off = decode_center_offset(out["center"], out["offset"]).cpu()
            for b in range(rgb.size(0)):
                for i in range(8):
                    if float(mask[b, i]) < 0.5:
                        continue
                    d1 = float(torch.linalg.norm(pred_hm[b, i] - gt[b, i]))
                    d2 = float(torch.linalg.norm(pred_off[b, i] - gt[b, i]))
                    errs_hm.append(d1)
                    errs_off.append(d2)
                    p10_hm += int(d1 <= 10)
                    p10_off += int(d2 <= 10)
                    n += 1
    if n == 0:
        return {}
    return {
        "n": n,
        "hm_mean": float(np.mean(errs_hm)),
        "hm_pck10": p10_hm / n,
        "off_mean": float(np.mean(errs_off)),
        "off_pck10": p10_off / n,
    }


def main():
    args = parse_args()
    if args.focus_offset:
        args.w_hm = 0.35
        args.w_ctr = 2.0
        args.w_off = 40.0
        args.w_vis = 0.3
        args.w_obj = 0.3
        if args.select_metric == "combo":
            args.select_metric = "off_pck10"
    if args.stable_preset:
        args.w_temp = 0.25
        args.w_struct = 0.15
        args.w_hm = 1.0
        args.w_ctr = 1.0
        args.w_off = 8.0
        args.select_metric = "hm_pck10"
    if args.stable2_preset:
        args.w_temp = 0.45
        args.w_struct = 0.20
        args.w_hm = 1.2
        args.w_ctr = 1.2
        args.w_off = 6.0
        args.w_vis = 0.4
        args.select_metric = "hm_pck10"
    if args.fuse_preset:
        # plan §9.2 p_temporal + §14.3 anti-copy
        args.w_fuse = 1.5
        args.w_temp = 0.20
        args.w_struct = 0.15
        args.w_hm = 1.0
        args.w_ctr = 1.0
        args.w_off = 5.0
        args.w_vis = 0.8
        args.prior_dropout = 0.40
        args.select_metric = "hm_pck10"
    if args.g1_preset:
        # S10 G1: only change decode path + scales; keep fuse weights family
        args.diff_decode = "soft"
        args.spatial_hm_norm = True
        args.w_coord = 1.0
        args.w_fuse = 0.8
        args.w_temp = 0.15
        args.w_struct = 0.15
        args.w_hm = 1.0
        args.w_ctr = 1.0
        args.w_off = 4.0
        args.w_vis = 1.0  # real PARTIAL visibility now available (S10 pack A)
        args.w_obj = 0.4
        args.prior_dropout = 0.35
        args.softargmax_tau = 0.8
        args.select_metric = "hm_mean"  # G1 gate prioritizes same-ID mean; hard-argmax PCK as guard
        args.mode = "e3"
        args.stage = "B"
        args.unfreeze_layer4 = True
        args.lr = 5e-5  # gentler from fuse ckpt
        args.backbone_lr = 5e-6
    # allow CLI to bump vis weight after preset (S10 relabel)
    # re-read: if user passed --w-vis explicitly we can't know; keep preset value.
    occ_prob = 0.55 if (args.fuse_preset or args.g1_preset) else 0.35
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    args.output.mkdir(parents=True, exist_ok=True)

    train_rows = [r for r in load_jsonl(args.train) if Path(r["abs_path"]).exists()]
    val_rows = [r for r in load_jsonl(args.val) if Path(r["abs_path"]).exists()]
    n_prior = sum(1 for r in train_rows if r.get("prev_corners_2d") is not None)
    print(
        "train",
        len(train_rows),
        "val",
        len(val_rows),
        "mode",
        args.mode,
        "seq_prior",
        n_prior,
        "select",
        args.select_metric,
        "w_off",
        args.w_off,
        "w_temp",
        args.w_temp,
        "w_struct",
        args.w_struct,
        "w_fuse",
        args.w_fuse,
        "w_coord",
        args.w_coord,
        "diff_decode",
        args.diff_decode,
        "spatial_hm_norm",
        bool(args.spatial_hm_norm),
        "prior_dropout",
        args.prior_dropout,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TemporalCornerNet(args.heatmap_size).to(device)
    ckpt = torch.load(args.init_ckpt, map_location="cpu", weights_only=False)
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    model.load_backbone_from_b812a(state)
    if args.resume is not None and args.resume.exists():
        rck = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(rck["model"] if isinstance(rck, dict) and "model" in rck else rck, strict=False)
        print("resumed", args.resume)

    # Stage freeze policy
    unfreeze_l4 = args.unfreeze_layer4 or args.stage == "B"
    for name, p in model.backbone.named_parameters():
        if name.startswith(("stem", "layer1", "layer2", "layer3")):
            p.requires_grad_(False)
        elif name.startswith("layer4"):
            p.requires_grad_(bool(unfreeze_l4))

    head_params, bb_params = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if n.startswith("backbone."):
            bb_params.append(p)
        else:
            head_params.append(p)
    groups = [{"params": head_params, "lr": args.lr}]
    if bb_params:
        groups.append({"params": bb_params, "lr": args.backbone_lr})
    opt = torch.optim.AdamW(groups, weight_decay=1e-4)

    weights = [float(r.get("weight") or 1.0) for r in train_rows]
    sampler = WeightedRandomSampler(weights, num_samples=len(train_rows), replacement=True)
    tr = DataLoader(
        S9Dataset(
            train_rows,
            args.mode,
            args.heatmap_size,
            train=True,
            prior_dropout=args.prior_dropout,
            occ_prob=occ_prob,
        ),
        batch_size=args.batch_size,
        sampler=sampler,
        collate_fn=collate,
        num_workers=2,
    )
    va = DataLoader(
        S9Dataset(
            val_rows,
            args.mode,
            args.heatmap_size,
            train=False,
            prior_dropout=0.0,
            occ_prob=0.0,
        ),
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate,
        num_workers=2,
    )

    best = None
    hist = []
    for ep in range(1, args.epochs + 1):
        model.train()
        loss_sum = 0.0
        n = 0
        for batch in tr:
            rgb = batch["rgb"].to(device)
            prior = batch["prior"].to(device)
            hm = batch["hm"].to(device)
            ctr = batch["center"].to(device)
            off = batch["offset"].to(device)
            mask = batch["mask"].to(device)
            vis = batch["vis"].to(device)
            obj = batch["obj"].to(device)
            w = batch["weight"].to(device)
            gt = batch["corners"].to(device)
            prev_c = batch["prev_corners"].to(device)
            has_prev = batch["has_prev"].to(device)
            prior_xy = batch["prior_xy"].to(device)
            prior_ok = batch["prior_ok"].to(device)

            out = model(rgb, prior)
            m4 = mask[:, :, None, None]
            loss_hm = (F.binary_cross_entropy_with_logits(out["heatmap"], hm, reduction="none") * m4).sum()
            if args.spatial_hm_norm:
                _, _, hh, ww = out["heatmap"].shape
                loss_hm = loss_hm / (m4.sum() * hh * ww).clamp_min(1.0)
            else:
                loss_hm = loss_hm / m4.sum().clamp_min(1.0)
            loss_ctr = F.binary_cross_entropy_with_logits(out["center"], ctr)
            mo = mask[:, :, None]
            off_tgt = off.clamp(-model.offset_tanh_scale, model.offset_tanh_scale)
            loss_off = ((out["offset"] - off_tgt) ** 2 * mo).sum() / mo.sum().clamp_min(1.0)
            loss_vis = F.binary_cross_entropy_with_logits(out["visibility"], vis)
            loss_obj = F.cross_entropy(out["objectness"], obj)
            # anneal tau mildly over epochs (plan G1)
            tau = float(args.softargmax_tau)
            if args.diff_decode == "soft" and args.epochs > 1:
                t = (ep - 1) / max(args.epochs - 1, 1)
                tau = float(args.softargmax_tau) * (1.0 - 0.5 * t)  # e.g. 1.5 → 0.75
            pred_hm = decode_train_corners(out["heatmap"], args.diff_decode, tau)
            loss_temp = temporal_consistency_loss(pred_hm, prev_c, gt, mask, has_prev)
            loss_struct = soft_structure_loss(pred_hm, gt, mask)
            loss_fuse = uncertainty_fuse_loss(pred_hm, prior_xy, prior_ok, out["visibility"], gt, mask)
            loss_coord = coord_loss(pred_hm, gt, mask) if args.w_coord > 0 else pred_hm.new_tensor(0.0)
            loss = (
                args.w_hm * loss_hm
                + args.w_ctr * loss_ctr
                + args.w_off * loss_off
                + args.w_vis * loss_vis
                + args.w_obj * loss_obj
                + args.w_temp * loss_temp
                + args.w_struct * loss_struct
                + args.w_fuse * loss_fuse
                + args.w_coord * loss_coord
            )
            loss = loss * w.mean()

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            loss_sum += float(loss.item()) * rgb.size(0)
            n += rgb.size(0)

        metrics = eval_same_id(model, va, device)
        row = {"epoch": ep, "train_loss": loss_sum / max(n, 1), **metrics}
        hist.append(row)
        print(json.dumps(row))
        if args.select_metric == "off_pck10":
            score = float(metrics.get("off_pck10") or 0) + 0.15 * float(metrics.get("hm_pck10") or 0)
        elif args.select_metric == "hm_pck10":
            score = float(metrics.get("hm_pck10") or 0) + 0.10 * float(metrics.get("off_pck10") or 0)
        elif args.select_metric == "hm_mean":
            # lower mean is better; require PCK not crash >3pp vs typical 0.60
            mean = float(metrics.get("hm_mean") or 1e9)
            pck = float(metrics.get("hm_pck10") or 0)
            score = -mean + 5.0 * max(0.0, pck - 0.55)
        else:
            score = float(metrics.get("hm_pck10") or 0) + 0.5 * float(metrics.get("off_pck10") or 0)
        if best is None or score >= best["score"]:
            best = {"score": score, "epoch": ep, "metrics": row}
            torch.save(
                {
                    "model": model.state_dict(),
                    "mode": args.mode,
                    "epoch": ep,
                    "metrics": row,
                    "init": str(args.init_ckpt),
                    "select_metric": args.select_metric,
                    "loss_weights": {
                        "hm": args.w_hm,
                        "ctr": args.w_ctr,
                        "off": args.w_off,
                        "vis": args.w_vis,
                        "obj": args.w_obj,
                        "temp": args.w_temp,
                        "struct": args.w_struct,
                        "fuse": args.w_fuse,
                        "coord": args.w_coord,
                    },
                    "note": (
                        f"S10 G1 softargmax; g1={args.g1_preset}"
                        if args.g1_preset
                        else f"S9.3 {args.mode} stage-{args.stage}; fuse={args.fuse_preset}"
                    ),
                },
                args.output / "best.pt",
            )

    summary = {
        "mode": args.mode,
        "stage": args.stage,
        "focus_offset": bool(args.focus_offset),
        "stable_preset": bool(args.stable_preset),
        "stable2_preset": bool(args.stable2_preset),
        "fuse_preset": bool(args.fuse_preset),
        "g1_preset": bool(args.g1_preset),
        "diff_decode": args.diff_decode,
        "spatial_hm_norm": bool(args.spatial_hm_norm),
        "softargmax_tau": args.softargmax_tau,
        "select_metric": args.select_metric,
        "loss_weights": {
            "hm": args.w_hm,
            "ctr": args.w_ctr,
            "off": args.w_off,
            "vis": args.w_vis,
            "obj": args.w_obj,
            "temp": args.w_temp,
            "struct": args.w_struct,
            "fuse": args.w_fuse,
            "coord": args.w_coord,
        },
        "prior_dropout": args.prior_dropout,
        "train_seq_prior": n_prior,
        "best": best,
        "history": hist,
        "train_n": len(train_rows),
        "val_n": len(val_rows),
        "plan_ref": (
            "0801 S10 G1 differentiable soft-argmax"
            if args.g1_preset
            else "0801 leap plan §9.2 p_temporal uncertainty fusion"
        ),
    }
    (args.output / "TRAIN_SUMMARY.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
