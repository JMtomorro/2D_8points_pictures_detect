#!/usr/bin/env python3
"""S10 no-new-label G2-lite: per-corner K + scheduled sampling on G1_vis.

Supervises K by who is closer to GT (z vs m). No EMA. No new human labels.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "03_network"))

from s9_temporal_model import (  # noqa: E402
    TemporalCornerNet,
    decode_heatmap_peaks,
    decode_heatmap_softargmax,
)
from train_corner_temporal_center_offset import (  # noqa: E402
    OBJ2ID,
    S9Dataset,
    collate,
    load_jsonl,
    soft_structure_loss,
)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--train", type=Path, required=True)
    p.add_argument("--val", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--resume", type=Path, required=True, help="G1_vis / G1 ckpt")
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--seed", type=int, default=20260801)
    p.add_argument("--ss-start", type=float, default=0.15, help="scheduled sampling student prior prob at ep1")
    p.add_argument("--ss-end", type=float, default=0.55)
    p.add_argument("--w-gate", type=float, default=1.0)
    p.add_argument("--w-fuse-coord", type=float, default=2.0)
    p.add_argument("--w-hm", type=float, default=0.5)
    p.add_argument("--w-vis", type=float, default=0.5)
    p.add_argument("--w-struct", type=float, default=0.1)
    p.add_argument("--tau-gate", type=float, default=8.0, help="soft K* temperature in px")
    p.add_argument("--freeze-backbone", action="store_true", default=True)
    p.add_argument("--unfreeze-backbone", action="store_true")
    return p.parse_args()


def heatmap_peaks_strength(logits: torch.Tensor) -> torch.Tensor:
    return torch.sigmoid(logits).amax(dim=(-1, -2))  # B,8


@torch.no_grad()
def eval_identity(model, loader, device, use_gate=True):
    model.eval()
    errs_z, errs_q = [], []
    p10_z = p10_q = n = 0
    for batch in loader:
        rgb = batch["rgb"].to(device)
        prior = batch["prior"].to(device)
        mask = batch["mask"]
        gt = batch["corners"]
        prior_xy = batch["prior_xy"]
        prior_ok = batch["prior_ok"]
        out = model(rgb, prior)
        z = decode_heatmap_peaks(out["heatmap"])
        peak = heatmap_peaks_strength(out["heatmap"])
        m = prior_xy.to(device)
        dist = torch.linalg.norm(z - m, dim=-1) / 256.0
        if use_gate and hasattr(model, "gate_logits"):
            k = torch.sigmoid(model.gate_logits(out["g"], peak, dist))
            ok = prior_ok.to(device).view(-1, 1)
            k = torch.where(ok > 0.5, k, torch.ones_like(k))
            q = k.unsqueeze(-1) * z + (1.0 - k).unsqueeze(-1) * m
        else:
            q = z
        z = z.cpu()
        q = q.cpu()
        for b in range(rgb.size(0)):
            for i in range(8):
                if float(mask[b, i]) < 0.5:
                    continue
                d0 = float(torch.linalg.norm(z[b, i] - gt[b, i]))
                d1 = float(torch.linalg.norm(q[b, i] - gt[b, i]))
                errs_z.append(d0)
                errs_q.append(d1)
                p10_z += int(d0 <= 10)
                p10_q += int(d1 <= 10)
                n += 1
    if n == 0:
        return {}
    return {
        "n": n,
        "z_mean": float(np.mean(errs_z)),
        "z_pck10": p10_z / n,
        "q_mean": float(np.mean(errs_q)),
        "q_pck10": p10_q / n,
    }


def main():
    args = parse_args()
    if args.unfreeze_backbone:
        args.freeze_backbone = False
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    args.output.mkdir(parents=True, exist_ok=True)

    train_rows = [r for r in load_jsonl(args.train) if Path(r["abs_path"]).exists()]
    val_rows = [r for r in load_jsonl(args.val) if Path(r["abs_path"]).exists()]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = TemporalCornerNet(64).to(device)
    ck = torch.load(args.resume, map_location="cpu", weights_only=False)
    state = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
    missing, unexpected = model.load_state_dict(state, strict=False)
    print("resumed", args.resume, "missing_gate", [m for m in missing if "gate" in m])

    # freeze most weights; train gate + light head fine-tune
    for n, p in model.named_parameters():
        if args.freeze_backbone and n.startswith("backbone."):
            p.requires_grad_(False)
        elif n.startswith("gate_mlp."):
            p.requires_grad_(True)
        else:
            # mild finetune heads
            p.requires_grad_(True)

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-4)

    weights = [float(r.get("weight") or 1.0) for r in train_rows]
    sampler = WeightedRandomSampler(weights, num_samples=len(train_rows), replacement=True)
    tr = DataLoader(
        S9Dataset(train_rows, "e3", 64, train=True, prior_dropout=0.25, occ_prob=0.4),
        batch_size=args.batch_size,
        sampler=sampler,
        collate_fn=collate,
        num_workers=2,
    )
    va = DataLoader(
        S9Dataset(val_rows, "e3", 64, train=False, prior_dropout=0.0, occ_prob=0.0),
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate,
        num_workers=2,
    )

    best = None
    hist = []
    for ep in range(1, args.epochs + 1):
        t = (ep - 1) / max(args.epochs - 1, 1)
        ss_prob = args.ss_start + (args.ss_end - args.ss_start) * t
        model.train()
        loss_sum = 0.0
        n_seen = 0
        for batch in tr:
            rgb = batch["rgb"].to(device)
            prior = batch["prior"].to(device)
            hm_t = batch["hm"].to(device)
            mask = batch["mask"].to(device)
            vis_t = batch["vis"].to(device)
            gt = batch["corners"].to(device)
            prior_xy = batch["prior_xy"].to(device)
            prior_ok = batch["prior_ok"].to(device)
            w = batch["weight"].to(device)

            # --- pass A: current prior (may be GT-seq) ---
            out_a = model(rgb, prior)
            z_a = decode_heatmap_softargmax(out_a["heatmap"], temperature=1.0)

            # scheduled sampling: rebuild prior from student z for a subset
            use_ss = (torch.rand(rgb.size(0), device=device) < ss_prob) & (prior_ok > 0.5)
            if bool(use_ss.any()):
                prior_ss = prior.clone()
                # write gaussian prior from detached z into channels 0..7; amp from vis pred
                with torch.no_grad():
                    z_det = z_a.detach()
                    # simple: for SS samples, shift prior_xy toward z and re-render is heavy;
                    # instead replace prior_xy used for gate, and zero prior16 → weak conditioning
                    # Better: inject z into prior heatmaps via soft splat
                    for bi in range(rgb.size(0)):
                        if not bool(use_ss[bi]):
                            continue
                        prior_ss[bi].zero_()
                        for i in range(8):
                            x = float(z_det[bi, i, 0].clamp(0, 255)) * (64 / 256.0)
                            y = float(z_det[bi, i, 1].clamp(0, 255)) * (64 / 256.0)
                            xi, yi = int(round(x)), int(round(y))
                            if 0 <= xi < 64 and 0 <= yi < 64:
                                prior_ss[bi, i, yi, xi] = 1.0
                                prior_ss[bi, 8 + i] = 0.7
                out = model(rgb, prior_ss)
                # motion prior m: mix GT prior_xy with student z for SS samples
                m = prior_xy.clone()
                m = torch.where(use_ss.view(-1, 1, 1), z_a.detach(), m)
                # add wrong-prior noise on some SS
                wrong = use_ss & (torch.rand(rgb.size(0), device=device) < 0.25)
                if bool(wrong.any()):
                    noise = torch.randn_like(m) * 12.0
                    m = torch.where(wrong.view(-1, 1, 1), m + noise, m)
            else:
                out = out_a
                m = prior_xy

            z = decode_heatmap_softargmax(out["heatmap"], temperature=1.0)
            peak = heatmap_peaks_strength(out["heatmap"])
            dist = torch.linalg.norm(z.detach() - m, dim=-1) / 256.0
            logits_k = model.gate_logits(out["g"], peak.detach(), dist)
            k = torch.sigmoid(logits_k).clamp(0.05, 0.95)
            ok = prior_ok.view(-1, 1)
            k = torch.where(ok > 0.5, k, torch.ones_like(k))

            # soft target: prefer whoever closer to GT; hard snap when z clearly better
            with torch.no_grad():
                dz = torch.linalg.norm(z.detach() - gt, dim=-1)
                dm = torch.linalg.norm(m - gt, dim=-1)
                k_star = torch.sigmoid((dm - dz) / max(args.tau_gate, 1e-3))
                k_star = torch.where(dz + 3.0 < dm, torch.ones_like(k_star), k_star)
                k_star = torch.where(dm + 3.0 < dz, torch.zeros_like(k_star), k_star)
                # unreliable prior (far from GT): force trust z
                k_star = torch.where(dm > 40.0, torch.ones_like(k_star), k_star)
                k_star = torch.where(ok > 0.5, k_star, torch.ones_like(k_star))

            loss_gate = F.binary_cross_entropy(k, k_star, reduction="none")
            loss_gate = (loss_gate * mask).sum() / mask.sum().clamp_min(1.0)

            q = k.unsqueeze(-1) * z + (1.0 - k).unsqueeze(-1) * m
            # only fuse-coord when prior is not garbage
            prior_trust = ((dm < 40.0) & (ok > 0.5)).float()
            err = ((q - gt) / 256.0) ** 2
            w_f = mask * (0.25 + 0.75 * prior_trust)
            loss_fuse = (err.sum(-1) * w_f).sum() / w_f.sum().clamp_min(1.0)
            # always pull z to gt
            err_z = ((z - gt) / 256.0) ** 2
            loss_z = (err_z.sum(-1) * mask).sum() / mask.sum().clamp_min(1.0)

            m4 = mask[:, :, None, None]
            loss_hm = (F.binary_cross_entropy_with_logits(out["heatmap"], hm_t, reduction="none") * m4).sum()
            loss_hm = loss_hm / (m4.sum() * 64 * 64).clamp_min(1.0)
            loss_vis = F.binary_cross_entropy_with_logits(out["visibility"], vis_t)
            loss_struct = soft_structure_loss(z, gt, mask)

            loss = (
                args.w_gate * loss_gate
                + args.w_fuse_coord * loss_fuse
                + 1.5 * loss_z
                + args.w_hm * loss_hm
                + args.w_vis * loss_vis
                + args.w_struct * loss_struct
            )
            loss = loss * w.mean()

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 5.0)
            opt.step()
            loss_sum += float(loss.item()) * rgb.size(0)
            n_seen += rgb.size(0)

        metrics = eval_identity(model, va, device, use_gate=True)
        row = {"epoch": ep, "train_loss": loss_sum / max(n_seen, 1), "ss_prob": ss_prob, **metrics}
        hist.append(row)
        print(json.dumps(row))
        # prefer identity z; only reward q when it beats z (true prior helps, not hurts)
        z_mean = float(metrics.get("z_mean") or 1e9)
        q_mean = float(metrics.get("q_mean") or 1e9)
        z_pck = float(metrics.get("z_pck10") or 0.0)
        q_pck = float(metrics.get("q_pck10") or 0.0)
        score = (
            -z_mean
            + 4.0 * max(0.0, z_pck - 0.50)
            + 1.5 * max(0.0, z_mean - q_mean)
            + 2.0 * max(0.0, q_pck - z_pck)
        )
        if best is None or score >= best["score"]:
            best = {"score": score, "epoch": ep, "metrics": row}
            torch.save(
                {
                    "model": model.state_dict(),
                    "epoch": ep,
                    "metrics": row,
                    "note": "S10 G2-lite gate+SS from G1_vis; no new labels; no EMA",
                    "init": str(args.resume),
                },
                args.output / "best.pt",
            )

    summary = {
        "best": best,
        "history": hist,
        "plan_ref": "S10 G2-lite scheduled sampling + K closer-to-GT (zero new labels)",
        "ss_start": args.ss_start,
        "ss_end": args.ss_end,
    }
    (args.output / "TRAIN_SUMMARY.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary["best"], indent=2))


if __name__ == "__main__":
    main()
