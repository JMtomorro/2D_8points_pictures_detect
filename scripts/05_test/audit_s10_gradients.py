#!/usr/bin/env python3
"""S10 Phase-0: prove hard-argmax breaks coord grads; soft-argmax restores them.

Writes: data/05_test/stages/STAGE-S10_diff_causal_graph/audit_gradient.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "03_network"))

from s9_temporal_model import (  # noqa: E402
    TemporalCornerNet,
    decode_heatmap_peaks,
    decode_heatmap_softargmax,
)


def _grad_norm(params) -> float:
    tot = 0.0
    for p in params:
        if p.grad is None:
            continue
        tot += float(p.grad.detach().float().norm().item() ** 2)
    return tot**0.5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--ckpt",
        type=Path,
        default=Path("data/04_train/corner_s9_e3_fuse/best.pt"),
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=Path("data/05_test/stages/STAGE-S10_diff_causal_graph/audit_gradient.json"),
    )
    ap.add_argument("--temperature", type=float, default=1.0)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TemporalCornerNet(64).to(device)
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    state = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
    model.load_state_dict(state, strict=False)
    model.train()

    b = 2
    rgb = torch.randn(b, 3, 256, 256, device=device)
    prior = torch.zeros(b, 16, 64, 64, device=device)
    gt = torch.rand(b, 8, 2, device=device) * 200 + 28
    mask = torch.ones(b, 8, device=device)
    prev = gt + torch.randn_like(gt) * 3
    has_prev = torch.ones(b, device=device)
    hm_tgt = torch.zeros(b, 8, 64, 64, device=device)

    out = model(rgb, prior)
    hm_logits = out["heatmap"]
    vis = out["visibility"]

    # --- hard vs soft decode graph flags ---
    hard = decode_heatmap_peaks(hm_logits)
    soft = decode_heatmap_softargmax(hm_logits, temperature=args.temperature)

    report = {
        "ckpt": str(args.ckpt),
        "temperature": args.temperature,
        "hard_argmax": {
            "requires_grad": bool(hard.requires_grad),
            "grad_fn": str(hard.grad_fn),
        },
        "soft_argmax": {
            "requires_grad": bool(soft.requires_grad),
            "grad_fn": str(soft.grad_fn),
        },
        "losses": {},
    }

    head_params = [p for n, p in model.named_parameters() if "head_corner" in n and p.requires_grad]
    enc_params = [p for n, p in model.named_parameters() if ("fuse" in n or "prior_enc" in n) and p.requires_grad]

    def run_one(name: str, loss_fn):
        model.zero_grad(set_to_none=True)
        out_i = model(rgb, prior)
        loss = loss_fn(out_i)
        ok = bool(torch.isfinite(loss).item())
        can_backward = ok and bool(loss.requires_grad) and float(loss.detach()) != 0.0
        if can_backward:
            loss.backward()
        gn_head = _grad_norm(head_params) if can_backward else 0.0
        gn_enc = _grad_norm(enc_params) if can_backward else 0.0
        report["losses"][name] = {
            "value": float(loss.detach().cpu()),
            "finite": ok,
            "requires_grad": bool(loss.requires_grad),
            "backward_ran": can_backward,
            "grad_norm_head_corner": gn_head,
            "grad_norm_fuse_prior": gn_enc,
            "head_has_grad": gn_head > 1e-12,
        }

    # heatmap BCE (spatial-normalized, as G1 will use)
    def loss_hm(o):
        m4 = mask[:, :, None, None]
        raw = F.binary_cross_entropy_with_logits(o["heatmap"], hm_tgt, reduction="none")
        return (raw * m4).sum() / (m4.sum() * 64 * 64).clamp_min(1.0)

    def loss_coord_hard(o):
        pred = decode_heatmap_peaks(o["heatmap"])
        err = ((pred - gt) ** 2).sum(-1)
        return (err * mask).sum() / mask.sum().clamp_min(1.0)

    def loss_coord_soft(o):
        pred = decode_heatmap_softargmax(o["heatmap"], temperature=args.temperature)
        err = ((pred - gt) ** 2).sum(-1)
        return (err * mask).sum() / mask.sum().clamp_min(1.0)

    def loss_temp_hard(o):
        pred = decode_heatmap_peaks(o["heatmap"])
        err = torch.linalg.norm(pred - prev, dim=-1)
        return (err * mask).sum() / mask.sum().clamp_min(1.0)

    def loss_temp_soft(o):
        pred = decode_heatmap_softargmax(o["heatmap"], temperature=args.temperature)
        err = torch.linalg.norm(pred - prev, dim=-1)
        return (err * mask).sum() / mask.sum().clamp_min(1.0)

    def loss_fuse_hard(o):
        pred = decode_heatmap_peaks(o["heatmap"])
        alpha = torch.sigmoid(o["visibility"]).clamp(0.05, 0.95)
        fused = alpha.unsqueeze(-1) * pred + (1 - alpha).unsqueeze(-1) * prev
        err = ((fused - gt) ** 2).sum(-1)
        return (err * mask).sum() / mask.sum().clamp_min(1.0)

    def loss_fuse_soft(o):
        pred = decode_heatmap_softargmax(o["heatmap"], temperature=args.temperature)
        alpha = torch.sigmoid(o["visibility"]).clamp(0.05, 0.95)
        fused = alpha.unsqueeze(-1) * pred + (1 - alpha).unsqueeze(-1) * prev
        err = ((fused - gt) ** 2).sum(-1)
        return (err * mask).sum() / mask.sum().clamp_min(1.0)

    run_one("L_heatmap_spatial_norm", loss_hm)
    run_one("L_coord_hard_argmax", loss_coord_hard)
    run_one("L_coord_soft_argmax", loss_coord_soft)
    run_one("L_temporal_hard_argmax", loss_temp_hard)
    run_one("L_temporal_soft_argmax", loss_temp_soft)
    run_one("L_fuse_hard_argmax", loss_fuse_hard)
    run_one("L_fuse_soft_argmax", loss_fuse_soft)

    # heatmap loss scale bug demo (old formula)
    model.zero_grad(set_to_none=True)
    out2 = model(rgb, prior)
    m4 = mask[:, :, None, None]
    raw = F.binary_cross_entropy_with_logits(out2["heatmap"], hm_tgt, reduction="none")
    old = (raw * m4).sum() / m4.sum().clamp_min(1.0)
    new = (raw * m4).sum() / (m4.sum() * 64 * 64).clamp_min(1.0)
    report["hm_loss_scale"] = {
        "old_div_by_mask_only": float(old.detach()),
        "new_div_by_mask_times_HW": float(new.detach()),
        "ratio_old_over_new": float((old / new.clamp_min(1e-12)).detach()),
        "note": "old formula inflates hm by ~H*W (~4096); buries temp/struct/fuse",
    }

    soft_ok = all(
        report["losses"][k]["head_has_grad"]
        for k in ("L_coord_soft_argmax", "L_temporal_soft_argmax", "L_fuse_soft_argmax")
    )
    hard_dead = not any(
        report["losses"][k]["head_has_grad"]
        for k in ("L_coord_hard_argmax", "L_temporal_hard_argmax")
    )
    report["verdict"] = {
        "hard_argmax_breaks_coord_path": hard_dead and not report["hard_argmax"]["requires_grad"],
        "soft_argmax_restores_coord_grads": soft_ok,
        "g1_ready": soft_ok,
        "phase0_gate": soft_ok,
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(report["verdict"], indent=2))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
