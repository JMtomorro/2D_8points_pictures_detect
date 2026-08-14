#!/usr/bin/env python3
"""Linearly interpolate a tuned YOLO checkpoint into a production base checkpoint."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", required=True)
    parser.add_argument("--tuned", required=True)
    parser.add_argument("--alpha", type=float, required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if not 0.0 <= args.alpha <= 1.0:
        raise ValueError("alpha must be in [0, 1]")
    base = torch.load(args.base, map_location="cpu", weights_only=False)
    tuned = torch.load(args.tuned, map_location="cpu", weights_only=False)
    base_model = base["model"].float()
    tuned_model = tuned["model"].float()
    base_state, tuned_state = base_model.state_dict(), tuned_model.state_dict()
    if base_state.keys() != tuned_state.keys():
        raise RuntimeError("Checkpoint model structures differ")
    with torch.no_grad():
        for key, value in base_state.items():
            other = tuned_state[key]
            if value.is_floating_point():
                value.mul_(1.0 - args.alpha).add_(other, alpha=args.alpha)
            elif not torch.equal(value, other):
                raise RuntimeError(f"Non-floating tensor differs: {key}")
    base_model.load_state_dict(base_state)
    base["model"] = base_model.half()
    base["ema"] = None
    base["optimizer"] = None
    base["epoch"] = -1
    base["updates"] = None
    base["best_fitness"] = None
    base["interpolation"] = {
        "base": str(Path(args.base).resolve()),
        "tuned": str(Path(args.tuned).resolve()),
        "alpha": args.alpha,
        "selection_policy": "alpha selected on synthetic garment negatives only; real video used only as pass/fail gate",
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(base, output)
    print({"output": str(output), "alpha": args.alpha, "parameters": len(base_state)})


if __name__ == "__main__":
    main()
