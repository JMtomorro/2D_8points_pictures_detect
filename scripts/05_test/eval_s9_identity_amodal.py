#!/usr/bin/env python3
"""Inventory / quality report for S9 amodal labels (same-id metrics when preds available)."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--labels",
        type=Path,
        default=Path("data/03_network/bb8_s9_amodal_sequence_v1/amodal_batch1/all.jsonl"),
    )
    p.add_argument("--output", type=Path, required=True)
    return p.parse_args()


def main():
    args = parse_args()
    labels = [json.loads(l) for l in args.labels.read_text().splitlines() if l.strip()]
    inv = {
        "n": len(labels),
        "by_state": dict(Counter(r.get("object_state") for r in labels)),
        "by_seq": dict(Counter(r.get("sequence_id") for r in labels)),
        "mean_vis": float(np.mean([sum(r.get("visibility") or []) for r in labels])) if labels else 0.0,
        "mean_sup": float(
            np.mean([sum(r.get("supervision_mask") or []) for r in labels])
        )
        if labels
        else 0.0,
        "note": "Batch1 inventory. Same-id PCK vs model preds added when overlay dumps crop corners.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"inventory": inv}, indent=2) + "\n")
    print(json.dumps(inv, indent=2))


if __name__ == "__main__":
    main()
