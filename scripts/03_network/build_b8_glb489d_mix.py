#!/usr/bin/env python3
"""Build B8.1 mix: keep real hard/adapt/val/final, replace synth with GLB489d corners.

Hypothesis (Round B8.1): better appearance synth helps target-domain 2D corners
without losing the visible-only hard supervision already collected.
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
from collections import Counter
from pathlib import Path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--base-real-mix",
        type=Path,
        default=Path("data/03_network/bb8_v3_b8_hard_mix_pad120"),
        help="Existing mix that already contains real_* rows",
    )
    p.add_argument(
        "--synth-manifest",
        type=Path,
        required=True,
        help="GLB489d corner manifest.jsonl from prepare_corner_dataset.py",
    )
    p.add_argument(
        "--output",
        type=Path,
        default=Path("data/03_network/bb8_v3_b8_glb489d_mix_pad120"),
    )
    p.add_argument("--synth-train", type=int, default=480)
    p.add_argument("--synth-val", type=int, default=80)
    p.add_argument("--seed", type=int, default=20260731)
    p.add_argument("--force", action="store_true")
    return p.parse_args()


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> int:
    args = parse_args()
    if args.output.exists() and any(args.output.iterdir()) and not args.force:
        raise FileExistsError(f"{args.output} exists; pass --force")
    if args.output.exists():
        shutil.rmtree(args.output)
    args.output.mkdir(parents=True)

    base = load_jsonl(args.base_real_mix / "manifest.jsonl")
    real = [r for r in base if str(r.get("domain", "")).startswith("real")]
    synth = load_jsonl(args.synth_manifest)
    rng = random.Random(args.seed)
    train_pool = [dict(r) for r in synth if r.get("split") == "train"]
    val_pool = [dict(r) for r in synth if r.get("split") == "val"]
    if not val_pool:
        # some manifests only use train; carve val from train groups if needed
        rng.shuffle(train_pool)
        cut = max(1, int(0.15 * len(train_pool)))
        val_pool = train_pool[:cut]
        train_pool = train_pool[cut:]
    rng.shuffle(train_pool)
    rng.shuffle(val_pool)
    train_pool = train_pool[: min(args.synth_train, len(train_pool))]
    val_pool = val_pool[: min(args.synth_val, len(val_pool))]
    for r in train_pool:
        r["split"] = "train"
        r["domain"] = "synth_glb489d"
        r.setdefault("corner_valid", [1] * 8)
    for r in val_pool:
        r["split"] = "synth_val"
        r["domain"] = "synth_glb489d"
        r.setdefault("corner_valid", [1] * 8)

    rows = real + train_pool + val_pool
    write_jsonl(args.output / "manifest.jsonl", rows)
    write_jsonl(args.output / "real_only_manifest.jsonl", real)
    audit = {
        "round": "B8.1",
        "hypothesis": "GLB489d appearance synth + keep real hard visible labels",
        "base_real_mix": str(args.base_real_mix),
        "synth_manifest": str(args.synth_manifest),
        "counts_split": dict(Counter(r["split"] for r in rows)),
        "counts_domain": dict(Counter(r.get("domain") for r in rows)),
        "n_real": len(real),
        "n_synth_train": len(train_pool),
        "n_synth_val": len(val_pool),
    }
    (args.output / "audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(audit, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
