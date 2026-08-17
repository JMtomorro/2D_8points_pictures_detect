#!/usr/bin/env python3
"""Build nested V51 training-scale manifests with one frozen validation set."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def build_subsets(rows: list[dict], train_clip_counts: list[int]) -> dict[int, list[dict]]:
    train_ids = sorted({int(row["clip_index"]) for row in rows if row["split"] == "train"})
    val_ids = {int(row["clip_index"]) for row in rows if row["split"] == "val"}
    if set(train_ids) & val_ids:
        raise ValueError("train/validation clip overlap")
    subsets = {}
    for count in train_clip_counts:
        if count <= 0 or count > len(train_ids):
            raise ValueError(f"invalid train clip count {count}; available={len(train_ids)}")
        selected = set(train_ids[:count])
        subsets[count] = [
            row for row in rows
            if row["split"] == "val" or int(row["clip_index"]) in selected
        ]
    return subsets


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train-clips", type=int, nargs="+", default=[40, 250, 900])
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.manifest.read_text(encoding="utf-8").splitlines()]
    if any(row.get("compliance") != "SYNTH_ONLY" for row in rows):
        raise ValueError("non-synthetic input refused")
    args.output.mkdir(parents=True, exist_ok=True)
    summary = {"source": str(args.manifest), "compliance": "SYNTH_ONLY", "subsets": {}}
    for count, subset in build_subsets(rows, args.train_clips).items():
        path = args.output / f"manifest_train{count:04d}.jsonl"
        with path.open("w", encoding="utf-8") as handle:
            for row in subset:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        summary["subsets"][str(count)] = {
            "manifest": str(path),
            "train_samples": sum(row["split"] == "train" for row in subset),
            "val_samples": sum(row["split"] == "val" for row in subset),
            "train_sequences": len({
                row["sequence_id"] for row in subset if row["split"] == "train"
            }),
            "val_sequences": len({
                row["sequence_id"] for row in subset if row["split"] == "val"
            }),
        }
    (args.output / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
