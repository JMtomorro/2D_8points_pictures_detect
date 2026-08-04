#!/usr/bin/env python3
"""Build a fair mesh A/B manifest by replacing only the synthetic B8 rows.

The real labelled rows and their splits are copied unchanged from a frozen B8
manifest.  Synthetic rows are paired by ``sample_id`` when possible; missing
new-mesh samples are deterministically backfilled from the same source split.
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
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--new-synth", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seed", type=int, default=20260731)
    p.add_argument("--force", action="store_true")
    return p.parse_args()


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> int:
    args = parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        if not args.force:
            raise FileExistsError(f"{args.output} already exists; use --force")
        shutil.rmtree(args.output)
    args.output.mkdir(parents=True, exist_ok=True)

    base = load_jsonl(args.base)
    new = load_jsonl(args.new_synth)
    old_synth = [r for r in base if r.get("domain") == "synth_current_v5"]
    nonsynth = [r for r in base if r.get("domain") != "synth_current_v5"]
    if not old_synth:
        raise RuntimeError("base manifest has no synth_current_v5 rows")
    new_by_id = {r["sample_id"]: r for r in new}
    used: set[str] = set()
    selected: list[dict] = []
    missing: list[dict] = []

    # Preserve each old synthetic row's train/synth_val assignment exactly.
    for old in old_synth:
        candidate = new_by_id.get(old["sample_id"])
        if candidate is None:
            missing.append(old)
            continue
        row = dict(candidate)
        row["split"] = old["split"]
        row["domain"] = "synth_action4_valid_mesh_ab"
        row.setdefault("corner_valid", [1] * 8)
        selected.append(row)
        used.add(row["sample_id"])

    rng = random.Random(args.seed)
    backfill: list[dict] = []
    for split in ("train", "synth_val"):
        need = sum(1 for r in missing if r.get("split") == split)
        source_split = "train" if split == "train" else "val"
        pool = [
            dict(r)
            for r in new
            if r.get("split") == source_split and r["sample_id"] not in used
        ]
        rng.shuffle(pool)
        if len(pool) < need:
            raise RuntimeError(f"not enough {source_split} new synth rows: need {need}, have {len(pool)}")
        for row in pool[:need]:
            row["split"] = split
            row["domain"] = "synth_action4_valid_mesh_ab"
            row.setdefault("corner_valid", [1] * 8)
            selected.append(row)
            backfill.append(row)
            used.add(row["sample_id"])

    selected.sort(key=lambda r: (r["split"], r["sample_id"]))
    rows = nonsynth + selected
    real = [r for r in rows if str(r.get("domain", "")).startswith("real")]
    write_jsonl(args.output / "manifest.jsonl", rows)
    write_jsonl(args.output / "real_only_manifest.jsonl", real)
    audit = {
        "purpose": "Strict mesh A/B: frozen B8.12 real rows and synthetic count/split; new mesh only",
        "base_manifest": str(args.base),
        "new_synth_manifest": str(args.new_synth),
        "selection_seed": args.seed,
        "counts_split": dict(Counter(r["split"] for r in rows)),
        "counts_domain": dict(Counter(r.get("domain") for r in rows)),
        "old_synth_rows": len(old_synth),
        "paired_by_identical_sample_id": len(old_synth) - len(missing),
        "unmatched_old_synth": len(missing),
        "deterministic_backfill": len(backfill),
        "unmatched_old_sample_ids": [r["sample_id"] for r in missing],
        "backfill_new_sample_ids": [r["sample_id"] for r in backfill],
        "policy": "Real rows/checkpoint selection split are byte-for-byte retained. Each matched synthetic sample keeps its old split; only missing new-mesh samples are backfilled within the same split.",
    }
    (args.output / "audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(audit, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
