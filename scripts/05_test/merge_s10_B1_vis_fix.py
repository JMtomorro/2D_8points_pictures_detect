#!/usr/bin/env python3
"""Merge visibility-only re-labels back into B1 amodal labels (corners unchanged)."""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--labels",
        type=Path,
        default=Path("data/05_test/labels/s10_true_sequence/amodal_s10_B1_labels.json"),
    )
    ap.add_argument(
        "--vis-fix",
        type=Path,
        default=Path("data/05_test/labels/s10_true_sequence/amodal_s10_B1_vis_fix.json"),
    )
    args = ap.parse_args()

    labels = json.loads(args.labels.read_text())
    fix = json.loads(args.vis_fix.read_text())
    bak = args.labels.with_suffix(args.labels.suffix + ".bak_merge_vis")
    shutil.copy2(args.labels, bak)

    n = 0
    vis_sums = []
    for name, rec in fix.items():
        if name not in labels:
            print("WARN missing in B1:", name)
            continue
        labels[name]["visibility"] = [int(x) for x in rec["visibility"]]
        labels[name]["supervision_mask"] = [
            int(x) for x in (rec.get("supervision_mask") or labels[name].get("supervision_mask") or [1] * 8)
        ]
        labels[name]["s10_vis_fix"] = True
        n += 1
        vis_sums.append(sum(labels[name]["visibility"]))

    args.labels.write_text(json.dumps(labels, indent=2, ensure_ascii=False) + "\n")
    print(
        json.dumps(
            {
                "merged": n,
                "vis_fix_file": str(args.vis_fix),
                "labels": str(args.labels),
                "backup": str(bak),
                "vis_sum_mean": sum(vis_sums) / max(len(vis_sums), 1),
                "still_all_ones_in_fix": sum(1 for s in vis_sums if s >= 7.99),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
