#!/usr/bin/env python3
"""Merge S10 PARTIAL visibility re-labels into amodal_v1 + amodal_sequences_v1.json."""
from __future__ import annotations

import json
import shutil
from collections import Counter
from pathlib import Path

import numpy as np

FIXED = Path("data/05_test/labels/s10_partial_vis_relabel/amodal_partial_vis_fixed.json")
SEED = Path("data/05_test/labels/s10_partial_vis_relabel/seed_labels.json")
AMODAL_JSON = Path("data/05_test/labels/amodal_sequences_v1.json")
OUT_A = Path("data/03_network/bb8_s9_amodal_sequence_v1/amodal_v1")


def strip_prefix(name: str) -> str:
    # 00_button_A_partial_f001220_t0.jpg -> button_A_partial_f001220_t0.jpg
    if len(name) > 3 and name[2] == "_" and name[:2].isdigit():
        return name[3:]
    return name


def main():
    fixed = json.loads(FIXED.read_text())
    seed = json.loads(SEED.read_text()) if SEED.exists() else {}

    # backup
    for p in (OUT_A / "all.jsonl", AMODAL_JSON):
        if p.exists():
            shutil.copy2(p, p.with_suffix(p.suffix + ".bak_before_s10_vis"))

    # update amodal_sequences_v1.json by original crop name
    labels = json.loads(AMODAL_JSON.read_text()) if AMODAL_JSON.exists() else {}
    n_json = 0
    for relabel_name, rec in fixed.items():
        orig = strip_prefix(relabel_name)
        if orig not in labels:
            # try abs_path_orig basename
            ap = rec.get("abs_path_orig") or seed.get(relabel_name, {}).get("abs_path_orig")
            if ap:
                orig = Path(ap).name
        if orig not in labels:
            print("WARN missing in amodal_sequences_v1:", orig)
            continue
        labels[orig]["visibility"] = [int(x) for x in rec["visibility"]]
        labels[orig]["supervision_mask"] = [int(x) for x in rec.get("supervision_mask") or [1] * 8]
        labels[orig]["s10_vis_relabel"] = True
        n_json += 1
    AMODAL_JSON.write_text(json.dumps(labels, indent=2, ensure_ascii=False) + "\n")

    # update amodal_v1 jsonl rows
    rows = [json.loads(l) for l in (OUT_A / "all.jsonl").read_text().splitlines() if l.strip()]
    by_name = {}
    for r in rows:
        by_name[Path(r.get("abs_path") or r.get("crop_image") or r.get("crop_name") or "").name] = r

    n_rows = 0
    vis_sums = []
    for relabel_name, rec in fixed.items():
        orig = strip_prefix(relabel_name)
        ap = rec.get("abs_path_orig") or seed.get(relabel_name, {}).get("abs_path_orig")
        keys = [orig]
        if ap:
            keys.append(Path(ap).name)
        hit = None
        for k in keys:
            if k in by_name:
                hit = by_name[k]
                break
        if hit is None:
            # match by sequence+frame
            for r in rows:
                if (
                    str(r.get("sequence_id")) == str(rec.get("sequence_id"))
                    and int(r.get("frame_idx") or -1) == int(rec.get("frame_idx") or -2)
                ):
                    hit = r
                    break
        if hit is None:
            print("WARN missing amodal_v1 row:", orig)
            continue
        hit["visibility"] = [int(x) for x in rec["visibility"]]
        hit["supervision_mask"] = [int(x) for x in rec.get("supervision_mask") or [1] * 8]
        hit["s10_vis_relabel"] = True
        vis_sums.append(sum(hit["visibility"]))
        n_rows += 1

    text = "\n".join(json.dumps(x, ensure_ascii=False) for x in rows) + "\n"
    (OUT_A / "all.jsonl").write_text(text)

    # rebuild train/val if they exist as subsets of all
    for split in ("train.jsonl", "val_sequence.jsonl", "val.jsonl"):
        sp = OUT_A / split
        if not sp.exists():
            continue
        srows = [json.loads(l) for l in sp.read_text().splitlines() if l.strip()]
        # index updated by path
        upd = {Path(r.get("abs_path") or "").name: r for r in rows}
        out = []
        for r in srows:
            name = Path(r.get("abs_path") or "").name
            out.append(upd.get(name, r))
        sp.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in out) + "\n")

    # also refresh s9_3_manifest rows that point to amodal
    man = Path("data/03_network/bb8_s9_amodal_sequence_v1/s9_3_manifest")
    for fname in ("train.jsonl", "val.jsonl", "train_with_seq_prior.jsonl", "val_with_seq_prior.jsonl"):
        mp = man / fname
        if not mp.exists():
            continue
        mrows = [json.loads(l) for l in mp.read_text().splitlines() if l.strip()]
        changed = 0
        for r in mrows:
            name = Path(r.get("abs_path") or "").name
            if name in by_name and by_name[name].get("s10_vis_relabel"):
                r["visibility"] = by_name[name]["visibility"]
                r["supervision_mask"] = by_name[name]["supervision_mask"]
                r["s10_vis_relabel"] = True
                changed += 1
            # also match via corners path in amodal source
            elif r.get("sequence_id") is not None and r.get("frame_idx") is not None:
                for a in rows:
                    if (
                        a.get("s10_vis_relabel")
                        and str(a.get("sequence_id")) == str(r.get("sequence_id"))
                        and int(a.get("frame_idx") or -1) == int(r.get("frame_idx") or -2)
                    ):
                        r["visibility"] = a["visibility"]
                        r["supervision_mask"] = a["supervision_mask"]
                        r["s10_vis_relabel"] = True
                        changed += 1
                        break
        mp.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in mrows) + "\n")
        print(fname, "vis_updated", changed)

    summary = {
        "n_fixed_file": len(fixed),
        "updated_amodal_sequences_json": n_json,
        "updated_amodal_v1_rows": n_rows,
        "vis_sum_mean": float(np.mean(vis_sums)) if vis_sums else None,
        "vis_sum_hist": dict(Counter(vis_sums)),
        "note": "PARTIAL visibility no longer all-ones; supervision mostly kept as labeled.",
    }
    (OUT_A / "S10_VIS_MERGE_SUMMARY.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
