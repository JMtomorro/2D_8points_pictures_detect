#!/usr/bin/env python3
"""Build unified S9.3 train/val manifests from amodal_v1 + real corner labels."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np


OUT = Path("data/03_network/bb8_s9_amodal_sequence_v1/s9_3_manifest")
AMODAL = Path("data/03_network/bb8_s9_amodal_sequence_v1/amodal_v1/all.jsonl")
REALS = [
    Path("data/05_test/labels/real_corner_labels.json"),
    Path("data/05_test/labels/real_corner_spaced_labels.json"),
]
CROP_DIRS = [
    Path("data/05_test/labels/real_corner_indep_spaced_crops"),
    Path("data/05_test/real_corner_indep_spaced_crops"),
    Path("data/05_test/labels/real_corner_hard_todo_crops_pad120"),
    Path("data/05_test/real_corner_hard_todo_crops_pad120"),
]


def resolve_real_crop(key: str, rec: dict) -> Path | None:
    for k in ("crop_image", "path", "abs_path"):
        v = rec.get(k)
        if not v:
            continue
        p = Path(v)
        if p.exists():
            return p
        if p.name:
            for d in CROP_DIRS:
                c = d / p.name
                if c.exists():
                    return c
    for d in CROP_DIRS:
        c = d / key
        if c.exists():
            return c
    return None


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []

    # amodal
    if AMODAL.exists():
        for line in AMODAL.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            rows.append(
                {
                    "abs_path": r["abs_path"],
                    "corners_2d": r["corners_2d_amodal"],
                    "visibility": r.get("visibility") or [1] * 8,
                    "supervision_mask": r.get("supervision_mask") or [1] * 8,
                    "object_state": r.get("object_state") or "PRESENT_PARTIAL",
                    "sequence_id": r.get("sequence_id"),
                    "frame_idx": r.get("frame_idx"),
                    "source": "amodal_v1",
                    "weight": 1.0,
                }
            )

    # real clear-ish
    for lp in REALS:
        if not lp.exists():
            continue
        data = json.loads(lp.read_text())
        items = data.items() if isinstance(data, dict) else enumerate(data)
        for key, rec in items:
            if not isinstance(rec, dict):
                continue
            src = resolve_real_crop(str(key), rec)
            if src is None:
                continue
            corners = rec.get("corners_2d_crop")
            vis = rec.get("visib") or [1] * 8
            if corners is None or len(corners) != 8:
                continue
            # skip nan-heavy
            arr = np.asarray(corners, dtype=np.float64)
            valid = np.isfinite(arr).all(axis=1)
            if int(valid.sum()) < 4:
                continue
            sup = valid.astype(int).tolist()
            nvis = int(np.asarray(vis, dtype=np.float64).sum()) if vis is not None else int(valid.sum())
            state = "PRESENT_CLEAR" if nvis >= 6 else "PRESENT_PARTIAL"
            rows.append(
                {
                    "abs_path": str(src.resolve()),
                    "corners_2d": [[float(x), float(y)] for x, y in arr],
                    "visibility": [int(v >= 0.5) for v in np.asarray(vis, dtype=np.float64)],
                    "supervision_mask": [0 if not valid[i] else 1 for i in range(8)],
                    "object_state": state,
                    "sequence_id": f"real_{lp.stem}",
                    "frame_idx": None,
                    "source": "real_corner",
                    "weight": 12.0 if state == "PRESENT_CLEAR" else 3.0,
                }
            )

    # split: hold out end_reacquire + button dense high frames + some real
    train, val = [], []
    for r in rows:
        seq = r.get("sequence_id") or ""
        fi = r.get("frame_idx")
        if seq == "end_reacquire":
            val.append(r)
        elif seq and seq.endswith("_dense") and isinstance(fi, int) and fi >= 1300:
            val.append(r)
        elif seq == "clear_control" and isinstance(fi, int) and fi >= 480:
            val.append(r)
        else:
            train.append(r)

    def dump(name, data):
        (OUT / name).write_text(
            "\n".join(json.dumps(x, ensure_ascii=False) for x in data) + ("\n" if data else "")
        )

    dump("train.jsonl", train)
    dump("val.jsonl", val)
    dump("all.jsonl", rows)
    summary = {
        "n_all": len(rows),
        "n_train": len(train),
        "n_val": len(val),
        "by_source": dict(Counter(r["source"] for r in rows)),
        "by_state": dict(Counter(r["object_state"] for r in rows)),
        "note": "S9.3 unified manifest; E1 ABSENT top-up not blocking",
    }
    (OUT / "SUMMARY.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
