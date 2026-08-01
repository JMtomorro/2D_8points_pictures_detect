#!/usr/bin/env python3
"""B9-S1: migrate BB8 mix to visibility / supervision_mask / amodal contract.

Does NOT retrain. Writes a new manifest that:
- keeps amodal coords when available (synth / legacy full-8);
- marks unlabeled real corners as ignore (supervision_mask=0), NOT empty-heatmap;
- attaches schema_id + domain policy flags.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def schema_hash(schema_path: Path) -> str:
    return hashlib.sha256(schema_path.read_bytes()).hexdigest()[:16]


def is_finite_xy(xy) -> bool:
    if xy is None or len(xy) != 2:
        return False
    return math.isfinite(float(xy[0])) and math.isfinite(float(xy[1]))


def migrate_row(row: dict, schema_id: str) -> dict:
    domain = str(row.get("domain", "unknown"))
    corners = row.get("corners_2d_crop")
    if corners is None:
        corners = [[float("nan"), float("nan")]] * 8
    corners = [list(c) if c is not None else [float("nan"), float("nan")] for c in corners]
    while len(corners) < 8:
        corners.append([float("nan"), float("nan")])
    corners = corners[:8]

    legacy_valid = row.get("corner_valid")
    if legacy_valid is None:
        legacy_valid = [1 if is_finite_xy(c) else 0 for c in corners]
    legacy_valid = [int(v) for v in legacy_valid]

    # Domain policy
    # synth: always amodal-supervised when coords finite (renderer projects all 8).
    # real_hard / real_spaced: visible-only; invalid = ignore, not empty target.
    # real_adapt/val/final: legacy often guessed full-8; keep supervision where finite+valid,
    # but flag as legacy_possibly_guessed_amodal.
    visibility = []
    supervision_mask = []
    amodal = []
    in_frame = []
    for i in range(8):
        finite = is_finite_xy(corners[i])
        v_legacy = legacy_valid[i] if i < len(legacy_valid) else (1 if finite else 0)
        if domain.startswith("synth"):
            vis = 1 if (finite and v_legacy) else 0
            # synth occlusions still keep projected amodal coords when finite
            sup = 1 if finite else 0
            # If renderer marked invalid but coord exists, still supervise amodal.
            if finite:
                sup = 1
                vis = int(v_legacy)  # keep occlusion flag if present
        elif domain in {"real_hard_b8", "real_hard_holdout", "real_spaced_b86", "real_spaced_holdout"}:
            vis = 1 if (finite and v_legacy) else 0
            sup = 1 if (finite and v_legacy) else 0
        else:
            # legacy real_adapt/val/final
            vis = 1 if (finite and v_legacy) else 0
            sup = 1 if (finite and v_legacy) else 0

        visibility.append(int(vis))
        supervision_mask.append(int(sup))
        if finite:
            amodal.append([float(corners[i][0]), float(corners[i][1])])
            x, y = float(corners[i][0]), float(corners[i][1])
            in_frame.append(int(0.0 <= x <= 255.0 and 0.0 <= y <= 255.0))
        else:
            amodal.append([None, None])
            in_frame.append(0)

    object_present = 1 if sum(visibility) > 0 or sum(supervision_mask) > 0 else 0
    if domain.startswith("synth"):
        object_present = 1

    out = dict(row)
    out["corner_id_schema"] = schema_id
    out["corners_2d_amodal"] = amodal
    out["visibility"] = visibility
    out["supervision_mask"] = supervision_mask
    out["in_frame"] = in_frame
    out["object_present"] = int(object_present)
    out["label_contract"] = "b9_v1"
    out["empty_heatmap_forbidden"] = True
    if domain in {"real_adapt", "real_val", "real_final"}:
        out["legacy_possibly_guessed_amodal"] = True
    else:
        out["legacy_possibly_guessed_amodal"] = False
    # Keep corner_valid as alias of supervision_mask for old loaders during transition.
    out["corner_valid"] = supervision_mask
    return out


def summarize(rows: list[dict]) -> dict:
    by = defaultdict(lambda: {
        "n": 0,
        "full8_supervised": 0,
        "partial_supervised": 0,
        "mean_supervised": 0.0,
        "mean_visible": 0.0,
        "mean_in_frame": 0.0,
        "object_absent": 0,
        "legacy_guessed_flag": 0,
    })
    for r in rows:
        d = r["domain"]
        s = by[d]
        s["n"] += 1
        nsup = sum(r["supervision_mask"])
        nvis = sum(r["visibility"])
        nin = sum(r["in_frame"])
        s["mean_supervised"] += nsup
        s["mean_visible"] += nvis
        s["mean_in_frame"] += nin
        if nsup == 8:
            s["full8_supervised"] += 1
        elif nsup > 0:
            s["partial_supervised"] += 1
        if r.get("object_present", 1) == 0:
            s["object_absent"] += 1
        if r.get("legacy_possibly_guessed_amodal"):
            s["legacy_guessed_flag"] += 1
    out = {}
    for d, s in by.items():
        n = max(s["n"], 1)
        out[d] = {
            "n": s["n"],
            "full8_supervised": s["full8_supervised"],
            "partial_supervised": s["partial_supervised"],
            "mean_supervised": s["mean_supervised"] / n,
            "mean_visible": s["mean_visible"] / n,
            "mean_in_frame": s["mean_in_frame"] / n,
            "object_absent": s["object_absent"],
            "legacy_guessed_flag": s["legacy_guessed_flag"],
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--manifest",
        type=Path,
        default=ROOT / "data/03_network/bb8_v3_b8_spaced_mix_pad120_v2/manifest.jsonl",
    )
    ap.add_argument(
        "--schema",
        type=Path,
        default=ROOT / "data/03_network/action4_bb8_schema_v1.json",
    )
    ap.add_argument(
        "--output",
        type=Path,
        default=ROOT / "data/03_network/bb8_b9_label_contract_v1",
    )
    args = ap.parse_args()

    schema = json.loads(args.schema.read_text())
    schema_id = schema["schema_id"]
    sh = schema_hash(args.schema)

    rows_in = [json.loads(l) for l in args.manifest.read_text().splitlines() if l.strip()]
    rows_out = [migrate_row(r, schema_id) for r in rows_in]
    stats = summarize(rows_out)

    args.output.mkdir(parents=True, exist_ok=True)
    man_path = args.output / "manifest.jsonl"
    with man_path.open("w") as f:
        for r in rows_out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # real-only helper
    real_path = args.output / "real_only_manifest.jsonl"
    with real_path.open("w") as f:
        for r in rows_out:
            if str(r.get("domain", "")).startswith("real"):
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    contract = {
        "purpose": "B9-S1 label contract v1",
        "schema_id": schema_id,
        "schema_hash16": sh,
        "source_manifest": str(args.manifest.relative_to(ROOT)),
        "n_rows": len(rows_out),
        "domains": dict(Counter(r["domain"] for r in rows_out)),
        "stats_by_domain": stats,
        "rules": {
            "synth": "finite coords => supervision_mask=1 (amodal); visibility from occlusion flags when present",
            "real_hard_spaced": "only manually visible corners supervised; others IGNORE (not empty heatmap)",
            "real_legacy_adapt_val_final": "finite+legacy_valid supervised but flagged legacy_possibly_guessed_amodal",
            "empty_heatmap_forbidden": True,
            "object_present": "0 only if no supervised/visible corners (real empty crops)",
        },
        "eval_reporting": [
            "visible-only localization",
            "supervised-amodal localization",
            "full-8 identity (only where supervision_mask all 1)",
            "partial-visible identity",
        ],
        "select_vs_test": {
            "epoch_select_ok": ["real_val", "real_hard_holdout", "real_spaced_holdout"],
            "not_independent_test": ["real_final", "real_hard_holdout", "real_spaced_holdout"],
            "independent": "data/05_test/B9_INDEPENDENT_SPLIT.json :: B9_indep_seg_A",
        },
    }
    (args.output / "LABEL_CONTRACT.json").write_text(
        json.dumps(contract, indent=2, ensure_ascii=False) + "\n"
    )
    print(json.dumps({"wrote": str(man_path), "n": len(rows_out), "stats": stats}, indent=2))


if __name__ == "__main__":
    main()
