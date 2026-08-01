#!/usr/bin/env python3
"""Aggregate B9.1 segment JSONs into COMPARE board + gate checks."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


BUCKETS = ["open", "button_A", "button_B", "end", "clear_control"]
KEYS = [
    "cross_per_inst",
    "collapse_per_inst",
    "corner_step_mean",
    "step_norm_p95",
    "high_rel_move_rate",
    "single_outlier_rate",
    "face_switch_per_100f",
    "source_switch_per_100f",
    "held_rate",
    "lost_false_draw",
]


def load_json(p: Path):
    return json.loads(p.read_text()) if p.exists() else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    root = args.root
    methods = []
    for d in sorted(root.iterdir()):
        if not d.is_dir():
            continue
        if d.name.startswith(("T", "raw", "soft", "D", "baseline")) or d.name in {
            "T0_raw",
            "T1_v1",
            "T2_raw_guard",
            "T3_multiface",
            "T4_causal",
            "T5_offline",
        }:
            methods.append(d.name)
    # also explicit
    prefer = ["T0_raw", "T1_v1", "T2_raw_guard", "T3_multiface", "T4_causal", "T5_offline"]
    methods = [m for m in prefer if (root / m).exists()] + [
        m for m in methods if m not in prefer
    ]

    table = {}
    for m in methods:
        table[m] = {}
        for b in BUCKETS:
            jp = root / m / f"VIEW_{b}.json"
            # also allow basename without VIEW_
            if not jp.exists():
                jp = root / m / f"{b}.json"
            table[m][b] = {k: (load_json(jp) or {}).get(k) for k in KEYS} if jp.exists() else None

    # gates vs T1
    t1 = table.get("T1_v1") or {}
    t0 = table.get("T0_raw") or {}
    gates = {}
    for cand in ["T2_raw_guard", "T3_multiface", "T4_causal", "T5_offline"]:
        if cand not in table:
            continue
        c = table[cand]
        g = {"candidate": cand}
        # open
        o1, oc, o0 = (t1.get("open") or {}), (c.get("open") or {}), (t0.get("open") or {})
        g["open_high_rel_move_down_50"] = (
            o1.get("high_rel_move_rate") is not None
            and oc.get("high_rel_move_rate") is not None
            and oc["high_rel_move_rate"] <= 0.5 * max(o1["high_rel_move_rate"], 1e-9)
        )
        g["open_cross_vs_raw_3pct"] = (
            o0.get("cross_per_inst") is not None
            and oc.get("cross_per_inst") is not None
            and oc["cross_per_inst"] <= o0["cross_per_inst"] * 1.03
        )
        g["open_collapse_vs_raw_3pct"] = (
            o0.get("collapse_per_inst") is not None
            and oc.get("collapse_per_inst") is not None
            and oc["collapse_per_inst"] <= o0["collapse_per_inst"] * 1.03
        )
        # button buckets
        for b in ["button_A", "button_B"]:
            b1, bc = (t1.get(b) or {}), (c.get(b) or {})
            g[f"{b}_step_norm_p95_down_20"] = (
                b1.get("step_norm_p95") is not None
                and bc.get("step_norm_p95") is not None
                and bc["step_norm_p95"] <= 0.8 * b1["step_norm_p95"]
            )
            g[f"{b}_held_le_20"] = (bc.get("held_rate") or 0) <= 0.20
            g[f"{b}_collapse_le_v1"] = (
                b1.get("collapse_per_inst") is not None
                and bc.get("collapse_per_inst") is not None
                and bc["collapse_per_inst"] <= b1["collapse_per_inst"] + 1e-9
            )
        e1, ec = (t1.get("end") or {}), (c.get("end") or {})
        g["end_lost_false_draw_0"] = (ec.get("lost_false_draw") or 0) == 0
        # clear control not worse than v1 by >5% cross
        c1, cc = (t1.get("clear_control") or {}), (c.get("clear_control") or {})
        g["clear_cross_near_v1"] = (
            c1.get("cross_per_inst") is not None
            and cc.get("cross_per_inst") is not None
            and cc["cross_per_inst"] <= c1["cross_per_inst"] * 1.05
        )
        g["pass_local"] = all(
            [
                g.get("open_cross_vs_raw_3pct"),
                g.get("open_collapse_vs_raw_3pct"),
                g.get("clear_cross_near_v1"),
                g.get("button_A_held_le_20"),
                g.get("button_B_held_le_20"),
                g.get("end_lost_false_draw_0"),
            ]
        )
        gates[cand] = g

    out = {"methods": methods, "table": table, "gates": gates}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
