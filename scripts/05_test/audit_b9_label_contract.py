#!/usr/bin/env python3
"""B9-S1 audit: consistency checks on migrated label contract."""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]

FACES = {
    "z-": [0, 1, 2, 3],
    "z+": [4, 5, 6, 7],
    "x-": [0, 1, 5, 4],
    "x+": [3, 2, 6, 7],
    "y-": [0, 3, 7, 4],
    "y+": [1, 2, 6, 5],
}


def finite_xy(xy) -> bool:
    return xy is not None and len(xy) == 2 and all(
        v is not None and math.isfinite(float(v)) for v in xy
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--contract-dir",
        type=Path,
        default=ROOT / "data/03_network/bb8_b9_label_contract_v1",
    )
    ap.add_argument(
        "--schema",
        type=Path,
        default=ROOT / "data/03_network/action4_bb8_schema_v1.json",
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=ROOT / "data/05_test/COMPARE_B9_S1_label_contract.json",
    )
    args = ap.parse_args()

    schema = json.loads(args.schema.read_text())
    rows = [
        json.loads(l)
        for l in (args.contract_dir / "manifest.jsonl").read_text().splitlines()
        if l.strip()
    ]

    issues = []
    face_complete = defaultdict(lambda: defaultdict(int))
    domain_n = defaultdict(int)

    for r in rows:
        sid = r.get("sample_id")
        domain = r.get("domain")
        domain_n[domain] += 1
        schema_id = r.get("corner_id_schema")
        if schema_id != schema["schema_id"]:
            issues.append({"sample_id": sid, "issue": "schema_mismatch", "got": schema_id})

        amodal = r.get("corners_2d_amodal") or []
        vis = r.get("visibility") or []
        sup = r.get("supervision_mask") or []
        if len(amodal) != 8 or len(vis) != 8 or len(sup) != 8:
            issues.append({"sample_id": sid, "issue": "length_not_8"})
            continue

        pts = []
        for i in range(8):
            if finite_xy(amodal[i]):
                pts.append([float(amodal[i][0]), float(amodal[i][1])])
            else:
                pts.append([np.nan, np.nan])
            # contract: supervision requires finite coord
            if int(sup[i]) == 1 and not finite_xy(amodal[i]):
                issues.append({"sample_id": sid, "issue": "supervised_without_coord", "i": i})
            # hard/spaced: must not invent coords for invisible
            if domain in {
                "real_hard_b8",
                "real_hard_holdout",
                "real_spaced_b86",
                "real_spaced_holdout",
            }:
                if int(vis[i]) == 0 and int(sup[i]) == 1:
                    issues.append({"sample_id": sid, "issue": "invis_but_supervised", "i": i})

        arr = np.asarray(pts, dtype=np.float64)
        # duplicate check among supervised
        for i in range(8):
            if not np.isfinite(arr[i]).all() or int(sup[i]) == 0:
                continue
            for j in range(i + 1, 8):
                if not np.isfinite(arr[j]).all() or int(sup[j]) == 0:
                    continue
                if np.linalg.norm(arr[i] - arr[j]) < 1.0:
                    issues.append(
                        {
                            "sample_id": sid,
                            "issue": "near_duplicate_supervised",
                            "i": i,
                            "j": j,
                            "dist": float(np.linalg.norm(arr[i] - arr[j])),
                        }
                    )

        for fname, idxs in FACES.items():
            if all(int(sup[i]) == 1 and np.isfinite(arr[i]).all() for i in idxs):
                face_complete[domain][fname] += 1

    report = {
        "n_rows": len(rows),
        "domain_n": dict(domain_n),
        "n_issues": len(issues),
        "issue_counts": dict(
            Counter := __import__("collections").Counter(i["issue"] for i in issues)
        ),
        "issues_sample": issues[:40],
        "face_complete_supervised_by_domain": {
            d: dict(v) for d, v in face_complete.items()
        },
        "pass_gates": {
            "schema_ok": all(r.get("corner_id_schema") == schema["schema_id"] for r in rows),
            "no_supervised_without_coord": Counter.get("supervised_without_coord", 0) == 0,
            "hard_spaced_no_invis_supervised": Counter.get("invis_but_supervised", 0) == 0,
            "empty_heatmap_forbidden_flag": all(r.get("empty_heatmap_forbidden") for r in rows),
        },
    }
    report["verdict"] = (
        "PASS"
        if report["pass_gates"]["schema_ok"]
        and report["pass_gates"]["no_supervised_without_coord"]
        and report["pass_gates"]["hard_spaced_no_invis_supervised"]
        else "FAIL"
    )
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({"out": str(args.out), "verdict": report["verdict"], "n_issues": report["n_issues"], "issue_counts": report["issue_counts"]}, indent=2))


if __name__ == "__main__":
    main()
