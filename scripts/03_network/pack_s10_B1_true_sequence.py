#!/usr/bin/env python3
"""Pack S10 B1 amodal labels into true-sequence jsonl with crop-aligned priors.

Only complete sequences (all frames labeled) are used. Prior corners are mapped
prev-crop → full frame → current-crop via xyxy_frame (fixes unmapped dm≈100 bug).
Whole sequences stay in train OR val (no split within a sequence).
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np


def crop_to_full(c256: np.ndarray, xyxy) -> np.ndarray:
    xa, ya, xb, yb = map(float, xyxy)
    w, h = max(xb - xa, 1.0), max(yb - ya, 1.0)
    c = np.asarray(c256, dtype=np.float64)
    out = np.empty_like(c)
    out[:, 0] = xa + c[:, 0] / 256.0 * w
    out[:, 1] = ya + c[:, 1] / 256.0 * h
    return out


def full_to_crop(cfull: np.ndarray, xyxy) -> np.ndarray:
    xa, ya, xb, yb = map(float, xyxy)
    w, h = max(xb - xa, 1.0), max(yb - ya, 1.0)
    c = np.asarray(cfull, dtype=np.float64)
    out = np.empty_like(c)
    out[:, 0] = (c[:, 0] - xa) / w * 256.0
    out[:, 1] = (c[:, 1] - ya) / h * 256.0
    return out


def seq_of(name: str) -> str:
    m = re.match(r"(s10_.+_g\d+_q\d+)_f", name)
    return m.group(1) if m else name


def load_jsonl(p: Path):
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]


def write_jsonl(p: Path, rows):
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--labels",
        type=Path,
        default=Path("data/05_test/labels/s10_true_sequence/amodal_s10_B1_labels.json"),
    )
    ap.add_argument(
        "--meta",
        type=Path,
        default=Path("data/05_test/labels/s10_true_sequence/meta_B1_priority.json"),
    )
    ap.add_argument(
        "--crops",
        type=Path,
        default=Path("data/05_test/labels/s10_true_sequence/crops"),
    )
    ap.add_argument(
        "--todo",
        type=Path,
        default=Path("data/05_test/labels/s10_true_sequence/todo_B1_priority.txt"),
    )
    ap.add_argument(
        "--base-train",
        type=Path,
        default=Path(
            "data/03_network/bb8_s9_amodal_sequence_v1/s9_3_manifest/train_with_seq_prior.jsonl"
        ),
    )
    ap.add_argument(
        "--base-val",
        type=Path,
        default=Path(
            "data/03_network/bb8_s9_amodal_sequence_v1/s9_3_manifest/val_with_seq_prior.jsonl"
        ),
    )
    ap.add_argument(
        "--output",
        type=Path,
        default=Path("data/03_network/bb8_s10_true_sequence_v1"),
    )
    ap.add_argument("--val-seqs", nargs="*", default=None, help="force val sequence ids")
    ap.add_argument("--true-weight", type=float, default=3.0)
    ap.add_argument("--require-complete", action="store_true", default=True)
    args = ap.parse_args()

    labels = json.loads(args.labels.read_text())
    meta_list = json.loads(args.meta.read_text())
    meta = {m["crop"]: m for m in meta_list}
    todo = [t.strip() for t in args.todo.read_text().splitlines() if t.strip()]

    by_seq = defaultdict(list)
    for name in todo:
        by_seq[seq_of(name)].append(name)

    complete, partial = [], []
    for sid, names in sorted(by_seq.items()):
        if all(n in labels for n in names):
            complete.append(sid)
        elif any(n in labels for n in names):
            partial.append(sid)

    # default holdout: one button_A complete seq + one clear if complete
    if args.val_seqs:
        val_seqs = set(args.val_seqs)
    else:
        ba = [s for s in complete if "button_A" in s]
        cl = [s for s in complete if "clear" in s]
        bb = [s for s in complete if "button_B" in s]
        val_seqs = set()
        if ba:
            val_seqs.add(ba[-1])  # last button_A
        if cl:
            val_seqs.add(cl[-1])
        elif bb:
            val_seqs.add(bb[-1])

    true_rows = []
    dm_list = []
    for sid in complete:
        names = sorted(by_seq[sid], key=lambda n: int(meta[n]["frame_idx"]))
        for i, name in enumerate(names):
            rec = labels[name]
            m = meta[name]
            crop_path = (args.crops / name).resolve()
            if not crop_path.exists():
                raise FileNotFoundError(crop_path)
            corners = np.asarray(rec["corners_2d_amodal"], dtype=np.float64)
            vis = [int(x) for x in (rec.get("visibility") or [1] * 8)]
            mask = [int(x) for x in (rec.get("supervision_mask") or [1] * 8)]
            row = {
                "abs_path": str(crop_path),
                "crop_image": name,
                "corners_2d": corners.tolist(),
                "visibility": vis,
                "supervision_mask": mask,
                "object_state": rec.get("object_state") or m.get("object_state_hint") or "PRESENT_PARTIAL",
                "sequence_id": sid,
                "frame_idx": int(m["frame_idx"]),
                "track_id": int(m.get("track_id") or 0),
                "xyxy_frame": m["xyxy_frame"],
                "source": "s10_B1_true_seq",
                "weight": float(args.true_weight),
                "schema_id": rec.get("schema_id") or "action4_bb8_v1",
                "bbox_definition": rec.get("bbox_definition") or "action4_body_v1",
                "split_hint": "val" if sid in val_seqs else "train",
            }
            if i > 0:
                prev_name = names[i - 1]
                prev_rec = labels[prev_name]
                prev_m = meta[prev_name]
                prev_c = np.asarray(prev_rec["corners_2d_amodal"], dtype=np.float64)
                prev_full = crop_to_full(prev_c, prev_m["xyxy_frame"])
                mapped = full_to_crop(prev_full, m["xyxy_frame"])
                gap = int(m["frame_idx"]) - int(prev_m["frame_idx"])
                row.update(
                    {
                        "prev_corners_2d": mapped.tolist(),
                        "prev_visibility": [int(x) for x in (prev_rec.get("visibility") or [1] * 8)],
                        "prev_frame_idx": int(prev_m["frame_idx"]),
                        "frame_gap": gap,
                        "prior_source": "true_seq_mapped",
                        "prev_pool": [
                            {
                                "prev_corners_2d": mapped.tolist(),
                                "prev_visibility": [
                                    int(x) for x in (prev_rec.get("visibility") or [1] * 8)
                                ],
                                "prev_frame_idx": int(prev_m["frame_idx"]),
                                "frame_gap": gap,
                            }
                        ],
                    }
                )
                dm = float(np.linalg.norm(mapped - corners, axis=1).mean())
                dm_list.append(dm)
                row["prior_dm_to_gt"] = dm
            true_rows.append(row)

    train_true = [r for r in true_rows if r["split_hint"] == "train"]
    val_true = [r for r in true_rows if r["split_hint"] == "val"]

    # mix with base (keep base weights; true_seq already upweighted)
    base_tr = load_jsonl(args.base_train) if args.base_train.exists() else []
    base_va = load_jsonl(args.base_val) if args.base_val.exists() else []
    # tag base so we can filter later
    for r in base_tr + base_va:
        r.setdefault("source", r.get("prior_source") or "base")

    out = args.output
    if out.exists():
        bak = out.with_name(out.name + "_bak")
        if bak.exists():
            shutil.rmtree(bak)
        # only backup manifests if re-run
    man = out / "manifest"
    man.mkdir(parents=True, exist_ok=True)
    (out / "crops").mkdir(parents=True, exist_ok=True)

    write_jsonl(man / "true_all.jsonl", true_rows)
    write_jsonl(man / "true_train.jsonl", train_true)
    write_jsonl(man / "true_val.jsonl", val_true)
    write_jsonl(man / "train_mix.jsonl", base_tr + train_true)
    write_jsonl(man / "val_mix.jsonl", base_va + val_true)
    # pure true for causal audits
    write_jsonl(man / "train_true_only.jsonl", train_true)
    write_jsonl(man / "val_true_only.jsonl", val_true)

    audit = {
        "n_labels": len(labels),
        "n_todo": len(todo),
        "complete_seqs": complete,
        "partial_seqs": partial,
        "val_seqs": sorted(val_seqs),
        "n_true_rows": len(true_rows),
        "n_true_train": len(train_true),
        "n_true_val": len(val_true),
        "n_with_prior": sum(1 for r in true_rows if r.get("prev_corners_2d") is not None),
        "prior_dm_mean": float(np.mean(dm_list)) if dm_list else None,
        "prior_dm_p50": float(np.median(dm_list)) if dm_list else None,
        "prior_dm_p90": float(np.percentile(dm_list, 90)) if dm_list else None,
        "vis_all_ones": sum(1 for r in true_rows if sum(r["visibility"]) >= 7.99),
        "mix_train": len(base_tr) + len(train_true),
        "mix_val": len(base_va) + len(val_true),
        "note": "prior_source=true_seq_mapped; whole-seq holdout; weight on true rows",
    }
    (man / "AUDIT_B1_pack.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
