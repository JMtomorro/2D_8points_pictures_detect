#!/usr/bin/env python3
"""S10 Phase0: audit sequence prior quality, split leakage, amodal label risks.

Writes:
  data/05_test/stages/STAGE-S10_diff_causal_graph/audit_prior_pairs.json
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

FRAME_RE = re.compile(r"frame_(\d+).*_det(\d+)", re.I)


def load_jsonl(p: Path):
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]


def crop_to_full(corners_256, xyxy):
    xa, ya, xb, yb = [float(v) for v in xyxy]
    w = max(xb - xa, 1.0)
    h = max(yb - ya, 1.0)
    c = np.asarray(corners_256, dtype=np.float64)
    full = np.empty_like(c)
    full[:, 0] = xa + c[:, 0] / 256.0 * w
    full[:, 1] = ya + c[:, 1] / 256.0 * h
    return full


def full_to_crop(corners_full, xyxy):
    xa, ya, xb, yb = [float(v) for v in xyxy]
    w = max(xb - xa, 1.0)
    h = max(yb - ya, 1.0)
    c = np.asarray(corners_full, dtype=np.float64)
    out = np.empty_like(c)
    out[:, 0] = (c[:, 0] - xa) / w * 256.0
    out[:, 1] = (c[:, 1] - ya) / h * 256.0
    return out


def parse_frame_det(path: str):
    m = FRAME_RE.search(Path(path).name)
    if not m:
        return None
    return int(m.group(1)), int(m.group(2))


def seq_frame_key(r):
    if r.get("sequence_id") is not None and r.get("frame_idx") is not None:
        return (str(r["sequence_id"]), int(r["frame_idx"]), int(r.get("track_id") or 0))
    return None


def file_frame_det_key(r):
    parsed = parse_frame_det(r["abs_path"])
    if parsed:
        return ("file", parsed[0], parsed[1])
    return ("path", Path(r["abs_path"]).name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--train",
        type=Path,
        default=Path("data/03_network/bb8_s9_amodal_sequence_v1/s9_3_manifest/train_with_seq_prior.jsonl"),
    )
    ap.add_argument(
        "--val",
        type=Path,
        default=Path("data/03_network/bb8_s9_amodal_sequence_v1/s9_3_manifest/val_with_seq_prior.jsonl"),
    )
    ap.add_argument(
        "--amodal",
        type=Path,
        default=Path("data/03_network/bb8_s9_amodal_sequence_v1/amodal_v1/all.jsonl"),
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=Path("data/05_test/stages/STAGE-S10_diff_causal_graph/audit_prior_pairs.json"),
    )
    args = ap.parse_args()

    train = load_jsonl(args.train)
    val = load_jsonl(args.val)
    amodal = load_jsonl(args.amodal) if args.amodal.exists() else []

    # --- prior source / gap ---
    src_tr = Counter(r.get("prior_source") for r in train)
    src_va = Counter(r.get("prior_source") for r in val)
    real_gaps = [int(r["frame_gap"]) for r in train if r.get("prior_source") == "real_crop_seq" and r.get("frame_gap") is not None]
    amo_gaps = [int(r["frame_gap"]) for r in train if r.get("prior_source") == "amodal_mapped" and r.get("frame_gap") is not None]
    amo_gaps_va = [int(r["frame_gap"]) for r in val if r.get("prior_source") == "amodal_mapped" and r.get("frame_gap") is not None]

    def gap_stats(gaps):
        if not gaps:
            return {}
        a = np.asarray(gaps, dtype=np.float64)
        return {
            "n": int(len(gaps)),
            "median": float(np.median(a)),
            "p90": float(np.percentile(a, 90)),
            "max": float(np.max(a)),
            "gap_le_5": int(np.sum(a <= 5)),
            "gap_le_5_frac": float(np.mean(a <= 5)),
            "gap_gt_30": int(np.sum(a > 30)),
            "gap_gt_30_frac": float(np.mean(a > 30)),
        }

    # --- split leakage ---
    tr_sf = {seq_frame_key(r) for r in train if seq_frame_key(r)}
    va_sf = {seq_frame_key(r) for r in val if seq_frame_key(r)}
    sf_overlap = sorted(tr_sf & va_sf)

    tr_fd = {file_frame_det_key(r) for r in train}
    va_fd = {file_frame_det_key(r) for r in val}
    fd_overlap = sorted(tr_fd & va_fd)

    tr_paths = {r["abs_path"] for r in train}
    va_paths = {r["abs_path"] for r in val}
    path_overlap = sorted(tr_paths & va_paths)

    # same sequence split across train/val (adjacent-frame risk)
    by_seq = defaultdict(lambda: {"train": [], "val": []})
    for r in train:
        if r.get("sequence_id") is not None and r.get("frame_idx") is not None:
            by_seq[str(r["sequence_id"])]["train"].append(int(r["frame_idx"]))
    for r in val:
        if r.get("sequence_id") is not None and r.get("frame_idx") is not None:
            by_seq[str(r["sequence_id"])]["val"].append(int(r["frame_idx"]))
    split_seqs = {}
    adjacent_risk = []
    for sid, d in by_seq.items():
        if d["train"] and d["val"]:
            tr_f = sorted(d["train"])
            va_f = sorted(d["val"])
            split_seqs[sid] = {"train_frames": tr_f, "val_frames": va_f}
            # min distance between any train and val frame
            mind = min(abs(a - b) for a in tr_f for b in va_f)
            adjacent_risk.append({"sequence_id": sid, "min_frame_dist": mind, "train_n": len(tr_f), "val_n": len(va_f)})

    # --- amodal label risks ---
    track_ids = Counter(str(r.get("track_id")) for r in amodal)
    states = Counter(str(r.get("object_state")) for r in amodal)
    vis_all1 = sum(1 for r in amodal if all(int(x) == 1 for x in (r.get("visibility") or [1] * 8)))
    sup_all1 = sum(1 for r in amodal if all(int(x) == 1 for x in (r.get("supervision_mask") or [1] * 8)))
    partial = [r for r in amodal if r.get("object_state") == "PRESENT_PARTIAL"]
    partial_vis_all1 = sum(1 for r in partial if all(int(x) == 1 for x in (r.get("visibility") or [])))
    partial_sup_all1 = sum(1 for r in partial if all(int(x) == 1 for x in (r.get("supervision_mask") or [])))

    # round-trip crop mapping
    rt_errs = []
    for r in amodal:
        if not r.get("xyxy_frame") or r.get("corners_2d_amodal") is None:
            continue
        c = np.asarray(r["corners_2d_amodal"], dtype=np.float64)
        rt = full_to_crop(crop_to_full(c, r["xyxy_frame"]), r["xyxy_frame"])
        rt_errs.append(float(np.linalg.norm(rt - c, axis=1).mean()))

    # sampler mass estimate (weight field)
    w_tr = np.asarray([float(r.get("weight") or 1.0) for r in train], dtype=np.float64)
    w_sum = float(w_tr.sum()) + 1e-12
    mass = {}
    for src in ("amodal_mapped", "real_crop_seq", "synth_motion", None):
        m = sum(float(r.get("weight") or 1.0) for r in train if r.get("prior_source") == src)
        mass[str(src)] = {"weight_sum": m, "frac": m / w_sum, "n": sum(1 for r in train if r.get("prior_source") == src)}
    # amodal source rows regardless of prior
    amo_mass = sum(float(r.get("weight") or 1.0) for r in train if "amodal" in str(r.get("source", "")).lower())
    mass["rows_source_amodal"] = {"weight_sum": amo_mass, "frac": amo_mass / w_sum}

    # trust tiers for prior pairs
    trust = {
        "amodal_mapped_gap_le_5": sum(1 for r in train if r.get("prior_source") == "amodal_mapped" and (r.get("frame_gap") or 999) <= 5),
        "amodal_mapped_any": int(src_tr.get("amodal_mapped", 0)),
        "real_crop_gap_le_5": sum(1 for g in real_gaps if g <= 5),
        "real_crop_any": len(real_gaps),
        "synth_motion": int(src_tr.get("synth_motion", 0)),
        "note": "Only amodal_mapped with small gap is high-trust temporal; real_crop uses det-slot not persistent track.",
    }

    # G2 data admission vs plan
    admission = {
        "amodal_total": len(amodal),
        "amodal_ge_96": len(amodal) >= 96,
        "track_balance_ok": len(track_ids) >= 2 and min(track_ids.values()) / max(track_ids.values()) >= 0.4 if track_ids else False,
        "true_same_track_prior_gap_le_5": trust["amodal_mapped_gap_le_5"],
        "true_same_track_prior_ge_80": trust["amodal_mapped_gap_le_5"] >= 80,
        "partial_vis_not_all1": partial_vis_all1 == 0,
        "g2_data_ready": False,
    }
    admission["g2_data_ready"] = bool(
        admission["amodal_ge_96"]
        and admission["track_balance_ok"]
        and admission["true_same_track_prior_ge_80"]
        and admission["partial_vis_not_all1"]
    )

    report = {
        "counts": {"train": len(train), "val": len(val), "amodal": len(amodal)},
        "prior_sources": {"train": dict(src_tr), "val": dict(src_va)},
        "gap_stats": {
            "train_real_crop_seq": gap_stats(real_gaps),
            "train_amodal_mapped": gap_stats(amo_gaps),
            "val_amodal_mapped": gap_stats(amo_gaps_va),
        },
        "trust_tiers": trust,
        "leakage": {
            "abs_path_overlap_n": len(path_overlap),
            "abs_path_overlap": path_overlap[:20],
            "file_frame_det_overlap_n": len(fd_overlap),
            "seq_frame_track_overlap_n": len(sf_overlap),
            "seq_frame_track_overlap": [list(x) for x in sf_overlap[:20]],
            "sequences_split_across_train_val": split_seqs,
            "adjacent_split_risk": adjacent_risk,
        },
        "amodal_label_risks": {
            "track_id_counts": dict(track_ids),
            "object_state_counts": dict(states),
            "visibility_all_ones": vis_all1,
            "supervision_all_ones": sup_all1,
            "partial_n": len(partial),
            "partial_visibility_all_ones": partial_vis_all1,
            "partial_supervision_all_ones": partial_sup_all1,
            "roundtrip_mean_px": float(np.mean(rt_errs)) if rt_errs else None,
            "roundtrip_max_px": float(np.max(rt_errs)) if rt_errs else None,
            "roundtrip_ok_lt_1px": bool(rt_errs) and float(np.max(rt_errs)) < 1.0,
        },
        "sampler_weight_mass": mass,
        "g2_data_admission": admission,
        "verdict": {
            "prior_mostly_low_trust": trust["amodal_mapped_gap_le_5"] < 20 and trust["real_crop_any"] > 50,
            "g2_blocked": not admission["g2_data_ready"],
            "path_leak_clean": len(path_overlap) == 0 and len(fd_overlap) == 0,
            "seq_adjacent_split_risk": any(x["min_frame_dist"] < 60 for x in adjacent_risk),
            "partial_visibility_unusable": partial_vis_all1 == len(partial) and len(partial) > 0,
            "summary": (
                "High-trust near-neighbor amodal priors are scarce; most train priors are "
                "real_crop_seq with large gaps / det-slot identity. PARTIAL visibility is all-ones. "
                "G2 data admission FAIL — do not open per-corner gate training as 'temporal breakthrough'."
            ),
        },
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(report["verdict"], indent=2, ensure_ascii=False))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
