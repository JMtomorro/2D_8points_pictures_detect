#!/usr/bin/env python3
"""Stage-0 audit: true Hungarian, per-corner PCK, real/synth split, leak check.

Implements the evaluation fixes from:
  md记录文档/规划/0730稳定立体八角框攻坚.md §六
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--predictions",
        type=Path,
        nargs="+",
        required=True,
        help="One or more val_predictions.jsonl (tag=parent folder name)",
    )
    p.add_argument("--real-manifest", type=Path, default=Path("data/03_network/real_corner_finetune/manifest_real.jsonl"))
    p.add_argument("--output", type=Path, required=True, help="Directory for reports")
    p.add_argument("--image-size", type=int, default=256)
    return p.parse_args()


def frame_id(path_or_id: str) -> int | None:
    m = re.search(r"frame_(\d+)", str(path_or_id))
    return int(m.group(1)) if m else None


def domain_of(row: dict) -> str:
    explicit = str(row.get("domain", ""))
    if explicit.startswith("real"):
        return "real"
    if explicit.startswith("synth"):
        return "synth"
    crop = str(row.get("crop_image", ""))
    if "real_corner" in crop or str(row.get("sample_id", "")).startswith("real_"):
        return "real"
    return "synth"


def true_hungarian(gt: np.ndarray, pred: np.ndarray) -> tuple[np.ndarray, float]:
    cost = np.linalg.norm(gt[:, None, :] - pred[None, :, :], axis=2)
    ri, ci = linear_sum_assignment(cost)
    # map gt_i -> pred_j
    assign = np.empty(len(gt), dtype=int)
    assign[ri] = ci
    mean = float(cost[ri, ci].mean())
    return assign, mean


def summarize(rows: list[dict], image_size: int) -> dict:
    if not rows:
        return {"n": 0}
    same_means, same_all, re_means = [], [], []
    non_id = 0
    perms = Counter()
    for row in rows:
        gt = np.asarray(row["corners_2d_crop_gt"], dtype=np.float64)
        pr = np.asarray(row["corners_2d_crop_pred"], dtype=np.float64)
        valid = np.asarray(row.get("corner_valid", [1] * len(gt)), dtype=bool)
        gt, pr = gt[valid], pr[valid]
        if len(gt) == 0:
            continue
        same = np.linalg.norm(gt - pr, axis=1)
        same_means.append(float(same.mean()))
        same_all.extend(same.tolist())
        assign, re_mean = true_hungarian(gt, pr)
        re_means.append(re_mean)
        perm = tuple(int(x) for x in assign.tolist())
        perms[perm] += 1
        if len(gt) == 8 and perm != tuple(range(8)):
            non_id += 1
    same_arr = np.asarray(same_means, dtype=np.float64)
    all_arr = np.asarray(same_all, dtype=np.float64)
    re_arr = np.asarray(re_means, dtype=np.float64)
    thr = {
        f"pck@{t}px_per_corner": float((all_arr <= t).mean())
        for t in (5, 10, 15, 25)
    }
    thr["pck@0.1_image_mean_legacy"] = float((same_arr <= image_size * 0.1).mean())
    top_perms = [
        {"perm": list(k), "count": int(v), "ratio": float(v / len(rows))}
        for k, v in perms.most_common(5)
    ]
    return {
        "n": len(rows),
        "same_id_mean_px": float(same_arr.mean()),
        "same_id_median_px": float(np.median(same_arr)),
        "true_hungarian_mean_px": float(re_arr.mean()),
        "same_minus_hungarian_px": float(same_arr.mean() - re_arr.mean()),
        "non_identity_ratio": float(non_id / max(sum(
            np.asarray(r.get("corner_valid", [1] * 8), dtype=bool).sum() == 8 for r in rows
        ), 1)),
        **thr,
        "top_permutations": top_perms,
    }


def leak_audit(manifest: Path) -> dict:
    if not manifest.exists():
        return {"error": f"missing {manifest}"}
    rows = [json.loads(l) for l in manifest.read_text().splitlines() if l.strip()]
    by_frame: dict[int, list[dict]] = defaultdict(list)
    for r in rows:
        fid = frame_id(r.get("crop_image", "") or r.get("sample_id", ""))
        if fid is not None:
            by_frame[fid].append(r)
    cross = []
    for fid, items in sorted(by_frame.items()):
        splits = {it.get("split") for it in items}
        if len(splits) > 1:
            cross.append(
                {
                    "frame": fid,
                    "splits": sorted(splits),
                    "samples": [it.get("sample_id") for it in items],
                }
            )
    # duplicate crops of same frame in same split (full vs det)
    dup_val = []
    for fid, items in sorted(by_frame.items()):
        val_items = [it for it in items if it.get("split") == "val"]
        if len(val_items) >= 2:
            dup_val.append({"frame": fid, "n_val": len(val_items), "samples": [it.get("sample_id") for it in val_items]})
    # proposed time split
    frames = sorted(by_frame.keys())
    proposal = {"real_adapt": [], "real_val": [], "real_final": []}
    for fid in frames:
        if fid < 1000:
            proposal["real_adapt"].append(fid)
        elif fid < 2400:
            proposal["real_val"].append(fid)
        else:
            proposal["real_final"].append(fid)
    return {
        "n_samples": len(rows),
        "n_unique_frames": len(by_frame),
        "split_counts": dict(Counter(r.get("split") for r in rows)),
        "cross_split_same_frame": cross,
        "multi_crop_in_val": dup_val,
        "time_split_proposal": proposal,
        "warning": "Existing train/val splits leak same-frame L/R instances across splits.",
    }


def write_time_split_manifest(src: Path, out: Path, proposal: dict) -> dict:
    rows = [json.loads(l) for l in src.read_text().splitlines() if l.strip()]
    frame_to_split = {}
    for split, fids in proposal.items():
        for fid in fids:
            frame_to_split[fid] = split
    out_rows = []
    for r in rows:
        fid = frame_id(r.get("crop_image", "") or r.get("sample_id", ""))
        rr = dict(r)
        rr["time_split"] = frame_to_split.get(fid, "unknown")
        # map to train/val for future training: adapt=train, val=val, final=heldout
        if rr["time_split"] == "real_adapt":
            rr["split"] = "train"
        elif rr["time_split"] == "real_val":
            rr["split"] = "val"
        else:
            rr["split"] = "final"
        out_rows.append(rr)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for r in out_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    counts = Counter(r["time_split"] for r in out_rows)
    return {"path": str(out), "counts": dict(counts)}


def main() -> int:
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    leak = leak_audit(args.real_manifest)
    (args.output / "leak_audit.json").write_text(json.dumps(leak, indent=2) + "\n", encoding="utf-8")
    if "time_split_proposal" in leak:
        split_info = write_time_split_manifest(
            args.real_manifest,
            args.output / "real_corner_time_split_manifest.jsonl",
            leak["time_split_proposal"],
        )
    else:
        split_info = {}

    compare = {"purpose": "Stage-0 real/synth split audit with true Hungarian", "models": {}}
    for pred_path in args.predictions:
        rows = [json.loads(l) for l in pred_path.read_text().splitlines() if l.strip()]
        # Prefer filename stem when many preds share one folder (e.g. stage0_all_real/).
        tag = pred_path.stem if pred_path.stem not in {"val_predictions", "predictions"} else pred_path.parent.name
        by_dom = defaultdict(list)
        for r in rows:
            by_dom[domain_of(r)].append(r)
        # also group real by proposed time split if possible
        real_by_time = defaultdict(list)
        proposal = leak.get("time_split_proposal", {})
        frame_to_split = {fid: s for s, fids in proposal.items() for fid in fids}
        for r in by_dom.get("real", []):
            fid = frame_id(r.get("crop_image", "") or r.get("sample_id", ""))
            real_by_time[frame_to_split.get(fid, "unknown")].append(r)

        report = {
            "predictions": str(pred_path),
            "mixed_all": summarize(rows, args.image_size),
            "real": summarize(by_dom.get("real", []), args.image_size),
            "synth": summarize(by_dom.get("synth", []), args.image_size),
            "real_by_time_split_proposal": {
                k: summarize(v, args.image_size) for k, v in sorted(real_by_time.items())
            },
            "note": (
                "real_* here still uses labels that may include guessed occluded corners; "
                "treat as diagnostic until ChArUco auto-GT exists."
            ),
        }
        out_p = args.output / f"{tag}_domain_audit.json"
        out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        compare["models"][tag] = {
            "real": report["real"],
            "synth": report["synth"],
            "mixed_all": report["mixed_all"],
        }
        print(json.dumps({"tag": tag, "real": report["real"], "synth_n": report["synth"].get("n")}, indent=2))

    compare["leak_audit"] = leak
    compare["time_split_manifest"] = split_info
    compare["selection_rule"] = (
        "Prefer real_val same_id_mean + non_identity; use synth only as guardrail. "
        "Do not rank models by mixed summary.json."
    )
    (args.output / "COMPARE_B3_B3b_GLB_domain_audit.json").write_text(
        json.dumps(compare, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"wrote": str(args.output), "split": split_info}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
