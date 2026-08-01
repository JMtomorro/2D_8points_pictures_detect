#!/usr/bin/env python3
"""Audit + mine D1-eligible clear amodal bases; export a short labeling pack.

D1 gate (planning): need ≥50 high-quality clear full-8 amodal instances before
occlusion distill. Auto-pseudo with all-8 reliability≥0.75 is usually empty;
this script reports inventory and a human-review shortlist from softer filters.
"""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path

import cv2
import numpy as np


FORBIDDEN = [
    (1139, 1647, "button"),
    (1597, 1999, "indep_holdout"),
]


def finite8(c) -> bool:
    if not c or len(c) < 8:
        return False
    for p in c[:8]:
        if p is None or len(p) < 2:
            return False
        if p[0] is None or p[1] is None:
            return False
        if isinstance(p[0], float) and (math.isnan(p[0]) or math.isnan(p[1])):
            return False
    return True


def forbidden(frame: int) -> bool:
    return any(a <= frame <= b for a, b, _ in FORBIDDEN)


def square_crop(image, xyxy, padding=1.20, out_size=256):
    h, w = image.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in xyxy]
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    side = max(max(x2 - x1, y2 - y1) * padding, 8.0)
    x0 = int(round(cx - side / 2))
    y0 = int(round(cy - side / 2))
    x1i = x0 + int(round(side))
    y1i = y0 + int(round(side))
    pad_l, pad_t = max(0, -x0), max(0, -y0)
    pad_r, pad_b = max(0, x1i - w), max(0, y1i - h)
    work = image
    if any(v > 0 for v in (pad_l, pad_t, pad_r, pad_b)):
        work = cv2.copyMakeBorder(
            image, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_CONSTANT, value=(0, 0, 0)
        )
        x0 += pad_l
        y0 += pad_t
        x1i += pad_l
        y1i += pad_t
    crop = cv2.resize(work[y0:y1i, x0:x1i], (out_size, out_size))
    return crop


def audit_manual(path: Path) -> dict:
    if not path.exists():
        return {"path": str(path), "missing": True}
    d = json.loads(path.read_text())
    full = partial = all_vis = 0
    for v in d.values():
        if finite8(v.get("corners_2d_crop")):
            full += 1
            vis = v.get("visib") or []
            if len(vis) >= 8 and sum(float(x) > 0.5 for x in vis[:8]) >= 8:
                all_vis += 1
        else:
            partial += 1
    return {
        "path": str(path),
        "entries": len(d),
        "full8_coords": full,
        "all_visible8": all_vis,
        "partial": partial,
    }


def audit_contract(path: Path) -> dict:
    rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    train_full_sup8 = []
    for r in rows:
        if r.get("split") != "train":
            continue
        if not finite8(r.get("corners_2d_amodal")):
            continue
        if sum(r.get("supervision_mask") or []) < 8:
            continue
        train_full_sup8.append(r)
    return {
        "path": str(path),
        "n": len(rows),
        "train_full8_sup8": len(train_full_sup8),
        "train_full8_sup8_non_guessed": sum(
            1 for r in train_full_sup8 if not r.get("legacy_possibly_guessed_amodal")
        ),
        "train_full8_sup8_guessed": sum(
            1 for r in train_full_sup8 if r.get("legacy_possibly_guessed_amodal")
        ),
    }


def mine_jsonl(path: Path, *, min_rel: float, mean_rel: float, n_hi: int, agree: float):
    cands = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        d = json.loads(line)
        if not d.get("draw"):
            continue
        f = int(d["frame_idx"])
        if forbidden(f):
            continue
        if (d.get("collapse") or 0) > 0:
            continue
        rel = d.get("reliability8") or []
        if len(rel) < 8:
            continue
        mn, mean = float(min(rel)), float(sum(rel) / 8)
        if mean < mean_rel:
            continue
        if sum(1 for r in rel if r >= min_rel) < n_hi:
            continue
        raw, fin = d.get("raw_corners_crop"), d.get("final_corners_crop")
        if not raw or not fin:
            continue
        md = sum(math.hypot(a[0] - b[0], a[1] - b[1]) for a, b in zip(raw, fin)) / 8.0
        if md >= agree:
            continue
        peak = float(sum(d["peak8"]) / 8)
        if peak < 0.55:
            continue
        cands.append(
            {
                "frame_idx": f,
                "track_id": int(d["track_id"]),
                "xyxy": d["xyxy"],
                "det_conf": d.get("det_conf"),
                "min_rel": mn,
                "mean_rel": mean,
                "peak_mean": peak,
                "agree_px": md,
                "source": d.get("source"),
                "corners_2d_crop": fin,
                "visib": [1 if float(v) > 0.5 else 0 for v in (d.get("visib") or d.get("vis8") or [1] * 8)],
            }
        )
    # prefer spaced unique (frame,track); keep best mean_rel
    best = {}
    for c in cands:
        k = (c["frame_idx"], c["track_id"])
        if k not in best or c["mean_rel"] > best[k]["mean_rel"]:
            best[k] = c
    out = sorted(best.values(), key=lambda x: (-x["mean_rel"], x["frame_idx"]))
    return out


def stable_runs(cands, min_len=5):
    by = {}
    for c in cands:
        by.setdefault(c["track_id"], []).append(c["frame_idx"])
    n_stable = 0
    for tid, fs in by.items():
        fs = sorted(set(fs))
        run = 1
        prev = None
        for f in fs:
            if prev is not None and f == prev + 2:
                run += 1
            else:
                run = 1
            if run >= min_len:
                n_stable += 1
            prev = f
    return n_stable


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--telemetry",
        type=Path,
        default=Path(
            "data/05_test/stages/STAGE-B9_1_temporal_trial/T3_2_det_gate/FINAL_T32_DG.jsonl"
        ),
    )
    ap.add_argument(
        "--video",
        type=Path,
        default=Path("data/00_raw/test_video/head_left_rgb_raw.mp4"),
    )
    ap.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/05_test/stages/STAGE-B9_1_temporal_trial/D1_amodal_mine"),
    )
    ap.add_argument("--max-export", type=int, default=40)
    ap.add_argument("--crop-padding", type=float, default=1.20)
    args = ap.parse_args()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    crops_dir = out / "review_crops"
    crops_dir.mkdir(exist_ok=True)

    inventory = {
        "manual_labels": audit_manual(Path("data/05_test/real_corner_labels.json")),
        "spaced_labels": audit_manual(Path("data/05_test/real_corner_spaced_labels.json")),
        "contract": audit_contract(
            Path("data/03_network/bb8_b9_label_contract_v1/real_only_manifest.jsonl")
        ),
    }
    # Strict plan filter
    strict = mine_jsonl(args.telemetry, min_rel=0.75, mean_rel=0.75, n_hi=8, agree=3.0)
    soft = mine_jsonl(args.telemetry, min_rel=0.45, mean_rel=0.70, n_hi=7, agree=3.0)
    inventory["auto_strict_all8_rel075"] = {
        "n": len(strict),
        "stable5_ends": stable_runs(strict),
    }
    inventory["auto_soft_7of8"] = {
        "n": len(soft),
        "stable5_ends": stable_runs(soft),
    }
    manual_full = inventory["manual_labels"].get("all_visible8", 0)
    d1_ready = (
        manual_full
        + inventory["contract"].get("train_full8_sup8_non_guessed", 0)
        + inventory["auto_strict_all8_rel075"]["n"]
    )
    inventory["d1_clear_base_estimate"] = d1_ready
    inventory["d1_gate_pass"] = d1_ready >= 50
    inventory["note"] = (
        "D1 requires ≥50 clear full-8 amodal bases. Guessed contract amodal and "
        "soft auto-pseudo are NOT counted in d1_clear_base_estimate."
    )

    # Export shortlist for human confirm (need ~12+ more if manual has 38)
    need = max(0, 50 - manual_full)
    export = soft[: max(args.max_export, need + 10)]
    labels = {}
    contact_rows = []
    cap = cv2.VideoCapture(str(args.video))
    for i, c in enumerate(export):
        cap.set(cv2.CAP_PROP_POS_FRAMES, c["frame_idx"])
        ok, frame = cap.read()
        if not ok:
            continue
        crop = square_crop(frame, c["xyxy"], args.crop_padding)
        name = f"frame_{c['frame_idx']:06d}_track{c['track_id']}.jpg"
        cv2.imwrite(str(crops_dir / name), crop)
        # draw preview
        prev = crop.copy()
        pts = np.asarray(c["corners_2d_crop"], dtype=np.float64)
        for j, (x, y) in enumerate(pts):
            cv2.circle(prev, (int(x), int(y)), 3, (0, 255, 0), -1)
            cv2.putText(
                prev, str(j), (int(x) + 2, int(y) - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 255), 1
            )
        preview_name = f"preview_{name}"
        cv2.imwrite(str(crops_dir / preview_name), prev)
        labels[name] = {
            "crop_image": str(crops_dir / name),
            "size": [256, 256],
            "corners_2d_crop": c["corners_2d_crop"],
            "visib": c["visib"],
            "source": "auto_pseudo_soft_pending_review",
            "frame_idx": c["frame_idx"],
            "track_id": c["track_id"],
            "xyxy": c["xyxy"],
            "mean_rel": c["mean_rel"],
            "peak_mean": c["peak_mean"],
            "needs_human_confirm": True,
        }
        if len(contact_rows) < 24:
            contact_rows.append(prev)
    cap.release()

    (out / "auto_pseudo_pending_review.json").write_text(
        json.dumps(labels, indent=2) + "\n", encoding="utf-8"
    )
    todo = [f"{k}\n" for k in labels]
    (out / "todo_confirm_full8.txt").write_text("".join(todo), encoding="utf-8")
    (out / "INVENTORY.json").write_text(json.dumps(inventory, indent=2) + "\n", encoding="utf-8")

    if contact_rows:
        # 4xN grid
        cols = 4
        rows = (len(contact_rows) + cols - 1) // cols
        cell = 256
        canvas = np.zeros((rows * cell, cols * cell, 3), dtype=np.uint8)
        for i, im in enumerate(contact_rows):
            r, c = divmod(i, cols)
            canvas[r * cell : (r + 1) * cell, c * cell : (c + 1) * cell] = im
        cv2.imwrite(str(out / "CONTACT_candidates.jpg"), canvas)

    print(json.dumps(inventory, indent=2))
    print(f"exported_review={len(labels)} dir={out}")
    print(
        f"D1_gate={'PASS' if inventory['d1_gate_pass'] else 'FAIL'} "
        f"clear_bases≈{d1_ready} need≈{max(0,50-d1_ready)} more confirmed full-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
