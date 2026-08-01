#!/usr/bin/env python3
"""Mine S9.1 objectness candidates from H1/T3.4 telemetry + spaced YOLO crops.

Produces weak labels for review (NOT final train labels until human audit):

  ABSENT          — bg_suppress / very weak peak / high-cross messy boxes
  PRESENT_PARTIAL — button-ish mid reliability / mid peak
  PRESENT_CLEAR   — open/clear high peak + high n_rel

Outputs under data/03_network/bb8_s9_amodal_sequence_v1/objectness_mine_v0/
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np


LABELS = ("ABSENT", "PRESENT_PARTIAL", "PRESENT_CLEAR")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--telemetry",
        type=Path,
        default=Path(
            "data/05_test/stages/STAGE-B9_1_temporal_trial/"
            "S9_0_family_hyst/H1_hyst/FINAL_H1_hyst.jsonl"
        ),
    )
    p.add_argument(
        "--video",
        type=Path,
        default=Path("data/00_raw/test_video/head_left_rgb_raw.mp4"),
    )
    p.add_argument(
        "--output",
        type=Path,
        default=Path(
            "data/03_network/bb8_s9_amodal_sequence_v1/objectness_mine_v0"
        ),
    )
    p.add_argument("--max-per-class", type=int, default=120)
    p.add_argument("--stride-keep", type=int, default=3, help="Keep every Nth candidate in time")
    p.add_argument("--pad", type=float, default=1.20)
    p.add_argument("--contact-n", type=int, default=24)
    return p.parse_args()


def bucket_of(frame_idx: int) -> str:
    if 0 <= frame_idx <= 179:
        return "open"
    if 300 <= frame_idx <= 539:
        return "clear_control"
    if 1139 <= frame_idx <= 1378:
        return "button_A"
    if 1498 <= frame_idx <= 1647:
        return "button_B"
    if 2550 <= frame_idx <= 2849:
        return "end"
    return "other"


def peak_mean(row: dict) -> float:
    pk = row.get("peak8") or []
    return float(np.mean(pk)) if pk else 0.0


def n_rel(row: dict, thr: float = 0.45) -> int:
    rel = np.asarray(row.get("reliability8") or [], dtype=np.float64)
    if rel.size == 0:
        return 0
    return int((rel >= thr).sum())


def propose_label(row: dict) -> str | None:
    """Heuristic weak label; human must audit before E1 train gate."""
    src = row.get("source")
    draw = bool(row.get("draw"))
    pk = peak_mean(row)
    nr = n_rel(row)
    cx = int(row.get("cross") or 0)
    b = bucket_of(int(row.get("frame_idx") or 0))
    conf = float(row.get("det_conf") or 0.0)

    if src == "bg_suppress" or not draw:
        return "ABSENT"
    if pk < 0.42 and conf < 0.55:
        return "ABSENT"
    if cx >= 5 and pk < 0.50:
        return "ABSENT"

    if b in {"open", "clear_control"} and pk >= 0.62 and nr >= 5 and cx <= 3:
        return "PRESENT_CLEAR"
    if b == "end" and pk >= 0.58 and nr >= 5 and cx <= 3:
        return "PRESENT_CLEAR"

    if b in {"button_A", "button_B", "end"} and 2 <= nr <= 5 and 0.42 <= pk < 0.62:
        return "PRESENT_PARTIAL"
    if b in {"button_A", "button_B"} and nr <= 4 and pk >= 0.45 and draw:
        return "PRESENT_PARTIAL"
    return None


def crop_xyxy(frame: np.ndarray, xyxy, pad: float) -> np.ndarray | None:
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in xyxy]
    bw, bh = max(x2 - x1, 1.0), max(y2 - y1, 1.0)
    cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    side = max(bw, bh) * pad
    xa = int(round(cx - 0.5 * side))
    ya = int(round(cy - 0.5 * side))
    xb = int(round(cx + 0.5 * side))
    yb = int(round(cy + 0.5 * side))
    xa, ya = max(xa, 0), max(ya, 0)
    xb, yb = min(xb, w), min(yb, h)
    if xb - xa < 16 or yb - ya < 16:
        return None
    crop = frame[ya:yb, xa:xb]
    return cv2.resize(crop, (256, 256), interpolation=cv2.INTER_LINEAR)


def main() -> int:
    args = parse_args()
    out = args.output
    crop_dir = out / "crops"
    out.mkdir(parents=True, exist_ok=True)
    crop_dir.mkdir(parents=True, exist_ok=True)

    rows = [json.loads(l) for l in args.telemetry.read_text().splitlines() if l.strip()]
    proposed: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        lab = propose_label(r)
        if lab is None:
            continue
        proposed[lab].append(r)

    # time-space diversify
    selected: dict[str, list[dict]] = {k: [] for k in LABELS}
    for lab, items in proposed.items():
        items = sorted(items, key=lambda r: (int(r["frame_idx"]), int(r.get("track_id") or 0)))
        last_f = -10**9
        for r in items:
            fi = int(r["frame_idx"])
            if fi - last_f < args.stride_keep:
                continue
            selected[lab].append(r)
            last_f = fi
            if len(selected[lab]) >= args.max_per_class:
                break

    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        raise SystemExit(f"cannot open {args.video}")

    frame_cache: dict[int, np.ndarray] = {}

    def get_frame(fi: int):
        if fi in frame_cache:
            return frame_cache[fi]
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ok, fr = cap.read()
        if not ok:
            return None
        frame_cache[fi] = fr
        if len(frame_cache) > 64:
            # drop oldest
            oldest = min(frame_cache)
            del frame_cache[oldest]
        return fr

    manifest = []
    counts = Counter()
    for lab in LABELS:
        for i, r in enumerate(selected[lab]):
            fi = int(r["frame_idx"])
            fr = get_frame(fi)
            if fr is None or r.get("xyxy") is None:
                continue
            crop = crop_xyxy(fr, r["xyxy"], args.pad)
            if crop is None:
                continue
            name = f"{lab}_{fi:06d}_t{int(r.get('track_id') or 0)}_{i:03d}.jpg"
            path = crop_dir / name
            cv2.imwrite(str(path), crop)
            rec = {
                "path": str(path.relative_to(out)),
                "abs_path": str(path),
                "label": lab,
                "weak": True,
                "needs_human_audit": True,
                "frame_idx": fi,
                "time_sec": r.get("time_sec"),
                "track_id": r.get("track_id"),
                "bucket": bucket_of(fi),
                "source": r.get("source"),
                "det_conf": r.get("det_conf"),
                "peak_mean": peak_mean(r),
                "n_rel": n_rel(r),
                "cross": r.get("cross"),
                "xyxy": r.get("xyxy"),
                "bbox_definition": "action4_body_v1",
            }
            manifest.append(rec)
            counts[lab] += 1

    cap.release()

    # contact sheet per class
    contact_rows = []
    for lab in LABELS:
        items = [m for m in manifest if m["label"] == lab][: args.contact_n]
        cells = []
        for m in items:
            im = cv2.imread(m["abs_path"])
            if im is None:
                continue
            im = cv2.resize(im, (160, 160))
            cv2.putText(
                im,
                f"{m['bucket'][:5]}@{m['frame_idx']}",
                (4, 16),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (0, 255, 255),
                1,
                cv2.LINE_AA,
            )
            cells.append(im)
        if not cells:
            continue
        # pad to rectangle
        cols = 8
        while len(cells) % cols:
            cells.append(np.zeros((160, 160, 3), dtype=np.uint8))
        grid = []
        for i in range(0, len(cells), cols):
            grid.append(np.concatenate(cells[i : i + cols], axis=1))
        ban = np.concatenate(grid, axis=0)
        # title bar
        bar = np.zeros((36, ban.shape[1], 3), dtype=np.uint8)
        cv2.putText(
            bar,
            f"{lab} n={counts[lab]} (weak)",
            (8, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        contact_rows.append(np.concatenate([bar, ban], axis=0))

    if contact_rows:
        # equalize widths
        w = max(r.shape[1] for r in contact_rows)
        norm = []
        for r in contact_rows:
            if r.shape[1] < w:
                pad = np.zeros((r.shape[0], w - r.shape[1], 3), dtype=np.uint8)
                r = np.concatenate([r, pad], axis=1)
            norm.append(r)
        sheet = np.concatenate(norm, axis=0)
        cv2.imwrite(str(out / "CONTACT_objectness_mine.jpg"), sheet)

    (out / "manifest.jsonl").write_text(
        "\n".join(json.dumps(m, ensure_ascii=False) for m in manifest) + ("\n" if manifest else "")
    )
    summary = {
        "purpose": "S9.1 objectness weak-label mine from H1 telemetry",
        "telemetry": str(args.telemetry),
        "counts": dict(counts),
        "proposed_before_stride": {k: len(v) for k, v in proposed.items()},
        "note": "WEAK labels only — human audit required before E1 train gate",
        "contact": str(out / "CONTACT_objectness_mine.jpg"),
    }
    (out / "SUMMARY.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
