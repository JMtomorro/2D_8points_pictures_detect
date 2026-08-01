#!/usr/bin/env python3
"""Attach previous-frame posterior for S9.3 E3 (thickened coverage).

Sources:
  1) amodal_v1: map prev crop → full → current crop via xyxy_frame
  2) real_corner crops: parse frame/det from filename; crop-space nearest prev
     (approx prior when box drifts; still useful with jitter)
  3) multi-hop: keep nearest + 2nd-nearest as alt pool
  4) train-only synth motion prior when no temporal neighbor exists
"""
from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

AMODAL = Path("data/03_network/bb8_s9_amodal_sequence_v1/amodal_v1/all.jsonl")
MANIFEST = Path("data/03_network/bb8_s9_amodal_sequence_v1/s9_3_manifest")
OUT = MANIFEST / "train_with_seq_prior.jsonl"
OUT_VAL = MANIFEST / "val_with_seq_prior.jsonl"
FRAME_RE = re.compile(r"frame_(\d+).*_det(\d+)", re.I)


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


def nearest_prevs(items, max_gap: int, k: int = 2):
    """items: list of (frame, record). Return map path -> list of prev info dicts."""
    items = sorted(items, key=lambda x: x[0])
    out = {}
    for i, (fi, cur) in enumerate(items):
        cands = []
        for j in range(i - 1, -1, -1):
            fj, prev = items[j]
            gap = fi - fj
            if gap <= 0:
                continue
            if gap > max_gap:
                break
            cands.append((gap, prev))
            if len(cands) >= k:
                break
        if cands:
            out[cur["abs_path"]] = cands
    return out


def main():
    amo = [json.loads(l) for l in AMODAL.read_text().splitlines() if l.strip()]
    by_seq = defaultdict(list)
    for r in amo:
        if r.get("sequence_id") and r.get("frame_idx") is not None and r.get("xyxy_frame"):
            by_seq[r["sequence_id"]].append(r)

    # amodal mapped links (nearest + alt)
    amodal_link = {}
    for seq, items in by_seq.items():
        items = sorted(items, key=lambda x: int(x["frame_idx"]))
        packed = [(int(x["frame_idx"]), x) for x in items]
        prevs = nearest_prevs(packed, max_gap=120, k=2)
        for path, cands in prevs.items():
            pool = []
            cur = next(x for _, x in packed if x["abs_path"] == path)
            for gap, prev in cands:
                full = crop_to_full(prev["corners_2d_amodal"], prev["xyxy_frame"])
                mapped = full_to_crop(full, cur["xyxy_frame"])
                pool.append(
                    {
                        "prev_corners_2d": mapped.tolist(),
                        "prev_visibility": prev.get("visibility") or [1] * 8,
                        "prev_frame_idx": prev["frame_idx"],
                        "prior_source": "amodal_mapped",
                        "frame_gap": gap,
                    }
                )
            amodal_link[path] = pool

    def enrich(path_in: Path, path_out: Path, allow_synth: bool):
        rows = [json.loads(l) for l in path_in.read_text().splitlines() if l.strip()]

        # real crop-space temporal by (det, frame)
        by_det = defaultdict(list)
        for r in rows:
            parsed = parse_frame_det(r["abs_path"])
            if not parsed:
                continue
            fi, det = parsed
            by_det[det].append((fi, r))
        real_link = {}
        for det, items in by_det.items():
            prevs = nearest_prevs(items, max_gap=250, k=2)
            for path, cands in prevs.items():
                pool = []
                for gap, prev in cands:
                    pool.append(
                        {
                            "prev_corners_2d": prev["corners_2d"],
                            "prev_visibility": prev.get("visibility") or [1] * 8,
                            "prev_frame_idx": parse_frame_det(prev["abs_path"])[0],
                            "prior_source": "real_crop_seq",
                            "frame_gap": gap,
                        }
                    )
                real_link[path] = pool

        n_seq = n_synth = n_amodal = n_real = 0
        out = []
        for r in rows:
            e = dict(r)
            pool = amodal_link.get(r["abs_path"]) or real_link.get(r["abs_path"])
            if pool:
                primary = pool[0]
                e.update(
                    {
                        "prev_corners_2d": primary["prev_corners_2d"],
                        "prev_visibility": primary["prev_visibility"],
                        "prev_frame_idx": primary["prev_frame_idx"],
                        "prior_source": primary["prior_source"],
                        "frame_gap": primary["frame_gap"],
                        "prev_pool": pool,
                    }
                )
                # upsample weight for true temporal prior
                e["weight"] = float(e.get("weight") or 1.0) * 3.0
                n_seq += 1
                if primary["prior_source"] == "amodal_mapped":
                    n_amodal += 1
                else:
                    n_real += 1
            elif allow_synth and r.get("corners_2d") is not None:
                # train-only: synthetic motion prior from current GT
                c = np.asarray(r["corners_2d"], dtype=np.float64)
                # small rigid-ish jitter as "previous"
                shift = np.array([[4.0, -3.0]] * 8, dtype=np.float64)
                e.update(
                    {
                        "prev_corners_2d": (c + shift).tolist(),
                        "prev_visibility": r.get("visibility") or [1] * 8,
                        "prev_frame_idx": None,
                        "prior_source": "synth_motion",
                        "frame_gap": None,
                    }
                )
                e["weight"] = float(e.get("weight") or 1.0) * 1.5
                n_synth += 1
                n_seq += 1
            out.append(e)
        path_out.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in out) + "\n")
        return {
            "n": len(out),
            "with_seq_prior": n_seq,
            "amodal_mapped": n_amodal,
            "real_crop_seq": n_real,
            "synth_motion": n_synth,
        }

    tr = enrich(MANIFEST / "train.jsonl", OUT, allow_synth=True)
    va = enrich(MANIFEST / "val.jsonl", OUT_VAL, allow_synth=False)
    summary = {
        "train": tr,
        "val": va,
        "sequences_amodal": {k: len(v) for k, v in by_seq.items()},
        "outputs": [str(OUT), str(OUT_VAL)],
        "note": "val excludes synth_motion; train uses amodal+real+synth to thicken prior path",
    }
    (MANIFEST / "SEQ_PRIOR_SUMMARY.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
