#!/usr/bin/env python3
"""Mine extra ABSENT candidates (round2) from H1 telemetry for objectness top-up."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def parse_args():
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
        "--existing",
        type=Path,
        default=Path(
            "data/03_network/bb8_s9_amodal_sequence_v1/objectness_v1/manifest.jsonl"
        ),
    )
    p.add_argument(
        "--output",
        type=Path,
        default=Path(
            "data/03_network/bb8_s9_amodal_sequence_v1/objectness_absent_round2"
        ),
    )
    p.add_argument("--max-n", type=int, default=100)
    p.add_argument("--stride", type=int, default=4)
    return p.parse_args()


def peak_mean(r):
    pk = r.get("peak8") or []
    return float(np.mean(pk)) if pk else 0.0


def main():
    args = parse_args()
    existing = set()
    for line in args.existing.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        existing.add((int(r.get("frame_idx") or -1), int(r.get("track_id") or 0)))

    cands = []
    for line in args.telemetry.read_text().splitlines():
        r = json.loads(line)
        fi = int(r["frame_idx"])
        ti = int(r.get("track_id") or 0)
        if (fi, ti) in existing:
            continue
        pk = peak_mean(r)
        conf = float(r.get("det_conf") or 0)
        cx = int(r.get("cross") or 0)
        src = r.get("source")
        draw = bool(r.get("draw"))
        if (
            src == "bg_suppress"
            or (not draw)
            or (pk < 0.40 and conf < 0.55)
            or (cx >= 5 and pk < 0.48)
        ):
            cands.append(r)

    cands = sorted(cands, key=lambda r: int(r["frame_idx"]))
    picked, last = [], -10**9
    for r in cands:
        fi = int(r["frame_idx"])
        if fi - last < args.stride:
            continue
        picked.append(r)
        last = fi
        if len(picked) >= args.max_n:
            break

    out = args.output
    crop_dir = out / "crops"
    out.mkdir(parents=True, exist_ok=True)
    crop_dir.mkdir(exist_ok=True)
    cap = cv2.VideoCapture(str(args.video))
    manifest = []
    for i, r in enumerate(picked):
        fi = int(r["frame_idx"])
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ok, fr = cap.read()
        if not ok or r.get("xyxy") is None:
            continue
        h, w = fr.shape[:2]
        x1, y1, x2, y2 = map(float, r["xyxy"])
        bw, bh = max(x2 - x1, 1.0), max(y2 - y1, 1.0)
        cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
        side = max(bw, bh) * 1.20
        xa, ya = int(cx - 0.5 * side), int(cy - 0.5 * side)
        xb, yb = int(cx + 0.5 * side), int(cy + 0.5 * side)
        xa, ya = max(0, xa), max(0, ya)
        xb, yb = min(w, xb), min(h, yb)
        if xb - xa < 16 or yb - ya < 16:
            continue
        crop = cv2.resize(fr[ya:yb, xa:xb], (256, 256))
        name = f"ABSENT_r2_f{fi:06d}_t{int(r.get('track_id') or 0)}_{i:03d}.jpg"
        path = crop_dir / name
        cv2.imwrite(str(path), crop)
        manifest.append(
            {
                "path": f"crops/{name}",
                "abs_path": str(path.resolve()),
                "label": "ABSENT",
                "weak": True,
                "needs_human_audit": True,
                "audit_status": "pending",
                "frame_idx": fi,
                "track_id": r.get("track_id"),
                "peak_mean": peak_mean(r),
                "det_conf": r.get("det_conf"),
                "source": r.get("source"),
                "round": 2,
                "bbox_definition": "action4_body_v1",
                "schema_id": "action4_bb8_v1",
            }
        )
    cap.release()
    (out / "manifest.jsonl").write_text(
        "\n".join(json.dumps(m, ensure_ascii=False) for m in manifest) + "\n"
    )
    print(json.dumps({"n": len(manifest), "output": str(out)}, indent=2))


if __name__ == "__main__":
    main()
