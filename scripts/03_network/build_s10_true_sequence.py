#!/usr/bin/env python3
"""S10 Phase1: mine true short sequences (gap 2–5, length 4–8) from H1 telemetry.

Uses IoU continuity on drawn boxes (do not trust track_id alone).
Writes:
  - amodal_todo_s10_true_seq.json  (for prepare_amodal_batch1.py)
  - audit_true_seq_candidates.json
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def box_iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    aa = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    bb = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    return inter / max(aa + bb - inter, 1e-6)


def bucket_of(fi: int) -> str:
    if 0 <= fi < 180:
        return "open"
    if 300 <= fi < 540:
        return "clear_control"
    if 1139 <= fi < 1379:
        return "button_A"
    if 1498 <= fi < 1648:
        return "button_B"
    if 2550 <= fi < 2850:
        return "end"
    return "other"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--telemetry",
        type=Path,
        default=Path(
            "data/05_test/stages/STAGE-B9_1_temporal_trial/"
            "S9_0_family_hyst/H1_hyst/FINAL_H1_hyst.jsonl"
        ),
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=Path("data/05_test/labels/s10_true_sequence"),
    )
    ap.add_argument("--min-gap", type=int, default=2)
    ap.add_argument("--max-gap", type=int, default=5)
    ap.add_argument("--min-len", type=int, default=4)
    ap.add_argument("--max-len", type=int, default=8)
    ap.add_argument("--iou-thr", type=float, default=0.35)
    ap.add_argument("--max-seqs-per-bucket", type=int, default=4)
    args = ap.parse_args()

    rows = []
    for line in args.telemetry.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if not r.get("draw") or r.get("xyxy") is None:
            continue
        rows.append(r)
    rows.sort(key=lambda r: (int(r["frame_idx"]), -float(r.get("det_conf") or 0)))

    # per-frame top-2 detections (by conf already sorted)
    by_frame = defaultdict(list)
    for r in rows:
        fi = int(r["frame_idx"])
        if len(by_frame[fi]) < 2:
            by_frame[fi].append(r)

    frames = sorted(by_frame.keys())
    # greedy chain building: start from each unused (frame, det_slot)
    used = set()
    chains = []

    def start_keys():
        for fi in frames:
            for si, r in enumerate(by_frame[fi]):
                yield fi, si, r

    for fi0, si0, r0 in start_keys():
        key0 = (fi0, si0)
        if key0 in used:
            continue
        # only start in priority buckets
        if bucket_of(fi0) == "other":
            continue
        chain = [(fi0, si0, r0)]
        used.add(key0)
        cur_fi, cur_r = fi0, r0
        while len(chain) < args.max_len:
            # find next frame in [cur+min_gap, cur+max_gap]
            found = None
            for d in range(args.min_gap, args.max_gap + 1):
                nft = cur_fi + d
                if nft not in by_frame:
                    continue
                best = None
                best_iou = args.iou_thr
                for sj, rj in enumerate(by_frame[nft]):
                    if (nft, sj) in used:
                        continue
                    iou = box_iou(cur_r["xyxy"], rj["xyxy"])
                    if iou > best_iou:
                        best_iou, best = iou, (nft, sj, rj, iou)
                if best is not None:
                    found = best
                    break
            if found is None:
                break
            nft, sj, rj, iou = found
            used.add((nft, sj))
            chain.append((nft, sj, rj))
            cur_fi, cur_r = nft, rj
        if len(chain) >= args.min_len:
            chains.append(chain)

    # rank: prefer occlusion buckets, longer chains, mid video
    priority = {"button_A": 0, "button_B": 1, "end": 2, "clear_control": 3, "open": 4}

    def score(ch):
        b = bucket_of(ch[0][0])
        return (priority.get(b, 9), -len(ch), ch[0][0])

    chains.sort(key=score)

    # pick per bucket
    picked = []
    per_bucket = defaultdict(int)
    for ch in chains:
        b = bucket_of(ch[0][0])
        if per_bucket[b] >= args.max_seqs_per_bucket:
            continue
        per_bucket[b] += 1
        picked.append(ch)

    todo = []
    audit = []
    for i, ch in enumerate(picked):
        b = bucket_of(ch[0][0])
        # physical track hint: use first telemetry track_id but also store slot path
        tid = int(ch[0][2].get("track_id") or 0)
        seq_id = f"s10_{b}_g{args.min_gap}{args.max_gap}_q{i:02d}"
        frames_list = [int(x[0]) for x in ch]
        gaps = [frames_list[j + 1] - frames_list[j] for j in range(len(frames_list) - 1)]
        ious = []
        for j in range(len(ch) - 1):
            ious.append(box_iou(ch[j][2]["xyxy"], ch[j + 1][2]["xyxy"]))
        todo.append(
            {
                "sequence_id": seq_id,
                "track_id": tid,
                "physical_track_hint": f"iou_chain_{i}",
                "object_state_hint": "PRESENT_PARTIAL" if b.startswith("button") or b == "end" else "PRESENT_CLEAR",
                "frames": frames_list,
                "notes": f"S10 true seq gap∈[{args.min_gap},{args.max_gap}]; mean_iou={float(np.mean(ious)):.2f}",
            }
        )
        audit.append(
            {
                "sequence_id": seq_id,
                "bucket": b,
                "frames": frames_list,
                "gaps": gaps,
                "ious": [float(x) for x in ious],
                "det_confs": [float(x[2].get("det_conf") or 0) for x in ch],
                "xyxy": [x[2]["xyxy"] for x in ch],
            }
        )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    todo_path = args.out_dir / "amodal_todo_s10_true_seq.json"
    audit_path = args.out_dir / "audit_true_seq_candidates.json"
    todo_path.write_text(json.dumps(todo, indent=2, ensure_ascii=False) + "\n")
    audit_path.write_text(
        json.dumps(
            {
                "n_chains_found": len(chains),
                "n_picked": len(picked),
                "per_bucket": dict(per_bucket),
                "params": {
                    "min_gap": args.min_gap,
                    "max_gap": args.max_gap,
                    "min_len": args.min_len,
                    "max_len": args.max_len,
                    "iou_thr": args.iou_thr,
                },
                "candidates": audit,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n"
    )
    readme = f"""# S10 真序列标注（gap {args.min_gap}–{args.max_gap}）

已挖到 **{len(todo)}** 段候选（见 `amodal_todo_s10_true_seq.json`）。

## 导出 crops

```bash
source scripts/activate_hccepose.sh
python scripts/05_test/prepare_amodal_batch1.py \\
  --todo {todo_path} \\
  --output {args.out_dir / 'crops'}
```

## 标注（满 8 点 amodal + 真实 vis/sup）

```bash
python scripts/05_test/label_amodal_crops.py \\
  --crops {args.out_dir / 'crops'} \\
  --list  {args.out_dir / 'crops'}/todo_batch1.txt \\
  --meta  {args.out_dir / 'crops'}/meta_batch1.json \\
  --output {args.out_dir / 'amodal_s10_true_seq_labels.json'} \\
  --cheat-sheet data/05_test/result/picture/VIEW_BB8_real_id_panel.jpg
```

整段 sequence 只进 train 或只进 val，禁止拆帧。
"""
    (args.out_dir / "README.md").write_text(readme)
    print(json.dumps({"n_picked": len(todo), "per_bucket": dict(per_bucket), "todo": str(todo_path)}, indent=2))


if __name__ == "__main__":
    main()
