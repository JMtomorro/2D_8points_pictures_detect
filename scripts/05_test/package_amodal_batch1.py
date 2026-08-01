#!/usr/bin/env python3
"""Package amodal batch1: skip list, contact sheet, train/val split, quality summary."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--labels",
        type=Path,
        default=Path("data/05_test/labels/amodal_sequences_v1.json"),
    )
    p.add_argument(
        "--todo",
        type=Path,
        default=Path("data/05_test/labels/amodal_batch1_crops/todo_batch1.txt"),
    )
    p.add_argument(
        "--crops",
        type=Path,
        default=Path("data/05_test/labels/amodal_batch1_crops"),
    )
    p.add_argument(
        "--output",
        type=Path,
        default=Path("data/03_network/bb8_s9_amodal_sequence_v1/amodal_batch1"),
    )
    return p.parse_args()


def main():
    args = parse_args()
    labels = json.loads(args.labels.read_text()) if args.labels.exists() else {}
    todo = [l.strip() for l in args.todo.read_text().splitlines() if l.strip()]
    skipped = [n for n in todo if n not in labels]

    out = args.output
    out.mkdir(parents=True, exist_ok=True)

    # mark skips as intentional ABSENT / no-object (user skipped no-camera frames)
    skip_recs = []
    for n in skipped:
        skip_recs.append(
            {
                "crop": n,
                "reason": "user_skipped_no_camera",
                "object_state": "ABSENT",
                "labeled": False,
            }
        )
    (out / "SKIPPED.json").write_text(json.dumps(skip_recs, indent=2) + "\n")

    records = []
    for name, rec in labels.items():
        r = dict(rec)
        r["crop_name"] = name
        r["abs_path"] = str((args.crops / name).resolve())
        records.append(r)

    # sequence-aware split: hold out end_reacquire + one clear frame band for val
    train, val = [], []
    for r in records:
        seq = r.get("sequence_id") or ""
        if seq in {"end_reacquire"} or (
            seq == "clear_control" and int(r.get("frame_idx") or 0) >= 480
        ):
            val.append(r)
        else:
            train.append(r)

    def dump_jsonl(path: Path, rows: list[dict]):
        path.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + ("\n" if rows else "")
        )

    dump_jsonl(out / "all.jsonl", records)
    dump_jsonl(out / "train.jsonl", train)
    dump_jsonl(out / "val_sequence.jsonl", val)

    # contact sheet
    cells = []
    for r in records:
        im = cv2.imread(r["abs_path"])
        if im is None:
            continue
        im = cv2.resize(im, (200, 200))
        corners = np.asarray(r["corners_2d_amodal"], dtype=np.float64)
        # scale corners from 256 to 200
        s = 200 / 256.0
        for i, (x, y) in enumerate(corners):
            pt = (int(x * s), int(y * s))
            vis = (r.get("visibility") or [1] * 8)[i]
            color = (0, 255, 0) if vis else (0, 0, 255)
            cv2.circle(im, pt, 4, color, -1)
            cv2.putText(im, str(i), (pt[0] + 3, pt[1] - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.35, color, 1)
        tag = f"{r.get('sequence_id','?')[:8]}@{r.get('frame_idx')}"
        cv2.putText(im, tag, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
        cells.append(im)
    if cells:
        cols = 6
        while len(cells) % cols:
            cells.append(np.zeros((200, 200, 3), dtype=np.uint8))
        rows_img = [
            np.concatenate(cells[i : i + cols], axis=1) for i in range(0, len(cells), cols)
        ]
        sheet = np.concatenate(rows_img, axis=0)
        cv2.imwrite(str(out / "VIEW_LABEL_CONTACT.jpg"), sheet)

    summary = {
        "n_todo": len(todo),
        "n_labeled": len(records),
        "n_skipped_no_camera": len(skipped),
        "skipped": skipped,
        "states": dict(Counter(r.get("object_state") for r in records)),
        "seqs": dict(Counter(r.get("sequence_id") for r in records)),
        "train_n": len(train),
        "val_n": len(val),
        "note": "vis/sup all-1 common on first pass; refine later if occlusions unmarked",
        "schema": "action4_bb8_v1 SIGNED",
    }
    (out / "LABEL_AUDIT.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
