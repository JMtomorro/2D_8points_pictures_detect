#!/usr/bin/env python3
"""S9.1 multi-frame amodal labeling skeleton (does not replace manual_label_corners).

Usage (after schema HUMAN freeze is signed):
  python scripts/05_test/label_amodal_sequence.py \
    --video data/00_raw/test_video/head_left_rgb_raw.mp4 \
    --todo data/05_test/labels/amodal_todo_example.json \
    --output data/05_test/labels/amodal_sequences_v0.json \
    --cheat-sheet data/05_test/result/picture/VIEW_BB8_real_id_panel.jpg

This skeleton:
  - loads a todo list of (sequence_id, frame indices, optional xyxy)
  - writes/merges amodal label records with the S9.1 schema fields
  - interactive GUI can be layered later; for now supports JSON merge + validate
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


REQUIRED = [
    "schema_id",
    "bbox_definition",
    "sequence_id",
    "track_id",
    "frame_idx",
    "corners_2d_amodal",
    "visibility",
    "supervision_mask",
    "object_state",
]


def validate_record(rec: dict) -> list[str]:
    errs = []
    for k in REQUIRED:
        if k not in rec:
            errs.append(f"missing {k}")
    if rec.get("schema_id") != "action4_bb8_v1":
        errs.append("schema_id must be action4_bb8_v1")
    if rec.get("bbox_definition") != "action4_body_v1":
        errs.append("bbox_definition must be action4_body_v1")
    c = rec.get("corners_2d_amodal")
    if c is not None and (not isinstance(c, list) or len(c) != 8):
        errs.append("corners_2d_amodal must be length 8")
    for key in ("visibility", "supervision_mask"):
        v = rec.get(key)
        if v is not None and (not isinstance(v, list) or len(v) != 8):
            errs.append(f"{key} must be length 8")
    st = rec.get("object_state")
    if st is not None and st not in {
        "PRESENT_CLEAR",
        "PRESENT_PARTIAL",
        "ABSENT",
    }:
        errs.append(f"bad object_state={st}")
    return errs


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--todo", type=Path, required=True, help="JSON list of sequence todos")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--cheat-sheet", type=Path, default=None)
    p.add_argument("--validate-only", action="store_true")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    todo = json.loads(args.todo.read_text())
    if not isinstance(todo, list):
        raise SystemExit("todo must be a JSON list")

    existing: list[dict] = []
    if args.output.exists():
        existing = json.loads(args.output.read_text())
        if not isinstance(existing, list):
            raise SystemExit("output must be a JSON list")

    if args.validate_only:
        bad = 0
        for i, rec in enumerate(existing):
            errs = validate_record(rec)
            if errs:
                bad += 1
                print(f"[{i}] {errs}")
        print(f"validated n={len(existing)} bad={bad}")
        return 1 if bad else 0

    # Skeleton: materialize empty stubs for each todo frame so labeling can fill in.
    by_key = {
        (r.get("sequence_id"), r.get("frame_idx"), r.get("track_id")): r for r in existing
    }
    added = 0
    for item in todo:
        seq = item["sequence_id"]
        track = int(item.get("track_id", 0))
        for fi in item.get("frames", []):
            key = (seq, int(fi), track)
            if key in by_key:
                continue
            rec = {
                "schema_id": "action4_bb8_v1",
                "bbox_definition": "action4_body_v1",
                "sequence_id": seq,
                "track_id": track,
                "frame_idx": int(fi),
                "corners_2d_amodal": None,
                "visibility": None,
                "supervision_mask": None,
                "object_state": item.get("object_state_hint", "PRESENT_PARTIAL"),
                "label_confidence": None,
                "crop_xyxy": item.get("crop_xyxy"),
                "notes": "stub; fill after HUMAN schema sign-off",
                "cheat_sheet": str(args.cheat_sheet) if args.cheat_sheet else None,
            }
            existing.append(rec)
            by_key[key] = rec
            added += 1

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(existing, indent=2) + "\n")
    print(f"wrote {args.output} total={len(existing)} added_stubs={added}")
    print("Next: interactive GUI / extend manual_label_corners for sequence mode.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
