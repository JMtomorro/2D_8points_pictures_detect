#!/usr/bin/env python3
"""Merge ABSENT-r2 into objectness_v1, package all amodal labels, write inventory."""
from __future__ import annotations

import json
import shutil
from collections import Counter
from pathlib import Path

import cv2
import numpy as np


ROOT = Path("data/03_network/bb8_s9_amodal_sequence_v1")
V1 = ROOT / "objectness_v1"
R2 = ROOT / "objectness_absent_round2" / "manifest_audit.jsonl"
AMODAL_JSON = Path("data/05_test/labels/amodal_sequences_v1.json")
BATCH1 = Path("data/05_test/labels/amodal_batch1_crops")
BATCH2 = Path("data/05_test/labels/amodal_batch2_crops")
OUT_A = ROOT / "amodal_v1"


def merge_objectness():
    rows = [json.loads(l) for l in (V1 / "manifest.jsonl").read_text().splitlines() if l.strip()]
    shutil.copy2(V1 / "manifest.jsonl", V1 / "manifest_before_r2.jsonl")
    seen = {Path(r["abs_path"]).name for r in rows}
    crop_dir = V1 / "crops"
    crop_dir.mkdir(exist_ok=True)
    added = 0
    for line in R2.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        name = Path(r["abs_path"]).name
        if name in seen:
            continue
        src = Path(r["abs_path"])
        dst = crop_dir / f"r2_{name}"
        if src.exists():
            shutil.copy2(src, dst)
            r = dict(r)
            r["abs_path"] = str(dst.resolve())
            r["path"] = f"crops/{dst.name}"
        r["needs_human_audit"] = False
        r["weak"] = False
        r["audit_status"] = "human_ok_r2"
        rows.append(r)
        seen.add(name)
        added += 1
    text = "\n".join(json.dumps(x, ensure_ascii=False) for x in rows) + "\n"
    (V1 / "manifest.jsonl").write_text(text)
    (V1 / "manifest_audited.jsonl").write_text(text)
    summary = {
        "n": len(rows),
        "added_r2": added,
        "counts": dict(Counter(r["label"] for r in rows)),
    }
    (V1 / "SUMMARY_after_r2.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def resolve_crop(name: str) -> Path | None:
    for d in (BATCH1, BATCH2):
        p = d / name
        if p.exists():
            return p
    return None


def package_amodal():
    labels = json.loads(AMODAL_JSON.read_text())
    OUT_A.mkdir(parents=True, exist_ok=True)
    records = []
    for name, rec in labels.items():
        src = resolve_crop(name)
        if src is None:
            continue
        r = dict(rec)
        r["crop_name"] = name
        r["abs_path"] = str(src.resolve())
        records.append(r)

    todo1 = [
        l.strip()
        for l in (BATCH1 / "todo_batch1.txt").read_text().splitlines()
        if l.strip()
    ]
    todo2 = [
        l.strip()
        for l in (BATCH2 / "todo_batch1.txt").read_text().splitlines()
        if l.strip()
    ]
    skipped = [n for n in todo1 + todo2 if n not in labels]
    (OUT_A / "SKIPPED.json").write_text(
        json.dumps(
            [{"crop": n, "reason": "user_skipped", "object_state": "ABSENT"} for n in skipped],
            indent=2,
        )
        + "\n"
    )

    train, val = [], []
    for r in records:
        seq = r.get("sequence_id") or ""
        fi = int(r.get("frame_idx") or 0)
        if seq in {"end_reacquire"} or seq.endswith("_dense") and fi >= 1300:
            val.append(r)
        elif seq == "clear_control" and fi >= 480:
            val.append(r)
        else:
            train.append(r)

    def dump(path: Path, rows):
        path.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + ("\n" if rows else "")
        )

    dump(OUT_A / "all.jsonl", records)
    dump(OUT_A / "train.jsonl", train)
    dump(OUT_A / "val_sequence.jsonl", val)

    # contact
    cells = []
    for r in records:
        im = cv2.imread(r["abs_path"])
        if im is None:
            continue
        im = cv2.resize(im, (180, 180))
        corners = np.asarray(r["corners_2d_amodal"], dtype=np.float64)
        s = 180 / 256.0
        for i, (x, y) in enumerate(corners):
            pt = (int(x * s), int(y * s))
            cv2.circle(im, pt, 3, (0, 255, 0), -1)
        cv2.putText(
            im,
            f"{(r.get('sequence_id') or '')[:10]}@{r.get('frame_idx')}",
            (3, 14),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            (0, 255, 255),
            1,
        )
        cells.append(im)
    if cells:
        cols = 8
        while len(cells) % cols:
            cells.append(np.zeros((180, 180, 3), dtype=np.uint8))
        grid = [
            np.concatenate(cells[i : i + cols], axis=1) for i in range(0, len(cells), cols)
        ]
        sheet = np.concatenate(grid, axis=0)
        cv2.imwrite(str(OUT_A / "VIEW_LABEL_CONTACT.jpg"), sheet)
        pic = Path("data/05_test/result/picture")
        pic.mkdir(parents=True, exist_ok=True)
        shutil.copy2(OUT_A / "VIEW_LABEL_CONTACT.jpg", pic / "CONTACT_S9_amodal_v1.jpg")

    summary = {
        "n_labeled": len(records),
        "n_skipped": len(skipped),
        "skipped": skipped,
        "states": dict(Counter(r.get("object_state") for r in records)),
        "seqs": dict(Counter(r.get("sequence_id") for r in records)),
        "train_n": len(train),
        "val_n": len(val),
    }
    (OUT_A / "LABEL_AUDIT.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main():
    obj = merge_objectness()
    amo = package_amodal()
    print(json.dumps({"objectness": obj, "amodal": amo}, indent=2))


if __name__ == "__main__":
    main()
