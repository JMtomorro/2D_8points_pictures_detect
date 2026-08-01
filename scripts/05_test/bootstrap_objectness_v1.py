#!/usr/bin/env python3
"""Bootstrap audited-grade objectness seeds from existing real corner labels + weak mine.

Rules (schema SIGNED):
  PRESENT_CLEAR   — existing real labels with >=6 visible corners
  PRESENT_PARTIAL — existing real labels with 2..5 visible corners
  ABSENT          — keep weak-mine ABSENT only as candidates (still needs audit)

Writes:
  data/03_network/bb8_s9_amodal_sequence_v1/objectness_v1/
    manifest.jsonl
    SUMMARY.json
"""
from __future__ import annotations

import argparse
import json
import shutil
from collections import Counter
from pathlib import Path

import cv2
import numpy as np


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--labels",
        type=Path,
        nargs="+",
        default=[
            Path("data/05_test/labels/real_corner_labels.json"),
            Path("data/05_test/labels/real_corner_spaced_labels.json"),
        ],
    )
    p.add_argument(
        "--weak-manifest",
        type=Path,
        default=Path(
            "data/03_network/bb8_s9_amodal_sequence_v1/objectness_mine_v0/manifest.jsonl"
        ),
    )
    p.add_argument(
        "--output",
        type=Path,
        default=Path("data/03_network/bb8_s9_amodal_sequence_v1/objectness_v1"),
    )
    p.add_argument("--max-absent-seed", type=int, default=80)
    return p.parse_args()


def vis_count(visib) -> int:
    if visib is None:
        return 0
    a = np.asarray(visib, dtype=np.float64).reshape(-1)
    return int((a >= 0.5).sum())


def resolve_crop(rec: dict) -> Path | None:
    for key in ("crop_image", "path", "abs_path"):
        v = rec.get(key)
        if not v:
            continue
        p = Path(v)
        if p.exists():
            return p
        # try under labels/
        for root in (
            Path("data/05_test/labels"),
            Path("data/05_test"),
        ):
            cand = root / p.name
            if cand.exists():
                return cand
            # sometimes relative like real_corner_.../file
            cand = root / p
            if cand.exists():
                return cand
    return None


def main():
    args = parse_args()
    out = args.output
    crop_dir = out / "crops"
    out.mkdir(parents=True, exist_ok=True)
    crop_dir.mkdir(parents=True, exist_ok=True)

    manifest = []
    seen = set()

    # 1) seed from real corner labels
    for lp in args.labels:
        if not lp.exists():
            continue
        data = json.loads(lp.read_text())
        items = data.items() if isinstance(data, dict) else enumerate(data)
        for key, rec in items:
            if not isinstance(rec, dict):
                continue
            src = resolve_crop(rec)
            if src is None:
                # try key as filename in common crop dirs
                for d in [
                    Path("data/05_test/labels/real_corner_indep_spaced_crops"),
                    Path("data/05_test/real_corner_indep_spaced_crops"),
                    Path("data/05_test/labels/real_corner_hard_todo_crops_pad120"),
                    Path("data/05_test/real_corner_hard_todo_crops_pad120"),
                ]:
                    cand = d / str(key)
                    if cand.exists():
                        src = cand
                        break
            if src is None:
                continue
            nvis = vis_count(rec.get("visib"))
            if nvis >= 6:
                lab = "PRESENT_CLEAR"
                conf = "seed_real_clear"
            elif 2 <= nvis <= 5:
                lab = "PRESENT_PARTIAL"
                conf = "seed_real_partial"
            else:
                continue
            name = f"{lab}_{src.stem}.jpg"
            dst = crop_dir / name
            if name in seen:
                continue
            shutil.copy2(src, dst)
            seen.add(name)
            manifest.append(
                {
                    "path": f"crops/{name}",
                    "abs_path": str(dst.resolve()),
                    "label": lab,
                    "weak": False,
                    "needs_human_audit": False,
                    "audit_status": "seed_from_real_labels",
                    "seed_source": str(lp),
                    "seed_key": str(key),
                    "n_visib": nvis,
                    "confidence_tag": conf,
                    "bbox_definition": "action4_body_v1",
                    "schema_id": "action4_bb8_v1",
                }
            )

    # 2) ABSENT candidates from weak mine (still need audit)
    absent_n = 0
    if args.weak_manifest.exists():
        for line in args.weak_manifest.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("label") != "ABSENT":
                continue
            src = Path(r.get("abs_path") or "")
            if not src.exists():
                continue
            name = f"ABSENT_cand_{src.stem}.jpg"
            if name in seen:
                continue
            dst = crop_dir / name
            shutil.copy2(src, dst)
            seen.add(name)
            rec = dict(r)
            rec.update(
                {
                    "path": f"crops/{name}",
                    "abs_path": str(dst.resolve()),
                    "label": "ABSENT",
                    "weak": True,
                    "needs_human_audit": True,
                    "audit_status": "pending",
                    "bbox_definition": "action4_body_v1",
                    "schema_id": "action4_bb8_v1",
                }
            )
            manifest.append(rec)
            absent_n += 1
            if absent_n >= args.max_absent_seed:
                break

    # also pull weak PARTIAL as pending audit (limited)
    partial_n = 0
    if args.weak_manifest.exists():
        for line in args.weak_manifest.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("label") != "PRESENT_PARTIAL":
                continue
            src = Path(r.get("abs_path") or "")
            if not src.exists():
                continue
            name = f"PARTIAL_cand_{src.stem}.jpg"
            if name in seen:
                continue
            dst = crop_dir / name
            shutil.copy2(src, dst)
            seen.add(name)
            rec = dict(r)
            rec.update(
                {
                    "path": f"crops/{name}",
                    "abs_path": str(dst.resolve()),
                    "label": "PRESENT_PARTIAL",
                    "weak": True,
                    "needs_human_audit": True,
                    "audit_status": "pending",
                    "bbox_definition": "action4_body_v1",
                    "schema_id": "action4_bb8_v1",
                }
            )
            manifest.append(rec)
            partial_n += 1
            if partial_n >= 60:
                break

    (out / "manifest.jsonl").write_text(
        "\n".join(json.dumps(m, ensure_ascii=False) for m in manifest) + "\n"
    )
    counts = Counter(m["label"] for m in manifest)
    pending = sum(1 for m in manifest if m.get("needs_human_audit"))
    summary = {
        "purpose": "objectness_v1 after HUMAN schema sign-off",
        "counts": dict(counts),
        "n_total": len(manifest),
        "n_pending_audit": pending,
        "n_seed_no_audit": len(manifest) - pending,
        "next": "python scripts/05_test/audit_objectness_crops.py --manifest .../manifest.jsonl",
    }
    (out / "SUMMARY.json").write_text(json.dumps(summary, indent=2) + "\n")

    # contact sheet of pending only
    pending_items = [m for m in manifest if m.get("needs_human_audit")][:48]
    if pending_items:
        cells = []
        for m in pending_items:
            im = cv2.imread(m["abs_path"])
            if im is None:
                continue
            im = cv2.resize(im, (140, 140))
            cv2.putText(
                im,
                m["label"][:7],
                (4, 16),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (0, 255, 255),
                1,
            )
            cells.append(im)
        cols = 8
        while len(cells) % cols:
            cells.append(np.zeros((140, 140, 3), dtype=np.uint8))
        rows = [
            np.concatenate(cells[i : i + cols], axis=1)
            for i in range(0, len(cells), cols)
        ]
        sheet = np.concatenate(rows, axis=0)
        cv2.imwrite(str(out / "CONTACT_pending_audit.jpg"), sheet)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
