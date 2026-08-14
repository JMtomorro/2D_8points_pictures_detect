#!/usr/bin/env python3
"""Audit V18 count, split isolation, labels, scale coverage and hard negatives."""

import argparse
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np


EDGES = ((0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6),
         (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7))


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--expected-count", type=int, default=6000)
    parser.add_argument("--expected-negative-fraction", type=float, default=0.10)
    return parser.parse_args()


def contact_sheet(rows, root, path, draw_gt):
    selected = rows[:25]
    if not selected:
        return
    tiles = []
    for row in selected:
        image = cv2.imread(str(root / row["crop_image"]))
        if draw_gt:
            points = np.rint(np.asarray(row["corners_2d_crop"])).astype(int)
            for a, b in EDGES:
                cv2.line(image, tuple(points[a]), tuple(points[b]), (0, 230, 255), 1, cv2.LINE_AA)
        label = row["negative_type"] or f"pos tf={row['target_fraction_bucket']:.2f}"
        cv2.rectangle(image, (0, 0), (image.shape[1], 20), (0, 0, 0), -1)
        cv2.putText(image, label, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                    (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(image)
    h, w = tiles[0].shape[:2]
    sheet = np.zeros((h * 5, w * 5, 3), dtype=np.uint8)
    for index, image in enumerate(tiles):
        sheet[index // 5 * h:(index // 5 + 1) * h,
              index % 5 * w:(index % 5 + 1) * w] = image
    cv2.imwrite(str(path), sheet)


def round_robin_categories(records):
    groups = {}
    for row in records:
        groups.setdefault(row["negative_type"] or str(row["target_fraction_bucket"]), []).append(row)
    selected = []
    while len(selected) < 25 and any(groups.values()):
        for key in sorted(groups):
            if groups[key] and len(selected) < 25:
                selected.append(groups[key].pop(len(selected) % len(groups[key])))
    return selected


def main():
    args = parse_args()
    records = [json.loads(line) for line in (args.dataset / "manifest.jsonl").read_text().splitlines()
               if line.strip()]
    errors = []
    if len(records) != args.expected_count:
        errors.append(f"count {len(records)} != {args.expected_count}")
    negatives = [row for row in records if row["negative"]]
    positives = [row for row in records if not row["negative"]]
    negative_fraction = len(negatives) / max(1, len(records))
    if abs(negative_fraction - args.expected_negative_fraction) > 1e-9:
        errors.append(f"negative fraction {negative_fraction}")
    train_frames = {row["frame_id"] for row in records if row["split"] == "train"}
    val_frames = {row["frame_id"] for row in records if row["split"] == "val"}
    if train_frames & val_frames:
        errors.append("source frame leakage between train and val")
    paths = [row["crop_image"] for row in records]
    if len(paths) != len(set(paths)):
        errors.append("duplicate crop paths")
    missing = [path for path in paths if not (args.dataset / path).is_file()]
    if missing:
        errors.append(f"missing crop files: {len(missing)}")
    invalid_positive = sum(
        row["corner_id_policy"] != "fixed_0_to_7"
        or sum(bool(value) for value in row["supervision_mask"]) != 8
        or not np.isfinite(np.asarray(row["corners_2d_crop"], dtype=float)).all()
        for row in positives
    )
    invalid_negative = sum(
        row["object_present"] != 0
        or any(row["supervision_mask"])
        or row["negative_type"] not in {"mount_only", "near_context", "garment_background"}
        for row in negatives
    )
    if invalid_positive:
        errors.append(f"invalid positives: {invalid_positive}")
    if invalid_negative:
        errors.append(f"invalid negatives: {invalid_negative}")
    category_counts = Counter(row["negative_type"] for row in negatives)
    if any(category_counts[name] == 0 for name in ("mount_only", "near_context", "garment_background")):
        errors.append("a hard-negative category is empty")
    scale_counts = Counter(str(row["target_fraction_bucket"]) for row in positives)
    if len(scale_counts) != 5:
        errors.append(f"scale bucket count {len(scale_counts)} != 5")

    qa_dir = args.dataset / "audit"
    qa_dir.mkdir(exist_ok=True)
    contact_sheet(round_robin_categories(positives), args.dataset,
                  qa_dir / "positive_contact_sheet.jpg", True)
    contact_sheet(round_robin_categories(negatives), args.dataset,
                  qa_dir / "hard_negative_contact_sheet.jpg", False)
    report = {
        "status": "pass" if not errors else "fail", "errors": errors,
        "records": len(records), "positive": len(positives), "negative": len(negatives),
        "negative_fraction": negative_fraction,
        "split_counts": dict(Counter(row["split"] for row in records)),
        "train_source_frames": len(train_frames), "val_source_frames": len(val_frames),
        "source_frame_overlap": len(train_frames & val_frames),
        "negative_type_counts": dict(category_counts),
        "positive_scale_bucket_counts": dict(scale_counts),
        "invalid_positive": invalid_positive, "invalid_negative": invalid_negative,
        "missing_files": len(missing), "fixed_corner_ids": True,
    }
    (qa_dir / "audit.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
