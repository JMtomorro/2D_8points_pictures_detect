#!/usr/bin/env python3
"""Build V14 by mining garment false positives in synthetic-only V13 negatives.

The script has no real-video argument. It copies the V13 synthetic dataset and
derives zoomed empty-label hard negatives exclusively from its empty-label images.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def copy_base(base: Path, dataset: Path) -> dict:
    counts = {"train": 0, "val": 0}
    for split in counts:
        for kind in ("images", "labels"):
            (dataset / kind / split).mkdir(parents=True, exist_ok=True)
        for image in sorted((base / "images" / split).glob("*")):
            shutil.copy2(image, dataset / "images" / split / image.name)
            counts[split] += 1
        for label in sorted((base / "labels" / split).glob("*.txt")):
            shutil.copy2(label, dataset / "labels" / split / label.name)
    return counts


def empty_images(base: Path, split: str) -> list[Path]:
    output = []
    for image in sorted((base / "images" / split).glob("*")):
        label = base / "labels" / split / f"{image.stem}.txt"
        if label.exists() and not label.read_text(encoding="utf-8").strip():
            output.append(image)
    return output


def crop_bounds(width: int, height: int, cx: float, cy: float, scale: float) -> tuple[int, int, int, int]:
    crop_w = max(64, round(width * scale))
    crop_h = max(64, round(height * scale))
    x1 = int(np.clip(round(cx - crop_w / 2), 0, width - crop_w))
    y1 = int(np.clip(round(cy - crop_h / 2), 0, height - crop_h))
    return x1, y1, x1 + crop_w, y1 + crop_h


def sensor_variant(image: np.ndarray, rng: random.Random) -> tuple[np.ndarray, int]:
    if rng.random() < 0.55:
        image = cv2.GaussianBlur(image, (0, 0), rng.uniform(0.25, 0.90))
    array = image.astype(np.float32) / 255.0
    array = (array - 0.5) * rng.uniform(0.83, 1.06) + 0.5
    array *= rng.uniform(0.72, 1.02)
    array[..., 0] *= rng.uniform(0.90, 1.04)
    array[..., 1] *= rng.uniform(0.92, 1.03)
    array[..., 2] *= rng.uniform(0.96, 1.08)
    noise = np.random.default_rng(rng.randrange(2**32)).normal(0, rng.uniform(0.003, 0.012), array.shape)
    return np.clip((array + noise) * 255, 0, 255).astype(np.uint8), rng.randint(72, 90)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-dataset", required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="0")
    parser.add_argument("--seed", type=int, default=81641)
    parser.add_argument("--train-copies", type=int, default=2)
    parser.add_argument("--val-copies", type=int, default=1)
    parser.add_argument("--candidate-conf", type=float, default=0.001)
    args = parser.parse_args()
    base, output = Path(args.base_dataset), Path(args.output)
    dataset = output / "dataset"
    rng = random.Random(args.seed)
    base_counts = copy_base(base, dataset)
    source_by_split = {split: empty_images(base, split) for split in ("train", "val")}
    all_sources = source_by_split["train"] + source_by_split["val"]
    if not all_sources:
        raise RuntimeError("No empty-label synthetic source images found")

    model = YOLO(args.weights)
    predictions = model.predict(
        source=[str(path) for path in all_sources], conf=args.candidate_conf, imgsz=640,
        device=args.device, batch=32, max_det=8, verbose=False,
    )
    candidates = {}
    for path, result in zip(all_sources, predictions):
        boxes = []
        if result.boxes is not None:
            for xyxy, confidence in zip(result.boxes.xyxy.cpu().tolist(), result.boxes.conf.cpu().tolist()):
                boxes.append({"xyxy": xyxy, "confidence": float(confidence)})
        candidates[str(path)] = sorted(boxes, key=lambda item: item["confidence"], reverse=True)

    records, added = [], {"train": 0, "val": 0}
    for split in ("train", "val"):
        copies = args.train_copies if split == "train" else args.val_copies
        for source_index, source_path in enumerate(source_by_split[split]):
            image = cv2.imread(str(source_path))
            if image is None:
                raise RuntimeError(f"Could not read synthetic image: {source_path}")
            height, width = image.shape[:2]
            source_candidates = candidates[str(source_path)]
            for copy_index in range(copies):
                # First copy centres on the model's strongest synthetic FP. If none
                # exists, or for the second copy, focus the upper/central garment.
                if copy_index == 0 and source_candidates:
                    x1, y1, x2, y2 = source_candidates[0]["xyxy"]
                    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
                    focus = "model_false_positive"
                    candidate_confidence = source_candidates[0]["confidence"]
                else:
                    cx = width * rng.uniform(0.38, 0.62)
                    cy = height * rng.uniform(0.24, 0.48)
                    focus = "garment_collar_pocket_button_region"
                    candidate_confidence = None
                bounds = crop_bounds(width, height, cx, cy, rng.uniform(0.54, 0.82))
                bx1, by1, bx2, by2 = bounds
                crop = image[by1:by2, bx1:bx2]
                crop = cv2.resize(crop, (width, height), interpolation=cv2.INTER_CUBIC)
                crop, quality = sensor_variant(crop, rng)
                stem = f"v14_garment_hn_{split}_{source_index:04d}_{copy_index}"
                destination = dataset / "images" / split / f"{stem}.jpg"
                cv2.imwrite(str(destination), crop, [cv2.IMWRITE_JPEG_QUALITY, quality])
                (dataset / "labels" / split / f"{stem}.txt").write_text("", encoding="utf-8")
                records.append({
                    "scene": stem,
                    "split": split,
                    "target_count": 0,
                    "source_image": str(source_path),
                    "source_relative": str(source_path.relative_to(base)),
                    "source_sha256": sha256(source_path),
                    "crop_xyxy": list(bounds),
                    "focus": focus,
                    "candidate_confidence": candidate_confidence,
                    "derived_sha256": sha256(destination),
                    "real_pixel_policy": "synthetic V10/V13 image only",
                })
                added[split] += 1
    (dataset / "dataset.yaml").write_text(
        f"path: {dataset.resolve()}\ntrain: images/train\nval: images/val\nnames:\n  0: action4\n", encoding="utf-8"
    )
    report = {
        "base_counts": base_counts,
        "empty_synthetic_source_counts": {split: len(paths) for split, paths in source_by_split.items()},
        "garment_hardneg_added": added,
        "final_counts": {split: base_counts[split] + added[split] for split in base_counts},
        "candidate_conf": args.candidate_conf,
        "candidate_source_images_with_fp": sum(bool(candidates[str(path)]) for path in all_sources),
        "candidate_total_boxes": sum(len(candidates[str(path)]) for path in all_sources),
        "policy": "synthetic-only: every new image derives from an empty-label V10/V13 synthetic image; no real path accepted",
        "records": records,
    }
    (output / "dataset_build_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: report[key] for key in report if key != "records"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
