#!/usr/bin/env python3
"""Build a synthetic-only low-optics continuation set from scene-disjoint V10 renders."""
from __future__ import annotations

import argparse
import json
import random
import shutil
from pathlib import Path

import cv2
import numpy as np


def motion_blur(image: np.ndarray, length: int, angle_deg: float) -> np.ndarray:
    kernel = np.zeros((length, length), np.float32)
    kernel[length // 2, :] = 1.0
    matrix = cv2.getRotationMatrix2D((length / 2 - .5, length / 2 - .5), angle_deg, 1.0)
    kernel = cv2.warpAffine(kernel, matrix, (length, length))
    kernel /= max(float(kernel.sum()), 1e-9)
    return cv2.filter2D(image, -1, kernel)


def low_optics(image: np.ndarray, rng: random.Random) -> tuple[np.ndarray, int]:
    """Approximate the real video's dark, low-edge small-target imaging pipeline."""
    h, w = image.shape[:2]
    scale = rng.uniform(.62, .86)
    small = cv2.resize(image, (max(2, round(w * scale)), max(2, round(h * scale))), interpolation=cv2.INTER_AREA)
    out = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    if rng.random() < .50:
        out = motion_blur(out, rng.choice((3, 5, 7)), rng.uniform(-85, 85))
    else:
        out = cv2.GaussianBlur(out, (0, 0), rng.uniform(.55, 1.20))

    arr = out.astype(np.float32) / 255.0
    contrast = rng.uniform(.78, .94)
    arr = (arr - .5) * contrast + .5
    arr *= rng.uniform(.54, .66)
    arr[..., 0] *= rng.uniform(.88, 1.03)
    arr[..., 1] *= rng.uniform(.91, 1.02)
    arr[..., 2] *= rng.uniform(.96, 1.10)
    noise = np.random.default_rng(rng.randrange(2**32)).normal(0, rng.uniform(.006, .018), arr.shape)
    arr += noise
    out = np.clip(arr * 255, 0, 255).astype(np.uint8)
    return out, rng.randint(66, 84)


def emit(root: Path, split: str, stem: str, image: np.ndarray, label: Path, quality: int) -> None:
    image_path = root / f"images/{split}/{stem}.jpg"
    label_path = root / f"labels/{split}/{stem}.txt"
    image_path.parent.mkdir(parents=True, exist_ok=True)
    label_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(image_path), image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    shutil.copy2(label, label_path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--seed", type=int, default=81315)
    parser.add_argument("--negative-copies", type=int, default=1)
    args = parser.parse_args()
    source = Path(args.source_root)
    output = Path(args.output_root)
    dataset = output / "dataset"
    rng = random.Random(args.seed)
    manifest = json.loads((source / "source_renders/manifest.json").read_text())
    counts = {"train": 0, "val": 0, "negative_train": 0, "negative_val": 0}

    for record in manifest["records"]:
        stem = record["scene"]
        split = record["split"]
        image = cv2.imread(str(source / f"source_renders/images/{stem}.png"))
        label = source / f"source_renders/labels/{stem}.txt"
        copies = args.negative_copies if split == "train" and record["target_count"] == 0 else 1
        for copy_index in range(copies):
            degraded, quality = low_optics(image, rng)
            suffix = f"_lowoptics_n{copy_index}" if copies > 1 else "_lowoptics"
            emit(dataset, split, stem + suffix, degraded, label, quality)
            counts[split] += 1
        counts[f"negative_{split}"] += int(record["target_count"] == 0)

    (dataset / "dataset.yaml").write_text(
        f"path: {dataset.resolve()}\ntrain: images/train\nval: images/val\nnames:\n  0: action4\n"
    )
    report = {
        **counts,
        "source": str(source),
        "policy": "synthetic renders only; scene-disjoint split inherited before degradation; screen-on source semantics retained",
        "purpose": "low-resolution, low-contrast, dark, blurred continuation after clear-screen curriculum",
        "negative_copies": args.negative_copies,
    }
    (output / "dataset_build_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
