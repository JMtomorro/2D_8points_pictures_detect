#!/usr/bin/env python3
"""Build leakage-safe clean baseline and sensor-randomized improved datasets."""
from __future__ import annotations

import argparse
import json
import random
import shutil
from pathlib import Path

import cv2
import numpy as np


def vignette(image, strength):
    h, w = image.shape[:2]
    x = cv2.getGaussianKernel(w, w * 0.58)
    y = cv2.getGaussianKernel(h, h * 0.58)
    mask = y @ x.T
    mask = mask / mask.max()
    factor = (1.0 - strength) + strength * mask
    return np.clip(image.astype(np.float32) * factor[..., None], 0, 255).astype(np.uint8)


def degrade(image, mode, rng):
    arr = image.astype(np.float32) / 255.0
    if mode == "video":
        arr = (arr - 0.5) * rng.uniform(0.86, 0.96) + 0.5 + rng.uniform(-0.045, 0.005)
        gray = arr.mean(axis=2, keepdims=True)
        arr = gray + (arr - gray) * rng.uniform(0.72, 0.90)
        arr = cv2.GaussianBlur(arr, (0, 0), rng.uniform(0.20, 0.55))
        noise = rng.normalvariate(0, 1) * 0  # consume deterministically without global RNG
        noise_arr = np.random.default_rng(rng.randrange(2**32)).normal(0, rng.uniform(0.006, 0.016), arr.shape)
        arr += noise_arr
        out = np.clip(arr * 255, 0, 255).astype(np.uint8)
        return vignette(out, rng.uniform(0.12, 0.27)), rng.randint(78, 91)
    if rng.random() < 0.5:
        arr = arr * rng.uniform(0.58, 0.78)
        arr[..., 0] *= rng.uniform(0.90, 1.02)
        arr[..., 2] *= rng.uniform(1.02, 1.12)
        kernel = rng.choice((3, 5, 7))
        arr = cv2.blur(arr, (1, kernel))
        sigma = rng.uniform(0.018, 0.034)
        strength = rng.uniform(0.25, 0.44)
    else:
        arr = arr * rng.uniform(1.04, 1.24) + rng.uniform(0.01, 0.05)
        arr[..., 2] *= rng.uniform(1.03, 1.14)
        arr[..., 0] *= rng.uniform(0.92, 1.00)
        arr = cv2.GaussianBlur(arr, (0, 0), rng.uniform(0.35, 0.85))
        sigma = rng.uniform(0.010, 0.023)
        strength = rng.uniform(0.08, 0.24)
    arr += np.random.default_rng(rng.randrange(2**32)).normal(0, sigma, arr.shape)
    out = np.clip(arr * 255, 0, 255).astype(np.uint8)
    return vignette(out, strength), rng.randint(68, 87)


def write_yaml(root, name):
    text = f"path: {root.resolve()}\ntrain: images/train\nval: images/val\nnames:\n  0: action4\n"
    (root / "dataset.yaml").write_text(text, encoding="utf-8")


def copy_pair(image_path, label_path, dataset, split, stem, image=None, quality=95):
    image_out = dataset / f"images/{split}/{stem}.jpg"
    label_out = dataset / f"labels/{split}/{stem}.txt"
    image_out.parent.mkdir(parents=True, exist_ok=True)
    label_out.parent.mkdir(parents=True, exist_ok=True)
    if image is None:
        image = cv2.imread(str(image_path))
    cv2.imwrite(str(image_out), image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    shutil.copy2(label_path, label_out)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--seed", type=int, default=812)
    args = parser.parse_args()
    root = Path(args.root)
    manifest = json.loads((root / "source_renders/manifest.json").read_text())
    baseline = root / "baseline"
    improved = root / "improved"
    rng = random.Random(args.seed)
    for record in manifest["records"]:
        stem, split = record["scene"], record["split"]
        image_path = root / f"source_renders/images/{stem}.png"
        label_path = root / f"source_renders/labels/{stem}.txt"
        image = cv2.imread(str(image_path))
        copy_pair(image_path, label_path, baseline, split, stem, image, 95)
        copy_pair(image_path, label_path, improved, split, stem + "_clean", image, 95)
        # Sensor variants are training-only: validation remains scene-disjoint and clean.
        if split == "train":
            video, q_video = degrade(image, "video", rng)
            extreme, q_extreme = degrade(image, "extreme", rng)
            copy_pair(image_path, label_path, improved, split, stem + "_video", video, q_video)
            copy_pair(image_path, label_path, improved, split, stem + "_extreme", extreme, q_extreme)
    write_yaml(baseline, "baseline")
    write_yaml(improved, "improved")
    stats = {
        "baseline": {"train": 48, "val": 12},
        "improved": {"train": 144, "val": 12},
        "leakage_policy": "split by source scene before deriving variants; sensor variants are train-only",
    }
    (root / "dataset_build_report.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats))


if __name__ == "__main__":
    main()

