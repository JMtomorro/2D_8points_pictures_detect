#!/usr/bin/env python3
"""Derive strong sensor-domain variants from independently rendered V5 scenes.

All inputs are synthetic renders. Real frames and labels are never read.
Train/validation are split at source-scene level by the renderer manifest.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import shutil
from pathlib import Path

import cv2
import numpy as np


def motion_kernel(size: int, angle: float) -> np.ndarray:
    kernel = np.zeros((size, size), np.float32)
    kernel[size // 2, :] = 1.0
    matrix = cv2.getRotationMatrix2D((size / 2 - .5, size / 2 - .5), angle, 1.0)
    kernel = cv2.warpAffine(kernel, matrix, (size, size))
    return kernel / max(kernel.sum(), 1e-6)


def yolo_boxes(label: Path, width: int, height: int) -> list[tuple[int, int, int, int]]:
    boxes = []
    for line in label.read_text().splitlines():
        _, cx, cy, bw, bh = map(float, line.split())
        boxes.append((
            max(0, int((cx - bw / 2) * width)), max(0, int((cy - bh / 2) * height)),
            min(width, int((cx + bw / 2) * width)), min(height, int((cy + bh / 2) * height)),
        ))
    return boxes


def local_target_randomization(image: np.ndarray, boxes, rng: random.Random) -> np.ndarray:
    result = image.copy()
    for x1, y1, x2, y2 in boxes:
        if x2 <= x1 or y2 <= y1:
            continue
        roi = result[y1:y2, x1:x2].astype(np.float32)
        mean = roi.mean(axis=(0, 1), keepdims=True)
        roi = (roi - mean) * rng.uniform(.22, .72) + mean
        roi *= rng.uniform(.42, .88)
        if rng.random() < .7:
            kernel = rng.choice((3, 5, 7, 9))
            roi = cv2.GaussianBlur(roi, (kernel, kernel), 0)
        # Synthetic reflection/occlusion, capped below one quarter of target.
        if rng.random() < .75:
            h, w = roi.shape[:2]
            overlay = roi.copy()
            rx1 = rng.randrange(max(1, int(w * .70))); ry1 = rng.randrange(max(1, int(h * .70)))
            rx2 = min(w, rx1 + max(2, int(w * rng.uniform(.10, .30))))
            ry2 = min(h, ry1 + max(2, int(h * rng.uniform(.08, .24))))
            shade = rng.choice((rng.uniform(12, 48), rng.uniform(115, 210)))
            overlay[ry1:ry2, rx1:rx2] = shade
            roi = cv2.addWeighted(roi, .68, overlay, .32, 0)
        result[y1:y2, x1:x2] = np.clip(roi, 0, 255).astype(np.uint8)
    return result


def border_decoys(image: np.ndarray, boxes, rng: random.Random) -> np.ndarray:
    result = image.copy(); height, width = result.shape[:2]
    if rng.random() < .72:
        side = rng.choice(("left", "right")); bar_w = rng.randint(5, 34)
        x1, x2 = (0, bar_w) if side == "left" else (width - bar_w, width)
        y1 = rng.randint(int(height * .15), int(height * .70)); y2 = min(height, y1 + rng.randint(45, 190))
        color = rng.randint(0, 35); result[y1:y2, x1:x2] = color
    return result


def strong_sensor(image: np.ndarray, boxes, rng: random.Random, severe: bool) -> np.ndarray:
    result = local_target_randomization(image, boxes, rng)
    result = border_decoys(result, boxes, rng)
    h, w = result.shape[:2]
    scale = rng.uniform(.42, .70) if severe else rng.uniform(.62, .86)
    small = cv2.resize(result, (max(16, int(w * scale)), max(16, int(h * scale))), interpolation=cv2.INTER_AREA)
    result = cv2.resize(small, (w, h), interpolation=rng.choice((cv2.INTER_LINEAR, cv2.INTER_CUBIC)))
    kernel_size = rng.choice((5, 7, 9, 11, 13)) if severe else rng.choice((3, 5, 7))
    result = cv2.filter2D(result, -1, motion_kernel(kernel_size, rng.uniform(-85, 85)))
    arr = result.astype(np.float32) / 255.0
    gamma = rng.uniform(.72, 1.55); arr = np.power(np.clip(arr, 0, 1), gamma)
    arr = (arr - .5) * rng.uniform(.55, .92) + .5 + rng.uniform(-.16, .02)
    arr[..., 0] *= rng.uniform(.92, 1.15); arr[..., 1] *= rng.uniform(.88, 1.04); arr[..., 2] *= rng.uniform(.78, 1.02)
    sigma = rng.uniform(.018, .050) if severe else rng.uniform(.008, .028)
    noise = np.random.default_rng(rng.randrange(2**32)).normal(0, sigma, arr.shape)
    result = np.clip((arr + noise) * 255, 0, 255).astype(np.uint8)
    return result


def emit(root: Path, split: str, stem: str, image: np.ndarray, label: Path, quality: int):
    ip = root / f"images/{split}/{stem}.jpg"; lp = root / f"labels/{split}/{stem}.txt"
    ip.parent.mkdir(parents=True, exist_ok=True); lp.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(ip), image, [cv2.IMWRITE_JPEG_QUALITY, quality]); shutil.copy2(label, lp)


def main():
    p=argparse.ArgumentParser(); p.add_argument('--source-root',required=True); p.add_argument('--output',required=True); p.add_argument('--seed',type=int,default=81360); a=p.parse_args()
    source=Path(a.source_root); output=Path(a.output); dataset=output/'dataset'; rng=random.Random(a.seed)
    manifest=json.loads((source/'source_renders/manifest.json').read_text()); counts={'source_train':0,'source_val':0,'derived_train':0,'derived_val':0}
    for rec in manifest['records']:
        stem, split = rec['scene'], rec['split']; image=cv2.imread(str(source/f'source_renders/images/{stem}.png')); label=source/f'source_renders/labels/{stem}.txt'
        h,w=image.shape[:2]; boxes=yolo_boxes(label,w,h); counts[f'source_{split}']+=1
        if split == 'val':
            emit(dataset,split,stem+'_clean',image,label,95); counts['derived_val']+=1; continue
        emit(dataset,split,stem+'_clean',image,label,94); counts['derived_train']+=1
        for variant, severe in (("strong",False),("severe",True),("severe_b",True)):
            transformed=strong_sensor(image,boxes,rng,severe); emit(dataset,split,stem+'_'+variant,transformed,label,rng.randint(30,72)); counts['derived_train']+=1
    (dataset/'dataset.yaml').write_text(f"path: {dataset.resolve()}\ntrain: images/train\nval: images/val\nnames:\n  0: action4\n")
    counts['policy']='synthetic renders only; source-scene split before derivatives; real pixels never read'
    (output/'dataset_build_report.json').write_text(json.dumps(counts,indent=2)+'\n'); print(json.dumps(counts))

if __name__=='__main__': main()
