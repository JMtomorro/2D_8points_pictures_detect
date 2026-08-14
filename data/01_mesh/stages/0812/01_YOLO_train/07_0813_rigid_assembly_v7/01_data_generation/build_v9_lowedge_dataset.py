#!/usr/bin/env python3
"""Create controlled low-edge variants from V7 synthetic renders only."""
from __future__ import annotations

import argparse
import json
import random
import shutil
from pathlib import Path

import cv2
import numpy as np


def motion_kernel(size, angle):
    kernel = np.zeros((size, size), np.float32)
    kernel[size // 2, :] = 1.0
    matrix = cv2.getRotationMatrix2D((size / 2 - .5, size / 2 - .5), angle, 1.0)
    kernel = cv2.warpAffine(kernel, matrix, (size, size))
    return kernel / max(kernel.sum(), 1e-6)


def boxes_from_label(path, width, height):
    result = []
    for line in path.read_text().splitlines():
        _, cx, cy, bw, bh = map(float, line.split())
        result.append((max(0, int((cx-bw/2)*width)), max(0, int((cy-bh/2)*height)),
                       min(width, int((cx+bw/2)*width)), min(height, int((cy+bh/2)*height))))
    return result


def lowedge(image, boxes, rng):
    result = image.copy().astype(np.float32)
    # Reduce local synthetic material contrast while retaining the rigid silhouette.
    for x1, y1, x2, y2 in boxes:
        roi = result[y1:y2, x1:x2]
        if roi.size == 0:
            continue
        mean = roi.mean(axis=(0, 1), keepdims=True)
        roi[:] = (roi - mean) * rng.uniform(.42, .68) + mean
    result = np.clip(result, 0, 255).astype(np.uint8)
    h, w = result.shape[:2]
    scale = rng.uniform(.52, .76)
    small = cv2.resize(result, (int(w*scale), int(h*scale)), interpolation=cv2.INTER_AREA)
    result = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    size = rng.choice((3, 5, 7))
    result = cv2.filter2D(result, -1, motion_kernel(size, rng.uniform(-75, 75)))
    arr = result.astype(np.float32) / 255.0
    arr = (arr - .5) * rng.uniform(.72, .92) + .5 + rng.uniform(-.08, .01)
    arr += np.random.default_rng(rng.randrange(2**32)).normal(0, rng.uniform(.008, .022), arr.shape)
    return np.clip(arr * 255, 0, 255).astype(np.uint8)


def emit(root, split, stem, image, label, quality):
    ip = root/f'images/{split}/{stem}.jpg'; lp = root/f'labels/{split}/{stem}.txt'
    ip.parent.mkdir(parents=True, exist_ok=True); lp.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(ip), image, [cv2.IMWRITE_JPEG_QUALITY, quality]); shutil.copy2(label, lp)


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--source-root',required=True); parser.add_argument('--output',required=True); parser.add_argument('--seed',type=int,default=81490); args=parser.parse_args()
    source=Path(args.source_root); output=Path(args.output); dataset=output/'dataset'; rng=random.Random(args.seed)
    manifest=json.loads((source/'source_renders/manifest.json').read_text())
    counts={'source_train':0,'source_val':0,'derived_train':0,'derived_val':0}
    for rec in manifest['records']:
        stem,split=rec['scene'],rec['split']; image=cv2.imread(str(source/f'source_renders/images/{stem}.png')); label=source/f'source_renders/labels/{stem}.txt'
        counts[f'source_{split}']+=1
        emit(dataset,split,stem+'_clean',image,label,94); counts[f'derived_{split}']+=1
        if split=='train':
            boxes=boxes_from_label(label,image.shape[1],image.shape[0])
            for suffix in ('lowedge_a','lowedge_b'):
                emit(dataset,split,stem+'_'+suffix,lowedge(image,boxes,rng),label,rng.randint(55,82)); counts['derived_train']+=1
    (dataset/'dataset.yaml').write_text(f'path: {dataset.resolve()}\ntrain: images/train\nval: images/val\nnames:\n  0: action4\n')
    counts['policy']='V7 synthetic renders only; split before derivatives; no real pixels'
    (output/'dataset_build_report.json').write_text(json.dumps(counts,indent=2)+'\n'); print(json.dumps(counts))


if __name__=='__main__': main()
