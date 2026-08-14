#!/usr/bin/env python3
"""Build scene-disjoint V3 train/val sets with train-only sensor variants."""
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
    x = cv2.getGaussianKernel(w, w * .60); y = cv2.getGaussianKernel(h, h * .60)
    mask = y @ x.T; mask /= mask.max()
    return np.clip(image.astype(np.float32) * ((1-strength)+strength*mask)[..., None], 0, 255).astype(np.uint8)


def sensor_variant(image, rng):
    arr = image.astype(np.float32) / 255.0
    arr = (arr - .5) * rng.uniform(.78, 1.04) + .5 + rng.uniform(-.08, .025)
    # Modest channel imbalance, blur and compression; geometry remains an independent render.
    arr[..., 0] *= rng.uniform(.88, 1.06); arr[..., 1] *= rng.uniform(.92, 1.04); arr[..., 2] *= rng.uniform(.94, 1.12)
    if rng.random() < .55:
        k = rng.choice((3, 5, 7, 9)); arr = cv2.blur(arr, (1, k))
    else:
        arr = cv2.GaussianBlur(arr, (0, 0), rng.uniform(.35, 1.15))
    arr += np.random.default_rng(rng.randrange(2**32)).normal(0, rng.uniform(.006, .026), arr.shape)
    out = np.clip(arr * 255, 0, 255).astype(np.uint8)
    return vignette(out, rng.uniform(.08, .30)), rng.randint(64, 90)


def emit(root, split, stem, image, label, quality):
    ip = root/f"images/{split}/{stem}.jpg"; lp = root/f"labels/{split}/{stem}.txt"
    ip.parent.mkdir(parents=True, exist_ok=True); lp.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(ip), image, [cv2.IMWRITE_JPEG_QUALITY, quality]); shutil.copy2(label, lp)


def main():
    p=argparse.ArgumentParser(); p.add_argument('--root',required=True); p.add_argument('--seed',type=int,default=81314); p.add_argument('--clean-only',action='store_true'); a=p.parse_args()
    root=Path(a.root); dataset=root/'dataset'; rng=random.Random(a.seed)
    manifest=json.loads((root/'source_renders/manifest.json').read_text())
    counts={'source_train':0,'source_val':0,'derived_train':0,'derived_val':0,'negative_source_train':0,'negative_source_val':0}
    for rec in manifest['records']:
        stem,split=rec['scene'],rec['split']; image=cv2.imread(str(root/f"source_renders/images/{stem}.png")); label=root/f"source_renders/labels/{stem}.txt"
        counts[f'source_{split}']+=1; counts[f'negative_source_{split}']+=int(rec['target_count']==0)
        emit(dataset,split,stem+'_clean',image,label,94); counts[f'derived_{split}']+=1
        if split=='train' and not a.clean_only:
            degraded,q=sensor_variant(image,rng); emit(dataset,split,stem+'_sensor',degraded,label,q); counts['derived_train']+=1
    (dataset/'dataset.yaml').write_text(f"path: {dataset.resolve()}\ntrain: images/train\nval: images/val\nnames:\n  0: action4\n")
    counts['policy']='each source scene is independently rendered; split before train-only sensor derivative; no real pixels'
    counts['clean_only']=a.clean_only
    (root/'dataset_build_report.json').write_text(json.dumps(counts,indent=2)+'\n'); print(json.dumps(counts))


if __name__=='__main__': main()
