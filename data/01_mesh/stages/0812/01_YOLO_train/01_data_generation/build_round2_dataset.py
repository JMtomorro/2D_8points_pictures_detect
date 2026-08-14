#!/usr/bin/env python3
"""Combine round-1 data with wide-pose/hard-negative round-2 scenes."""
from __future__ import annotations

import argparse
import json
import random
import shutil
from pathlib import Path

import cv2

# Reuse the deterministic sensor degradation implementation.
from build_dataset_variants import degrade


def emit(dataset, split, stem, image, label, quality=92):
    image_out=dataset/f"images/{split}/{stem}.jpg"; label_out=dataset/f"labels/{split}/{stem}.txt"
    image_out.parent.mkdir(parents=True,exist_ok=True); label_out.parent.mkdir(parents=True,exist_ok=True)
    cv2.imwrite(str(image_out),image,[cv2.IMWRITE_JPEG_QUALITY,quality]); shutil.copy2(label,label_out)


def main():
    p=argparse.ArgumentParser(); p.add_argument('--round1',required=True); p.add_argument('--round2',required=True); p.add_argument('--output',required=True); p.add_argument('--seed',type=int,default=813); a=p.parse_args()
    r1,r2,out=Path(a.round1),Path(a.round2),Path(a.output); rng=random.Random(a.seed)
    # Keep every existing round-1 improved pair, including its scene-disjoint validation.
    for split in ('train','val'):
        for image in sorted((r1/f'improved/images/{split}').glob('*.jpg')):
            label=r1/f'improved/labels/{split}/{image.stem}.txt'; emit(out,split,'r1_'+image.stem,cv2.imread(str(image)),label,95)
    manifest=json.loads((r2/'source_renders/manifest.json').read_text())
    for rec in manifest['records']:
        stem,split=rec['scene'],rec['split']; image_path=r2/f'source_renders/images/{stem}.png'; label=r2/f'source_renders/labels/{stem}.txt'; image=cv2.imread(str(image_path))
        emit(out,split,'r2_'+stem+'_clean',image,label,95)
        if split=='train':
            video,q=degrade(image,'video',rng); emit(out,split,'r2_'+stem+'_video',video,label,q)
            extreme,q=degrade(image,'extreme',rng); emit(out,split,'r2_'+stem+'_extreme',extreme,label,q)
    (out/'dataset.yaml').write_text(f"path: {out.resolve()}\ntrain: images/train\nval: images/val\nnames:\n  0: action4\n")
    stats={s:len(list((out/f'images/{s}').glob('*.jpg'))) for s in ('train','val')}
    stats['policy']='round1 sensor set + round2 wide poses and empty-label hard negatives; all variants split by source scene'
    (out/'dataset_build_report.json').write_text(json.dumps(stats,indent=2)+'\n'); print(json.dumps(stats))


if __name__=='__main__': main()
