#!/usr/bin/env python3
from __future__ import annotations
import argparse, json, shutil
from pathlib import Path

def main():
    p=argparse.ArgumentParser(); p.add_argument('--v3',required=True); p.add_argument('--v4',required=True); p.add_argument('--output',required=True); a=p.parse_args()
    out=Path(a.output); stats={}
    for tag,src in (('v3',Path(a.v3)/'dataset'),('v4',Path(a.v4)/'dataset')):
        for split in ('train','val'):
            n=0
            for image in sorted((src/f'images/{split}').glob('*.jpg')):
                label=src/f'labels/{split}/{image.stem}.txt'; stem=f'{tag}_{image.stem}'
                io=out/f'images/{split}/{stem}.jpg'; lo=out/f'labels/{split}/{stem}.txt'
                io.parent.mkdir(parents=True,exist_ok=True); lo.parent.mkdir(parents=True,exist_ok=True)
                shutil.copy2(image,io); shutil.copy2(label,lo); n+=1
            stats[f'{tag}_{split}']=n
    (out/'dataset.yaml').write_text(f"path: {out.resolve()}\ntrain: images/train\nval: images/val\nnames:\n  0: action4\n")
    stats['total_train']=sum(v for k,v in stats.items() if k.endswith('_train')); stats['total_val']=sum(v for k,v in stats.items() if k.endswith('_val'))
    stats['policy']='V3 and V4 are independently rendered; source-disjoint validation; real pixels absent'
    (out/'dataset_build_report.json').write_text(json.dumps(stats,indent=2)+'\n'); print(json.dumps(stats))
if __name__=='__main__': main()
