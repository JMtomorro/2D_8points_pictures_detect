#!/usr/bin/env python3
from __future__ import annotations
import argparse
from pathlib import Path
import cv2
import numpy as np

def main():
    p=argparse.ArgumentParser(); p.add_argument('--images',required=True); p.add_argument('--labels',required=True); p.add_argument('--output',required=True); p.add_argument('--limit',type=int,default=12); a=p.parse_args()
    images=Path(a.images); labels=Path(a.labels); crops=[]
    for path in sorted(images.glob('*')):
        if path.suffix.lower() not in {'.png','.jpg','.jpeg'}: continue
        im=cv2.imread(str(path)); h,w=im.shape[:2]; lp=labels/f'{path.stem}.txt'
        if not lp.exists(): continue
        for line in lp.read_text().splitlines():
            _,cx,cy,bw,bh=map(float,line.split()); x1=int((cx-bw/2)*w); y1=int((cy-bh/2)*h); x2=int((cx+bw/2)*w); y2=int((cy+bh/2)*h)
            pad=int(max(x2-x1,y2-y1)*.32); x1=max(0,x1-pad); y1=max(0,y1-pad); x2=min(w,x2+pad); y2=min(h,y2+pad)
            crop=im[y1:y2,x1:x2]
            if crop.size:
                tile=cv2.resize(crop,(256,192)); cv2.putText(tile,path.stem,(5,20),0,.52,(0,255,0),1,cv2.LINE_AA); crops.append(tile)
            if len(crops)>=a.limit: break
        if len(crops)>=a.limit: break
    rows=[]
    for i in range(0,len(crops),4):
        row=crops[i:i+4]
        while len(row)<4: row.append(np.zeros_like(crops[0]))
        rows.append(np.hstack(row))
    if not rows: raise RuntimeError('no labeled crops')
    cv2.imwrite(a.output,np.vstack(rows))

if __name__=='__main__': main()
