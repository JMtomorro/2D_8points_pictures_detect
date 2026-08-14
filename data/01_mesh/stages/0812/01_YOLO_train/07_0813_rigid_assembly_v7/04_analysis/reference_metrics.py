#!/usr/bin/env python3
from __future__ import annotations
import argparse, json
from pathlib import Path
import cv2
import numpy as np

def metrics(crop):
    gray=cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY)
    edges=cv2.Canny(gray,60,140)
    return {
        'mean_gray':float(gray.mean()), 'std_gray':float(gray.std()),
        'dark_fraction_lt64':float(np.mean(gray<64)),
        'edge_fraction':float(np.mean(edges>0)),
        'aspect':float(crop.shape[1]/crop.shape[0]),
    }

def summarize(items):
    keys=items[0].keys()
    return {key:{'mean':float(np.mean([x[key] for x in items])),'min':float(np.min([x[key] for x in items])),'max':float(np.max([x[key] for x in items]))} for key in keys}

def real_crops(frames,gt):
    data=json.loads(Path(gt).read_text()); out=[]
    for frame_key,boxes in data['frames'].items():
        frame=cv2.imread(str(Path(frames)/f'f{int(frame_key):03d}.png'))
        for box in boxes:
            x1,y1,x2,y2=map(int,box); out.append(frame[y1:y2,x1:x2])
    return out

def synth_crops(images,labels,limit=80):
    out=[]
    for path in sorted(Path(images).glob('*')):
        if path.suffix.lower() not in {'.png','.jpg','.jpeg'}:
            continue
        im=cv2.imread(str(path)); h,w=im.shape[:2]; lp=Path(labels)/f'{path.stem}.txt'
        for line in lp.read_text().splitlines():
            _,cx,cy,bw,bh=map(float,line.split()); x1=max(0,int((cx-bw/2)*w)); y1=max(0,int((cy-bh/2)*h)); x2=min(w,int((cx+bw/2)*w)); y2=min(h,int((cy+bh/2)*h)); out.append(im[y1:y2,x1:x2])
            if len(out)>=limit:return out
    return out

def main():
    p=argparse.ArgumentParser(); p.add_argument('--frames',required=True); p.add_argument('--gt',required=True); p.add_argument('--synth-images',required=True); p.add_argument('--synth-labels',required=True); p.add_argument('--output',required=True); a=p.parse_args()
    real=[metrics(c) for c in real_crops(a.frames,a.gt)]; synth=[metrics(c) for c in synth_crops(a.synth_images,a.synth_labels)]
    result={'real_n':len(real),'synthetic_n':len(synth),'real':summarize(real),'synthetic':summarize(synth)}
    Path(a.output).write_text(json.dumps(result,indent=2)+'\n'); print(json.dumps(result,indent=2))
if __name__=='__main__':main()
