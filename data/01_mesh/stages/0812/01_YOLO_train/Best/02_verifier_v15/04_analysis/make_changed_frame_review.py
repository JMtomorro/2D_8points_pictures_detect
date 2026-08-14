#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def iou(a, b):
    x1,y1=max(a[0],b[0]),max(a[1],b[1]); x2,y2=min(a[2],b[2]),min(a[3],b[3])
    inter=max(0,x2-x1)*max(0,y2-y1)
    union=(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-inter
    return inter/max(union,1e-9)


def draw(image, boxes, color, tag, offset=0):
    for b in boxes:
        x1,y1,x2,y2=[round(v) for v in b["xyxy"]]
        cv2.rectangle(image,(x1,y1),(x2,y2),color,4)
        extra = f" p={b['verifier_probability']:.2f}" if "verifier_probability" in b else ""
        cv2.putText(image, tag+extra,(x1,max(30+offset,y1-8-offset)),cv2.FONT_HERSHEY_SIMPLEX,.75,color,2,cv2.LINE_AA)


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--video',required=True); ap.add_argument('--baseline',required=True); ap.add_argument('--verified',required=True); ap.add_argument('--output',required=True); a=ap.parse_args()
    baseline=json.loads(Path(a.baseline).read_text()); verified=json.loads(Path(a.verified).read_text())
    changed=[]
    for old,new in zip(baseline,verified):
        oo={x.get('wrist_roi_index'):x for x in old['boxes']}; nn={x.get('wrist_roi_index'):x for x in new['boxes']}
        if oo.keys()!=nn.keys() or any(iou(oo[k]['xyxy'],nn[k]['xyxy'])<.99 for k in oo.keys()&nn.keys()): changed.append(old['frame'])
    cap=cv2.VideoCapture(a.video); frames={}; wanted=set(changed); idx=0
    while wanted:
        ok,im=cap.read()
        if not ok:break
        if idx in wanted:frames[idx]=im.copy();wanted.remove(idx)
        idx+=1
    cap.release(); tiles=[]
    for frame_idx in changed:
        im=frames[frame_idx]
        old=baseline[frame_idx]['boxes']; new=verified[frame_idx]['boxes']
        draw(im,old,(20,30,230),'V13'); draw(im,new,(40,220,40),'V15',22)
        cv2.putText(im,f'frame {frame_idx}: red=V13 / green=verified',(20,40),cv2.FONT_HERSHEY_SIMPLEX,.85,(255,255,255),3,cv2.LINE_AA)
        tiles.append(cv2.resize(im,(640,488)))
    cols=4; rows=(len(tiles)+cols-1)//cols
    sheet=np.full((rows*488,cols*640,3),230,np.uint8)
    for i,im in enumerate(tiles):sheet[(i//cols)*488:(i//cols+1)*488,(i%cols)*640:(i%cols+1)*640]=im
    out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True);cv2.imwrite(str(out),sheet,[cv2.IMWRITE_JPEG_QUALITY,94])
    out.with_suffix('.json').write_text(json.dumps({'changed_frames':changed,'count':len(changed)},indent=2)+'\n')
    print({'changed_frames':len(changed),'output':str(out)})


if __name__=='__main__':main()
