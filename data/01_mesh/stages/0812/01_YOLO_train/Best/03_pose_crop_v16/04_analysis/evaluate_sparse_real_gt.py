#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def iou(a,b):
    x1,y1=max(a[0],b[0]),max(a[1],b[1]); x2,y2=min(a[2],b[2]),min(a[3],b[3])
    inter=max(0,x2-x1)*max(0,y2-y1)
    union=(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-inter
    return inter/max(union,1e-9)


def match(gt,pred,threshold):
    pairs=sorted(((iou(g,p),gi,pi) for gi,g in enumerate(gt) for pi,p in enumerate(pred)),reverse=True)
    used_g=set(); used_p=set(); hits=[]
    for score,gi,pi in pairs:
        if score<threshold: break
        if gi not in used_g and pi not in used_p:
            used_g.add(gi); used_p.add(pi); hits.append(score)
    return len(hits),len(pred)-len(hits),len(gt)-len(hits),hits


def main():
    p=argparse.ArgumentParser(); p.add_argument('--gt',required=True); p.add_argument('--predictions',required=True); p.add_argument('--output',required=True); p.add_argument('--frames-dir',required=True); p.add_argument('--iou',type=float,default=.3); a=p.parse_args()
    gt=json.loads(Path(a.gt).read_text()); preds=json.loads(Path(a.predictions).read_text()); by_frame={int(x['frame']):x for x in preds}
    tp=fp=fn=0; hits=[]; details={}; tiles=[]; out=Path(a.output); out.parent.mkdir(parents=True,exist_ok=True)
    for frame_s,boxes_gt in gt['frames'].items():
        frame=int(frame_s); boxes_pred=[x['xyxy'] for x in by_frame[frame]['boxes']]
        t,f,n,scores=match(boxes_gt,boxes_pred,a.iou); tp+=t; fp+=f; fn+=n; hits+=scores
        details[frame_s]={'gt':boxes_gt,'predictions':by_frame[frame]['boxes'],'tp':t,'fp':f,'fn':n,'matched_ious':scores}
        image=cv2.imread(str(Path(a.frames_dir)/f'f{frame:03d}.png'))
        for box in boxes_gt: cv2.rectangle(image,(box[0],box[1]),(box[2],box[3]),(0,255,0),3)
        for box in boxes_pred:
            b=[round(x) for x in box]; cv2.rectangle(image,(b[0],b[1]),(b[2],b[3]),(0,0,255),2)
        cv2.putText(image,f'frame {frame}: GT green / prediction red',(20,35),cv2.FONT_HERSHEY_SIMPLEX,.8,(255,255,255),2)
        tiles.append(cv2.resize(image,(640,488)))
    report={'iou_threshold':a.iou,'gt_instances':tp+fn,'predictions':tp+fp,'tp':tp,'fp':fp,'fn':fn,'precision':tp/max(tp+fp,1),'recall':tp/max(tp+fn,1),'f1':2*tp/max(2*tp+fp+fn,1),'mean_matched_iou':float(np.mean(hits)) if hits else 0.0,'details':details,'limitation':'Micro evaluation: 4 manually boxed frames only; not an unbiased full-video benchmark.'}
    out.write_text(json.dumps(report,indent=2)+'\n'); cv2.imwrite(str(out.with_name(out.stem+'_annotated.jpg')),np.vstack([np.hstack(tiles[:2]),np.hstack(tiles[2:])]))
    print(json.dumps({k:report[k] for k in ('tp','fp','fn','precision','recall','f1','mean_matched_iou')}))


if __name__=='__main__': main()
