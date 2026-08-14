#!/usr/bin/env python3
"""Run Action4 detection on a video and report no-GT temporal proxy metrics."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO


def iou(a,b):
    x1,y1=max(a[0],b[0]),max(a[1],b[1]); x2,y2=min(a[2],b[2]),min(a[3],b[3])
    inter=max(0,x2-x1)*max(0,y2-y1)
    return inter/(max(1e-9,(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-inter))


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--weights',required=True); p.add_argument('--video',required=True)
    p.add_argument('--output',required=True); p.add_argument('--conf',type=float,default=.10)
    p.add_argument('--imgsz',type=int,default=640)
    p.add_argument('--device',default='0',help='Device visible inside CUDA_VISIBLE_DEVICES')
    args=p.parse_args(); out=Path(args.output); out.mkdir(parents=True,exist_ok=True)
    cap=cv2.VideoCapture(args.video); fps=cap.get(cv2.CAP_PROP_FPS); w=int(cap.get(3)); h=int(cap.get(4))
    writer=cv2.VideoWriter(str(out/'annotated.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),fps,(w,h))
    model=YOLO(args.weights); frames=[]; samples=[]; prev={}
    idx=0
    while True:
        ok,frame=cap.read()
        if not ok: break
        pred=model.predict(frame,imgsz=args.imgsz,conf=args.conf,iou=.5,max_det=4,device=args.device,verbose=False)[0]
        boxes=[]
        if pred.boxes is not None:
            xyxy=pred.boxes.xyxy.cpu().numpy(); confs=pred.boxes.conf.cpu().numpy()
            for box,score in zip(xyxy,confs): boxes.append({'xyxy':[float(x) for x in box], 'confidence':float(score)})
        boxes.sort(key=lambda x:(x['xyxy'][0]+x['xyxy'][2])/2)
        continuity=[]
        for side,box in enumerate(boxes[:2]):
            if side in prev: continuity.append(iou(prev[side],box['xyxy']))
            prev[side]=box['xyxy']
        frames.append({'frame':idx,'count':len(boxes),'boxes':boxes,'mean_prev_iou':float(np.mean(continuity)) if continuity else None})
        canvas=pred.plot(line_width=2,font_size=.7)
        writer.write(canvas)
        if idx % max(1,round(fps*2)) == 0: samples.append(canvas)
        idx+=1
    cap.release(); writer.release()
    counts=np.array([x['count'] for x in frames]); confs=[b['confidence'] for f in frames for b in f['boxes']]
    continuity=[f['mean_prev_iou'] for f in frames if f['mean_prev_iou'] is not None]
    summary={
        'has_ground_truth':False,
        'metric_note':'Proxy only: smoke video has no manual boxes; expected count is visually two Action4 units for nearly all frames.',
        'frames':len(frames),'fps':fps,'threshold':args.conf,
        'frames_ge_1_fraction':float(np.mean(counts>=1)),
        'frames_eq_2_fraction':float(np.mean(counts==2)),
        'mean_detections_per_frame':float(np.mean(counts)),
        'mean_detection_confidence':float(np.mean(confs)) if confs else 0.0,
        'mean_consecutive_iou_proxy':float(np.mean(continuity)) if continuity else 0.0,
    }
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    (out/'frame_predictions.json').write_text(json.dumps(frames,indent=2)+'\n')
    if samples:
        thumbs=[cv2.resize(x,(640,488)) for x in samples]
        while len(thumbs)%4: thumbs.append(np.zeros_like(thumbs[0]))
        sheet=np.vstack([np.hstack(thumbs[i:i+4]) for i in range(0,len(thumbs),4)])
        cv2.imwrite(str(out/'sample_contact_sheet.jpg'),sheet)
    print('INFER_SUMMARY='+json.dumps(summary))


if __name__=='__main__': main()
