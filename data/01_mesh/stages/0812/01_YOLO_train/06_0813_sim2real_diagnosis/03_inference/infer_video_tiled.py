#!/usr/bin/env python3
"""Overlapping tiled inference for small Action4 instances; no real-data fitting."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import cv2, numpy as np, torch
from ultralytics import YOLO
from torchvision.ops import nms

def main():
    p=argparse.ArgumentParser(); p.add_argument('--weights',required=True); p.add_argument('--video',required=True); p.add_argument('--output',required=True)
    p.add_argument('--conf',type=float,default=.05); p.add_argument('--imgsz',type=int,default=640); p.add_argument('--device',default='0'); a=p.parse_args()
    out=Path(a.output); out.mkdir(parents=True,exist_ok=True); cap=cv2.VideoCapture(a.video); fps=cap.get(cv2.CAP_PROP_FPS); W=int(cap.get(3)); H=int(cap.get(4))
    writer=cv2.VideoWriter(str(out/'annotated.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),fps,(W,H)); model=YOLO(a.weights); frames=[]; samples=[]
    # Four overlapping crops cover the lower 72% where wrist-mounted cameras occur.
    tile_w=int(W*.62); tile_h=int(H*.72); ys=[int(H*.28)]; xs=[0,W-tile_w]
    tiles=[(x,y,x+tile_w,y+tile_h) for y in ys for x in xs]
    for idx in range(10**9):
        ok,im=cap.read()
        if not ok: break
        boxes=[]; scores=[]
        for x1,y1,x2,y2 in tiles:
            pred=model.predict(im[y1:y2,x1:x2],imgsz=a.imgsz,conf=a.conf,iou=.5,max_det=8,device=a.device,verbose=False)[0]
            if pred.boxes is None: continue
            for b,s in zip(pred.boxes.xyxy.cpu().numpy(),pred.boxes.conf.cpu().numpy()):
                boxes.append([float(b[0]+x1),float(b[1]+y1),float(b[2]+x1),float(b[3]+y1)]); scores.append(float(s))
        keep=nms(torch.tensor(boxes),torch.tensor(scores),.45).tolist() if boxes else []
        chosen=[{'xyxy':boxes[i],'confidence':scores[i]} for i in keep[:4]]; chosen.sort(key=lambda x:x['xyxy'][0]); frames.append({'frame':idx,'count':len(chosen),'boxes':chosen})
        canvas=im.copy()
        for b in chosen:
            x1,y1,x2,y2=map(round,b['xyxy']); cv2.rectangle(canvas,(x1,y1),(x2,y2),(0,255,0),2); cv2.putText(canvas,f"action4 {b['confidence']:.2f}",(x1,max(20,y1-5)),0,.55,(0,255,0),2)
        writer.write(canvas)
        if idx%60==0: samples.append(cv2.resize(canvas,(640,488)))
    cap.release(); writer.release(); counts=np.array([x['count'] for x in frames]); confs=[b['confidence'] for f in frames for b in f['boxes']]
    summary={'frames':len(frames),'fps':fps,'threshold':a.conf,'tiles':tiles,'frames_ge_1_fraction':float(np.mean(counts>=1)),'frames_eq_2_fraction':float(np.mean(counts==2)),'mean_detections_per_frame':float(np.mean(counts)),'mean_detection_confidence':float(np.mean(confs)) if confs else 0.0}
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n'); (out/'frame_predictions.json').write_text(json.dumps(frames,indent=2)+'\n')
    if samples: cv2.imwrite(str(out/'sample_contact_sheet.jpg'),np.hstack(samples))
    print('TILED_SUMMARY='+json.dumps(summary))
if __name__=='__main__': main()
