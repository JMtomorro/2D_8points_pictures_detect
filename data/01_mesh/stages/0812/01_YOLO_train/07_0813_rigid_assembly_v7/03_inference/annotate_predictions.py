#!/usr/bin/env python3
from __future__ import annotations
import argparse, json
from pathlib import Path
import cv2
import numpy as np

def main():
    p=argparse.ArgumentParser(); p.add_argument('--video',required=True); p.add_argument('--predictions',required=True); p.add_argument('--output',required=True); a=p.parse_args()
    out=Path(a.output); out.mkdir(parents=True,exist_ok=True); frames=json.loads(Path(a.predictions).read_text()); cap=cv2.VideoCapture(a.video); fps=cap.get(cv2.CAP_PROP_FPS); w,h=int(cap.get(3)),int(cap.get(4)); writer=cv2.VideoWriter(str(out/'annotated.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),fps,(w,h)); samples=[]; index=0
    while True:
        ok,image=cap.read()
        if not ok: break
        rec=frames[index]
        for roi in rec.get('wrist_rois',[]): cv2.rectangle(image,(roi[0],roi[1]),(roi[2],roi[3]),(255,160,0),1)
        for det in rec['boxes']:
            x1,y1,x2,y2=map(round,det['xyxy']); source=det.get('source_model','?'); cv2.rectangle(image,(x1,y1),(x2,y2),(0,255,0),2); cv2.putText(image,f'action4 m{source} {det["confidence"]:.2f}',(x1,max(20,y1-5)),0,.5,(0,255,0),2)
        writer.write(image)
        if index%60==0: samples.append(cv2.resize(image,(640,488)))
        index+=1
    cap.release(); writer.release()
    if samples: cv2.imwrite(str(out/'sample_contact_sheet.jpg'),np.hstack(samples))
    print({'frames':index,'output':str(out/'annotated.mp4')})

if __name__=='__main__': main()

