#!/usr/bin/env python3
from __future__ import annotations
import argparse, json
from pathlib import Path
import cv2, numpy as np

def main():
    p=argparse.ArgumentParser(); p.add_argument('--root',required=True); p.add_argument('--output',required=True); a=p.parse_args()
    root=Path(a.root); out=Path(a.output); out.mkdir(parents=True,exist_ok=True)
    m=json.loads((root/'source_renders/manifest.json').read_text()); W,H=m['resolution']; areas=[]; aspects=[]; bad=[]; neg=0
    positives=[]; negatives=[]
    for r in m['records']:
        neg += int(r['target_count']==0)
        for b in r['boxes_xyxy_norm']:
            x1,y1,x2,y2=b; areas.append((x2-x1)*(y2-y1)); aspects.append((x2-x1)*W/((y2-y1)*H))
            if min(b)<0 or max(b)>1 or x2<=x1 or y2<=y1: bad.append(r['scene'])
        (negatives if r['target_count']==0 else positives).append(r)
    chosen=positives[::max(1,len(positives)//12)][:12]+negatives[::max(1,len(negatives)//4)][:4]
    tiles=[]
    for r in chosen:
        im=cv2.imread(str(root/f"source_renders/images/{r['scene']}.png"))
        for b in r['boxes_xyxy_norm']:
            x1,y1,x2,y2=b; cv2.rectangle(im,(round(x1*W),round(y1*H)),(round(x2*W),round(y2*H)),(0,255,0),2)
        cv2.putText(im,f"{r['scene']}  target={r['target_count']}  {','.join(r['screen_modes'])}",(8,24),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),2)
        tiles.append(cv2.resize(im,(480,366)))
    while len(tiles)%4: tiles.append(np.zeros_like(tiles[0]))
    sheet=np.vstack([np.hstack(tiles[i:i+4]) for i in range(0,len(tiles),4)]); cv2.imwrite(str(out/'v3_annotated_contact_sheet.jpg'),sheet)
    report={'source_scenes':len(m['records']),'instances':len(areas),'negative_scenes':neg,'invalid_boxes':bad,'mean_area_fraction':float(np.mean(areas)),'area_range':[float(np.min(areas)),float(np.max(areas))],'mean_pixel_aspect':float(np.mean(aspects)),'pixel_aspect_range':[float(np.min(aspects)),float(np.max(aspects))]}
    (out/'v3_dataset_qa.json').write_text(json.dumps(report,indent=2)+'\n'); print(json.dumps(report))
if __name__=='__main__': main()
