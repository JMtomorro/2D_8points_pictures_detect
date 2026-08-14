#!/usr/bin/env python3
"""Train a reproducible CPU smoke detector from the same pretrained start."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from ultralytics import YOLO


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--data',required=True)
    parser.add_argument('--weights',required=True)
    parser.add_argument('--output',required=True)
    parser.add_argument('--name',required=True)
    parser.add_argument('--epochs',type=int,required=True)
    parser.add_argument('--imgsz',type=int,default=512)
    parser.add_argument('--device',default='0',help='Device visible inside CUDA_VISIBLE_DEVICES')
    args=parser.parse_args()
    model=YOLO(args.weights)
    result=model.train(
        data=args.data, epochs=args.epochs, imgsz=args.imgsz, batch=16, device=args.device,
        workers=2, cache=True, pretrained=True, optimizer='AdamW', lr0=0.0015,
        lrf=0.05, warmup_epochs=1.0, patience=0, seed=812, deterministic=True,
        project=args.output, name=args.name, exist_ok=True, plots=True, verbose=True,
        degrees=8.0, translate=0.10, scale=0.30, shear=2.0, perspective=0.0002,
        fliplr=0.5, flipud=0.0, hsv_h=0.02, hsv_s=0.35, hsv_v=0.25,
        mosaic=0.45, mixup=0.0, close_mosaic=2,
    )
    metrics={
        'save_dir':str(result.save_dir),
        'map50':float(result.results_dict.get('metrics/mAP50(B)',0)),
        'map50_95':float(result.results_dict.get('metrics/mAP50-95(B)',0)),
        'precision':float(result.results_dict.get('metrics/precision(B)',0)),
        'recall':float(result.results_dict.get('metrics/recall(B)',0)),
    }
    Path(args.output,f'{args.name}_summary.json').write_text(json.dumps(metrics,indent=2)+'\n')
    print('TRAIN_SUMMARY='+json.dumps(metrics))


if __name__=='__main__':
    main()
