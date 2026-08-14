#!/usr/bin/env python3
"""Train a reproducible Action4 detector on synthetic-only V3 data."""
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
    parser.add_argument('--imgsz',type=int,default=640)
    parser.add_argument('--batch',type=int,default=24)
    parser.add_argument('--lr0',type=float,default=0.0012)
    parser.add_argument('--device',default='0',help='Device visible inside CUDA_VISIBLE_DEVICES')
    args=parser.parse_args()
    model=YOLO(args.weights)
    result=model.train(
        data=args.data, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch, device=args.device,
        workers=4, cache=True, pretrained=True, optimizer='AdamW', lr0=args.lr0,
        lrf=0.05, warmup_epochs=1.0, patience=0, seed=812, deterministic=True,
        project=args.output, name=args.name, exist_ok=True, plots=True, verbose=True,
        degrees=5.0, translate=0.08, scale=0.25, shear=1.5, perspective=0.00015,
        fliplr=0.5, flipud=0.0, hsv_h=0.015, hsv_s=0.25, hsv_v=0.20,
        mosaic=0.25, mixup=0.0, close_mosaic=8, erasing=0.15,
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
