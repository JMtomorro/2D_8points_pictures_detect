#!/usr/bin/env python3
"""Conservative head-only garment-negative calibration from V13 weights."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ultralytics import YOLO


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--device", default="0")
    args = parser.parse_args()
    model = YOLO(args.weights)
    result = model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=640,
        batch=32,
        device=args.device,
        workers=4,
        cache=True,
        pretrained=True,
        optimizer="AdamW",
        lr0=1e-5,
        lrf=0.10,
        warmup_epochs=0.0,
        warmup_bias_lr=0.0,
        freeze=23,
        patience=0,
        seed=812,
        deterministic=True,
        project=args.output,
        name=args.name,
        exist_ok=True,
        plots=True,
        verbose=True,
        degrees=2.0,
        translate=0.03,
        scale=0.08,
        shear=0.0,
        perspective=0.0,
        fliplr=0.5,
        flipud=0.0,
        hsv_h=0.008,
        hsv_s=0.10,
        hsv_v=0.08,
        mosaic=0.0,
        mixup=0.0,
        erasing=0.0,
    )
    metrics = {
        "save_dir": str(result.save_dir),
        "map50": float(result.results_dict.get("metrics/mAP50(B)", 0)),
        "map50_95": float(result.results_dict.get("metrics/mAP50-95(B)", 0)),
        "precision": float(result.results_dict.get("metrics/precision(B)", 0)),
        "recall": float(result.results_dict.get("metrics/recall(B)", 0)),
        "policy": "V13 initialization; layers 0-22 frozen; detect head only; zero warmup; synthetic-only",
    }
    Path(args.output, f"{args.name}_summary.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print("TRAIN_SUMMARY=" + json.dumps(metrics))


if __name__ == "__main__":
    main()
