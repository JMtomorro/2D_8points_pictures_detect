#!/usr/bin/env python3
"""Infer corner model on a manifest of crops; write val_predictions-compatible jsonl."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from infer_crop_pose import ResNetFPNCornerNet, decode_argmax, decode_local_softargmax


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument(
        "--decoder",
        choices=["checkpoint", "argmax", "local_softargmax"],
        default="checkpoint",
        help="Override checkpoint decoder for an inference-only ablation.",
    )
    return p.parse_args()


def main() -> int:
    args = parse_args()
    device = torch.device(
        args.device if args.device != "cpu" and torch.cuda.is_available() else "cpu"
    )
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model_cfg = ckpt.get("model_config", {}) if isinstance(ckpt, dict) else {}
    heatmap_size = int(model_cfg.get("heatmap_size", 64))
    decoder = str(model_cfg.get("decoder", "argmax"))
    if args.decoder != "checkpoint":
        decoder = args.decoder
    model = ResNetFPNCornerNet(heatmap_size).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(3, 1, 1)

    rows = [json.loads(l) for l in args.manifest.read_text().splitlines() if l.strip()]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as out:
        for r in rows:
            img = cv2.imread(str(r["crop_image"]), cv2.IMREAD_COLOR)
            if img is None:
                continue
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            if rgb.shape[0] != 256 or rgb.shape[1] != 256:
                rgb = cv2.resize(rgb, (256, 256))
            tensor = torch.from_numpy(rgb.transpose(2, 0, 1)).float().to(device) / 255.0
            tensor = ((tensor - mean) / std).unsqueeze(0)
            with torch.no_grad():
                logits = model(tensor)
                decode = decode_local_softargmax if decoder.startswith("local_softargmax") else decode_argmax
                pred_hm = decode(logits)[0].cpu().numpy()
            pred = pred_hm * ((256 - 1) / (heatmap_size - 1))
            gt = np.asarray(r["corners_2d_crop"], dtype=np.float64)
            row = {
                "sample_id": r.get("sample_id"),
                "crop_image": r["crop_image"],
                "split": r.get("split"),
                "time_split": r.get("time_split"),
                "domain": r.get("domain"),
                "corner_valid": r.get("corner_valid", [1] * 8),
                "corners_2d_crop_gt": gt.tolist(),
                "corners_2d_crop_pred": pred.tolist(),
                "corners_3d_mm": r.get("corners_3d_mm"),
                "K": r.get("K"),
                "crop": r.get("crop"),
                "rotation_gt": r.get("rotation"),
                "translation_mm_gt": r.get("translation_mm"),
            }
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps({"wrote": str(args.output), "n": len(rows)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
