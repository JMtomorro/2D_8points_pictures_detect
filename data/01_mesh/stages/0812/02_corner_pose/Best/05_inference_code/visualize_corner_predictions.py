#!/usr/bin/env python3
"""Render fixed-ID validation predictions for qualitative smoke inspection."""

import argparse
import importlib.util
import json
from pathlib import Path

import cv2
import numpy as np
import torch


EDGES = ((0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6),
         (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7))


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trainer", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    return parser.parse_args()


def load_trainer(path):
    spec = importlib.util.spec_from_file_location("corner_trainer", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    args = parse_args()
    trainer = load_trainer(args.trainer)
    checkpoint = torch.load(args.weights, map_location="cpu", weights_only=False)
    heatmap_size = int(checkpoint["model_config"]["heatmap_size"])
    model = trainer.ResNetFPNCornerNet(heatmap_size)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    records = [record for record in trainer.load_records(args.manifest) if record["split"] == "val"]
    dataset = trainer.CornerDataset(records, heatmap_size, 1.8, False, False)
    tiles = []
    for index, record in enumerate(records[:12]):
        sample = dataset[index]
        with torch.no_grad():
            logits, _, presence = model(sample["image"].unsqueeze(0))
            pred_hm, concentration = trainer.decode_window(logits)
        image = cv2.imread(record["crop_image"])
        pred = trainer.hm_to_image(
            pred_hm, torch.tensor([image.shape[1]]), torch.tensor([image.shape[0]]), heatmap_size
        )[0]
        if record["object_present"]:
            gt = np.asarray(record["corners_2d_crop"], dtype=np.float32)
            for a, b in EDGES:
                cv2.line(image, tuple(np.rint(gt[a]).astype(int)), tuple(np.rint(gt[b]).astype(int)),
                         (20, 220, 20), 1, cv2.LINE_AA)
                cv2.line(image, tuple(np.rint(pred[a]).astype(int)), tuple(np.rint(pred[b]).astype(int)),
                         (20, 20, 240), 1, cv2.LINE_AA)
            for corner_id, point in enumerate(pred):
                x, y = np.rint(point).astype(int)
                cv2.putText(image, str(corner_id), (x + 2, y - 2), cv2.FONT_HERSHEY_SIMPLEX,
                            0.35, (255, 255, 255), 1, cv2.LINE_AA)
        text = (f"{record['sample_id']} obj={torch.sigmoid(presence).item():.2f} "
                f"peak={concentration.median().item():.2f}")
        cv2.rectangle(image, (0, 0), (image.shape[1], 22), (0, 0, 0), -1)
        cv2.putText(image, text, (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.38,
                    (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(image)
    tile_h, tile_w = tiles[0].shape[:2]
    sheet = np.zeros((tile_h * 3, tile_w * 4, 3), dtype=np.uint8)
    for index, tile in enumerate(tiles):
        sheet[(index // 4) * tile_h:(index // 4 + 1) * tile_h,
              (index % 4) * tile_w:(index % 4 + 1) * tile_w] = tile
    args.output.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.output), sheet)
    print(args.output)


if __name__ == "__main__":
    main()
