#!/usr/bin/env python3
from __future__ import annotations

import argparse
import math
from pathlib import Path

import cv2
import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--count", type=int, default=24)
    parser.add_argument("--columns", type=int, default=4)
    args = parser.parse_args()
    paths = sorted(Path(args.images).glob("v14_garment_hn_*"))
    indices = np.linspace(0, len(paths) - 1, min(args.count, len(paths))).round().astype(int)
    selected = [paths[index] for index in indices]
    tile_w, tile_h, header = 480, 366, 58
    rows = math.ceil(len(selected) / args.columns)
    sheet = np.full((header + rows * tile_h, args.columns * tile_w, 3), 24, np.uint8)
    cv2.putText(sheet, "V14 synthetic-only garment hard negatives | all labels empty", (18, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (245,245,245), 2, cv2.LINE_AA)
    for position, path in enumerate(selected):
        image = cv2.imread(str(path))
        image = cv2.resize(image, (tile_w, tile_h), interpolation=cv2.INTER_AREA)
        cv2.rectangle(image, (0, 0), (tile_w, 32), (0,0,0), -1)
        cv2.putText(image, path.stem, (8, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255,255,255), 1, cv2.LINE_AA)
        row, column = divmod(position, args.columns)
        y, x = header + row * tile_h, column * tile_w
        sheet[y:y+tile_h, x:x+tile_w] = image
    if not cv2.imwrite(args.output, sheet, [cv2.IMWRITE_JPEG_QUALITY, 94]):
        raise RuntimeError("Could not write contact sheet")


if __name__ == "__main__":
    main()
