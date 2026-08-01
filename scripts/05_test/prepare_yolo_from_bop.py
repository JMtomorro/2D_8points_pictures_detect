#!/usr/bin/env python3
"""Convert BOP train_pbr (multi-instance OK) into a minimal YOLO detection set."""

from __future__ import annotations

import argparse
import json
import random
import shutil
from pathlib import Path

import cv2


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--bop-dataset", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--val-fraction", type=float, default=0.2)
    p.add_argument("--min-visib", type=float, default=0.2)
    p.add_argument("--min-side", type=int, default=16)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--force", action="store_true")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    if args.output.exists() and any(args.output.iterdir()) and not args.force:
        raise FileExistsError(f"{args.output} not empty; pass --force")
    if args.output.exists() and args.force:
        shutil.rmtree(args.output)

    img_train = args.output / "images" / "train"
    img_val = args.output / "images" / "val"
    lab_train = args.output / "labels" / "train"
    lab_val = args.output / "labels" / "val"
    for d in (img_train, img_val, lab_train, lab_val):
        d.mkdir(parents=True, exist_ok=True)

    samples = []
    for scene_dir in sorted((args.bop_dataset / "train_pbr").glob("[0-9]*")):
        scene_gt = json.loads((scene_dir / "scene_gt.json").read_text())
        scene_info = json.loads((scene_dir / "scene_gt_info.json").read_text())
        for frame_key, gts in scene_gt.items():
            frame_id = int(frame_key)
            rgb = scene_dir / "rgb" / f"{frame_id:06d}.jpg"
            if not rgb.exists():
                continue
            image = cv2.imread(str(rgb), cv2.IMREAD_COLOR)
            if image is None:
                continue
            h, w = image.shape[:2]
            lines = []
            for inst_id, info in enumerate(scene_info[frame_key]):
                if float(info.get("visib_fract", 0)) < args.min_visib:
                    continue
                x, y, bw, bh = [int(v) for v in info["bbox_visib"]]
                if min(bw, bh) < args.min_side:
                    continue
                # YOLO xywh normalized
                cx = (x + bw / 2.0) / w
                cy = (y + bh / 2.0) / h
                nw = bw / w
                nh = bh / h
                cx = min(max(cx, 0.0), 1.0)
                cy = min(max(cy, 0.0), 1.0)
                nw = min(max(nw, 0.0), 1.0)
                nh = min(max(nh, 0.0), 1.0)
                lines.append(f"0 {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")
            if not lines:
                continue
            stem = f"s{scene_dir.name}_f{frame_id:06d}"
            samples.append((rgb, stem, "\n".join(lines) + "\n"))

    random.Random(args.seed).shuffle(samples)
    n_val = max(1, int(len(samples) * args.val_fraction))
    val_set = set(s[1] for s in samples[:n_val])

    for rgb, stem, text in samples:
        if stem in val_set:
            shutil.copy2(rgb, img_val / f"{stem}.jpg")
            (lab_val / f"{stem}.txt").write_text(text, encoding="utf-8")
        else:
            shutil.copy2(rgb, img_train / f"{stem}.jpg")
            (lab_train / f"{stem}.txt").write_text(text, encoding="utf-8")

    yaml_path = args.output / "data.yaml"
    yaml_path.write_text(
        "\n".join(
            [
                f"path: {args.output.resolve()}",
                "train: images/train",
                "val: images/val",
                "names:",
                "  0: action4",
                "",
            ]
        ),
        encoding="utf-8",
    )
    meta = {
        "source": str(args.bop_dataset),
        "n_images": len(samples),
        "n_train": len(samples) - n_val,
        "n_val": n_val,
        "class": "action4",
    }
    (args.output / "metadata.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(meta, indent=2))
    print("yaml:", yaml_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
