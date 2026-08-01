#!/usr/bin/env python3
"""Build mixed YOLO dataset from synth + accepted real labels, then optional split."""

from __future__ import annotations

import argparse
import json
import random
import shutil
from pathlib import Path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--synth-yolo", type=Path, required=True)
    p.add_argument("--accepted-json", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--real-val-fraction", type=float, default=0.25)
    p.add_argument("--synth-train-fraction", type=float, default=0.5, help="subsample synth train")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--force", action="store_true")
    return p.parse_args()


def ensure_clean(path: Path, force: bool):
    if path.exists() and any(path.iterdir()) and not force:
        raise FileExistsError(f"{path} not empty")
    if path.exists() and force:
        shutil.rmtree(path)


def write_yolo_label(path: Path, boxes_xyxy, w, h):
    lines = []
    for xyxy in boxes_xyxy:
        x1, y1, x2, y2 = xyxy
        cx = ((x1 + x2) / 2.0) / w
        cy = ((y1 + y2) / 2.0) / h
        nw = (x2 - x1) / w
        nh = (y2 - y1) / h
        lines.append(f"0 {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def main() -> int:
    args = parse_args()
    ensure_clean(args.output, args.force)
    rng = random.Random(args.seed)
    for split in ("train", "val"):
        (args.output / "images" / split).mkdir(parents=True)
        (args.output / "labels" / split).mkdir(parents=True)

    accepted = json.loads(args.accepted_json.read_text())
    real_keys = sorted(accepted.keys())
    rng.shuffle(real_keys)
    n_val = max(1, int(len(real_keys) * args.real_val_fraction))
    real_val = set(real_keys[:n_val])
    real_train = set(real_keys[n_val:])

    counts = {"real_train": 0, "real_val": 0, "synth_train": 0, "synth_val": 0}

    for key, rec in accepted.items():
        split = "val" if key in real_val else "train"
        src = Path(rec["image"])
        stem = f"real_{Path(key).stem}"
        dst = args.output / "images" / split / f"{stem}.jpg"
        shutil.copy2(src, dst)
        w, h = rec["size"]
        write_yolo_label(
            args.output / "labels" / split / f"{stem}.txt",
            rec["boxes_xyxy"],
            w,
            h,
        )
        counts[f"real_{split}"] += 1

    # subsample synth
    synth_train_imgs = sorted((args.synth_yolo / "images" / "train").glob("*.jpg"))
    synth_val_imgs = sorted((args.synth_yolo / "images" / "val").glob("*.jpg"))
    rng.shuffle(synth_train_imgs)
    keep_n = max(1, int(len(synth_train_imgs) * args.synth_train_fraction))
    synth_train_imgs = synth_train_imgs[:keep_n]

    def copy_synth(imgs, split):
        n = 0
        for img in imgs:
            stem = f"synth_{img.stem}"
            shutil.copy2(img, args.output / "images" / split / f"{stem}.jpg")
            lab = args.synth_yolo / "labels" / split / f"{img.stem}.txt"
            if not lab.exists():
                # train/val label folders mirror names
                alt = args.synth_yolo / "labels" / ("train" if split == "train" else "val") / f"{img.stem}.txt"
                lab = alt if alt.exists() else lab
            # synth val labels are under labels/val with same stem
            if split == "val":
                lab = args.synth_yolo / "labels" / "val" / f"{img.stem}.txt"
            else:
                lab = args.synth_yolo / "labels" / "train" / f"{img.stem}.txt"
            shutil.copy2(lab, args.output / "labels" / split / f"{stem}.txt")
            n += 1
        return n

    counts["synth_train"] = copy_synth(synth_train_imgs, "train")
    # keep a smaller synth val to not drown real val metrics
    rng.shuffle(synth_val_imgs)
    counts["synth_val"] = copy_synth(synth_val_imgs[: max(20, len(synth_val_imgs)//5)], "val")

    yaml = args.output / "data.yaml"
    yaml.write_text(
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
        "counts": counts,
        "real_val_keys": sorted(real_val),
        "real_train_keys": sorted(real_train),
        "accepted_json": str(args.accepted_json),
        "synth_yolo": str(args.synth_yolo),
    }
    (args.output / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
