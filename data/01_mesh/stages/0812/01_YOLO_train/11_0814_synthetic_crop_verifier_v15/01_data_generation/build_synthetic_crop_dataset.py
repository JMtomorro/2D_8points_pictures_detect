#!/usr/bin/env python3
"""Build a scene-disjoint, synthetic-only candidate crop verifier dataset."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_gt(label: Path, w: int, h: int) -> list[list[float]]:
    boxes = []
    if not label.exists():
        return boxes
    for line in label.read_text().splitlines():
        fields = line.split()
        if len(fields) != 5:
            continue
        _, cx, cy, bw, bh = map(float, fields)
        boxes.append([(cx-bw/2)*w, (cy-bh/2)*h, (cx+bw/2)*w, (cy+bh/2)*h])
    return boxes


def iou(box: list[float], boxes: list[list[float]]) -> float:
    if not boxes:
        return 0.0
    a = np.asarray(box, dtype=np.float32)
    b = np.asarray(boxes, dtype=np.float32)
    x1, y1 = np.maximum(a[:2], b[:, :2]).T
    x2, y2 = np.minimum(a[2:], b[:, 2:]).T
    inter = np.maximum(0, x2-x1) * np.maximum(0, y2-y1)
    area_a = max(0, a[2]-a[0]) * max(0, a[3]-a[1])
    area_b = np.maximum(0, b[:, 2]-b[:, 0]) * np.maximum(0, b[:, 3]-b[:, 1])
    return float(np.max(inter / np.maximum(area_a + area_b - inter, 1e-6)))


def square_crop(image: np.ndarray, box: list[float], context: float, size: int) -> np.ndarray:
    h, w = image.shape[:2]
    x1, y1, x2, y2 = box
    cx, cy = (x1+x2)/2, (y1+y2)/2
    side = max(x2-x1, y2-y1, 8.0) * context
    sx1, sy1 = int(round(cx-side/2)), int(round(cy-side/2))
    sx2, sy2 = int(round(cx+side/2)), int(round(cy+side/2))
    left, top = max(0, -sx1), max(0, -sy1)
    right, bottom = max(0, sx2-w), max(0, sy2-h)
    sx1, sy1, sx2, sy2 = max(0, sx1), max(0, sy1), min(w, sx2), min(h, sy2)
    crop = image[sy1:sy2, sx1:sx2]
    if crop.size == 0:
        return np.zeros((size, size, 3), np.uint8)
    if any((left, top, right, bottom)):
        crop = cv2.copyMakeBorder(crop, top, bottom, left, right, cv2.BORDER_REPLICATE)
    return cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA if crop.shape[0] > size else cv2.INTER_CUBIC)


def images_for_split(dataset: Path, split: str, extra_only: bool = False) -> list[Path]:
    paths = sorted((dataset / "images" / split).glob("*"))
    paths = [p for p in paths if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
    if extra_only:
        paths = [p for p in paths if p.stem.startswith("v14_garment_hn_")]
    return paths


def make_contact_sheet(records: list[dict], root: Path, output: Path, seed: int = 1508) -> None:
    rng = random.Random(seed)
    chosen = []
    for label in (1, 0):
        pool = [r for r in records if r["label"] == label and r["split"] == "train"]
        chosen.extend(rng.sample(pool, min(32, len(pool))))
    tiles = []
    for r in chosen:
        im = cv2.imread(str(root / r["crop_relative"]))
        color = (30, 210, 30) if r["label"] else (40, 40, 230)
        cv2.rectangle(im, (0, 0), (im.shape[1]-1, im.shape[0]-1), color, 3)
        cv2.putText(im, "A4" if r["label"] else "NEG", (5, 18), cv2.FONT_HERSHEY_SIMPLEX, .5, color, 1, cv2.LINE_AA)
        tiles.append(im)
    if not tiles:
        return
    cols = 8
    rows = (len(tiles)+cols-1)//cols
    sheet = np.full((rows*128, cols*128, 3), 235, np.uint8)
    for i, im in enumerate(tiles):
        sheet[(i//cols)*128:(i//cols+1)*128, (i%cols)*128:(i%cols+1)*128] = cv2.resize(im, (128, 128))
    output.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output), sheet, [cv2.IMWRITE_JPEG_QUALITY, 94])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-dataset", required=True, type=Path)
    ap.add_argument("--garment-dataset", required=True, type=Path)
    ap.add_argument("--weights", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--device", default="0")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--crop-size", type=int, default=128)
    ap.add_argument("--conf", type=float, default=.001)
    ap.add_argument("--max-det", type=int, default=12)
    args = ap.parse_args()

    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(args.weights))
    records: list[dict] = []
    counters = Counter()

    for split in ("train", "val"):
        sources = [(p, "v13_mixed") for p in images_for_split(args.base_dataset, split)]
        sources += [(p, "v14_garment_hardnegative") for p in images_for_split(args.garment_dataset, split, True)]
        paths = [str(p) for p, _ in sources]
        results = model.predict(paths, imgsz=args.imgsz, conf=args.conf, iou=.7, max_det=args.max_det,
                                device=args.device, batch=32, verbose=False, stream=False)
        for (src, source_kind), result in zip(sources, results):
            image = cv2.imread(str(src))
            if image is None:
                raise RuntimeError(f"cannot read {src}")
            h, w = image.shape[:2]
            if source_kind == "v13_mixed":
                label_path = args.base_dataset / "labels" / split / f"{src.stem}.txt"
                gt = read_gt(label_path, w, h)
            else:
                gt = []
            source_hash = sha256(src)

            def save(box, label, origin, context, confidence=None, max_iou=None):
                cls = "action4" if label else "garment_background"
                index = counters[(split, cls)]
                counters[(split, cls)] += 1
                crop_dir = out / "crops" / split / cls
                crop_dir.mkdir(parents=True, exist_ok=True)
                crop_path = crop_dir / f"{split}_{cls}_{index:05d}.jpg"
                crop = square_crop(image, box, context, args.crop_size)
                cv2.imwrite(str(crop_path), crop, [cv2.IMWRITE_JPEG_QUALITY, 96])
                records.append({
                    "split": split, "label": int(label), "class_name": cls, "origin": origin,
                    "source_kind": source_kind, "source_image": str(src.resolve()),
                    "source_sha256": source_hash, "source_scene": src.stem,
                    "crop_relative": str(crop_path.relative_to(out)),
                    "box_xyxy": [round(float(v), 3) for v in box], "context": context,
                    "proposal_confidence": None if confidence is None else float(confidence),
                    "max_iou_gt": None if max_iou is None else float(max_iou),
                    "pixel_policy": "synthetic-only; no real image/video frame",
                })

            # Ground-truth crops preserve difficult target poses even if the proposal model misses them.
            for box in gt:
                save(box, 1, "ground_truth_context_1.15", 1.15, max_iou=1.0)
                save(box, 1, "ground_truth_context_1.40", 1.40, max_iou=1.0)

            boxes = result.boxes.xyxy.detach().cpu().numpy() if result.boxes is not None else np.zeros((0, 4))
            confs = result.boxes.conf.detach().cpu().numpy() if result.boxes is not None else np.zeros((0,))
            neg_added = 0
            for box_np, conf in zip(boxes, confs):
                box = box_np.tolist()
                overlap = iou(box, gt)
                if overlap >= .30:
                    save(box, 1, "v13_positive_proposal", 1.25, conf, overlap)
                elif overlap <= .08 and neg_added < 6:
                    save(box, 0, "v13_false_positive_proposal", 1.25, conf, overlap)
                    neg_added += 1

    manifest = {
        "version": "v15_synthetic_crop_verifier",
        "policy": "Only V10/V13/V14 synthetic pixels. No raw real image or video frame is admitted.",
        "proposal_model": str(args.weights.resolve()),
        "proposal_model_note": "V13 is used only to mine candidate-shaped crops; verifier starts from random weights.",
        "base_dataset": str(args.base_dataset.resolve()),
        "garment_dataset": str(args.garment_dataset.resolve()),
        "crop_size": args.crop_size, "proposal_conf": args.conf,
        "records": records,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    counts = {split: {cls: counters[(split, cls)] for cls in ("action4", "garment_background")} for split in ("train", "val")}
    report = {
        "counts": counts,
        "records": len(records),
        "train_val_source_overlap": sorted(set(r["source_sha256"] for r in records if r["split"] == "train") &
                                           set(r["source_sha256"] for r in records if r["split"] == "val")),
        "real_path_hits": [r["source_image"] for r in records if "00_raw" in r["source_image"] or r["source_image"].lower().endswith(".mp4")],
    }
    report["pass"] = not report["train_val_source_overlap"] and not report["real_path_hits"]
    (out / "dataset_audit.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    make_contact_sheet(records, out, out / "crop_contact_sheet.jpg")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
