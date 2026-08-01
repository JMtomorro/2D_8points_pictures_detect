#!/usr/bin/env python3
"""Build the leakage-free target-domain BB8-v3 manifest.

The legacy real labels were clicked on padding=1.35 crops. This tool maps
those points back to the full video frame, de-duplicates repeated
``*_full_det*``/``*_det*`` crops, and re-crops at the requested padding.

Real split policy is time based:
  frame < adapt_end             -> train (real_adapt)
  adapt_end <= frame < final_at -> val   (real_val)
  frame >= final_at             -> final (never seen by training/selection)

Synthetic samples are copied by reference (images are not duplicated).
They use ``train`` and ``synth_val`` so checkpoint selection can be led by
real_val while retaining an independent synthetic guardrail.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--video", type=Path, required=True)
    p.add_argument("--labels", type=Path, required=True)
    p.add_argument("--crop-meta", type=Path, required=True)
    p.add_argument("--synth-manifest", type=Path, required=True)
    p.add_argument(
        "--synth-domain",
        type=str,
        default="synth_current",
        help="Provenance label written to selected synthetic rows.",
    )
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--crop-padding", type=float, default=1.20)
    p.add_argument("--adapt-end", type=int, default=1000)
    p.add_argument("--final-at", type=int, default=2400)
    p.add_argument("--synth-train", type=int, default=480)
    p.add_argument("--synth-val", type=int, default=80)
    p.add_argument("--seed", type=int, default=20260731)
    p.add_argument("--force", action="store_true")
    return p.parse_args()


def frame_id(name: str) -> int:
    m = re.search(r"frame_(\d+)", name)
    if not m:
        raise ValueError(f"cannot parse frame id: {name}")
    return int(m.group(1))


def iou(a: list[float], b: list[float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    aa = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    bb = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    return inter / max(aa + bb - inter, 1e-9)


def choose_unique(labels: dict, meta: dict) -> tuple[list[str], list[dict]]:
    """De-duplicate multiple saved crops of the same physical detection."""
    by_frame: dict[int, list[str]] = defaultdict(list)
    for name in labels:
        by_frame[frame_id(name)].append(name)
    kept, dropped = [], []
    for fid, names in sorted(by_frame.items()):
        # Prefer the ordinary label-pool crop over duplicated ``full`` crops.
        names = sorted(names, key=lambda n: ("_full_" in n, n))
        frame_kept: list[str] = []
        for name in names:
            box = meta[name]["box_xyxy"]
            match = next(
                (old for old in frame_kept if iou(box, meta[old]["box_xyxy"]) >= 0.95),
                None,
            )
            if match is None:
                frame_kept.append(name)
                kept.append(name)
            else:
                dropped.append(
                    {
                        "frame": fid,
                        "dropped": name,
                        "kept": match,
                        "box_iou": iou(box, meta[match]["box_xyxy"]),
                    }
                )
    return kept, dropped


def old_crop_to_full(points: np.ndarray, crop_meta: list[float]) -> np.ndarray:
    x0, y0, side = [float(v) for v in crop_meta[:3]]
    out = points.astype(np.float64).copy()
    out[:, 0] = out[:, 0] * side / 256.0 + x0
    out[:, 1] = out[:, 1] * side / 256.0 + y0
    return out


def square_crop(
    image: np.ndarray, box: list[float], padding: float, out_size: int = 256
) -> tuple[np.ndarray, dict]:
    h, w = image.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in box]
    cx, cy = (x1 + x2) * 0.5, (y1 + y2) * 0.5
    side = max(x2 - x1, y2 - y1) * padding
    side = max(side, 8.0)
    x0 = int(round(cx - side * 0.5))
    y0 = int(round(cy - side * 0.5))
    size = int(round(side))
    x1i, y1i = x0 + size, y0 + size
    pad_l, pad_t = max(0, -x0), max(0, -y0)
    pad_r, pad_b = max(0, x1i - w), max(0, y1i - h)
    work = image
    if any((pad_l, pad_t, pad_r, pad_b)):
        work = cv2.copyMakeBorder(
            image, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_CONSTANT, value=(0, 0, 0)
        )
    crop = work[
        y0 + pad_t : y1i + pad_t,
        x0 + pad_l : x1i + pad_l,
    ]
    if crop.shape[:2] != (size, size):
        raise RuntimeError(f"bad crop shape {crop.shape} expected {size}: {box}")
    crop = cv2.resize(crop, (out_size, out_size), interpolation=cv2.INTER_AREA)
    return crop, {
        "origin_xy": [float(x0), float(y0)],
        "side": float(size),
        "box_xyxy": [x1, y1, x2, y2],
        "padding": float(padding),
        "scale_to_256": float(out_size / size),
    }


def full_to_new_crop(points: np.ndarray, crop: dict) -> tuple[np.ndarray, np.ndarray]:
    out = points.astype(np.float64).copy()
    x0, y0 = crop["origin_xy"]
    scale = crop["scale_to_256"]
    out[:, 0] = (out[:, 0] - x0) * scale
    out[:, 1] = (out[:, 1] - y0) * scale
    valid = (
        (out[:, 0] >= 0)
        & (out[:, 0] <= 255)
        & (out[:, 1] >= 0)
        & (out[:, 1] <= 255)
    )
    return out, valid


def read_frame(cap: cv2.VideoCapture, fid: int) -> np.ndarray:
    cap.set(cv2.CAP_PROP_POS_FRAMES, fid)
    ok, frame = cap.read()
    if not ok:
        raise RuntimeError(f"cannot read video frame {fid}")
    return frame


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_real_preview(rows: list[dict], path: Path) -> None:
    tiles = []
    for row in rows:
        image = cv2.imread(row["crop_image"], cv2.IMREAD_COLOR)
        points = np.asarray(row["corners_2d_crop"], dtype=np.float64)
        valid = np.asarray(row["corner_valid"], dtype=bool)
        for a, b in (
            (0, 1), (1, 2), (2, 3), (3, 0),
            (4, 5), (5, 6), (6, 7), (7, 4),
            (0, 4), (1, 5), (2, 6), (3, 7),
        ):
            if valid[a] and valid[b]:
                cv2.line(
                    image, tuple(np.round(points[a]).astype(int)),
                    tuple(np.round(points[b]).astype(int)), (0, 255, 255), 1, cv2.LINE_AA
                )
        for i, (x, y) in enumerate(points):
            if valid[i]:
                cv2.circle(image, (int(round(x)), int(round(y))), 3, (0, 80, 255), -1)
                cv2.putText(
                    image, str(i), (int(round(x)) + 3, int(round(y)) - 3),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1, cv2.LINE_AA
                )
        cv2.putText(
            image, f"{row['domain']} f{row['frame_id']}", (5, 16),
            cv2.FONT_HERSHEY_SIMPLEX, 0.42, (40, 255, 40), 1, cv2.LINE_AA
        )
        tiles.append(image)
    columns = 4
    rows_n = (len(tiles) + columns - 1) // columns
    canvas = np.zeros((rows_n * 256, columns * 256, 3), dtype=np.uint8)
    for i, tile in enumerate(tiles):
        y, x = divmod(i, columns)
        canvas[y * 256 : (y + 1) * 256, x * 256 : (x + 1) * 256] = tile
    cv2.imwrite(str(path), canvas)


def main() -> int:
    args = parse_args()
    if args.output.exists() and any(args.output.iterdir()) and not args.force:
        raise FileExistsError(f"{args.output} exists; use --force")
    args.output.mkdir(parents=True, exist_ok=True)
    crop_dir = args.output / "real_crops_pad120"
    crop_dir.mkdir(exist_ok=True)

    labels = json.loads(args.labels.read_text(encoding="utf-8"))
    meta = json.loads(args.crop_meta.read_text(encoding="utf-8"))
    kept, dropped = choose_unique(labels, meta)

    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        raise FileNotFoundError(args.video)

    corners_3d = [
        [-35.25, -16.4, -22.1], [-35.25, 16.4, -22.1],
        [35.25, 16.4, -22.1], [35.25, -16.4, -22.1],
        [-35.25, -16.4, 22.1], [-35.25, 16.4, 22.1],
        [35.25, 16.4, 22.1], [35.25, -16.4, 22.1],
    ]
    real_rows: list[dict] = []
    cached_frame_id, cached_frame = None, None
    for name in kept:
        fid = frame_id(name)
        if cached_frame_id != fid:
            cached_frame = read_frame(cap, fid)
            cached_frame_id = fid
        old_points = np.asarray(labels[name]["corners_2d_crop"], dtype=np.float64)
        full_points = old_crop_to_full(old_points, meta[name]["crop_meta"])
        crop_img, crop = square_crop(
            cached_frame, meta[name]["box_xyxy"], args.crop_padding
        )
        new_points, in_frame = full_to_new_crop(full_points, crop)
        if fid < args.adapt_end:
            split, domain = "train", "real_adapt"
        elif fid < args.final_at:
            split, domain = "val", "real_val"
        else:
            split, domain = "final", "real_final"
        stem = Path(name).stem
        out_image = crop_dir / f"{stem}_pad120.jpg"
        cv2.imwrite(str(out_image), crop_img, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        real_rows.append(
            {
                "sample_id": f"real120_{stem}",
                "split": split,
                "domain": domain,
                "frame_id": fid,
                "crop_image": str(out_image),
                "corners_2d_crop": new_points.tolist(),
                "corner_valid": in_frame.astype(int).tolist(),
                "corners_2d_full": full_points.tolist(),
                "corners_3d_mm": corners_3d,
                "K": [[500.0, 0.0, 128.0], [0.0, 500.0, 128.0], [0.0, 0.0, 1.0]],
                "crop": crop,
                "rotation": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
                "translation_mm": [0, 0, 500],
                "source": "manual_real_recrop_from_full_video",
                "legacy_label": name,
                "label_warning": "Occluded corners are manually inferred, not metric pose GT.",
            }
        )
    cap.release()

    synth = [
        json.loads(line)
        for line in args.synth_manifest.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    synth_train = [dict(r) for r in synth if r.get("split") == "train"]
    synth_val = [dict(r) for r in synth if r.get("split") == "val"]
    rng = random.Random(args.seed)
    rng.shuffle(synth_train)
    rng.shuffle(synth_val)
    synth_train = synth_train[: min(args.synth_train, len(synth_train))]
    synth_val = synth_val[: min(args.synth_val, len(synth_val))]
    for row in synth_train:
        row["split"] = "train"
        row["domain"] = args.synth_domain
        row.setdefault("corner_valid", [1] * 8)
    for row in synth_val:
        row["split"] = "synth_val"
        row["domain"] = args.synth_domain
        row.setdefault("corner_valid", [1] * 8)

    rows = real_rows + synth_train + synth_val
    write_jsonl(args.output / "manifest.jsonl", rows)
    write_jsonl(args.output / "real_only_manifest.jsonl", real_rows)
    finalfit_rows = []
    for row in rows:
        rr = dict(row)
        if rr.get("domain") in ("real_adapt", "real_val"):
            rr["split"] = "train"
            rr["domain"] = "real_fit"
        finalfit_rows.append(rr)
    write_jsonl(args.output / "manifest_finalfit.jsonl", finalfit_rows)
    write_real_preview(real_rows, args.output / "VIEW_real_pad120_labels.jpg")
    audit = {
        "purpose": "Leakage-free BB8-v3 target-domain mix",
        "video": str(args.video),
        "crop_padding": args.crop_padding,
        "time_split": {
            "real_adapt": f"frame < {args.adapt_end}",
            "real_val": f"{args.adapt_end} <= frame < {args.final_at}",
            "real_final": f"frame >= {args.final_at}",
        },
        "legacy_labels": len(labels),
        "deduplicated_real_instances": len(real_rows),
        "duplicates_removed": dropped,
        "counts": dict(Counter(r["split"] for r in rows)),
        "domains": dict(Counter(r["domain"] for r in rows)),
        "real_frames": {
            key: sorted({r["frame_id"] for r in real_rows if r["domain"] == key})
            for key in ("real_adapt", "real_val", "real_final")
        },
        "out_of_frame_corner_counts": {
            r["sample_id"]: int(8 - sum(r["corner_valid"]))
            for r in real_rows
            if sum(r["corner_valid"]) < 8
        },
        "selection_policy": "real_val drives checkpoint; synth_val is guardrail; final is never loaded by trainer",
        "limitations": [
            "Real occluded corners remain manually inferred.",
            "The split has few unique frames and is diagnostic rather than publication-grade GT.",
        ],
    }
    (args.output / "audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(audit, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
