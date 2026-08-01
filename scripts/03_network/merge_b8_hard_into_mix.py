#!/usr/bin/env python3
"""Merge STAGE-B8 pad120 hard labels into the current BB8-v3 mix.

New hard crops are already padding=1.20. Most sit in the late / final time
region; putting them all in ``final`` would hide them from training. Policy:

* keep the old real_adapt / real_val / real_final rows unchanged (selection gate);
* add new hard labels with ``corner_valid = visib`` (visible-only supervision);
* hold out the last 4 unique frames as ``real_hard_holdout`` (split=final);
* put the rest into train as ``real_hard_b8``.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import shutil
from collections import Counter
from pathlib import Path

import cv2
import numpy as np


CORNERS_3D = [
    [-35.25, -16.4, -22.1],
    [-35.25, 16.4, -22.1],
    [35.25, 16.4, -22.1],
    [35.25, -16.4, -22.1],
    [-35.25, -16.4, 22.1],
    [-35.25, 16.4, 22.1],
    [35.25, 16.4, 22.1],
    [35.25, -16.4, 22.1],
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--base-mix",
        type=Path,
        default=Path("data/03_network/bb8_v3_current_target_mix_pad120"),
    )
    p.add_argument("--labels", type=Path, default=Path("data/05_test/real_corner_labels.json"))
    p.add_argument(
        "--hard-meta",
        type=Path,
        default=Path("data/05_test/real_corner_hard_todo_pad120_meta.json"),
    )
    p.add_argument(
        "--output",
        type=Path,
        default=Path("data/03_network/bb8_v3_b8_hard_mix_pad120"),
    )
    p.add_argument("--holdout-frames", type=int, default=4)
    p.add_argument("--force", action="store_true")
    return p.parse_args()


def frame_id(name: str) -> int:
    m = re.search(r"frame_(\d+)", name)
    if not m:
        raise ValueError(name)
    return int(m.group(1))


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def is_pad120_hard(name: str, row: dict) -> bool:
    crop = str(row.get("crop_image", ""))
    return "hard_todo_crops_pad120" in crop


def sanitize_corners(raw, visib) -> tuple[list, list[int]]:
    corners = []
    valid = []
    for i in range(8):
        p = raw[i] if i < len(raw) else [float("nan"), float("nan")]
        v = int(visib[i]) if visib is not None and i < len(visib) else 1
        if p is None or (isinstance(p, list) and any(
            (isinstance(x, float) and (math.isnan(x) or x < 0)) for x in p
        )):
            corners.append([float("nan"), float("nan")])
            valid.append(0)
            continue
        x, y = float(p[0]), float(p[1])
        if math.isnan(x) or math.isnan(y) or x < 0 or y < 0:
            corners.append([float("nan"), float("nan")])
            valid.append(0)
        else:
            corners.append([x, y])
            valid.append(1 if v else 0)
            if not v:
                # respect explicit invisible even if a point was stored
                corners[-1] = [float("nan"), float("nan")]
                valid[-1] = 0
    return corners, valid


def write_preview(rows: list[dict], path: Path) -> None:
    tiles = []
    for row in rows:
        image = cv2.imread(row["crop_image"], cv2.IMREAD_COLOR)
        if image is None:
            continue
        pts = np.asarray(row["corners_2d_crop"], dtype=np.float64)
        valid = np.asarray(row["corner_valid"], dtype=bool)
        for a, b in (
            (0, 1), (1, 2), (2, 3), (3, 0),
            (4, 5), (5, 6), (6, 7), (7, 4),
            (0, 4), (1, 5), (2, 6), (3, 7),
        ):
            if valid[a] and valid[b] and np.isfinite(pts[a]).all() and np.isfinite(pts[b]).all():
                cv2.line(
                    image,
                    tuple(np.round(pts[a]).astype(int)),
                    tuple(np.round(pts[b]).astype(int)),
                    (0, 255, 255),
                    1,
                    cv2.LINE_AA,
                )
        for i, (x, y) in enumerate(pts):
            if valid[i] and np.isfinite([x, y]).all():
                cv2.circle(image, (int(round(x)), int(round(y))), 3, (0, 80, 255), -1)
                cv2.putText(
                    image,
                    str(i),
                    (int(round(x)) + 3, int(round(y)) - 3),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.35,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )
        cv2.putText(
            image,
            f"{row['domain']} f{row['frame_id']}",
            (5, 16),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (40, 255, 40),
            1,
            cv2.LINE_AA,
        )
        tiles.append(image)
    if not tiles:
        return
    cols = 4
    rows_n = (len(tiles) + cols - 1) // cols
    canvas = np.zeros((rows_n * 256, cols * 256, 3), dtype=np.uint8)
    for i, tile in enumerate(tiles):
        y, x = divmod(i, cols)
        canvas[y * 256 : (y + 1) * 256, x * 256 : (x + 1) * 256] = tile
    cv2.imwrite(str(path), canvas)


def main() -> int:
    args = parse_args()
    if args.output.exists() and any(args.output.iterdir()) and not args.force:
        raise FileExistsError(f"{args.output} exists; pass --force")
    if args.output.exists():
        shutil.rmtree(args.output)
    args.output.mkdir(parents=True)
    crop_dir = args.output / "real_hard_crops"
    crop_dir.mkdir()

    base_rows = [
        json.loads(l)
        for l in (args.base_mix / "manifest.jsonl").read_text().splitlines()
        if l.strip()
    ]
    # Keep base image paths as absolute-or-relative references (do not copy synth).
    labels = json.loads(args.labels.read_text(encoding="utf-8"))
    hard_meta = json.loads(args.hard_meta.read_text(encoding="utf-8")) if args.hard_meta.exists() else {}

    hard_items = []
    for name, row in labels.items():
        if not is_pad120_hard(name, row):
            continue
        src = Path(row["crop_image"])
        if not src.exists():
            src = Path("data/05_test/real_corner_hard_todo_crops_pad120") / name
        if not src.exists():
            print("missing crop", name)
            continue
        corners, valid = sanitize_corners(row.get("corners_2d_crop", []), row.get("visib"))
        if sum(valid) == 0:
            print("skip all-invisible", name)
            continue
        hard_items.append((frame_id(name), name, row, src, corners, valid))

    hard_items.sort(key=lambda t: (t[0], t[1]))
    unique_frames = sorted({fid for fid, *_ in hard_items})
    holdout_frame_set = set(unique_frames[-args.holdout_frames :]) if unique_frames else set()

    hard_rows = []
    for fid, name, row, src, corners, valid in hard_items:
        dst = crop_dir / name
        shutil.copy2(src, dst)
        if fid in holdout_frame_set:
            split, domain = "final", "real_hard_holdout"
        else:
            split, domain = "train", "real_hard_b8"
        meta = hard_meta.get(name, {})
        crop_info = meta.get("crop_meta") or meta.get("crop") or {
            "box_xyxy": meta.get("box_xyxy"),
            "padding": 1.20,
        }
        # Approximate full-frame corners from crop meta when available.
        full = None
        if isinstance(crop_info, dict) and "origin_xy" in crop_info and "side" in crop_info:
            ox, oy = crop_info["origin_xy"]
            side = float(crop_info["side"])
            full = []
            for (x, y), v in zip(corners, valid):
                if not v or not math.isfinite(x):
                    full.append([float("nan"), float("nan")])
                else:
                    full.append([x / 256.0 * side + ox, y / 256.0 * side + oy])
        hard_rows.append(
            {
                "sample_id": f"b8hard_{Path(name).stem}",
                "split": split,
                "domain": domain,
                "frame_id": fid,
                "crop_image": str(dst),
                "corners_2d_crop": corners,
                "corner_valid": valid,
                "corners_2d_full": full,
                "corners_3d_mm": CORNERS_3D,
                "K": [[500.0, 0.0, 128.0], [0.0, 500.0, 128.0], [0.0, 0.0, 1.0]],
                "crop": crop_info,
                "rotation": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
                "translation_mm": [0, 0, 500],
                "source": "manual_pad120_hard_visible_only",
                "legacy_label": name,
                "label_warning": "Visible corners only; invisible marked NaN / corner_valid=0.",
                "n_visible": int(sum(valid)),
            }
        )

    # Drop any accidental duplicate sample_ids if base already had them (shouldn't).
    hard_ids = {r["sample_id"] for r in hard_rows}
    rows = [r for r in base_rows if r.get("sample_id") not in hard_ids] + hard_rows
    real_rows = [r for r in rows if str(r.get("domain", "")).startswith("real")]

    write_jsonl(args.output / "manifest.jsonl", rows)
    write_jsonl(args.output / "real_only_manifest.jsonl", real_rows)
    finalfit = []
    for row in rows:
        rr = dict(row)
        if rr.get("domain") in ("real_adapt", "real_val", "real_hard_b8"):
            rr["split"] = "train"
            rr["domain"] = "real_fit"
        finalfit.append(rr)
    write_jsonl(args.output / "manifest_finalfit.jsonl", finalfit)
    write_preview(real_rows, args.output / "VIEW_real_b8_hard_labels.jpg")

    audit = {
        "purpose": "STAGE-B8 merge: old pad120 mix + new visible-only hard labels",
        "base_mix": str(args.base_mix),
        "n_base_rows": len(base_rows),
        "n_hard_added": len(hard_rows),
        "holdout_frames": sorted(holdout_frame_set),
        "counts_split": dict(Counter(r["split"] for r in rows)),
        "counts_domain": dict(Counter(r.get("domain") for r in rows)),
        "hard_visible_mean": float(np.mean([r["n_visible"] for r in hard_rows])) if hard_rows else None,
        "policy": {
            "old_real_time_split": "unchanged (real_val selects; real_final gates)",
            "new_hard_train": "real_hard_b8 -> train",
            "new_hard_holdout": f"last {args.holdout_frames} unique frames -> final/real_hard_holdout",
            "supervision": "corner_valid = manual visib; invisible not guessed",
        },
    }
    (args.output / "audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(audit, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
