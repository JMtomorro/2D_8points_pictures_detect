#!/usr/bin/env python3
"""Merge STAGE-B8.6 spaced visible-only labels into the hard mix.

Policy
------
* keep existing hard-mix rows unchanged (adapt/val/final/hard_b8/hard_holdout/synth);
* add new spaced labels with ``corner_valid = visib``;
* hold out the last N unique frames as ``real_spaced_holdout`` (split=final);
* remaining spaced crops -> train as ``real_spaced_b86``;
* empty / unlabeled queue leftovers are recorded as skipped (no camera).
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
        default=Path("data/03_network/bb8_v3_b8_hard_mix_pad120"),
    )
    p.add_argument(
        "--labels",
        type=Path,
        default=Path("data/05_test/real_corner_spaced_labels.json"),
    )
    p.add_argument(
        "--todo-list",
        type=Path,
        default=Path("data/05_test/real_corner_spaced_todo_top30.txt"),
    )
    p.add_argument(
        "--meta",
        type=Path,
        default=Path("data/05_test/real_corner_indep_spaced_meta.json"),
    )
    p.add_argument(
        "--crop-src",
        type=Path,
        default=Path("data/05_test/real_corner_indep_spaced_crops"),
    )
    p.add_argument(
        "--output",
        type=Path,
        default=Path("data/03_network/bb8_v3_b8_spaced_mix_pad120"),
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


def sanitize_corners(raw, visib) -> tuple[list, list[int]]:
    corners = []
    valid = []
    for i in range(8):
        p = raw[i] if i < len(raw) else [float("nan"), float("nan")]
        v = int(visib[i]) if visib is not None and i < len(visib) else 1
        if p is None or (
            isinstance(p, list)
            and any((isinstance(x, float) and (math.isnan(x) or x < 0)) for x in p)
        ):
            corners.append([float("nan"), float("nan")])
            valid.append(0)
            continue
        x, y = float(p[0]), float(p[1])
        if math.isnan(x) or math.isnan(y) or x < 0 or y < 0 or not v:
            corners.append([float("nan"), float("nan")])
            valid.append(0)
        else:
            corners.append([x, y])
            valid.append(1)
    return corners, valid


def write_preview(rows: list[dict], path: Path) -> None:
    tiles = []
    for row in rows:
        if not str(row.get("domain", "")).startswith("real_spaced"):
            continue
        image = cv2.imread(row["crop_image"], cv2.IMREAD_COLOR)
        if image is None:
            continue
        if image.shape[:2] != (256, 256):
            image = cv2.resize(image, (256, 256))
        pts = np.asarray(row["corners_2d_crop"], dtype=np.float64)
        valid = np.asarray(row["corner_valid"], dtype=bool)
        for a, b in (
            (0, 1),
            (1, 2),
            (2, 3),
            (3, 0),
            (4, 5),
            (5, 6),
            (6, 7),
            (7, 4),
            (0, 4),
            (1, 5),
            (2, 6),
            (3, 7),
        ):
            if (
                valid[a]
                and valid[b]
                and np.isfinite(pts[a]).all()
                and np.isfinite(pts[b]).all()
            ):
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
            f"{row['domain']} f{row['frame_id']} v{row['n_visible']}",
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
    crop_dir = args.output / "real_spaced_crops"
    crop_dir.mkdir()

    base_rows = [
        json.loads(l)
        for l in (args.base_mix / "manifest.jsonl").read_text().splitlines()
        if l.strip()
    ]
    labels = json.loads(args.labels.read_text(encoding="utf-8"))
    meta = json.loads(args.meta.read_text(encoding="utf-8")) if args.meta.exists() else {}
    todo = [
        ln.strip()
        for ln in args.todo_list.read_text().splitlines()
        if ln.strip() and not ln.startswith("#")
    ]
    skipped_empty = [n for n in todo if n not in labels]

    items = []
    for name, row in labels.items():
        src = Path(row.get("crop_image", args.crop_src / name))
        if not src.exists():
            src = args.crop_src / name
        if not src.exists():
            print("missing crop", name)
            continue
        corners, valid = sanitize_corners(
            row.get("corners_2d_crop", []), row.get("visib")
        )
        if sum(valid) == 0:
            print("skip all-invisible", name)
            continue
        items.append((frame_id(name), name, row, src, corners, valid))

    items.sort(key=lambda t: (t[0], t[1]))
    unique_frames = sorted({fid for fid, *_ in items})
    holdout_frame_set = set(unique_frames[-args.holdout_frames :]) if unique_frames else set()

    spaced_rows = []
    for fid, name, row, src, corners, valid in items:
        dst = crop_dir / name
        shutil.copy2(src, dst)
        if fid in holdout_frame_set:
            split, domain = "final", "real_spaced_holdout"
        else:
            split, domain = "train", "real_spaced_b86"
        m = meta.get(name, {})
        crop_info = m.get("crop_meta") or {
            "xyxy": m.get("box_xyxy"),
            "padding": 1.20,
        }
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
        spaced_rows.append(
            {
                "sample_id": f"b86spaced_{Path(name).stem}",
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
                "source": "manual_spaced_visible_only",
                "legacy_label": name,
                "label_warning": "Visible corners only; invisible marked NaN / corner_valid=0.",
                "n_visible": int(sum(valid)),
            }
        )

    spaced_ids = {r["sample_id"] for r in spaced_rows}
    rows = [r for r in base_rows if r.get("sample_id") not in spaced_ids] + spaced_rows
    real_rows = [r for r in rows if str(r.get("domain", "")).startswith("real")]

    write_jsonl(args.output / "manifest.jsonl", rows)
    write_jsonl(args.output / "real_only_manifest.jsonl", real_rows)
    write_preview(spaced_rows, args.output / "VIEW_real_spaced_labels.jpg")

    audit = {
        "purpose": "STAGE-B8.6 merge: hard mix + spaced visible-only labels",
        "base_mix": str(args.base_mix),
        "n_base_rows": len(base_rows),
        "n_spaced_added": len(spaced_rows),
        "n_train_spaced": sum(1 for r in spaced_rows if r["domain"] == "real_spaced_b86"),
        "n_holdout_spaced": sum(
            1 for r in spaced_rows if r["domain"] == "real_spaced_holdout"
        ),
        "holdout_frames": sorted(holdout_frame_set),
        "skipped_empty_no_camera": skipped_empty,
        "counts_domain": dict(Counter(r.get("domain") for r in rows)),
        "spaced_visible_mean": float(np.mean([r["n_visible"] for r in spaced_rows]))
        if spaced_rows
        else None,
        "policy": {
            "old_splits": "unchanged",
            "new_train": "real_spaced_b86 -> train",
            "new_holdout": f"last {args.holdout_frames} unique frames -> final/real_spaced_holdout",
            "empty_queue": "9 todo leftovers = no camera, not labeled",
        },
    }
    (args.output / "audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (args.output / "skipped_empty.json").write_text(
        json.dumps(
            {
                "reason": "user confirmed empty background / no Action4 in crop",
                "names": skipped_empty,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(json.dumps(audit, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
