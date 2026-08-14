#!/usr/bin/env python3
"""Build proposal-scale square crops from the audited BOP corner labels."""

import argparse
import json
import random
from pathlib import Path

import cv2
import numpy as np


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--crop-size", type=int, default=256)
    parser.add_argument("--train-variants", type=int, default=3)
    parser.add_argument("--seed", type=int, default=81491)
    return parser.parse_args()


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def warp_square(image, center, side, output_size):
    scale = output_size / side
    matrix = np.array([
        [scale, 0.0, -scale * (center[0] - side / 2)],
        [0.0, scale, -scale * (center[1] - side / 2)],
        [0.0, 0.0, 1.0],
    ], dtype=np.float32)
    crop = cv2.warpPerspective(
        image, matrix, (output_size, output_size), flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )
    return crop, matrix


def transform(points, matrix):
    homogeneous = np.concatenate([points, np.ones((len(points), 1))], axis=1)
    mapped = (matrix @ homogeneous.T).T
    return mapped[:, :2] / mapped[:, 2:3]


def frame_splits(dataset):
    manifest = load(dataset / "source_renders/manifest.json")
    return {str(index): record["split"] for index, record in enumerate(manifest["records"])}


def main():
    args = parse_args()
    rng = random.Random(args.seed)
    scene = args.dataset / "train_pbr/000000"
    labels = load(scene / "scene_corners.json")
    splits = frame_splits(args.dataset)
    crop_dir = args.output / "crops"
    crop_dir.mkdir(parents=True, exist_ok=True)
    records = []
    sample_index = 0

    def write_record(image, frame_id, split, corners, visible, negative, variant, source):
        nonlocal sample_index
        height, width = image.shape[:2]
        if negative:
            side = rng.uniform(0.34, 0.55) * min(width, height)
            center = (rng.uniform(side / 2, width - side / 2),
                      rng.uniform(side / 2, height - side / 2))
            crop, matrix = warp_square(image, center, side, args.crop_size)
            mapped = np.zeros((8, 2), dtype=np.float32)
            supervision = [False] * 8
            visibility = [False] * 8
        else:
            points = np.asarray(corners, dtype=np.float32)
            low, high = points.min(axis=0), points.max(axis=0)
            box_center = (low + high) / 2
            extent = float(max(high - low))
            target_fraction = 0.48 if split == "val" else rng.uniform(0.40, 0.58)
            side = max(48.0, extent / target_fraction)
            jitter = 0.0 if split == "val" else 0.035 * side
            center = (float(box_center[0] + rng.uniform(-jitter, jitter)),
                      float(box_center[1] + rng.uniform(-jitter, jitter)))
            crop, matrix = warp_square(image, center, side, args.crop_size)
            mapped = transform(points, matrix).astype(np.float32)
            supervision = [bool(np.isfinite(p).all() and 0 <= p[0] < args.crop_size
                                and 0 <= p[1] < args.crop_size) for p in mapped]
            visibility = [bool(v and supervision[i]) for i, v in enumerate(visible)]
        name = f"corner_{sample_index:05d}.jpg"
        cv2.imwrite(str(crop_dir / name), crop, [cv2.IMWRITE_JPEG_QUALITY, 94])
        records.append({
            "sample_id": f"corner_{sample_index:05d}", "split": split,
            "crop_image": f"crops/{name}", "frame_id": int(frame_id),
            "variant": variant, "source": source,
            "corners_2d_crop": mapped.tolist(),
            "supervision_mask": supervision, "corner_valid": supervision,
            "visibility": visibility, "object_present": int(not negative),
            "negative": bool(negative), "crop_side_full_px": float(side),
            "crop_center_full_px": [float(center[0]), float(center[1])],
            "crop_size": args.crop_size, "corner_id_policy": "fixed_0_to_7",
            "compliance": "SYNTH_ONLY",
        })
        sample_index += 1

    for frame_id in sorted(labels, key=int):
        image = cv2.imread(str(scene / "rgb" / f"{int(frame_id):06d}.png"))
        if image is None:
            raise FileNotFoundError(frame_id)
        split = splits[frame_id]
        instances = labels[frame_id]
        variants = args.train_variants if split == "train" else 1
        for instance_index, instance in enumerate(instances):
            for variant in range(variants):
                write_record(image, frame_id, split, instance["corners_2d"],
                             instance["corner_visible"], False, variant,
                             f"positive_instance_{instance_index}")
        # Empty frames are clean negatives; positive frames contribute one context
        # negative whose crop is retried until it excludes all projected cuboids.
        negative_variants = 4 if not instances else 1
        for variant in range(negative_variants):
            for _ in range(30):
                before = len(records)
                write_record(image, frame_id, split, None, None, True, variant,
                             "empty_frame" if not instances else "context_hard_negative")
                candidate = records[-1]
                cx, cy = candidate["crop_center_full_px"]
                side = candidate["crop_side_full_px"]
                x1, y1, x2, y2 = cx - side / 2, cy - side / 2, cx + side / 2, cy + side / 2
                intersects = False
                for instance in instances:
                    points = np.asarray(instance["corners_2d"])
                    lo, hi = points.min(axis=0), points.max(axis=0)
                    ix = max(0.0, min(x2, hi[0]) - max(x1, lo[0]))
                    iy = max(0.0, min(y2, hi[1]) - max(y1, lo[1]))
                    if ix * iy > 0:
                        intersects = True
                        break
                if not intersects:
                    break
                records.pop()
                (crop_dir / f"corner_{sample_index - 1:05d}.jpg").unlink(missing_ok=True)
                sample_index -= 1
                assert len(records) == before
            else:
                raise RuntimeError(f"could not sample a negative crop for frame {frame_id}")

    manifest_path = args.output / "manifest.jsonl"
    manifest_path.write_text("".join(json.dumps(row) + "\n" for row in records), encoding="utf-8")
    summary = {
        "records": len(records),
        "train": sum(row["split"] == "train" for row in records),
        "val": sum(row["split"] == "val" for row in records),
        "positive": sum(bool(row["object_present"]) for row in records),
        "negative": sum(not bool(row["object_present"]) for row in records),
        "fixed_corner_ids": True,
        "crop_size": args.crop_size,
        "seed": args.seed,
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
