#!/usr/bin/env python3
"""Build an exact-size proposal-matched fixed-ID corner dataset.

The default contract is 6000 crops: 5400 positives and 600 hard negatives.
Splits are inherited from source frames, so crop variants never leak across
train and validation.
"""

import argparse
import json
import random
from collections import Counter
from pathlib import Path

import cv2
import numpy as np


SCALE_BUCKETS = (0.32, 0.40, 0.48, 0.56, 0.64)
NEGATIVE_TYPES = ("mount_only", "near_context", "garment_background")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--target-count", type=int, default=6000)
    parser.add_argument("--negative-fraction", type=float, default=0.10)
    parser.add_argument("--crop-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=81801)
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
    points = np.asarray(points, dtype=np.float32)
    homogeneous = np.concatenate([points, np.ones((len(points), 1), dtype=np.float32)], axis=1)
    mapped = (matrix @ homogeneous.T).T
    return mapped[:, :2] / mapped[:, 2:3]


def square_bounds(center, side):
    return (center[0] - side / 2, center[1] - side / 2,
            center[0] + side / 2, center[1] + side / 2)


def intersects_any(center, side, instances, margin=0.03):
    x1, y1, x2, y2 = square_bounds(center, side)
    for instance in instances:
        points = np.asarray(instance["corners_2d"], dtype=np.float32)
        low, high = points.min(axis=0), points.max(axis=0)
        pad = max(high - low) * margin
        ix = max(0.0, min(x2, high[0] + pad) - max(x1, low[0] - pad))
        iy = max(0.0, min(y2, high[1] + pad) - max(y1, low[1] - pad))
        if ix * iy > 0.0:
            return True
    return False


def allocate(total, ratios):
    raw = [total * value / sum(ratios) for value in ratios]
    counts = [int(value) for value in raw]
    for index in sorted(range(len(raw)), key=lambda i: raw[i] - counts[i], reverse=True)[:total - sum(counts)]:
        counts[index] += 1
    return counts


def main():
    args = parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(f"output is not empty: {args.output}")
    if not (0.0 < args.negative_fraction < 0.5):
        raise ValueError("negative fraction must be between 0 and 0.5")
    rng = random.Random(args.seed)
    scene = args.dataset / "train_pbr/000000"
    corners_by_frame = load(scene / "scene_corners.json")
    context_by_frame = load(scene / "scene_context.json")
    poses_by_frame = load(scene / "scene_gt.json")
    cameras_by_frame = load(scene / "scene_camera.json")
    source_manifest = load(args.dataset / "source_renders/manifest.json")
    splits = {str(index): row["split"] for index, row in enumerate(source_manifest["records"])}
    crop_dir = args.output / "crops"
    crop_dir.mkdir(parents=True, exist_ok=True)

    descriptors = {"train": [], "val": []}
    empty_frames = {"train": [], "val": []}
    all_frames = {"train": [], "val": []}
    for frame_id in sorted(corners_by_frame, key=int):
        split = splits[frame_id]
        instances = corners_by_frame[frame_id]
        frame = {"frame_id": frame_id, "split": split, "instances": instances,
                 "hidden_anchors": context_by_frame[frame_id]["hidden_target_anchors"]}
        all_frames[split].append(frame)
        if not instances and frame["hidden_anchors"]:
            empty_frames[split].append(frame)
        for gt_index, (instance, pose) in enumerate(zip(instances, poses_by_frame[frame_id])):
            descriptors[split].append({"frame": frame, "instance": instance,
                                       "pose": pose, "gt_index": gt_index})
    if not all(descriptors.values()) or not all(empty_frames.values()):
        raise RuntimeError("both splits need positive instances and mount-only empty frames")

    n_negative = round(args.target_count * args.negative_fraction)
    n_positive = args.target_count - n_negative
    frame_ratios = [len(all_frames["train"]), len(all_frames["val"])]
    pos_split_counts = dict(zip(("train", "val"), allocate(n_positive, frame_ratios)))
    neg_split_counts = dict(zip(("train", "val"), allocate(n_negative, frame_ratios)))
    records = []
    image_cache = {}

    def image_for(frame_id):
        if frame_id not in image_cache:
            path = scene / "rgb" / f"{int(frame_id):06d}.png"
            image_cache[frame_id] = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if image_cache[frame_id] is None:
                raise FileNotFoundError(path)
        return image_cache[frame_id]

    def save(crop, record):
        sample_id = f"v18_{len(records):05d}"
        filename = f"{sample_id}.jpg"
        cv2.imwrite(str(crop_dir / filename), crop, [cv2.IMWRITE_JPEG_QUALITY, 94])
        record.update({"sample_id": sample_id, "crop_image": f"crops/{filename}",
                       "crop_size": args.crop_size, "corner_id_policy": "fixed_0_to_7",
                       "compliance": "SYNTH_ONLY"})
        records.append(record)

    for split in ("train", "val"):
        pool = descriptors[split]
        for index in range(pos_split_counts[split]):
            descriptor = pool[index % len(pool)]
            frame, instance = descriptor["frame"], descriptor["instance"]
            image = image_for(frame["frame_id"])
            points = np.asarray(instance["corners_2d"], dtype=np.float32)
            low, high = points.min(axis=0), points.max(axis=0)
            extent = float(max(high - low))
            target_fraction = SCALE_BUCKETS[(index // len(pool) + index) % len(SCALE_BUCKETS)]
            side = max(48.0, extent / target_fraction)
            jitter = 0.045 * side
            center = ((low[0] + high[0]) / 2 + rng.uniform(-jitter, jitter),
                      (low[1] + high[1]) / 2 + rng.uniform(-jitter, jitter))
            crop, matrix = warp_square(image, center, side, args.crop_size)
            mapped = transform(points, matrix)
            supervision = [bool(np.isfinite(point).all() and 0 <= point[0] < args.crop_size
                                and 0 <= point[1] < args.crop_size) for point in mapped]
            if sum(supervision) < 8:
                raise RuntimeError(f"positive crop lost a corner: {frame['frame_id']}")
            visibility = [bool(value) for value in instance["corner_visible"]]
            camera = cameras_by_frame[frame["frame_id"]]
            save(crop, {
                "split": split, "frame_id": int(frame["frame_id"]),
                "gt_index": descriptor["gt_index"], "variant": index // len(pool),
                "source": "proposal_matched_positive", "negative_type": None,
                "object_present": 1, "negative": False,
                "corners_2d_crop": mapped.tolist(), "corners_2d_original": points.tolist(),
                "corners_3d_mm": instance["corners_3d_mm"],
                "supervision_mask": supervision, "corner_valid": supervision,
                "visibility": visibility, "crop_side_full_px": float(side),
                "crop_center_full_px": [float(center[0]), float(center[1])],
                "target_fraction_bucket": target_fraction,
                "K": camera["cam_K"], "R_o2c": descriptor["pose"]["cam_R_m2c"],
                "t_o2c_mm": descriptor["pose"]["cam_t_m2c"],
            })

    def sample_mount_only(split, index):
        frame = empty_frames[split][index % len(empty_frames[split])]
        anchor = frame["hidden_anchors"][index % len(frame["hidden_anchors"])]
        image = image_for(frame["frame_id"])
        points = np.asarray(anchor["corners_2d_counterfactual"], dtype=np.float32)
        low, high = points.min(axis=0), points.max(axis=0)
        extent = max(48.0, float(max(high - low)))
        side = extent / rng.uniform(0.36, 0.52)
        jitter = side * 0.035
        center = ((low[0] + high[0]) / 2 + rng.uniform(-jitter, jitter),
                  (low[1] + high[1]) / 2 + rng.uniform(-jitter, jitter))
        return image, center, side, frame

    def sample_context(split, index, near):
        frames = [frame for frame in all_frames[split] if frame["instances"]]
        frame = frames[index % len(frames)]
        image = image_for(frame["frame_id"])
        height, width = image.shape[:2]
        if near:
            instance = frame["instances"][index % len(frame["instances"])]
            points = np.asarray(instance["corners_2d"], dtype=np.float32)
            low, high = points.min(axis=0), points.max(axis=0)
            extent = max(36.0, float(max(high - low)))
            side = rng.uniform(1.0, 1.8) * extent
            box_center = (low + high) / 2
            for _ in range(80):
                angle = rng.uniform(0, 2 * np.pi)
                distance = rng.uniform(0.9, 1.8) * (extent + side) / 2
                center = (float(box_center[0] + np.cos(angle) * distance),
                          float(box_center[1] + np.sin(angle) * distance))
                if not intersects_any(center, side, frame["instances"]):
                    return image, center, side, frame
        else:
            for _ in range(80):
                side = rng.uniform(0.28, 0.52) * min(width, height)
                center = (rng.uniform(side / 2, width - side / 2),
                          rng.uniform(side / 2, height - side / 2))
                if not intersects_any(center, side, frame["instances"], margin=0.12):
                    return image, center, side, frame
        raise RuntimeError(f"could not sample {'near' if near else 'far'} negative for frame {frame['frame_id']}")

    for split in ("train", "val"):
        type_counts = allocate(neg_split_counts[split], [1, 1, 1])
        for negative_type, count in zip(NEGATIVE_TYPES, type_counts):
            for index in range(count):
                if negative_type == "mount_only":
                    image, center, side, frame = sample_mount_only(split, index)
                else:
                    image, center, side, frame = sample_context(
                        split, index, negative_type == "near_context"
                    )
                crop, _ = warp_square(image, center, side, args.crop_size)
                save(crop, {
                    "split": split, "frame_id": int(frame["frame_id"]),
                    "gt_index": None, "variant": index, "source": "hard_negative",
                    "negative_type": negative_type, "object_present": 0, "negative": True,
                    "corners_2d_crop": [[0.0, 0.0]] * 8,
                    "corners_2d_original": [[0.0, 0.0]] * 8,
                    "corners_3d_mm": [], "supervision_mask": [False] * 8,
                    "corner_valid": [False] * 8, "visibility": [False] * 8,
                    "crop_side_full_px": float(side),
                    "crop_center_full_px": [float(center[0]), float(center[1])],
                    "target_fraction_bucket": None, "K": [], "R_o2c": [], "t_o2c_mm": [],
                })

    rng.shuffle(records)
    # Filenames stay stable; order is shuffled for sequential readers.
    manifest = args.output / "manifest.jsonl"
    manifest.write_text("".join(json.dumps(row) + "\n" for row in records), encoding="utf-8")
    counts = Counter((row["split"], row["negative_type"] or "positive") for row in records)
    summary = {
        "schema_id": "v18_proposal_matched_fixed_id",
        "records": len(records), "positive": n_positive, "negative": n_negative,
        "negative_fraction": n_negative / len(records),
        "split_counts": dict(Counter(row["split"] for row in records)),
        "category_counts": {f"{key[0]}:{key[1]}": value for key, value in sorted(counts.items())},
        "scale_buckets": SCALE_BUCKETS, "fixed_corner_ids": True,
        "source_dataset": str(args.dataset), "seed": args.seed,
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
