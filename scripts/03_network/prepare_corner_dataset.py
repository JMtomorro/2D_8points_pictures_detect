#!/usr/bin/env python3
"""Convert BOP RGB/pose annotations into per-instance BB8 crop records."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np


EDGES = [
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
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--bop-dataset",
        type=Path,
        default=Path("data/02_synthetic/pilot_action4"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/03_network/pilot_action4_corners"),
    )
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--crop-padding", type=float, default=1.45)
    parser.add_argument(
        "--frames-per-render-scene",
        type=int,
        default=6,
        help="Used to keep physics/render groups intact across train/val.",
    )
    parser.add_argument("--val-fraction", type=float, default=0.25)
    parser.add_argument("--qa-count", type=int, default=12)
    parser.add_argument(
        "--min-visib-fract",
        type=float,
        default=0.3,
        help="Skip heavily occluded/truncated instances below this visible fraction.",
    )
    parser.add_argument(
        "--min-bbox-side",
        type=int,
        default=32,
        help="Skip instances whose visible bbox short side is below this (px).",
    )
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def project_corners(
    corners_3d: np.ndarray, rotation: np.ndarray, translation: np.ndarray, K: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    camera_points = (rotation @ corners_3d.T).T + translation.reshape(1, 3)
    homogeneous = (K @ camera_points.T).T
    projected = homogeneous[:, :2] / homogeneous[:, 2:3]
    return projected, camera_points[:, 2]


def mask_bbox(mask: np.ndarray) -> np.ndarray | None:
    ys, xs = np.nonzero(mask > 0)
    if len(xs) == 0:
        return None
    return np.array([xs.min(), ys.min(), xs.max(), ys.max()], dtype=np.float64)


def square_crop(
    image: np.ndarray,
    silhouette_bbox: np.ndarray,
    projected: np.ndarray,
    output_size: int,
    padding: float,
) -> tuple[np.ndarray, np.ndarray, dict]:
    projected_bbox = np.array(
        [
            projected[:, 0].min(),
            projected[:, 1].min(),
            projected[:, 0].max(),
            projected[:, 1].max(),
        ],
        dtype=np.float64,
    )
    union = np.array(
        [
            min(silhouette_bbox[0], projected_bbox[0]),
            min(silhouette_bbox[1], projected_bbox[1]),
            max(silhouette_bbox[2], projected_bbox[2]),
            max(silhouette_bbox[3], projected_bbox[3]),
        ]
    )
    center_x = (union[0] + union[2]) / 2.0
    center_y = (union[1] + union[3]) / 2.0
    side = max(union[2] - union[0] + 1.0, union[3] - union[1] + 1.0)
    side = max(side * padding, 16.0)

    scale = output_size / side
    matrix = np.array(
        [
            [scale, 0.0, output_size / 2.0 - scale * center_x],
            [0.0, scale, output_size / 2.0 - scale * center_y],
        ],
        dtype=np.float32,
    )
    crop = cv2.warpAffine(
        image,
        matrix,
        (output_size, output_size),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(127, 127, 127),
    )
    corners_h = np.concatenate(
        [projected, np.ones((len(projected), 1), dtype=np.float64)], axis=1
    )
    crop_corners = corners_h @ matrix.T
    metadata = {
        "center_xy": [float(center_x), float(center_y)],
        "side": float(side),
        "original_to_crop_affine": matrix.astype(float).tolist(),
    }
    return crop, crop_corners, metadata


def draw_box(image: np.ndarray, corners: np.ndarray) -> np.ndarray:
    canvas = image.copy()
    points = np.round(corners).astype(int)
    for start, end in EDGES:
        cv2.line(
            canvas,
            tuple(points[start]),
            tuple(points[end]),
            (40, 220, 40),
            2,
            cv2.LINE_AA,
        )
    for index, point in enumerate(points):
        cv2.circle(canvas, tuple(point), 4, (20, 40, 240), -1, cv2.LINE_AA)
        cv2.putText(
            canvas,
            str(index),
            tuple(point + np.array([4, -4])),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
    return canvas


def discover_records(args: argparse.Namespace) -> list[dict]:
    corners_data = load_json(args.bop_dataset / "models" / "bbox_corners_mm.json")
    corners_3d = np.asarray(corners_data["corners"], dtype=np.float64)
    records = []

    for scene_dir in sorted((args.bop_dataset / "train_pbr").glob("[0-9]*")):
        scene_id = int(scene_dir.name)
        scene_gt = load_json(scene_dir / "scene_gt.json")
        scene_camera = load_json(scene_dir / "scene_camera.json")
        scene_info = load_json(scene_dir / "scene_gt_info.json")
        for frame_key in sorted(scene_gt, key=lambda value: int(value)):
            frame_id = int(frame_key)
            image_path = scene_dir / "rgb" / f"{frame_id:06d}.jpg"
            image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if image is None:
                raise FileNotFoundError(image_path)
            K = np.asarray(scene_camera[frame_key]["cam_K"], dtype=np.float64).reshape(
                3, 3
            )
            group = (
                scene_id,
                frame_id // args.frames_per_render_scene,
            )
            for instance_id, gt in enumerate(scene_gt[frame_key]):
                info = scene_info[frame_key][instance_id]
                visib = float(info.get("visib_fract", 1.0))
                if visib < args.min_visib_fract:
                    continue
                bbox_visib = [int(v) for v in info.get("bbox_visib", [0, 0, 0, 0])]
                if min(bbox_visib[2], bbox_visib[3]) < args.min_bbox_side:
                    continue
                rotation = np.asarray(gt["cam_R_m2c"], dtype=np.float64).reshape(3, 3)
                translation = np.asarray(gt["cam_t_m2c"], dtype=np.float64)
                projected, depths = project_corners(
                    corners_3d, rotation, translation, K
                )
                if np.any(depths <= 0):
                    continue
                mask_path = (
                    scene_dir
                    / "mask_visib"
                    / f"{frame_id:06d}_{instance_id:06d}.png"
                )
                mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
                if mask is None:
                    raise FileNotFoundError(mask_path)
                bbox = mask_bbox(mask)
                if bbox is None:
                    continue
                crop, crop_corners, crop_metadata = square_crop(
                    image,
                    bbox,
                    projected,
                    args.image_size,
                    args.crop_padding,
                )
                records.append(
                    {
                        "scene_id": scene_id,
                        "frame_id": frame_id,
                        "instance_id": instance_id,
                        "obj_id": int(gt["obj_id"]),
                        "visib_fract": visib,
                        "group": f"{group[0]:06d}_{group[1]:06d}",
                        "source_image": str(image_path),
                        "mask_path": str(mask_path),
                        "K": K.tolist(),
                        "rotation": rotation.tolist(),
                        "translation_mm": translation.tolist(),
                        "corners_3d_mm": corners_3d.tolist(),
                        "corners_2d_original": projected.tolist(),
                        "corners_2d_crop": crop_corners.tolist(),
                        "crop": crop_metadata,
                        "_crop_image": crop,
                    }
                )
    return records


def assign_splits(records: list[dict], val_fraction: float) -> None:
    groups = sorted({record["group"] for record in records})
    val_count = max(1, math.ceil(len(groups) * val_fraction))
    val_groups = set(groups[-val_count:])
    for record in records:
        record["split"] = "val" if record["group"] in val_groups else "train"


def main() -> int:
    args = parse_args()
    if args.output.exists() and any(args.output.iterdir()) and not args.force:
        raise FileExistsError(f"{args.output} is not empty; pass --force")

    records = discover_records(args)
    if not records:
        raise RuntimeError("no valid BOP instances found")
    assign_splits(records, args.val_fraction)

    crops_dir = args.output / "crops"
    qa_dir = args.output / "qa"
    crops_dir.mkdir(parents=True, exist_ok=True)
    qa_dir.mkdir(parents=True, exist_ok=True)

    clean_records = []
    for index, record in enumerate(records):
        sample_id = (
            f"s{record['scene_id']:06d}_f{record['frame_id']:06d}"
            f"_i{record['instance_id']:03d}"
        )
        crop_path = crops_dir / f"{sample_id}.jpg"
        cv2.imwrite(str(crop_path), record.pop("_crop_image"))
        record["sample_id"] = sample_id
        record["crop_image"] = str(crop_path)
        clean_records.append(record)
        if index < args.qa_count:
            crop = cv2.imread(str(crop_path), cv2.IMREAD_COLOR)
            overlay = draw_box(crop, np.asarray(record["corners_2d_crop"]))
            cv2.imwrite(str(qa_dir / f"{sample_id}_gt.jpg"), overlay)

    manifest_path = args.output / "manifest.jsonl"
    with manifest_path.open("w", encoding="utf-8") as handle:
        for record in clean_records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    counts = {
        split: sum(record["split"] == split for record in clean_records)
        for split in ("train", "val")
    }
    metadata = {
        "source_bop_dataset": str(args.bop_dataset),
        "image_size": args.image_size,
        "crop_padding": args.crop_padding,
        "frames_per_render_scene": args.frames_per_render_scene,
        "samples": len(clean_records),
        "counts": counts,
        "groups": sorted({record["group"] for record in clean_records}),
        "warning": "Pilot flow validation only; not a final training dataset.",
    }
    (args.output / "metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(metadata, indent=2, ensure_ascii=False))
    print(f"manifest: {manifest_path}")
    print(f"qa: {qa_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
