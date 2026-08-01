#!/usr/bin/env python3
"""检查 BOP 合成数据的完整性、目标尺度和观察方向覆盖（支持多实例）。"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--output-json", type=Path)
    parser.add_argument("--preview", type=Path)
    parser.add_argument("--preview-count", type=int, default=16)
    parser.add_argument("--min-frames", type=int, default=100)
    return parser.parse_args()


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def numeric_keys(data: dict) -> set[int]:
    return {int(key) for key in data}


def summarize(values: list[float]) -> dict:
    array = np.asarray(values, dtype=np.float64)
    if array.size == 0:
        return {}
    return {
        "min": round(float(array.min()), 6),
        "p05": round(float(np.percentile(array, 5)), 6),
        "median": round(float(np.median(array)), 6),
        "mean": round(float(array.mean()), 6),
        "p95": round(float(np.percentile(array, 95)), 6),
        "max": round(float(array.max()), 6),
    }


def view_bin(rotation: np.ndarray, translation: np.ndarray) -> str:
    camera_in_model = -(rotation.T @ translation)
    direction = camera_in_model / np.linalg.norm(camera_in_model)
    axis = int(np.argmax(np.abs(direction)))
    sign = "+" if direction[axis] >= 0 else "-"
    return f"{sign}{'XYZ'[axis]}"


def build_preview(
    records: list[dict],
    output: Path,
    count: int,
) -> None:
    if not records:
        return
    indices = np.linspace(0, len(records) - 1, min(count, len(records))).astype(int)
    tiles = []
    for index in indices:
        record = records[index]
        image = cv2.imread(record["rgb_path"], cv2.IMREAD_COLOR)
        x, y, width, height = record["bbox_visib"]
        cv2.rectangle(
            image,
            (x, y),
            (x + width, y + height),
            (80, 220, 80),
            2,
        )
        label = (
            f"{record['frame_id']:03d} {record['view_bin']} "
            f"{record['distance_mm']:.0f}mm"
        )
        cv2.putText(
            image,
            label,
            (8, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (40, 240, 240),
            2,
            cv2.LINE_AA,
        )
        tiles.append(image)

    columns = 4
    rows = int(np.ceil(len(tiles) / columns))
    height, width = tiles[0].shape[:2]
    canvas = np.zeros((rows * height, columns * width, 3), dtype=np.uint8)
    for index, tile in enumerate(tiles):
        row, column = divmod(index, columns)
        canvas[row * height : (row + 1) * height,
               column * width : (column + 1) * width] = tile
    output.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output), canvas)


def main() -> int:
    args = parse_args()
    train_root = args.dataset / "train_pbr"
    corners_path = args.dataset / "models" / "bbox_corners_mm.json"
    if not corners_path.exists():
        raise FileNotFoundError(f"缺少固定三维八角点：{corners_path}")
    corners = np.asarray(load_json(corners_path)["corners"], dtype=np.float64)
    scene_dirs = sorted(path for path in train_root.iterdir() if path.is_dir())

    missing_files: list[str] = []
    records: list[dict] = []
    scene_summaries: list[dict] = []

    for scene_dir in scene_dirs:
        required_json = {
            name: scene_dir / f"{name}.json"
            for name in ("scene_gt", "scene_camera", "scene_gt_info")
        }
        for path in required_json.values():
            if not path.exists():
                missing_files.append(str(path))
        if any(not path.exists() for path in required_json.values()):
            continue

        scene_gt = load_json(required_json["scene_gt"])
        scene_camera = load_json(required_json["scene_camera"])
        scene_info = load_json(required_json["scene_gt_info"])
        gt_keys = numeric_keys(scene_gt)
        camera_keys = numeric_keys(scene_camera)
        info_keys = numeric_keys(scene_info)
        common_keys = sorted(gt_keys & camera_keys & info_keys)
        scene_summaries.append(
            {
                "scene": scene_dir.name,
                "scene_gt": len(gt_keys),
                "scene_camera": len(camera_keys),
                "scene_gt_info": len(info_keys),
                "共同帧": len(common_keys),
            }
        )

        for frame_id in common_keys:
            key = str(frame_id)
            n_gt = len(scene_gt[key])
            n_info = len(scene_info[key])
            if n_gt == 0 or n_gt != n_info:
                missing_files.append(
                    f"{scene_dir}: frame {frame_id} gt/info 数量不一致 ({n_gt}/{n_info})"
                )
                continue

            rgb_path = scene_dir / "rgb" / f"{frame_id:06d}.jpg"
            depth_path = scene_dir / "depth" / f"{frame_id:06d}.png"
            if not rgb_path.exists() or not depth_path.exists():
                if not rgb_path.exists():
                    missing_files.append(str(rgb_path))
                if not depth_path.exists():
                    missing_files.append(str(depth_path))
                continue

            image = cv2.imread(str(rgb_path), cv2.IMREAD_COLOR)
            depth = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
            if image is None or depth is None:
                missing_files.append(f"{scene_dir}: frame {frame_id} 图像不可读")
                continue

            height, width = image.shape[:2]
            grayscale = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            camera_matrix = np.asarray(
                scene_camera[key]["cam_K"], dtype=np.float64
            ).reshape(3, 3)

            for instance_id in range(n_gt):
                mask_path = (
                    scene_dir / "mask" / f"{frame_id:06d}_{instance_id:06d}.png"
                )
                visible_path = (
                    scene_dir
                    / "mask_visib"
                    / f"{frame_id:06d}_{instance_id:06d}.png"
                )
                if not mask_path.exists() or not visible_path.exists():
                    if not mask_path.exists():
                        missing_files.append(str(mask_path))
                    if not visible_path.exists():
                        missing_files.append(str(visible_path))
                    continue

                mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
                visible = cv2.imread(str(visible_path), cv2.IMREAD_GRAYSCALE)
                if mask is None or visible is None:
                    missing_files.append(
                        f"{scene_dir}: frame {frame_id} inst {instance_id} 掩码不可读"
                    )
                    continue

                visible_pixels = visible > 0
                mask_pixels = mask > 0
                visible_count = int(np.count_nonzero(visible_pixels))
                mask_count = int(np.count_nonzero(mask_pixels))
                object_brightness = (
                    float(grayscale[visible_pixels].mean())
                    if visible_count
                    else 0.0
                )
                background_pixels = ~mask_pixels
                background_brightness = (
                    float(grayscale[background_pixels].mean())
                    if np.any(background_pixels)
                    else 0.0
                )

                gt = scene_gt[key][instance_id]
                info = scene_info[key][instance_id]
                rotation = np.asarray(gt["cam_R_m2c"], dtype=np.float64).reshape(
                    3, 3
                )
                translation = np.asarray(gt["cam_t_m2c"], dtype=np.float64)
                distance = float(np.linalg.norm(translation))
                corners_camera = (rotation @ corners.T).T + translation
                projected_homogeneous = (camera_matrix @ corners_camera.T).T
                projected_corners = (
                    projected_homogeneous[:, :2]
                    / projected_homogeneous[:, 2:3]
                )
                corners_in_image = (
                    (projected_corners[:, 0] >= 0)
                    & (projected_corners[:, 0] < width)
                    & (projected_corners[:, 1] >= 0)
                    & (projected_corners[:, 1] < height)
                )
                bbox = [int(value) for value in info["bbox_visib"]]
                records.append(
                    {
                        "scene": scene_dir.name,
                        "frame_id": frame_id,
                        "instance_id": instance_id,
                        "rgb_path": str(rgb_path),
                        "bbox_visib": bbox,
                        "bbox_min_side_px": min(bbox[2], bbox[3]),
                        "bbox_area_fraction": bbox[2]
                        * bbox[3]
                        / (width * height),
                        "mask_area_fraction": mask_count / (width * height),
                        "visible_area_fraction": visible_count
                        / (width * height),
                        "visibility_fraction": float(info["visib_fract"]),
                        "object_brightness": object_brightness,
                        "background_brightness": background_brightness,
                        "brightness_contrast": abs(
                            object_brightness - background_brightness
                        ),
                        "nonzero_depth_fraction_in_mask": (
                            float(np.count_nonzero(depth[mask_pixels]))
                            / max(mask_count, 1)
                        ),
                        "distance_mm": distance,
                        "view_bin": view_bin(rotation, translation),
                        "all_corner_depths_positive": bool(
                            np.all(corners_camera[:, 2] > 0)
                        ),
                        "corners_in_image": int(
                            np.count_nonzero(corners_in_image)
                        ),
                    }
                )

    view_counts = Counter(record["view_bin"] for record in records)
    min_sides = [record["bbox_min_side_px"] for record in records]
    mask_fractions = [record["mask_area_fraction"] for record in records]
    visibility = [record["visibility_fraction"] for record in records]
    contrast = [record["brightness_contrast"] for record in records]
    object_brightness = [record["object_brightness"] for record in records]
    depth_validity = [
        record["nonzero_depth_fraction_in_mask"] for record in records
    ]
    distances = [record["distance_mm"] for record in records]
    corners_in_image = [record["corners_in_image"] for record in records]
    positive_corner_depths = [
        record["all_corner_depths_positive"] for record in records
    ]

    checks = {
        "达到最小帧数": len(records) >= args.min_frames,
        "文件与标注完整": not missing_files,
        "至少95%帧的可见框短边不小于40像素": (
            bool(min_sides) and float(np.percentile(min_sides, 5)) >= 40
        ),
        "至少95%帧的物体掩码不少于画面0.5%": (
            bool(mask_fractions)
            and float(np.percentile(mask_fractions, 5)) >= 0.005
        ),
        "所有深度掩码区域有效": (
            bool(depth_validity) and min(depth_validity) >= 0.999
        ),
        "六个主观察方向均有覆盖": all(
            view_counts.get(label, 0) > 0
            for label in ("+X", "-X", "+Y", "-Y", "+Z", "-Z")
        ),
        "所有三维角点均位于相机前方": (
            bool(positive_corner_depths) and all(positive_corner_depths)
        ),
        "所有帧的八个投影角点均在画面内": (
            bool(corners_in_image) and min(corners_in_image) == 8
        ),
    }

    report = {
        "数据集": str(args.dataset),
        "场景目录数": len(scene_dirs),
        "有效帧数": len(records),
        "缺失或异常项": missing_files,
        "分场景计数": scene_summaries,
        "观察方向计数": dict(sorted(view_counts.items())),
        "可见框短边_px": summarize(min_sides),
        "物体掩码画面占比": summarize(mask_fractions),
        "可见比例": summarize(visibility),
        "物体亮度_0到255": summarize(object_brightness),
        "物体背景亮度差": summarize(contrast),
        "掩码内有效深度比例": summarize(depth_validity),
        "相机距离_mm": summarize(distances),
        "每帧落在画面内的投影角点数": summarize(corners_in_image),
        "自动检查": checks,
        "通过全部自动检查": all(checks.values()),
    }

    output_text = json.dumps(report, indent=2, ensure_ascii=False)
    print(output_text)
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(output_text + "\n", encoding="utf-8")
    if args.preview:
        build_preview(records, args.preview, args.preview_count)
        print(f"预览图：{args.preview}")
    return 0 if report["通过全部自动检查"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
