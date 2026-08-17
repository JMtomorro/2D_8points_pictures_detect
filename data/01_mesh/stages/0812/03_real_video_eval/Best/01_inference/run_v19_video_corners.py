#!/usr/bin/env python3
"""Run the frozen V16 crop -> V19 calibrated 2D-corner pipeline on video.

This stage deliberately draws raw 2D fixed-ID corner predictions.  It does not
solve PnP, redraw a rigid cuboid, train on real pixels, or claim accuracy in the
absence of dense real corner ground truth.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import cv2
import numpy as np
import torch


EDGES = (
    (0, 1), (1, 2), (2, 3), (3, 0),
    (4, 5), (5, 6), (6, 7), (7, 4),
    (0, 4), (1, 5), (2, 6), (3, 7),
)
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def load_module(path: Path):
    spec = importlib.util.spec_from_file_location("corner_v19", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def clip_crop_box(box, width: int, height: int) -> tuple[int, int, int, int]:
    x1 = max(0, min(width - 1, int(np.floor(box[0]))))
    y1 = max(0, min(height - 1, int(np.floor(box[1]))))
    x2 = max(x1 + 1, min(width, int(np.ceil(box[2]))))
    y2 = max(y1 + 1, min(height, int(np.ceil(box[3]))))
    return x1, y1, x2, y2


def crop_to_tensor(frame: np.ndarray, box, size: int = 256) -> tuple[torch.Tensor, tuple]:
    height, width = frame.shape[:2]
    clipped = clip_crop_box(box, width, height)
    x1, y1, x2, y2 = clipped
    crop = cv2.resize(frame[y1:y2, x1:x2], (size, size), interpolation=cv2.INTER_LINEAR)
    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    tensor = torch.from_numpy(rgb.transpose(2, 0, 1)).float() / 255.0
    return (tensor - MEAN) / STD, clipped


def normalized_to_frame(points_norm: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    x1, y1, x2, y2 = box
    result = points_norm.copy()
    result[:, 0] = x1 + result[:, 0] * max(x2 - x1 - 1, 1)
    result[:, 1] = y1 + result[:, 1] * max(y2 - y1 - 1, 1)
    return result


def find_wrist_item(prediction: dict, wrist: int) -> dict | None:
    for local_index, item in enumerate(prediction.get("boxes", [])):
        if int(item.get("wrist_roi_index", local_index)) == int(wrist):
            return item
    return None


def temporal_frame_indices(frame_index: int, n_frames: int, clip_length: int,
                           mode: str) -> list[int]:
    if mode == "causal":
        offsets = range(-(clip_length - 1), 1)
    elif mode == "center":
        radius = clip_length // 2
        offsets = range(-radius, radius + 1)
    else:
        raise ValueError(f"unknown temporal mode: {mode}")
    return [min(max(frame_index + offset, 0), n_frames - 1) for offset in offsets]


def distribution(values: list[float]) -> dict:
    if not values:
        return {"n": 0, "mean": None, "median": None, "p90": None, "p95": None}
    array = np.asarray(values, dtype=np.float64)
    return {
        "n": int(len(array)),
        "mean": float(array.mean()),
        "median": float(np.median(array)),
        "p90": float(np.quantile(array, 0.90)),
        "p95": float(np.quantile(array, 0.95)),
    }


def resolve_decoder_config(model_config: dict) -> dict:
    """Read legacy decoder metadata or the frozen V39 training defaults."""
    required = (
        "heatmap_size", "visibility_threshold",
        "concentration_threshold", "completion_alpha",
    )
    if all(key in model_config for key in required):
        return {key: model_config[key] for key in required}
    if model_config.get("architecture") == "ResNet18-FPN-V39-joint-single-frame":
        return {
            "heatmap_size": model_config["heatmap_size"],
            "visibility_threshold": 0.30,
            "concentration_threshold": 0.70,
            "completion_alpha": 1.0,
        }
    if model_config.get("architecture") == "ResNet18_FPN_zero_init_temporal_residual":
        return {
            "heatmap_size": model_config["heatmap_size"],
            "visibility_threshold": 0.30,
            "concentration_threshold": 0.70,
            "completion_alpha": 1.0,
        }
    missing = [key for key in required if key not in model_config]
    raise KeyError(f"checkpoint model_config lacks decoder fields: {missing}")


def parse_args() -> argparse.Namespace:
    stage = next(
        parent for parent in Path(__file__).resolve().parents
        if (parent / "01_YOLO_train/Best").is_dir()
        and (parent / "02_corner_pose/Best").is_dir()
    )
    project = stage.parents[3]
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--video", type=Path,
        default=project / "data/00_raw/test_raw_video.mp4",
    )
    parser.add_argument(
        "--pose-crops", type=Path,
        default=stage / "01_YOLO_train/Best/03_pose_crop_v16/result/03_real_eval/"
        "v16_full_pose_crops/frame_predictions.json",
    )
    parser.add_argument(
        "--trainer", type=Path,
        default=stage / "02_corner_pose/Best/04_training_code/"
        "train_corner_completion_v19.py",
    )
    parser.add_argument(
        "--weights", type=Path,
        default=stage / "02_corner_pose/Best/06_result_v19/best_calibrated.pt",
    )
    parser.add_argument(
        "--temporal-trainer", type=Path,
        default=stage / "02_corner_pose/03_training/train_corner_temporal_v38.py",
    )
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--presence-threshold", type=float, default=0.29936763644218445)
    parser.add_argument("--disable-completion", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    predictions = json.loads(args.pose_crops.read_text())
    trainer = load_module(args.trainer)
    checkpoint = torch.load(args.weights, map_location="cpu", weights_only=False)
    config = checkpoint["model_config"]
    decoder = resolve_decoder_config(config)
    heatmap_size = int(decoder["heatmap_size"])
    vis_threshold = float(decoder["visibility_threshold"])
    conc_threshold = float(decoder["concentration_threshold"])
    completion_alpha = float(decoder["completion_alpha"])
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    temporal_enabled = (
        config.get("architecture") == "ResNet18_FPN_zero_init_temporal_residual"
    )
    if temporal_enabled:
        temporal_trainer = load_module(args.temporal_trainer)
        clip_length = int(config.get("clip_length", 3))
        if clip_length != 3:
            raise ValueError("real-video temporal inference currently requires clip_length=3")
        temporal_mode = str(config.get("temporal_mode", "center"))
        align_crops = config.get("crop_alignment") == "neighbor_to_target_affine"
        model = temporal_trainer.TemporalCornerNet(
            heatmap_size, clip_length, temporal_mode
        ).to(device)
    else:
        clip_length = 1
        temporal_mode = "center"
        align_crops = False
        model = trainer.ResNetFPNCornerNet(heatmap_size).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    capture = cv2.VideoCapture(str(args.video))
    if not capture.isOpened():
        raise FileNotFoundError(args.video)
    total_video_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n_frames = min(total_video_frames, len(predictions))
    if args.max_frames > 0:
        n_frames = min(n_frames, args.max_frames)

    args.output.mkdir(parents=True, exist_ok=True)
    output_video = args.output / "v19_2d_corners.mp4"
    writer = cv2.VideoWriter(
        str(output_video), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
    )
    if not writer.isOpened():
        raise RuntimeError(f"cannot create {output_video}")

    previous = {}
    normalized_motion, pixel_motion = [], []
    frame_rows = []
    detections = accepted = rejected = completed_points = 0
    colors = {0: (255, 180, 0), 1: (255, 0, 220)}

    ok, frame = capture.read()
    if not ok:
        raise RuntimeError("video has no readable frame")
    previous_frame = frame
    previous_previous_frame = frame
    if n_frames > 1:
        ok, next_frame = capture.read()
        if not ok:
            raise RuntimeError("video ended at frame 1")
    else:
        next_frame = frame

    for frame_index in range(n_frames):
        display = frame.copy()
        pred_frame = predictions[frame_index]
        if int(pred_frame["frame"]) != frame_index:
            raise ValueError(f"prediction/frame mismatch at {frame_index}")
        items = pred_frame.get("boxes", [])
        detections += len(items)
        tensors, boxes = [], []
        for item in items:
            detector_box = item.get("detector_xyxy")
            if detector_box is not None:
                dx1, dy1, dx2, dy2 = np.rint(detector_box).astype(int)
                cv2.rectangle(display, (dx1, dy1), (dx2, dy2), (40, 40, 255), 2)
                cv2.putText(
                    display, f"YOLO {float(item.get('confidence', 0)):.2f}",
                    (dx1, max(18, dy1 - 5)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.44, (40, 40, 255), 1, cv2.LINE_AA,
                )
            tensor, clipped = crop_to_tensor(frame, item["xyxy"])
            if temporal_enabled:
                wrist = int(item.get("wrist_roi_index", len(tensors)))
                neighbor_tensors = []
                if temporal_mode == "causal":
                    neighbor_specs = tuple(zip(
                        temporal_frame_indices(
                            frame_index, n_frames, clip_length, temporal_mode
                        ),
                        (previous_previous_frame, previous_frame, frame),
                    ))
                else:
                    neighbor_specs = (
                        (max(frame_index - 1, 0), previous_frame),
                        (frame_index, frame),
                        (min(frame_index + 1, n_frames - 1), next_frame),
                    )
                for neighbor_index, neighbor_frame in neighbor_specs:
                    if align_crops:
                        neighbor_tensor, _ = crop_to_tensor(
                            neighbor_frame, item["xyxy"]
                        )
                        neighbor_tensors.append(neighbor_tensor)
                    else:
                        neighbor_item = find_wrist_item(predictions[neighbor_index], wrist)
                        if neighbor_item is None:
                            neighbor_tensors.append(tensor)
                        else:
                            neighbor_tensor, _ = crop_to_tensor(
                                neighbor_frame, neighbor_item["xyxy"]
                            )
                            neighbor_tensors.append(neighbor_tensor)
                tensors.append(torch.cat(neighbor_tensors, dim=0))
            else:
                tensors.append(tensor)
            boxes.append(clipped)
            px1, py1, px2, py2 = clipped
            cv2.rectangle(display, (px1, py1), (px2, py2), (40, 220, 40), 1)

        row = {"frame": frame_index, "objects": []}
        if tensors:
            batch = torch.stack(tensors).to(device)
            with torch.no_grad():
                logits, vis_logits, presence_logits, completion_norm = model(batch)
                heatmap_xy, concentration = trainer.decode_window(logits)
                completion_xy = completion_norm * (heatmap_size - 1)
                if args.disable_completion:
                    fused_xy = heatmap_xy
                else:
                    fused_xy = trainer.fuse_corner_coordinates(
                        heatmap_xy, completion_xy, vis_logits, vis_threshold,
                        concentration, conc_threshold, completion_alpha,
                    )
            points_norm = (fused_xy / max(heatmap_size - 1, 1)).cpu().numpy()
            heatmap_points_norm = (
                heatmap_xy / max(heatmap_size - 1, 1)
            ).cpu().numpy()
            presence = torch.sigmoid(presence_logits).cpu().numpy()
            visibility_np = torch.sigmoid(vis_logits).cpu().numpy()
            replaced = (
                (torch.sigmoid(vis_logits) < vis_threshold)
                & (concentration < conc_threshold)
            ).cpu().numpy()
            if args.disable_completion:
                replaced[:] = False
            concentration_np = concentration.cpu().numpy()

            for local_index, (item, box) in enumerate(zip(items, boxes)):
                wrist = int(item.get("wrist_roi_index", local_index))
                probability = float(presence[local_index])
                is_accepted = probability >= args.presence_threshold
                accepted += int(is_accepted)
                rejected += int(not is_accepted)
                completed_points += int(replaced[local_index].sum())
                points = normalized_to_frame(points_norm[local_index], box)
                heatmap_peaks = normalized_to_frame(
                    heatmap_points_norm[local_index], box
                )
                object_row = {
                    "wrist_roi_index": wrist,
                    "presence": probability,
                    "accepted": is_accepted,
                    "completed_corner_ids": np.flatnonzero(replaced[local_index]).tolist(),
                    "concentration_median": float(np.median(concentration_np[local_index])),
                    "heatmap_peaks_frame": heatmap_peaks.tolist(),
                    "corner_visibility": visibility_np[local_index].tolist(),
                    "corner_concentration": concentration_np[local_index].tolist(),
                    "corner_reliability": (
                        visibility_np[local_index] * concentration_np[local_index]
                    ).tolist(),
                    "temporal_support": (
                        [float(clip_length - 1)] * 8 if temporal_enabled else [0.0] * 8
                    ),
                    "corners_frame": points.tolist(),
                }
                row["objects"].append(object_row)

                if not is_accepted:
                    continue
                if wrist in previous and previous[wrist]["frame"] == frame_index - 1:
                    normalized_motion.append(float(np.linalg.norm(
                        points_norm[local_index] - previous[wrist]["normalized"], axis=1
                    ).mean()))
                    pixel_motion.append(float(np.linalg.norm(
                        points - previous[wrist]["frame_points"], axis=1
                    ).mean()))
                previous[wrist] = {
                    "frame": frame_index,
                    "normalized": points_norm[local_index].copy(),
                    "frame_points": points.copy(),
                }

                color = colors.get(wrist, (0, 200, 255))
                for a, b in EDGES:
                    cv2.line(
                        display, tuple(np.rint(points[a]).astype(int)),
                        tuple(np.rint(points[b]).astype(int)), color, 2, cv2.LINE_AA,
                    )
                for corner_id, point in enumerate(points):
                    x, y = np.rint(point).astype(int)
                    point_color = (0, 255, 255) if replaced[local_index, corner_id] else color
                    cv2.circle(display, (x, y), 3, point_color, -1, cv2.LINE_AA)
                    cv2.putText(
                        display, str(corner_id), (x + 3, y - 3),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1, cv2.LINE_AA,
                    )
                x1, y1, _, _ = box
                cv2.putText(
                    display, f"W{wrist} p={probability:.2f} fill={int(replaced[local_index].sum())}",
                    (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.52,
                    color, 2, cv2.LINE_AA,
                )

        cv2.rectangle(display, (0, 0), (width, 28), (0, 0, 0), -1)
        cv2.putText(
            display, (
                f"red=YOLO green=V16 crop | "
                f"{'V51 causal temporal' if temporal_enabled and temporal_mode == 'causal' else 'V46 temporal' if temporal_enabled else 'V19 raw'} 2D | "
                f"frame {frame_index}/{n_frames - 1}"
            ),
            (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA,
        )
        writer.write(display)
        frame_rows.append(row)
        if frame_index + 1 < n_frames:
            previous_previous_frame, previous_frame, frame = (
                previous_frame, frame, next_frame
            )
            if frame_index + 2 < n_frames:
                ok, next_frame = capture.read()
                if not ok:
                    raise RuntimeError(f"video ended at frame {frame_index + 2}")
            else:
                next_frame = frame

    capture.release()
    writer.release()
    summary = {
        "pipeline": (
            "V16 pose crop -> V51 causal aligned three-frame fixed-ID 2D corners"
            if temporal_enabled and temporal_mode == "causal" and align_crops else
            "V16 pose crop -> V46 three-frame fixed-ID 2D corners" if temporal_enabled else
            "V16 pose crop -> V19 calibrated fixed-ID 2D corners"
        ),
        "frames": n_frames,
        "fps": fps,
        "resolution": [width, height],
        "pose_crop_detections": detections,
        "presence_accepted": accepted,
        "presence_rejected": rejected,
        "completion_points": completed_points,
        "completion_fraction": completed_points / max(detections * 8, 1),
        "temporal_proxy": {
            "normalized_corner_step": distribution(normalized_motion),
            "frame_pixel_corner_step": distribution(pixel_motion),
            "note": "Adjacent-frame raw-prediction motion; includes true object/camera motion and is not accuracy.",
        },
        "model": str(args.weights),
        "crop_predictions": str(args.pose_crops),
        "video": str(args.video),
        "decoder": {
            "completion_enabled": not args.disable_completion,
            "visibility_threshold": vis_threshold,
            "concentration_threshold": conc_threshold,
            "completion_alpha": completion_alpha,
            "presence_threshold": args.presence_threshold,
            "temporal_enabled": temporal_enabled,
            "clip_length": clip_length,
            "temporal_mode": temporal_mode,
            "crop_alignment": "current_box_full_frame" if align_crops else "none",
        },
        "device": str(device),
        "claim_limit": "No dense real corner GT; no PnP; stability proxies are not precision/recall.",
    }
    (args.output / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    with (args.output / "frame_predictions.jsonl").open("w", encoding="utf-8") as handle:
        for row in frame_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    report = [
        "# V19 真实视频二维角点评测",
        "",
        f"- 帧数：{n_frames}；V16 crop：{detections}；presence 接受/拒绝：{accepted}/{rejected}；",
        f"- 补全角点：{completed_points}（{summary['completion_fraction']:.2%}）；",
        f"- 归一化相邻帧角点步长中位/P95："
        f"{summary['temporal_proxy']['normalized_corner_step']['median']} / "
        f"{summary['temporal_proxy']['normalized_corner_step']['p95']}；",
        f"- 像素相邻帧角点步长中位/P95："
        f"{summary['temporal_proxy']['frame_pixel_corner_step']['median']} / "
        f"{summary['temporal_proxy']['frame_pixel_corner_step']['p95']} px。",
        "",
        "画面是模型原始固定编号二维角点连线，没有 PnP 或刚体重绘。由于没有密集真实角点 GT，"
        "上述时序量只用于定位跳动，不代表准确率。",
        "",
    ]
    (args.output / "REPORT.md").write_text("\n".join(report), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
