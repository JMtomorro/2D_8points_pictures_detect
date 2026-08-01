#!/usr/bin/env python3
"""汇总 BB8 过夜实验，并生成真实标签与固定视频的同帧对照图。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


EDGES = (
    (0, 1), (1, 2), (2, 3), (3, 0),
    (4, 5), (5, 6), (6, 7), (7, 4),
    (0, 4), (1, 5), (2, 6), (3, 7),
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--stage",
        type=Path,
        default=Path("data/05_test/stages/STAGE-B6_bb8_v3_overnight"),
    )
    p.add_argument("--output-json", type=Path, default=Path("data/05_test/COMPARE_B6_overnight.json"))
    p.add_argument(
        "--output-predictions",
        type=Path,
        default=Path("data/05_test/VIEW_B6_real_predictions_compare.jpg"),
    )
    p.add_argument(
        "--output-video",
        type=Path,
        default=Path("data/05_test/VIEW_B6_video_compare.jpg"),
    )
    p.add_argument(
        "--output-full-video",
        type=Path,
        default=Path("data/05_test/VIEW_B6_best_full_stills.jpg"),
    )
    p.add_argument(
        "--output-full-track",
        type=Path,
        default=Path("data/05_test/VIEW_B6_temporal_track_full_stills.jpg"),
    )
    p.add_argument(
        "--output-compliant-measure",
        type=Path,
        default=Path("data/05_test/VIEW_B6_compliant_measurement_full_stills.jpg"),
    )
    p.add_argument(
        "--output-compliant-track",
        type=Path,
        default=Path("data/05_test/VIEW_B6_compliant_track_full_stills.jpg"),
    )
    return p.parse_args()


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def metric_subset(metrics: dict) -> dict:
    keys = (
        "n", "same_id_mean_px", "true_hungarian_mean_px", "non_identity_ratio",
        "pck@5px_per_corner", "pck@10px_per_corner", "pck@25px_per_corner",
    )
    return {key: metrics[key] for key in keys if key in metrics}


def collect(stage: Path) -> tuple[dict, dict[str, Path], dict[str, Path]]:
    audit_paths = {
        "baseline_argmax": stage / "baseline_glb_b3style_pad120/audit/baseline_glb_b3style_pad120_domain_audit.json",
        "E0_safe_localdecode": stage / "e0_localdecode/audit/e0_localdecode_domain_audit.json",
        "E1_hm128": stage / "e1_hm128/audit/e1_hm128_domain_audit.json",
        "E2_hm64": stage / "e2_hm64/audit/e2_hm64_domain_audit.json",
        "E3_hm128_lowreal": stage / "e3_hm128_lowreal/audit/e3_hm128_lowreal_domain_audit.json",
        "E4_conservative": stage / "e4_conservative/audit/e4_conservative_domain_audit.json",
        "E5_finalfit": stage / "e5_finalfit/audit/e5_finalfit_domain_audit.json",
        "C0_B3b_local": stage / "c0_compliant_b3b_local/audit/c0_compliant_b3b_local_domain_audit.json",
        "C3_current_conservative": stage / "c3_current_conservative/audit/c3_current_conservative_domain_audit.json",
    }
    pred_paths = {
        name: path.parents[1] / "predictions.jsonl"
        for name, path in audit_paths.items()
    }
    video_paths = {
        "E0_safe_pad120": stage / "VIDEO_e0_safe_localdecode.mp4",
        "E1_hm128": stage / "VIDEO_e1_hm128.mp4",
        "E5_finalfit": stage / "VIDEO_e5_finalfit.mp4",
        "E0_safe_pad135": stage / "VIDEO_e0_safe_localdecode_pad135.mp4",
        "E6b_temporal_track_assoc": stage / "VIDEO_e6b_temporal_track_assoc_pad135.mp4",
        "C0_B3b_local_pad120": stage / "VIDEO_compliant_b3b_local_pad120.mp4",
        "C1_B3b_local_pad135": stage / "VIDEO_compliant_b3b_local_pad135.mp4",
        "C2_B3b_track_pad120": stage / "VIDEO_compliant_b3b_track_pad120.mp4",
    }
    extra_video_jsons = {
        "E0_best_full_pad135": Path("data/05_test/VIEW_B6_best_safe_localdecode_full.json"),
        "E6b_temporal_track_full": Path("data/05_test/VIEW_B6_temporal_track_full.json"),
        "C0_B3b_measurement_full": Path("data/05_test/VIEW_B6_compliant_b3b_measurement_full.json"),
        "C2_B3b_track_full": Path("data/05_test/VIEW_B6_compliant_b3b_track_full.json"),
    }

    report: dict = {
        "purpose": "0731 BB8-v3 过夜实验：二维真实分段、独立 final 与固定视频统一复核",
        "selection_policy": (
            "real_val 仅用于训练期选择；real_final 在全部配方冻结后只复核一次。"
            "若重训练在 final 明显退化，则保留原权重，采用无训练的局部亚像素解码。"
        ),
        "models": {},
        "fixed_video": {},
    }
    for name, path in audit_paths.items():
        data = read_json(path)
        by_time = data["real_by_time_split_proposal"]
        report["models"][name] = {
            split: metric_subset(by_time[split])
            for split in ("real_adapt", "real_val", "real_final")
        }
    for name, path in video_paths.items():
        data = read_json(path.with_suffix(".json"))
        keys = (
            "processed_frames", "frames_with_det", "rigid_drawn", "gated",
            "reproj_mean", "reproj_median", "reproj_lt25_rate",
            "rot_jump_median_deg", "rot_jump_p90_deg",
            "held_drawn", "innovation_rejected",
        )
        report["fixed_video"][name] = {key: data[key] for key in keys if key in data}
    for name, path in extra_video_jsons.items():
        data = read_json(path)
        report["fixed_video"][name] = {key: data[key] for key in keys if key in data}
    report["research_best_but_license_restricted"] = {
        "name": "E0_safe_localdecode",
        "checkpoint": "data/04_train/corner_heatmap_v2_resnet_glb_b3style/best.pt",
        "decoder": "local_softargmax_r2",
        "video_crop_padding": 1.35,
        "video_mode": "rigid_gate",
        "reason": (
            "它是唯一同时保持独立 final、不降低视频覆盖，并改善 real_val PCK@10 的方案；"
            "所有重训练方案都在仅4实例的 final 上明显退化，因此不能替换生产基线。"
        ),
    }
    report["research_presentation_variant"] = {
        "name": "E6b_temporal_track_assoc",
        "base_model": "E0_safe_localdecode",
        "reason": (
            "在不改模型权重的前提下，使用最近中心双实例关联、45度旋转创新门控、"
            "SE(3) EMA 与最多2个输出帧的显式橙色 hold，减少闪烁和大跳变。"
            "它是展示层增强，不计作二维识别精度提升。"
        ),
    }
    report["winner"] = {
        "name": "C0_B3b_compliant_delivery",
        "checkpoint": "data/04_train/corner_heatmap_v2_resnet_b3b_geo/best.pt",
        "mesh": "data/01_mesh/current/models/obj_000001.ply",
        "decoder": "local_softargmax_r2",
        "video_crop_padding": 1.20,
        "video_mode": "rigid_gate",
        "reason": (
            "B3b仅使用current程序化工程模型的v4/v5合成数据和本项目真实标注；"
            "不依赖Hunyuan3D输出。GLB文件元数据指向Hunyuan3D-2mv，而其社区许可"
            "限制用输出改进其他AI模型，因此GLB训练线只保留研究审计，不作为合规交付。"
        ),
    }
    report["compliant_presentation_variant"] = {
        "name": "C2_B3b_track_pad120",
        "base_model": "C0_B3b_compliant_delivery",
        "note": "黄色为新姿态，橙色为最多2输出帧的显式hold；hold不计作识别成功。",
    }
    return report, pred_paths, video_paths


def label_image(img: np.ndarray, text: str, color=(255, 255, 255)) -> np.ndarray:
    out = img.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 34), (25, 25, 25), -1)
    cv2.putText(out, text, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.62, color, 2, cv2.LINE_AA)
    return out


def draw_box(img: np.ndarray, pts: np.ndarray, color: tuple[int, int, int], valid=None) -> None:
    valid = np.ones(8, dtype=bool) if valid is None else np.asarray(valid, dtype=bool)
    for a, b in EDGES:
        if valid[a] and valid[b]:
            cv2.line(img, tuple(np.rint(pts[a]).astype(int)), tuple(np.rint(pts[b]).astype(int)), color, 2, cv2.LINE_AA)
    for i, point in enumerate(pts):
        if valid[i]:
            xy = tuple(np.rint(point).astype(int))
            cv2.circle(img, xy, 4, color, -1, cv2.LINE_AA)
            cv2.putText(img, str(i), (xy[0] + 4, xy[1] - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, color, 1, cv2.LINE_AA)


def make_prediction_sheet(pred_paths: dict[str, Path], output: Path) -> None:
    names = ("E0_safe_localdecode", "E1_hm128", "E2_hm64", "E5_finalfit")
    rows_by_model = {
        name: {row["sample_id"]: row for row in read_jsonl(pred_paths[name]) if row.get("domain") == "real_final"}
        for name in names
    }
    sample_ids = sorted(set.intersection(*(set(rows) for rows in rows_by_model.values())))
    cells = []
    for sample_id in sample_ids:
        row_cells = []
        for col, name in enumerate(names):
            row = rows_by_model[name][sample_id]
            image = cv2.imread(row["crop_image"])
            if image is None:
                raise FileNotFoundError(row["crop_image"])
            image = cv2.resize(image, (256, 256), interpolation=cv2.INTER_AREA)
            gt = np.asarray(row["corners_2d_crop_gt"], dtype=np.float32)
            pred = np.asarray(row["corners_2d_crop_pred"], dtype=np.float32)
            valid = row.get("corner_valid", [1] * 8)
            draw_box(image, gt, (60, 220, 60), valid)
            draw_box(image, pred, (40, 40, 240), valid)
            title = name if col else f"{sample_id} | {name}"
            row_cells.append(label_image(image, title))
        cells.append(np.hstack(row_cells))
    sheet = np.vstack(cells)
    sheet = cv2.copyMakeBorder(sheet, 42, 0, 0, 0, cv2.BORDER_CONSTANT, value=(20, 20, 20))
    cv2.putText(
        sheet, "real_final: green=manual GT, red=prediction (hidden GT may be uncertain)",
        (10, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (235, 235, 235), 2, cv2.LINE_AA,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output), sheet)


def read_frame(path: Path, index: int) -> np.ndarray:
    cap = cv2.VideoCapture(str(path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, index)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"cannot read frame {index}: {path}")
    return frame


def make_video_sheet(video_paths: dict[str, Path], output: Path) -> None:
    frame_ids = (20, 85, 150, 220)
    rows = []
    for name, path in video_paths.items():
        cells = []
        for i, frame_id in enumerate(frame_ids):
            frame = read_frame(path, frame_id)
            h, w = frame.shape[:2]
            frame = cv2.resize(frame, (640, round(h * 640 / w)), interpolation=cv2.INTER_AREA)
            cells.append(label_image(frame, f"{name} | output frame {frame_id}" if i == 0 else f"frame {frame_id}"))
        rows.append(np.hstack(cells))
    sheet = np.vstack(rows)
    output.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output), sheet)


def make_full_video_sheet(path: Path, output: Path) -> None:
    cap = cv2.VideoCapture(str(path))
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    frame_ids = np.linspace(0, max(count - 1, 0), 8, dtype=int).tolist()
    cells = []
    for frame_id in frame_ids:
        frame = read_frame(path, frame_id)
        h, w = frame.shape[:2]
        frame = cv2.resize(frame, (640, round(h * 640 / w)), interpolation=cv2.INTER_AREA)
        cells.append(label_image(frame, f"output frame {frame_id}"))
    sheet = np.vstack((np.hstack(cells[:4]), np.hstack(cells[4:])))
    output.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output), sheet)


def main() -> int:
    args = parse_args()
    report, pred_paths, video_paths = collect(args.stage)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    make_prediction_sheet(pred_paths, args.output_predictions)
    make_video_sheet(video_paths, args.output_video)
    make_full_video_sheet(Path("data/05_test/VIEW_B6_best_safe_localdecode_full.mp4"), args.output_full_video)
    make_full_video_sheet(Path("data/05_test/VIEW_B6_temporal_track_full.mp4"), args.output_full_track)
    make_full_video_sheet(
        Path("data/05_test/VIEW_B6_compliant_b3b_measurement_full.mp4"),
        args.output_compliant_measure,
    )
    make_full_video_sheet(
        Path("data/05_test/VIEW_B6_compliant_b3b_track_full.mp4"),
        args.output_compliant_track,
    )
    print(json.dumps({
        "json": str(args.output_json),
        "predictions": str(args.output_predictions),
        "video": str(args.output_video),
        "full_video": str(args.output_full_video),
        "full_track": str(args.output_full_track),
        "compliant_measure": str(args.output_compliant_measure),
        "compliant_track": str(args.output_compliant_track),
        "winner": report["winner"]["name"],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
