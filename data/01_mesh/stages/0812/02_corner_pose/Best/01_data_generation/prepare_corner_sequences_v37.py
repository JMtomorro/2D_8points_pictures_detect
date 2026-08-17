#!/usr/bin/env python3
"""Create coherent 256px temporal crops from V37 SYNTH_ONLY source clips."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np


def stable_seed(text: str, seed: int) -> int:
    digest = hashlib.sha256(f"{seed}:{text}".encode()).digest()
    return int.from_bytes(digest[:8], "little") & 0x7FFFFFFF


def sequence_target_fraction(sequence_id: str, fractions: list[float], seed: int) -> float:
    if not fractions or any(not 0.0 < value < 1.0 for value in fractions):
        raise ValueError("target fractions must be non-empty and lie in (0, 1)")
    return float(fractions[stable_seed(sequence_id, seed) % len(fractions)])


def square_crop(
    image: np.ndarray, center: np.ndarray, side: float, output_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    side = max(float(side), 2.0)
    scale = output_size / side
    matrix = np.asarray([
        [scale, 0.0, output_size * 0.5 - scale * center[0]],
        [0.0, scale, output_size * 0.5 - scale * center[1]],
    ], dtype=np.float32)
    crop = cv2.warpAffine(
        image, matrix, (output_size, output_size), flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )
    return crop, matrix


def transform_points(points: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    homogeneous = np.concatenate([points, np.ones((len(points), 1))], axis=1)
    return homogeneous @ matrix.T


def sensorize(
    image: np.ndarray, rng: np.random.Generator, phase: float, profile: str,
) -> np.ndarray:
    image = image.astype(np.float32)
    if profile == "v46_high_quality":
        gain_range, noise_range, sigma_range, quality_range = (
            (0.92, 1.06), (0.4, 2.0), (0.0, 0.45), (94, 100)
        )
    elif profile == "v51_realistic":
        gain_range, noise_range, sigma_range, quality_range = (
            (0.84, 1.10), (0.7, 3.2), (0.05, 0.85), (76, 99)
        )
    else:
        gain_range, noise_range, sigma_range, quality_range = (
            (0.78, 1.08), (1.5, 5.0), (0.15, 1.1), (58, 94)
        )
    gain = rng.uniform(*gain_range) * (1.0 + 0.04 * np.sin(np.pi * phase))
    image = np.clip(
        image * gain + rng.normal(0.0, rng.uniform(*noise_range), image.shape), 0, 255
    )
    sigma = rng.uniform(*sigma_range)
    if sigma > 0.3:
        image = cv2.GaussianBlur(image.astype(np.uint8), (0, 0), sigma).astype(np.float32)
    if profile == "v51_realistic" and rng.random() < 0.35:
        kernel_size = int(rng.choice((3, 5, 7)))
        kernel = np.zeros((kernel_size, kernel_size), dtype=np.float32)
        if rng.random() < 0.5:
            kernel[kernel_size // 2, :] = 1.0 / kernel_size
        else:
            kernel[:, kernel_size // 2] = 1.0 / kernel_size
        image = cv2.filter2D(image, -1, kernel)
    quality = int(rng.integers(*quality_range))
    ok, encoded = cv2.imencode(".jpg", image.astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("JPEG sensor simulation failed")
    return cv2.imdecode(encoded, cv2.IMREAD_COLOR)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--crop-size", type=int, default=256)
    parser.add_argument("--target-fraction", type=float, default=0.56)
    parser.add_argument("--target-fractions", type=float, nargs="+")
    parser.add_argument(
        "--sensor-profile", choices=(
            "legacy", "v46_high_quality", "v51_realistic",
        ), default="legacy"
    )
    parser.add_argument("--seed", type=int, default=20260837)
    args = parser.parse_args()
    records = [json.loads(line) for line in args.source.read_text(encoding="utf-8").splitlines()]
    by_sequence: dict[str, list[dict]] = {}
    for record in records:
        if record.get("compliance") != "SYNTH_ONLY":
            raise ValueError("non-synthetic record refused")
        by_sequence.setdefault(record["sequence_id"], []).append(record)
    args.output.mkdir(parents=True, exist_ok=True)
    crop_dir = args.output / "crops"
    crop_dir.mkdir(parents=True, exist_ok=True)
    output_rows = []
    for sequence_id, sequence in sorted(by_sequence.items()):
        sequence.sort(key=lambda item: int(item["timestep"]))
        rng = np.random.default_rng(stable_seed(sequence_id, args.seed))
        directional = args.sensor_profile in ("v46_high_quality", "v51_realistic")
        scaled_temporal = args.sensor_profile == "v51_realistic"
        bias_limit = 0.050 if scaled_temporal else (0.025 if directional else 0.055)
        center_bias_start = rng.uniform(-bias_limit, bias_limit, size=2)
        center_bias_end = rng.uniform(-bias_limit, bias_limit, size=2)
        scale_start, scale_end = rng.uniform(
            0.90 if scaled_temporal else (0.97 if directional else 0.92),
            1.12 if scaled_temporal else (1.03 if directional else 1.10), size=2
        )
        target_fraction = sequence_target_fraction(
            sequence_id,
            args.target_fractions or [args.target_fraction],
            args.seed,
        )
        for record in sequence:
            timestep = int(record["timestep"])
            phase = timestep / max(int(record["clip_length"]) - 1, 1)
            points = np.asarray(record["corners_2d"], dtype=np.float64)
            target_center = (points.min(axis=0) + points.max(axis=0)) * 0.5
            max_side = float(np.max(np.ptp(points, axis=0)))
            bias = (1.0 - phase) * center_bias_start + phase * center_bias_end
            crop_center = target_center + bias * max_side
            crop_scale = (1.0 - phase) * scale_start + phase * scale_end
            crop_side = max_side / target_fraction * crop_scale
            image = cv2.imread(record["image"], cv2.IMREAD_COLOR)
            if image is None:
                raise FileNotFoundError(record["image"])
            crop, matrix = square_crop(image, crop_center, crop_side, args.crop_size)
            crop = sensorize(crop, rng, phase, args.sensor_profile)
            crop_points = transform_points(points, matrix)
            valid = (
                (crop_points[:, 0] >= 0) & (crop_points[:, 0] < args.crop_size)
                & (crop_points[:, 1] >= 0) & (crop_points[:, 1] < args.crop_size)
            )
            sample_id = f"{sequence_id}_t{timestep:02d}"
            crop_path = crop_dir / f"{sample_id}.jpg"
            if not cv2.imwrite(str(crop_path), crop, [cv2.IMWRITE_JPEG_QUALITY, 95]):
                raise RuntimeError(f"cannot write {crop_path}")
            output_rows.append({
                "split": record["split"],
                "sequence_id": sequence_id,
                "clip_index": record["clip_index"],
                "timestep": timestep,
                "clip_length": record["clip_length"],
                "side": record["side"],
                "wrist_roi_index": record["wrist_roi_index"],
                "sample_id": sample_id,
                "crop_image": str(crop_path.resolve()),
                "crop_size": args.crop_size,
                "crop_center_full_px": crop_center.tolist(),
                "crop_side_full_px": crop_side,
                "target_fraction": max_side / crop_side,
                "target_fraction_bucket": target_fraction,
                "corners_2d_crop": crop_points.tolist(),
                "corners_2d_original": points.tolist(),
                "corner_valid": valid.tolist(),
                "supervision_mask": valid.tolist(),
                "visibility": record["visibility"],
                "object_present": 1,
                "negative": False,
                "negative_type": None,
                "occlusion_mode": record["occlusion_mode"],
                "view_mode": record.get("view_mode", "legacy_random"),
                "render_profile": record.get("render_profile", "v37_legacy"),
                "screen_contract": record.get("screen_contract", "legacy_source"),
                "corner_id_policy": "fixed_0_to_7",
                "domain": (
                    "v51_scaled_aligned_temporal_synth" if scaled_temporal
                    else "v46_v44_directional_temporal_synth" if directional
                    else "v37_installed_context_temporal_synth"
                ),
                "sensor_profile": args.sensor_profile,
                "compliance": "SYNTH_ONLY",
            })
    manifest = args.output / "manifest.jsonl"
    with manifest.open("w", encoding="utf-8") as handle:
        for row in output_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps({
        "sequences": len(by_sequence), "samples": len(output_rows),
        "manifest": str(manifest), "compliance": "SYNTH_ONLY",
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
