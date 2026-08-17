#!/usr/bin/env python3
"""V32 robust alignment: trusted residual gates and explicit tag geometry."""
from __future__ import annotations

import argparse
import json
import subprocess
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from postprocess_v29_detector_anchor import (
    EDGES,
    design_matrix,
    project_theta,
    refit_projective,
    smooth_segment,
)
from postprocess_v30_tag_face import (
    BODY_FACE_IDS,
    BODY_HEIGHT_MM,
    BODY_LOCAL,
    BODY_WIDTH_MM,
    DirectTagDetector,
    TAG_SIDE_MM,
    TAG_TO_WRIST,
    body_face_from_tag,
    fuse_tag_face,
    h264_transcode_command,
)
from temporal_camera_v25 import (
    SHAPE_PARAMETER_MASK,
    affine_output_theta,
    recenter_projective_output,
)


AXIS_EDGES = (
    ((0, 3), (1, 2), (4, 7), (5, 6)),
    ((0, 1), (3, 2), (4, 5), (7, 6)),
    ((0, 4), (1, 5), (2, 6), (3, 7)),
)

# Pure-asset contract from action4_photoreal_0812_master.blend.  The small
# front screen occupies x=[-30.4025, 0.0956], z=[-17.4885, 16.6715] mm, so a
# centered square marker on it is not centered on the 70.5 x 44.2 mm body.
FRONT_BODY_FACE_IDS = np.asarray([4, 7, 3, 0], dtype=np.int64)
FRONT_SCREEN_CENTER_X_MM = (-30.4025 + 0.0956) * 0.5
FRONT_SCREEN_CENTER_Z_MM = (-17.4885 + 16.6715) * 0.5
FRONT_BODY_LOCAL = np.asarray(
    [
        [(-BODY_WIDTH_MM / 2 - FRONT_SCREEN_CENTER_X_MM) / TAG_SIDE_MM,
         -(BODY_HEIGHT_MM / 2 - FRONT_SCREEN_CENTER_Z_MM) / TAG_SIDE_MM],
        [(BODY_WIDTH_MM / 2 - FRONT_SCREEN_CENTER_X_MM) / TAG_SIDE_MM,
         -(BODY_HEIGHT_MM / 2 - FRONT_SCREEN_CENTER_Z_MM) / TAG_SIDE_MM],
        [(BODY_WIDTH_MM / 2 - FRONT_SCREEN_CENTER_X_MM) / TAG_SIDE_MM,
         -(-BODY_HEIGHT_MM / 2 - FRONT_SCREEN_CENTER_Z_MM) / TAG_SIDE_MM],
        [(-BODY_WIDTH_MM / 2 - FRONT_SCREEN_CENTER_X_MM) / TAG_SIDE_MM,
         -(-BODY_HEIGHT_MM / 2 - FRONT_SCREEN_CENTER_Z_MM) / TAG_SIDE_MM],
    ],
    dtype=np.float32,
)


def tag_face_contract(name: str) -> tuple[np.ndarray, np.ndarray]:
    if name == "rear_centered":
        return BODY_FACE_IDS.copy(), BODY_LOCAL.copy()
    if name == "front_screen_centered":
        return FRONT_BODY_FACE_IDS.copy(), FRONT_BODY_LOCAL.copy()
    raise ValueError(f"unknown tag body-face contract: {name}")


@dataclass
class TrustedTrackerResult:
    points: np.ndarray
    theta: np.ndarray
    used_trusted: np.ndarray
    used_trusted_count: int
    innovation_rejected_count: int
    geometry_rejected: bool
    source: str


def crop_jump_ratio(previous: np.ndarray, current: np.ndarray) -> float:
    previous = np.asarray(previous, dtype=np.float64)
    current = np.asarray(current, dtype=np.float64)
    previous_center = (previous[:2] + previous[2:]) * 0.5
    current_center = (current[:2] + current[2:]) * 0.5
    current_side = max(float(np.max(current[2:] - current[:2])), 1.0)
    return float(np.linalg.norm(current_center - previous_center) / current_side)


def scale_neutral_tag_face(
    tag_quad: np.ndarray, current_face: np.ndarray,
    body_local: np.ndarray = BODY_LOCAL,
) -> np.ndarray:
    """Use tag plane orientation/center while preserving current face RMS scale."""
    absolute_face = body_face_from_tag(tag_quad, body_local)
    current_face = np.asarray(current_face, dtype=np.float64).reshape(4, 2)
    absolute_centered = absolute_face - absolute_face.mean(axis=0)
    current_centered = current_face - current_face.mean(axis=0)
    absolute_rms = max(float(np.sqrt(np.square(absolute_centered).sum())), 1e-6)
    current_rms = max(float(np.sqrt(np.square(current_centered).sum())), 1e-6)
    tag_center = np.asarray(tag_quad, dtype=np.float64).reshape(4, 2).mean(axis=0)
    return absolute_centered * (current_rms / absolute_rms) + tag_center


def relative_geometry_tag_face(
    tag_quad: np.ndarray, current_face: np.ndarray,
    body_local: np.ndarray = BODY_LOCAL,
) -> np.ndarray:
    """Use Tag plane/offset while preserving the current body-face scale.

    Unlike the legacy ``scale_neutral_tag_face``, scaling is performed around
    the Tag center rather than the body-face center.  This preserves the
    screen-to-body center offset encoded by ``body_local`` while cancelling
    the unverified physical Tag side from the output scale.
    """
    tag_quad = np.asarray(tag_quad, dtype=np.float64).reshape(4, 2)
    tag_center = tag_quad.mean(axis=0)
    absolute_face = body_face_from_tag(tag_quad, body_local)
    current_face = np.asarray(current_face, dtype=np.float64).reshape(4, 2)
    absolute_centered = absolute_face - absolute_face.mean(axis=0)
    current_centered = current_face - current_face.mean(axis=0)
    absolute_rms = max(float(np.sqrt(np.square(absolute_centered).sum())), 1e-6)
    current_rms = max(float(np.sqrt(np.square(current_centered).sum())), 1e-6)
    return tag_center + (absolute_face - tag_center) * (current_rms / absolute_rms)


def update_tag_gain(
    previous: float, detected: bool, attack: float, release: float,
) -> float:
    """Attack/release envelope used to avoid hard Tag visibility switches."""
    previous = float(np.clip(previous, 0.0, 1.0))
    if detected:
        return float(previous + np.clip(attack, 0.0, 1.0) * (1.0 - previous))
    return float(previous * (1.0 - np.clip(release, 0.0, 1.0)))


def orientation_only_tag_face(
    tag_quad: np.ndarray, current_face: np.ndarray,
    body_local: np.ndarray = BODY_LOCAL,
) -> np.ndarray:
    """Use tag-plane orientation while preserving current center and RMS scale."""
    absolute_face = body_face_from_tag(tag_quad, body_local)
    current_face = np.asarray(current_face, dtype=np.float64).reshape(4, 2)
    absolute_centered = absolute_face - absolute_face.mean(axis=0)
    current_centered = current_face - current_face.mean(axis=0)
    absolute_rms = max(float(np.sqrt(np.square(absolute_centered).sum())), 1e-6)
    current_rms = max(float(np.sqrt(np.square(current_centered).sum())), 1e-6)
    return (
        absolute_centered * (current_rms / absolute_rms)
        + current_face.mean(axis=0)
    )


def bounded_tag_face(
    tag_quad: np.ndarray,
    current_face: np.ndarray,
    max_scale_ratio: float = 1.5,
    max_center_shift_ratio: float = 0.25,
    body_local: np.ndarray = BODY_LOCAL,
) -> tuple[np.ndarray, str]:
    """Apply the absolute legacy contract only when it agrees with the pose."""
    absolute_face = body_face_from_tag(tag_quad, body_local)
    current_face = np.asarray(current_face, dtype=np.float64).reshape(4, 2)
    absolute_centered = absolute_face - absolute_face.mean(axis=0)
    current_centered = current_face - current_face.mean(axis=0)
    absolute_rms = max(float(np.sqrt(np.square(absolute_centered).sum())), 1e-6)
    current_rms = max(float(np.sqrt(np.square(current_centered).sum())), 1e-6)
    scale_ratio = max(absolute_rms / current_rms, current_rms / absolute_rms)
    current_diagonal = max(
        float(np.linalg.norm(np.ptp(current_face, axis=0))), 1e-6
    )
    center_shift_ratio = float(np.linalg.norm(
        absolute_face.mean(axis=0) - current_face.mean(axis=0)
    )) / current_diagonal
    if (
        scale_ratio <= float(max_scale_ratio)
        and center_shift_ratio <= float(max_center_shift_ratio)
    ):
        return absolute_face, "absolute"
    return orientation_only_tag_face(
        tag_quad, current_face, body_local
    ), "orientation_only"


def select_tag_face(
    tag_quad: np.ndarray,
    current_face: np.ndarray,
    mode: str,
    max_scale_ratio: float,
    max_center_shift_ratio: float,
    body_local: np.ndarray = BODY_LOCAL,
) -> tuple[np.ndarray, str]:
    if mode == "absolute":
        return body_face_from_tag(tag_quad, body_local), "absolute"
    if mode == "preserve_current":
        return scale_neutral_tag_face(
            tag_quad, current_face, body_local
        ), "preserve_current"
    if mode == "stateful_relative":
        return relative_geometry_tag_face(
            tag_quad, current_face, body_local
        ), "stateful_relative"
    if mode == "orientation_only":
        return orientation_only_tag_face(
            tag_quad, current_face, body_local
        ), "orientation_only"
    if mode == "bounded_absolute":
        return bounded_tag_face(
            tag_quad, current_face, max_scale_ratio, max_center_shift_ratio,
            body_local,
        )
    raise ValueError(f"unknown tag scale mode: {mode}")


def split_track_items(
    items: list[tuple[int, int]], break_items: set[tuple[int, int]],
) -> list[list[tuple[int, int]]]:
    """Keep a crop-jump frame isolated and prevent smoothing across it."""
    segments: list[list[tuple[int, int]]] = []
    previous_was_break = False
    for item in items:
        is_break = item in break_items
        contiguous = bool(segments) and item[0] == segments[-1][-1][0] + 1
        if is_break:
            segments.append([item])
        elif not contiguous or previous_was_break:
            segments.append([item])
        else:
            segments[-1].append(item)
        previous_was_break = is_break
    return segments


def fit_theta(points: np.ndarray, xyz: np.ndarray) -> np.ndarray:
    design, values = design_matrix(points, xyz)
    theta, *_ = np.linalg.lstsq(design, values, rcond=None)
    return theta


def blend_projective_cuboids(
    current: np.ndarray,
    measurement: np.ndarray,
    xyz: np.ndarray,
    image_wh: tuple[int, int],
    gain: float,
) -> np.ndarray:
    """Blend two cuboids in projective-parameter space, preserving structure."""
    width, height = image_wh
    scale = np.asarray([max(width - 1, 1), max(height - 1, 1)], dtype=np.float64)
    current_theta = fit_theta(np.asarray(current, dtype=np.float64) / scale, xyz)
    measurement_theta = fit_theta(
        np.asarray(measurement, dtype=np.float64) / scale, xyz
    )
    gain = float(np.clip(gain, 0.0, 1.0))
    theta = (1.0 - gain) * current_theta + gain * measurement_theta
    points, denominator = project_theta(theta, xyz)
    if not _valid_projective(points, denominator):
        return np.asarray(current, dtype=np.float64).copy()
    return points * scale


def axis_signature(points: np.ndarray) -> np.ndarray:
    values = []
    for edges in AXIS_EDGES:
        values.append(np.median([
            np.linalg.norm(points[a] - points[b]) for a, b in edges
        ]))
    return np.asarray(values, dtype=np.float64)


def _valid_projective(points: np.ndarray, denominator: np.ndarray) -> bool:
    return bool(
        np.isfinite(points).all()
        and np.isfinite(denominator).all()
        and denominator.min() > 0.05
        and denominator.max() < 20.0
        and min(np.linalg.norm(points[a] - points[b]) for a, b in EDGES) > 1e-3
    )


def update_trusted_cuboid(
    baseline_points: np.ndarray,
    heatmap_peaks: np.ndarray,
    reliability: np.ndarray,
    trusted: np.ndarray,
    xyz: np.ndarray,
    image_wh: tuple[int, int],
    previous_theta: np.ndarray | None = None,
    min_trusted_corners: int = 3,
    observation_strength: float = 4.0,
    baseline_prior_strength: float = 0.03,
    temporal_shape_strength: float = 0.03,
    innovation_gate: float = 0.55,
    max_axis_change: float = 1.8,
    max_extent_ratio: float = 1.5,
    max_used_residual_ratio: float = 0.25,
    temporal_center_memory: float = 0.0,
    temporal_scale_memory: float = 0.0,
) -> TrustedTrackerResult:
    """Update pose from trusted fixed-ID peaks and project all eight 3D corners.

    Low-confidence peaks are never observations.  With too few observations,
    the previous 3D projective shape is merely recentered to the current
    single-frame baseline; this is the occluded-corner completion path.
    """
    width, height = image_wh
    scale = np.asarray([max(width - 1, 1), max(height - 1, 1)], dtype=np.float64)
    baseline = np.asarray(baseline_points, dtype=np.float64) / scale
    peaks = np.asarray(heatmap_peaks, dtype=np.float64) / scale
    reliability = np.clip(np.asarray(reliability, dtype=np.float64), 0.0, 1.0)
    trusted = np.asarray(trusted, dtype=bool)
    xyz = np.asarray(xyz, dtype=np.float64)
    if baseline.shape != (8, 2) or peaks.shape != (8, 2):
        raise ValueError("baseline_points and heatmap_peaks must have shape (8, 2)")
    if reliability.shape != (8,) or trusted.shape != (8,):
        raise ValueError("reliability and trusted must have shape (8,)")

    baseline_theta = fit_theta(baseline, xyz)
    prior_theta = baseline_theta.copy()
    prior_weight = np.full(11, float(baseline_prior_strength), dtype=np.float64)
    source = "single_frame_3d_prior"
    if previous_theta is not None:
        previous_points, previous_denominator = project_theta(previous_theta, xyz)
        if _valid_projective(previous_points, previous_denominator):
            memory_center = float(np.clip(temporal_center_memory, 0.0, 1.0))
            center_target = (
                memory_center * previous_points.mean(axis=0)
                + (1.0 - memory_center) * baseline.mean(axis=0)
            )
            temporal_theta, temporal_points = recenter_projective_output(
                previous_theta, previous_points, center_target
            )
            baseline_extent = max(
                float(np.linalg.norm(np.ptp(baseline, axis=0))), 1e-6
            )
            temporal_extent = max(
                float(np.linalg.norm(np.ptp(temporal_points, axis=0))), 1e-6
            )
            frame_scale = float(np.clip(
                baseline_extent / temporal_extent, 0.5, 2.0
            ))
            memory_scale = float(np.clip(temporal_scale_memory, 0.0, 1.0))
            frame_scale = 1.0 + (frame_scale - 1.0) * (1.0 - memory_scale)
            center = center_target
            temporal_theta = affine_output_theta(
                temporal_theta,
                frame_scale, (1.0 - frame_scale) * center[0],
                frame_scale, (1.0 - frame_scale) * center[1],
            )
            temporal_weight = SHAPE_PARAMETER_MASK * float(temporal_shape_strength)
            total = prior_weight + temporal_weight
            prior_theta = (
                prior_weight * baseline_theta + temporal_weight * temporal_theta
            ) / total
            prior_weight = total
            source = "temporal_3d_completion"

    prior_points, prior_denominator = project_theta(prior_theta, xyz)
    if not _valid_projective(prior_points, prior_denominator):
        prior_theta = baseline_theta
        prior_points, _ = project_theta(prior_theta, xyz)
        source = "single_frame_3d_prior"

    object_diagonal = max(float(np.linalg.norm(np.ptp(prior_points, axis=0))), 1e-3)
    innovation = np.linalg.norm(peaks - prior_points, axis=1)
    innovation_ok = innovation <= float(innovation_gate) * object_diagonal
    used = trusted & (reliability > 0.0) & innovation_ok
    rejected_count = int((trusted & ~innovation_ok).sum())
    if int(used.sum()) < int(min_trusted_corners):
        return TrustedTrackerResult(
            prior_points * scale, prior_theta, used, int(used.sum()),
            rejected_count, False, source,
        )

    design, values = design_matrix(peaks, xyz)
    corner_weight = np.where(
        used, float(observation_strength) * np.square(reliability), 0.0
    )
    row_weight = np.repeat(np.sqrt(corner_weight), 2)
    weighted_design = design * row_weight[:, None]
    weighted_values = values * row_weight
    normal = weighted_design.T @ weighted_design + np.diag(prior_weight)
    vector = weighted_design.T @ weighted_values + prior_weight * prior_theta
    try:
        candidate_theta = np.linalg.solve(normal, vector)
    except np.linalg.LinAlgError:
        return TrustedTrackerResult(
            prior_points * scale, prior_theta, used, int(used.sum()),
            rejected_count, True, source,
        )
    candidate_points, denominator = project_theta(candidate_theta, xyz)
    used_residual = np.linalg.norm(candidate_points[used] - peaks[used], axis=1)
    prior_axes = np.maximum(axis_signature(prior_points), 1e-6)
    candidate_axes = np.maximum(axis_signature(candidate_points), 1e-6)
    axis_ratio = candidate_axes / prior_axes
    baseline_extent = max(float(np.linalg.norm(np.ptp(baseline, axis=0))), 1e-6)
    candidate_extent = float(np.linalg.norm(np.ptp(candidate_points, axis=0)))
    geometry_rejected = (
        not _valid_projective(candidate_points, denominator)
        or np.any(axis_ratio < 1.0 / float(max_axis_change))
        or np.any(axis_ratio > float(max_axis_change))
        or candidate_extent > float(max_extent_ratio) * baseline_extent
        or np.median(used_residual) > float(max_used_residual_ratio) * object_diagonal
        or used_residual.max() > 2.0 * float(max_used_residual_ratio) * object_diagonal
    )
    if geometry_rejected:
        return TrustedTrackerResult(
            prior_points * scale, prior_theta, used, int(used.sum()),
            rejected_count, True, source,
        )
    return TrustedTrackerResult(
        candidate_points * scale, candidate_theta, used, int(used.sum()),
        rejected_count, False, "trusted_heatmap_update",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True, type=Path)
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument("--pose-crops", required=True, type=Path)
    parser.add_argument("--schema", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--visibility-threshold", type=float, default=0.30)
    parser.add_argument("--concentration-threshold", type=float, default=0.50)
    parser.add_argument("--min-trusted-corners", type=int, default=3)
    parser.add_argument("--observation-strength", type=float, default=4.0)
    parser.add_argument("--baseline-prior-strength", type=float, default=0.03)
    parser.add_argument("--temporal-shape-strength", type=float, default=0.03)
    parser.add_argument("--innovation-gate", type=float, default=0.55)
    parser.add_argument("--max-axis-change", type=float, default=1.8)
    parser.add_argument("--max-extent-ratio", type=float, default=1.5)
    parser.add_argument("--max-used-residual-ratio", type=float, default=0.25)
    parser.add_argument("--crop-jump-threshold", type=float, default=0.5)
    parser.add_argument(
        "--tag-scale-mode",
        choices=(
            "bounded_absolute", "orientation_only", "preserve_current",
            "stateful_relative", "absolute",
        ),
        default="absolute",
    )
    parser.add_argument("--tag-max-scale-ratio", type=float, default=1.5)
    parser.add_argument("--tag-max-center-shift-ratio", type=float, default=0.25)
    parser.add_argument(
        "--tag-body-face-contract",
        choices=("rear_centered", "front_screen_centered"),
        default="front_screen_centered",
    )
    parser.add_argument("--tag-face-weight", type=float, default=12.0)
    parser.add_argument("--tag-prior-strength", type=float, default=0.003)
    parser.add_argument("--tag-attack", type=float, default=0.25)
    parser.add_argument("--tag-release", type=float, default=0.08)
    parser.add_argument("--tag-state-shape-strength", type=float, default=0.15)
    parser.add_argument("--smooth-radius", type=int, default=2)
    parser.add_argument("--smooth-blend", type=float, default=0.8)
    parser.add_argument("--smooth-projective-prior-strength", type=float, default=0.01)
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--no-video", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    rows = [
        json.loads(line)
        for line in args.predictions.read_text(encoding="utf-8").splitlines()
    ]
    crop_rows = json.loads(args.pose_crops.read_text(encoding="utf-8"))
    if args.max_frames > 0:
        rows, crop_rows = rows[:args.max_frames], crop_rows[:args.max_frames]
    corners = np.asarray(
        json.loads(args.schema.read_text(encoding="utf-8"))["corners"],
        dtype=np.float64,
    )
    xyz = corners / max(float(np.abs(corners).max()), 1e-6)
    tag_face_ids, tag_body_local = tag_face_contract(
        args.tag_body_face_contract
    )

    capture = cv2.VideoCapture(str(args.video))
    if not capture.isOpened():
        raise FileNotFoundError(args.video)
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    detector = DirectTagDetector()
    tag_quads: dict[tuple[int, int], np.ndarray] = {}
    for row_index, row in enumerate(rows):
        ok, frame = capture.read()
        if not ok:
            raise RuntimeError(f"video ended at frame {row.get('frame', row_index)}")
        for tag_id, quad in detector.detect(frame).items():
            wrist = TAG_TO_WRIST[tag_id]
            tag_quads[(row_index, wrist)] = quad
    capture.release()

    scale = np.asarray([max(width - 1, 1), max(height - 1, 1)], dtype=np.float64)
    previous: dict[int, dict] = {}
    previous_crop: dict[int, np.ndarray] = {}
    tag_gain = {int(wrist): 0.0 for wrist in TAG_TO_WRIST.values()}
    crop_lookup = [
        {
            int(box["wrist_roi_index"]): np.asarray(box["xyxy"], dtype=np.float64)
            for box in crop_row.get("boxes", [])
        }
        for crop_row in crop_rows
    ]
    trusted_histogram: Counter[int] = Counter()
    source_histogram: Counter[str] = Counter()
    tag_constraint_histogram: Counter[str] = Counter()
    innovation_rejected = geometry_rejected = tag_applied = accepted = 0
    crop_jumps = 0
    tag_residual_before, tag_residual_after = [], []
    for row_index, row in enumerate(rows):
        frame_index = int(row["frame"])
        for wrist in tag_gain:
            tag_gain[wrist] = update_tag_gain(
                tag_gain[wrist], (row_index, wrist) in tag_quads,
                args.tag_attack, args.tag_release,
            )
        for obj in row.get("objects", []):
            if not obj.get("accepted", False):
                obj["v32_applied"] = False
                continue
            accepted += 1
            wrist = int(obj["wrist_roi_index"])
            baseline = np.asarray(obj["corners_frame"], dtype=np.float64)
            peaks = np.asarray(obj["heatmap_peaks_frame"], dtype=np.float64)
            visibility = np.asarray(obj["corner_visibility"], dtype=np.float64)
            concentration = np.asarray(obj["corner_concentration"], dtype=np.float64)
            reliability = visibility * concentration
            trusted = (
                (visibility >= args.visibility_threshold)
                & (concentration >= args.concentration_threshold)
            )
            old = previous.get(wrist)
            previous_theta = (
                old["theta"]
                if old is not None and old["frame"] == frame_index - 1
                else None
            )
            current_crop = crop_lookup[row_index].get(wrist)
            jump_ratio = 0.0
            jump_detected = False
            if current_crop is not None:
                if wrist in previous_crop:
                    jump_ratio = crop_jump_ratio(previous_crop[wrist], current_crop)
                    jump_detected = (
                        previous_theta is not None
                        and jump_ratio > float(args.crop_jump_threshold)
                    )
                    crop_jumps += int(jump_detected)
                previous_crop[wrist] = current_crop.copy()
            result = update_trusted_cuboid(
                baseline, peaks, reliability, trusted, xyz, (width, height),
                previous_theta=previous_theta,
                min_trusted_corners=args.min_trusted_corners,
                observation_strength=args.observation_strength,
                baseline_prior_strength=args.baseline_prior_strength,
                temporal_shape_strength=(
                    args.temporal_shape_strength
                    + (
                        tag_gain[wrist] * args.tag_state_shape_strength
                        if args.tag_scale_mode == "stateful_relative" else 0.0
                    )
                ),
                innovation_gate=args.innovation_gate,
                max_axis_change=args.max_axis_change,
                max_extent_ratio=args.max_extent_ratio,
                max_used_residual_ratio=args.max_used_residual_ratio,
                temporal_center_memory=(
                    tag_gain[wrist]
                    if args.tag_scale_mode == "stateful_relative" else 0.0
                ),
                temporal_scale_memory=(
                    tag_gain[wrist]
                    if args.tag_scale_mode == "stateful_relative" else 0.0
                ),
            )
            points = result.points
            temporal_state_theta = result.theta
            quad = tag_quads.get((row_index, wrist))
            is_tag_applied = quad is not None
            tag_constraint_source = None
            effective_tag_weight = 0.0
            if quad is not None:
                face, tag_constraint_source = select_tag_face(
                    quad, points[tag_face_ids], args.tag_scale_mode,
                    args.tag_max_scale_ratio, args.tag_max_center_shift_ratio,
                    tag_body_local,
                )
                tag_residual_before.append(float(np.linalg.norm(
                    points[tag_face_ids] - face, axis=1
                ).mean()))
                tag_measurement = fuse_tag_face(
                    points, face, xyz, (width, height),
                    args.tag_face_weight, args.tag_prior_strength,
                    tag_face_ids,
                )
                effective_tag_weight = args.tag_face_weight
                if args.tag_scale_mode == "stateful_relative":
                    points = blend_projective_cuboids(
                        points, tag_measurement, xyz, (width, height),
                        tag_gain[wrist],
                    )
                    effective_tag_weight *= tag_gain[wrist]
                else:
                    points = tag_measurement
                tag_residual_after.append(float(np.linalg.norm(
                    points[tag_face_ids] - face, axis=1
                ).mean()))
                is_tag_applied = True
                tag_applied += 1
                tag_constraint_histogram[tag_constraint_source] += 1
                if args.tag_scale_mode == "stateful_relative":
                    fitted_theta = fit_theta(points / scale, xyz)
                    fitted_points, fitted_denominator = project_theta(
                        fitted_theta, xyz
                    )
                    if _valid_projective(fitted_points, fitted_denominator):
                        temporal_state_theta = fitted_theta

            obj["corners_frame_v28"] = obj["corners_frame"]
            obj["corners_frame"] = points.tolist()
            obj["corner_trusted"] = trusted.tolist()
            obj["corner_trusted_used"] = result.used_trusted.tolist()
            obj["trusted_corner_count"] = int(trusted.sum())
            obj["trusted_corner_used_count"] = result.used_trusted_count
            obj["v32_innovation_rejected_count"] = result.innovation_rejected_count
            obj["v32_geometry_rejected"] = result.geometry_rejected
            obj["v32_source"] = result.source
            obj["v32_tag_face_applied"] = is_tag_applied
            obj["v32_tag_scale_mode"] = args.tag_scale_mode if is_tag_applied else None
            obj["v32_tag_constraint_source"] = tag_constraint_source
            obj["v32_tag_updates_temporal_state"] = bool(
                is_tag_applied and args.tag_scale_mode == "stateful_relative"
            )
            obj["v36_tag_gain"] = tag_gain[wrist]
            obj["v36_tag_effective_weight"] = effective_tag_weight
            obj["v32_crop_jump_ratio"] = jump_ratio
            obj["v32_crop_jump_detected"] = jump_detected
            obj["v32_applied"] = True
            previous[wrist] = {
                "frame": frame_index, "theta": temporal_state_theta.copy()
            }
            trusted_histogram[result.used_trusted_count] += 1
            source_histogram[obj["v32_source"]] += 1
            innovation_rejected += result.innovation_rejected_count
            geometry_rejected += int(result.geometry_rejected)

    tracks: dict[int, list[tuple[int, int]]] = {}
    initial: dict[tuple[int, int], np.ndarray] = {}
    for row_index, row in enumerate(rows):
        for object_index, obj in enumerate(row.get("objects", [])):
            if not obj.get("accepted", False) or not obj.get("v32_applied", False):
                continue
            item = (row_index, object_index)
            initial[item] = np.asarray(obj["corners_frame"], dtype=np.float64)
            tracks.setdefault(int(obj["wrist_roi_index"]), []).append(item)
    refined: dict[tuple[int, int], np.ndarray] = {}
    for items in tracks.values():
        for segment in split_track_items(items, set()):
            sequence = np.stack([initial[item] for item in segment])
            smoothed = smooth_segment(sequence, args.smooth_radius, args.smooth_blend)
            for item, current, target in zip(segment, sequence, smoothed):
                points = refit_projective(
                    target / scale, current / scale, xyz,
                    args.smooth_projective_prior_strength,
                ) * scale
                row_index, object_index = item
                obj = rows[row_index]["objects"][object_index]
                wrist = int(obj["wrist_roi_index"])
                quad = tag_quads.get((row_index, wrist))
                if quad is not None:
                    face, _ = select_tag_face(
                        quad, points[tag_face_ids], args.tag_scale_mode,
                        args.tag_max_scale_ratio, args.tag_max_center_shift_ratio,
                        tag_body_local,
                    )
                    tag_measurement = fuse_tag_face(
                        points, face, xyz, (width, height),
                        args.tag_face_weight, args.tag_prior_strength,
                        tag_face_ids,
                    )
                    if args.tag_scale_mode == "stateful_relative":
                        points = blend_projective_cuboids(
                            points, tag_measurement, xyz, (width, height),
                            float(obj.get("v36_tag_gain", 0.0)),
                        )
                    else:
                        points = tag_measurement
                refined[item] = points
    tag_residual_after = []
    for item, points in refined.items():
        row_index, object_index = item
        obj = rows[row_index]["objects"][object_index]
        obj["corners_frame_v32_pre_smooth"] = obj["corners_frame"]
        obj["corners_frame"] = points.tolist()
        obj["v32_temporal_smoothed"] = True
        wrist = int(obj["wrist_roi_index"])
        quad = tag_quads.get((row_index, wrist))
        if quad is not None:
            face, _ = select_tag_face(
                quad, points[tag_face_ids], args.tag_scale_mode,
                args.tag_max_scale_ratio, args.tag_max_center_shift_ratio,
                tag_body_local,
            )
            tag_residual_after.append(float(np.linalg.norm(
                points[tag_face_ids] - face, axis=1
            ).mean()))

    args.output.mkdir(parents=True, exist_ok=True)
    prediction_path = args.output / "frame_predictions.jsonl"
    with prediction_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    writer = None
    raw_video_path = args.output / "v32_2d_corners_mp4v.tmp.mp4"
    if not args.no_video:
        writer = cv2.VideoWriter(
            str(raw_video_path), cv2.VideoWriter_fourcc(*"mp4v"),
            fps, (width, height),
        )
        if not writer.isOpened():
            raise RuntimeError("cannot create V32 video")
    capture = cv2.VideoCapture(str(args.video))
    colors = {0: (255, 180, 0), 1: (255, 0, 220)}
    for row_index, (row, crop_row) in enumerate(zip(rows, crop_rows)):
        ok, frame = capture.read()
        if not ok:
            raise RuntimeError(f"video ended at frame {row['frame']}")
        if writer is None:
            continue
        display = frame.copy()
        for item in crop_row.get("boxes", []):
            if item.get("detector_xyxy") is not None:
                x1, y1, x2, y2 = np.rint(item["detector_xyxy"]).astype(int)
                cv2.rectangle(display, (x1, y1), (x2, y2), (40, 40, 255), 2)
            x1, y1, x2, y2 = np.rint(item["xyxy"]).astype(int)
            cv2.rectangle(display, (x1, y1), (x2, y2), (40, 220, 40), 1)
        for obj in row.get("objects", []):
            if not obj.get("accepted", False) or not obj.get("v32_applied", False):
                continue
            wrist = int(obj["wrist_roi_index"])
            color = colors.get(wrist, (0, 200, 255))
            points = np.asarray(obj["corners_frame"], dtype=np.float64)
            baseline = np.asarray(obj["corners_frame_v28"], dtype=np.float64)
            peaks = np.asarray(obj["heatmap_peaks_frame"], dtype=np.float64)
            trusted = np.asarray(obj["corner_trusted"], dtype=bool)
            used = np.asarray(obj["corner_trusted_used"], dtype=bool)
            for first, second in EDGES:
                cv2.line(display, tuple(np.rint(baseline[first]).astype(int)),
                         tuple(np.rint(baseline[second]).astype(int)),
                         (120, 120, 120), 1, cv2.LINE_AA)
            for first, second in EDGES:
                cv2.line(display, tuple(np.rint(points[first]).astype(int)),
                         tuple(np.rint(points[second]).astype(int)), color, 2, cv2.LINE_AA)
            for corner_id, peak in enumerate(peaks):
                x, y = np.rint(peak).astype(int)
                peak_color = (
                    (40, 255, 40) if used[corner_id]
                    else (0, 160, 255) if trusted[corner_id]
                    else (150, 150, 150)
                )
                cv2.drawMarker(
                    display, (x, y), peak_color, cv2.MARKER_TILTED_CROSS,
                    8, 1, cv2.LINE_AA,
                )
            for corner_id, point in enumerate(points):
                x, y = np.rint(point).astype(int)
                cv2.circle(display, (x, y), 3, color, -1, cv2.LINE_AA)
                cv2.putText(display, str(corner_id), (x + 4, y - 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.38, color, 1, cv2.LINE_AA)
            if obj.get("v32_tag_face_applied"):
                quad = tag_quads[(row_index, wrist)]
                cv2.polylines(display, [np.rint(quad).astype(np.int32)], True,
                              (0, 255, 255), 1, cv2.LINE_AA)
            anchor = np.rint(points.mean(axis=0)).astype(int)
            status = (
                f"W{wrist} {obj['v32_source']} used={obj['trusted_corner_used_count']} "
                f"jump={obj['v32_crop_jump_ratio']:.2f}"
            )
            cv2.putText(
                display, status, (int(anchor[0]) + 8, int(anchor[1]) + 16),
                cv2.FONT_HERSHEY_SIMPLEX, 0.40, color, 1, cv2.LINE_AA,
            )
        cv2.rectangle(display, (0, 0), (width, 30), (0, 0, 0), -1)
        cv2.putText(
            display,
            f"red=YOLO green=crop gray=V28 | X=raw peak (green used/orange rejected) | V32 frame {row['frame']}/{len(rows)-1}",
            (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.52,
            (255, 255, 255), 1, cv2.LINE_AA,
        )
        writer.write(display)
    capture.release()
    if writer is not None:
        writer.release()
        subprocess.run(
            h264_transcode_command(raw_video_path, args.output / "v32_2d_corners.mp4"),
            check=True,
        )
        raw_video_path.unlink()

    summary = {
        "version": (
            "V36_stateful_relative_tag_fusion"
            if args.tag_scale_mode == "stateful_relative"
            else "V32_front_geometry"
        ),
        "frames": len(rows),
        "accepted_objects": accepted,
        "trusted_used_count_histogram": {
            str(key): value for key, value in sorted(trusted_histogram.items())
        },
        "source_histogram": dict(sorted(source_histogram.items())),
        "innovation_rejected_corners": innovation_rejected,
        "geometry_rejected_objects": geometry_rejected,
        "crop_jump_objects": crop_jumps,
        "tag_direct_objects": tag_applied,
        "tag_constraint_histogram": dict(sorted(tag_constraint_histogram.items())),
        "tag_face_residual_px_before_mean": (
            float(np.mean(tag_residual_before)) if tag_residual_before else None
        ),
        "tag_face_residual_px_after_mean": (
            float(np.mean(tag_residual_after)) if tag_residual_after else None
        ),
        "config": {
            "visibility_threshold": args.visibility_threshold,
            "concentration_threshold": args.concentration_threshold,
            "min_trusted_corners": args.min_trusted_corners,
            "observation_strength": args.observation_strength,
            "baseline_prior_strength": args.baseline_prior_strength,
            "temporal_shape_strength": args.temporal_shape_strength,
            "innovation_gate": args.innovation_gate,
            "max_axis_change": args.max_axis_change,
            "max_extent_ratio": args.max_extent_ratio,
            "max_used_residual_ratio": args.max_used_residual_ratio,
            "crop_jump_threshold": args.crop_jump_threshold,
            "tag_scale_mode": args.tag_scale_mode,
            "tag_body_face_contract": args.tag_body_face_contract,
            "tag_max_scale_ratio": args.tag_max_scale_ratio,
            "tag_max_center_shift_ratio": args.tag_max_center_shift_ratio,
            "tag_attack": args.tag_attack,
            "tag_release": args.tag_release,
            "tag_state_shape_strength": args.tag_state_shape_strength,
            "smooth_radius": args.smooth_radius,
            "smooth_blend": args.smooth_blend,
            "smooth_projective_prior_strength": args.smooth_projective_prior_strength,
            "completion": (
                "previous projective 3D cuboid rescaled/recentered by current V28 baseline"
            ),
            "real_data_training": False,
        },
        "claim_limit": (
            "Real video supplies runtime observations only; temporal and tag residual "
            "proxies are not dense real eight-corner GT accuracy."
        ),
    }
    (args.output / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
