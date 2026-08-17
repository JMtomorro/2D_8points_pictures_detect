#!/usr/bin/env python3
"""V30 offline refinement: AprilTag rear-face fusion plus short structured smoothing.

The real video remains evaluation-only.  AprilTag 36H11 IDs 18/19 are used as
runtime image observations, never as training labels.  The marker-to-body scale
comes from the synthetic rear-screen asset contract, not from fitting real data.
"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np

from postprocess_v29_detector_anchor import (
    EDGES,
    contiguous_segments,
    design_matrix,
    project_theta,
    refit_projective,
    smooth_segment,
)


TAG_TO_WRIST = {18: 0, 19: 1}
BODY_FACE_IDS = np.asarray([5, 6, 2, 1], dtype=np.int64)
BODY_WIDTH_MM = 70.5
BODY_HEIGHT_MM = 44.2
REAR_SCREEN_HEIGHT_MM = 33.0
LEGACY_TAG_SCREEN_FRACTION = 0.68
TAG_SIDE_MM = REAR_SCREEN_HEIGHT_MM * LEGACY_TAG_SCREEN_FRACTION
TAG_LOCAL = np.asarray(
    [[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]],
    dtype=np.float32,
)
BODY_LOCAL = np.asarray(
    [
        [-BODY_WIDTH_MM / (2 * TAG_SIDE_MM), -BODY_HEIGHT_MM / (2 * TAG_SIDE_MM)],
        [BODY_WIDTH_MM / (2 * TAG_SIDE_MM), -BODY_HEIGHT_MM / (2 * TAG_SIDE_MM)],
        [BODY_WIDTH_MM / (2 * TAG_SIDE_MM), BODY_HEIGHT_MM / (2 * TAG_SIDE_MM)],
        [-BODY_WIDTH_MM / (2 * TAG_SIDE_MM), BODY_HEIGHT_MM / (2 * TAG_SIDE_MM)],
    ],
    dtype=np.float32,
)


def h264_transcode_command(source: Path, destination: Path) -> list[str]:
    """Return the fixed browser/player-compatible delivery transcode command."""
    return [
        "ffmpeg", "-y", "-v", "error", "-i", str(source),
        "-map", "0:v:0", "-c:v", "libx264", "-preset", "medium",
        "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        "-an", str(destination),
    ]


def body_face_from_tag(
    tag_quad: np.ndarray, body_local: np.ndarray = BODY_LOCAL,
) -> np.ndarray:
    tag_quad = np.asarray(tag_quad, dtype=np.float32).reshape(4, 2)
    transform = cv2.getPerspectiveTransform(TAG_LOCAL, tag_quad)
    body_local = np.asarray(body_local, dtype=np.float32).reshape(4, 2)
    return cv2.perspectiveTransform(body_local[None], transform)[0].astype(np.float64)


def fuse_tag_face(
    points: np.ndarray,
    body_face: np.ndarray,
    xyz: np.ndarray,
    image_wh: tuple[int, int],
    face_weight: float,
    prior_strength: float,
    face_ids: np.ndarray = BODY_FACE_IDS,
) -> np.ndarray:
    """Fit one finite projective cuboid while strongly observing one body face."""
    points = np.asarray(points, dtype=np.float64)
    face_ids = np.asarray(face_ids, dtype=np.int64).reshape(4)
    target = points.copy()
    target[face_ids] = np.asarray(body_face, dtype=np.float64)
    width, height = image_wh
    scale = np.asarray([max(width - 1, 1), max(height - 1, 1)], dtype=np.float64)
    normalized_current = points / scale
    normalized_target = target / scale
    current_design, current_values = design_matrix(normalized_current, xyz)
    prior, *_ = np.linalg.lstsq(current_design, current_values, rcond=None)
    design, values = design_matrix(normalized_target, xyz)
    corner_weights = np.ones(8, dtype=np.float64)
    corner_weights[face_ids] = max(float(face_weight), 1.0)
    row_weights = np.repeat(np.sqrt(corner_weights), 2)
    weighted_design = design * row_weights[:, None]
    weighted_values = values * row_weights
    normal = weighted_design.T @ weighted_design + prior_strength * np.eye(11)
    vector = weighted_design.T @ weighted_values + prior_strength * prior
    try:
        theta = np.linalg.solve(normal, vector)
    except np.linalg.LinAlgError:
        return points.copy()
    projected, denominator = project_theta(theta, xyz)
    projected *= scale
    if (
        not np.isfinite(projected).all()
        or denominator.min() <= 0.05
        or denominator.max() >= 20.0
        or min(np.linalg.norm(projected[a] - projected[b]) for a, b in EDGES) < 1.0
    ):
        return points.copy()
    return projected


class DirectTagDetector:
    def __init__(self):
        dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
        parameters = cv2.aruco.DetectorParameters()
        parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        self.detector = cv2.aruco.ArucoDetector(dictionary, parameters)

    def detect(self, frame: np.ndarray) -> dict[int, np.ndarray]:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        corners, ids, _ = self.detector.detectMarkers(gray)
        if ids is None:
            return {}
        candidates: dict[int, list[np.ndarray]] = {}
        for corner, raw_id in zip(corners, ids.reshape(-1)):
            tag_id = int(raw_id)
            if tag_id not in TAG_TO_WRIST:
                continue
            quad = np.asarray(corner, dtype=np.float32).reshape(4, 2)
            if cv2.isContourConvex(quad) and abs(cv2.contourArea(quad)) >= 9.0:
                candidates.setdefault(tag_id, []).append(quad)
        return {
            tag_id: max(quads, key=lambda q: abs(cv2.contourArea(q)))
            for tag_id, quads in candidates.items()
        }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True, type=Path)
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument("--pose-crops", required=True, type=Path)
    parser.add_argument("--schema", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--face-weight", type=float, default=12.0)
    parser.add_argument("--smooth-radius", type=int, default=2)
    parser.add_argument("--smooth-blend", type=float, default=0.6)
    parser.add_argument("--projective-prior-strength", type=float, default=0.003)
    parser.add_argument("--smooth-projective-prior-strength", type=float, default=0.01)
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--no-video", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    rows = [json.loads(line) for line in args.predictions.read_text(encoding="utf-8").splitlines()]
    crop_rows = json.loads(args.pose_crops.read_text(encoding="utf-8"))
    if args.max_frames > 0:
        rows, crop_rows = rows[:args.max_frames], crop_rows[:args.max_frames]
    corners = np.asarray(json.loads(args.schema.read_text(encoding="utf-8"))["corners"], dtype=np.float64)
    xyz = corners / max(float(np.abs(corners).max()), 1e-6)

    capture = cv2.VideoCapture(str(args.video))
    if not capture.isOpened():
        raise FileNotFoundError(args.video)
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    detector = DirectTagDetector()
    tag_faces: dict[tuple[int, int], np.ndarray] = {}
    raw_tag_quads: dict[tuple[int, int], np.ndarray] = {}
    for row_index, row in enumerate(rows):
        ok, frame = capture.read()
        if not ok:
            raise RuntimeError(f"video ended at frame {row.get('frame', row_index)}")
        for tag_id, quad in detector.detect(frame).items():
            wrist = TAG_TO_WRIST[tag_id]
            tag_faces[(row_index, wrist)] = body_face_from_tag(quad)
            raw_tag_quads[(row_index, wrist)] = quad
    capture.release()

    initial: dict[tuple[int, int], np.ndarray] = {}
    tracks: dict[int, list[tuple[int, int]]] = {}
    tag_items: dict[tuple[int, int], np.ndarray] = {}
    residual_before = []
    for row_index, row in enumerate(rows):
        for object_index, obj in enumerate(row.get("objects", [])):
            if not obj.get("accepted", False):
                continue
            item = (row_index, object_index)
            wrist = int(obj["wrist_roi_index"])
            points = np.asarray(obj["corners_frame"], dtype=np.float64)
            face = tag_faces.get((row_index, wrist))
            if face is not None:
                residual_before.append(float(np.linalg.norm(points[BODY_FACE_IDS] - face, axis=1).mean()))
                points = fuse_tag_face(
                    points, face, xyz, (width, height),
                    args.face_weight, args.projective_prior_strength,
                )
                tag_items[item] = face
            initial[item] = points
            tracks.setdefault(wrist, []).append(item)

    refined: dict[tuple[int, int], np.ndarray] = {}
    for items in tracks.values():
        for segment in contiguous_segments(items):
            sequence = np.stack([initial[item] for item in segment])
            smoothed = smooth_segment(sequence, args.smooth_radius, args.smooth_blend)
            for item, current, target in zip(segment, sequence, smoothed):
                points = refit_projective(
                    target / np.asarray([width - 1, height - 1]),
                    current / np.asarray([width - 1, height - 1]),
                    xyz,
                    args.smooth_projective_prior_strength,
                ) * np.asarray([width - 1, height - 1])
                if item in tag_items:
                    points = fuse_tag_face(
                        points, tag_items[item], xyz, (width, height),
                        args.face_weight, args.projective_prior_strength,
                    )
                refined[item] = points

    residual_after = []
    for row_index, row in enumerate(rows):
        for object_index, obj in enumerate(row.get("objects", [])):
            item = (row_index, object_index)
            if item not in refined:
                obj["v30_tag_face_applied"] = False
                continue
            obj["corners_frame_v28"] = obj["corners_frame"]
            obj["corners_frame"] = refined[item].tolist()
            obj["v30_tag_face_applied"] = item in tag_items
            if item in tag_items:
                obj["v30_tag_id"] = 18 + int(obj["wrist_roi_index"])
                residual_after.append(float(np.linalg.norm(refined[item][BODY_FACE_IDS] - tag_items[item], axis=1).mean()))

    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "frame_predictions.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    writer = None
    raw_video_path = args.output / "v30_2d_corners_mp4v.tmp.mp4"
    capture = cv2.VideoCapture(str(args.video))
    if not args.no_video:
        writer = cv2.VideoWriter(
            str(raw_video_path), cv2.VideoWriter_fourcc(*"mp4v"),
            fps, (width, height),
        )
        if not writer.isOpened():
            raise RuntimeError("cannot create V30 video")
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
        active_tags = []
        for obj in row.get("objects", []):
            if not obj.get("accepted", False):
                continue
            wrist = int(obj["wrist_roi_index"])
            points = np.asarray(obj["corners_frame"], dtype=np.float64)
            color = colors.get(wrist, (0, 200, 255))
            for first, second in EDGES:
                cv2.line(display, tuple(np.rint(points[first]).astype(int)),
                         tuple(np.rint(points[second]).astype(int)), color, 2, cv2.LINE_AA)
            for corner_id, point in enumerate(points):
                x, y = np.rint(point).astype(int)
                cv2.circle(display, (x, y), 3, color, -1, cv2.LINE_AA)
                cv2.putText(display, str(corner_id), (x + 3, y - 3),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1, cv2.LINE_AA)
            if obj.get("v30_tag_face_applied"):
                tag_id = int(obj["v30_tag_id"])
                active_tags.append(str(tag_id))
                quad = raw_tag_quads[(row_index, wrist)]
                cv2.polylines(display, [np.rint(quad).astype(np.int32)], True, (0, 255, 255), 1, cv2.LINE_AA)
        cv2.rectangle(display, (0, 0), (width, 28), (0, 0, 0), -1)
        tag_text = ",".join(active_tags) if active_tags else "none"
        cv2.putText(display,
                    f"red=YOLO green=crop yellow=tag | V30 tag-face+stability tag={tag_text} | frame {row['frame']}/{len(rows)-1}",
                    (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)
        writer.write(display)
    capture.release()
    if writer is not None:
        writer.release()
        subprocess.run(
            h264_transcode_command(
                raw_video_path, args.output / "v30_2d_corners.mp4"
            ),
            check=True,
        )
        raw_video_path.unlink()

    summary = {
        "version": "V30_candidate",
        "frames": len(rows),
        "accepted_objects": len(refined),
        "tag_direct_objects": len(tag_items),
        "tag_face_residual_px_before_mean": float(np.mean(residual_before)) if residual_before else None,
        "tag_face_residual_px_after_mean": float(np.mean(residual_after)) if residual_after else None,
        "config": {
            "tag_family": "AprilTag 36H11",
            "tag_to_wrist": TAG_TO_WRIST,
            "tag_side_mm": TAG_SIDE_MM,
            "tag_side_source": "SYNTH_ONLY legacy rear-screen texture: 33.0 mm * 0.68",
            "body_face_ids": BODY_FACE_IDS.tolist(),
            "face_weight": args.face_weight,
            "smooth_radius": args.smooth_radius,
            "smooth_blend": args.smooth_blend,
            "projective_prior_strength": args.projective_prior_strength,
            "smooth_projective_prior_strength": args.smooth_projective_prior_strength,
        },
        "claim_limit": "Tag-face residual and temporal smoothness are runtime proxies, not real eight-corner GT accuracy.",
    }
    (args.output / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
