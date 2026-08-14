#!/usr/bin/env python3
"""Audit the minimal BOP pose/corner contract and write visual QA artifacts."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np


EDGES = ((0, 1), (1, 2), (2, 3), (3, 0),
         (4, 5), (5, 6), (6, 7), (7, 4),
         (0, 4), (1, 5), (2, 6), (3, 7))


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--max-reprojection-px", type=float, default=0.5)
    return parser.parse_args()


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def project(points, rotation, translation, intrinsics):
    camera_points = (rotation @ points.T).T + translation.reshape(1, 3)
    pixels_h = (intrinsics @ camera_points.T).T
    return pixels_h[:, :2] / pixels_h[:, 2:3]


def main():
    args = parse_args()
    scene = args.dataset / "train_pbr/000000"
    cameras = load(scene / "scene_camera.json")
    poses = load(scene / "scene_gt.json")
    corners = load(scene / "scene_corners.json")
    rgb_dir = scene / "rgb"
    frame_ids = sorted(cameras, key=int)
    errors, pnp_errors, instances, visible_corners = [], [], 0, 0
    qa_images = []

    for frame_id in frame_ids:
        image = cv2.imread(str(rgb_dir / f"{int(frame_id):06d}.png"))
        if image is None:
            raise FileNotFoundError(rgb_dir / f"{int(frame_id):06d}.png")
        intrinsics = np.asarray(cameras[frame_id]["cam_K"], dtype=np.float64).reshape(3, 3)
        for gt, label in zip(poses[frame_id], corners[frame_id]):
            points = np.asarray(label["corners_3d_mm"], dtype=np.float64)
            expected = np.asarray(label["corners_2d"], dtype=np.float64)
            rotation = np.asarray(gt["cam_R_m2c"], dtype=np.float64).reshape(3, 3)
            translation = np.asarray(gt["cam_t_m2c"], dtype=np.float64)
            reprojected = project(points, rotation, translation, intrinsics)
            errors.extend(np.linalg.norm(reprojected - expected, axis=1).tolist())

            ok, rvec, tvec = cv2.solvePnP(
                points, expected, intrinsics, None, flags=cv2.SOLVEPNP_ITERATIVE
            )
            if not ok:
                raise RuntimeError(f"solvePnP failed at frame {frame_id}, instance {instances}")
            solved, _ = cv2.projectPoints(points, rvec, tvec, intrinsics, None)
            pnp_errors.extend(np.linalg.norm(solved.reshape(-1, 2) - expected, axis=1).tolist())
            visible_corners += sum(bool(value) for value in label["corner_visible"])
            instances += 1
            pts = np.rint(expected).astype(int)
            for a, b in EDGES:
                cv2.line(image, tuple(pts[a]), tuple(pts[b]), (0, 220, 255), 1, cv2.LINE_AA)
            for index, (x, y) in enumerate(pts):
                cv2.circle(image, (x, y), 3, (20, 20, 255), -1, cv2.LINE_AA)
                cv2.putText(image, str(index), (x + 4, y - 3), cv2.FONT_HERSHEY_SIMPLEX,
                            0.35, (255, 255, 255), 1, cv2.LINE_AA)
        if corners[frame_id] and len(qa_images) < 6:
            qa_images.append(image)

    if instances == 0:
        raise RuntimeError("dataset contains no positive object instance")
    maximum = float(max(errors))
    report = {
        "status": "pass" if maximum <= args.max_reprojection_px else "fail",
        "frames": len(frame_ids),
        "instances": instances,
        "corners": len(errors),
        "visible_corner_fraction": visible_corners / len(errors),
        "bop_reprojection_px": {"mean": float(np.mean(errors)), "max": maximum},
        "pnp_reprojection_px": {"mean": float(np.mean(pnp_errors)), "max": float(max(pnp_errors))},
        "threshold_px": args.max_reprojection_px,
        "geometry_sha256": {
            "obj_000001.ply": sha256(args.dataset / "models/obj_000001.ply"),
            "bbox_corners_mm.json": sha256(args.dataset / "models/bbox_corners_mm.json"),
        },
        "mask_policy": "not generated at this gate; corner visibility comes from Blender ray casting",
    }
    qa_dir = args.dataset / "audit"
    qa_dir.mkdir(exist_ok=True)
    if qa_images:
        height, width = qa_images[0].shape[:2]
        sheet = np.zeros((height * 2, width * 3, 3), dtype=np.uint8)
        for index, image in enumerate(qa_images):
            sheet[(index // 3) * height:(index // 3 + 1) * height,
                  (index % 3) * width:(index % 3 + 1) * width] = image
        cv2.imwrite(str(qa_dir / "corner_overlay_contact_sheet.jpg"), sheet)
    (qa_dir / "audit.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    if report["status"] != "pass":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
