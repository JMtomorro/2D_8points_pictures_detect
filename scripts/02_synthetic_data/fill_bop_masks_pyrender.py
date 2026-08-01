#!/usr/bin/env python3
"""Fill BOP mask / mask_visib / scene_gt_info using a clean pyrender EGL process.

BlenderProc's in-process pyrender often breaks after Cycles (glGenVertexArrays /
PyOpenGL). Run this *after* rgb+depth+scene_gt are written.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

import cv2
import numpy as np
import trimesh


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("dataset", type=Path, help="BOP dataset root with models/ and train_pbr/")
    p.add_argument("--delta", type=int, default=15)
    p.add_argument("--m2mm", action="store_true", default=True)
    p.add_argument("--force", action="store_true", help="Overwrite existing masks/info")
    return p.parse_args()


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path: Path, content: dict) -> None:
    # BOP-friendly stable formatting
    items = []
    for key in sorted(content, key=lambda k: int(k)):
        items.append(f'  "{key}": {json.dumps(content[key], sort_keys=True)}')
    path.write_text("{\n" + ",\n".join(items) + "\n}\n", encoding="utf-8")


def bop_pose_to_pyrender(cam_R_m2c: np.ndarray, cam_t_m2c: np.ndarray) -> np.ndarray:
    pose = np.eye(4, dtype=np.float64)
    pose[:3, :3] = cam_R_m2c
    pose[:3, 3] = cam_t_m2c.reshape(3)
    # BOP cam -> pyrender cam: keep X, flip Y/Z
    tmat = np.diag([1.0, -1.0, -1.0, 1.0])
    return tmat @ pose


def depth_to_dist(depth: np.ndarray, K: np.ndarray) -> np.ndarray:
    h, w = depth.shape
    ys, xs = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    x = (xs - cx) / fx
    y = (ys - cy) / fy
    return depth * np.sqrt(x * x + y * y + 1.0)


def estimate_visib_mask(dist_im: np.ndarray, dist_gt: np.ndarray, delta: float) -> np.ndarray:
    # BOP'19-style: visible if gt closer than scene within delta (mm)
    mask_gt = dist_gt > 0
    visib = mask_gt & ((dist_im <= 0) | (dist_gt <= dist_im + delta))
    return visib


def bbox_from_mask(mask: np.ndarray, im_size: tuple[int, int]) -> list[int]:
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return [-1, -1, -1, -1]
    x1, x2 = int(xs.min()), int(xs.max())
    y1, y2 = int(ys.min()), int(ys.max())
    w = x2 - x1 + 1
    h = y2 - y1 + 1
    # clip
    x1 = max(0, min(x1, im_size[0] - 1))
    y1 = max(0, min(y1, im_size[1] - 1))
    return [x1, y1, w, h]


def load_depth_u16(path: Path, depth_scale: float) -> np.ndarray:
    raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise FileNotFoundError(path)
    return raw.astype(np.float64) * float(depth_scale)


def load_meshes(models_dir: Path) -> dict[int, trimesh.Trimesh]:
    meshes: dict[int, trimesh.Trimesh] = {}
    for ply in sorted(models_dir.glob("obj_*.ply")):
        obj_id = int(ply.stem.split("_")[1])
        mesh = trimesh.load(ply, force="mesh", process=False)
        if not isinstance(mesh, trimesh.Trimesh):
            raise TypeError(ply)
        meshes[obj_id] = mesh
    if not meshes:
        raise FileNotFoundError(f"no obj_*.ply under {models_dir}")
    return meshes


def process_chunk(
    chunk_dir: Path,
    meshes: dict,
    delta: int,
    m2mm: bool,
    force: bool,
) -> None:
    import pyrender

    scene_gt = {int(k): v for k, v in load_json(chunk_dir / "scene_gt.json").items()}
    scene_camera = {int(k): v for k, v in load_json(chunk_dir / "scene_camera.json").items()}
    mask_dir = chunk_dir / "mask"
    mask_visib_dir = chunk_dir / "mask_visib"
    mask_dir.mkdir(exist_ok=True)
    mask_visib_dir.mkdir(exist_ok=True)

    info_path = chunk_dir / "scene_gt_info.json"
    if info_path.exists() and not force:
        # still ensure masks exist
        sample = next(iter(scene_gt))
        sample_mask = mask_visib_dir / f"{sample:06d}_000000.png"
        if sample_mask.exists():
            print(f"skip {chunk_dir.name} (exists)")
            return

    # infer resolution from first depth
    first_id = sorted(scene_gt)[0]
    depth0 = load_depth_u16(
        chunk_dir / "depth" / f"{first_id:06d}.png",
        scene_camera[first_id]["depth_scale"],
    )
    im_h, im_w = depth0.shape

    renderer = pyrender.OffscreenRenderer(viewport_width=im_w, viewport_height=im_h)

    scene_gt_info: dict[int, list] = {}
    for im_id in sorted(scene_gt):
        K = np.asarray(scene_camera[im_id]["cam_K"], dtype=np.float64).reshape(3, 3)
        depth = load_depth_u16(
            chunk_dir / "depth" / f"{im_id:06d}.png",
            scene_camera[im_id]["depth_scale"],
        )
        dist_im = depth_to_dist(depth, K)
        fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]

        infos = []
        for gt_id, gt in enumerate(scene_gt[im_id]):
            obj_id = int(gt["obj_id"])
            pose = bop_pose_to_pyrender(
                np.asarray(gt["cam_R_m2c"], dtype=np.float64).reshape(3, 3),
                np.asarray(gt["cam_t_m2c"], dtype=np.float64),
            )

            # Recreate mesh node each time — pyrender forbids reusing a bound Mesh
            # across different Scene/renderer contexts.
            tri = meshes[obj_id]
            material = pyrender.MetallicRoughnessMaterial(
                alphaMode="BLEND",
                baseColorFactor=[0.3, 0.3, 0.3, 1.0],
                metallicFactor=0.2,
                roughnessFactor=0.8,
                doubleSided=True,
            )
            mesh = pyrender.Mesh.from_trimesh(mesh=tri, material=material)

            cam = pyrender.IntrinsicsCamera(fx=fx, fy=fy, cx=cx, cy=cy, znear=0.1, zfar=1e5)
            scene = pyrender.Scene()
            scene.add(cam)
            scene.add(mesh, pose=pose)
            _, depth_gt = renderer.render(scene)
            if not m2mm:
                depth_gt = depth_gt * 1000.0
            dist_gt = depth_to_dist(depth_gt, K)
            mask = dist_gt > 0
            mask_visib = estimate_visib_mask(dist_im, dist_gt, delta)

            cv2.imwrite(
                str(mask_dir / f"{im_id:06d}_{gt_id:06d}.png"),
                (255 * mask.astype(np.uint8)),
            )
            cv2.imwrite(
                str(mask_visib_dir / f"{im_id:06d}_{gt_id:06d}.png"),
                (255 * mask_visib.astype(np.uint8)),
            )

            px_count_all = int(mask.sum())
            px_count_valid = int(np.sum(dist_im[mask] > 0))
            px_count_visib = int(mask_visib.sum())
            visib_fract = (
                float(px_count_visib / float(px_count_all)) if px_count_all > 0 else 0.0
            )
            bbox = bbox_from_mask(mask, (im_w, im_h)) if px_count_all > 0 else [-1, -1, -1, -1]
            bbox_visib = (
                bbox_from_mask(mask_visib, (im_w, im_h))
                if px_count_visib > 0
                else [-1, -1, -1, -1]
            )

            infos.append(
                {
                    "px_count_all": px_count_all,
                    "px_count_valid": px_count_valid,
                    "px_count_visib": px_count_visib,
                    "visib_fract": visib_fract,
                    "bbox_obj": bbox,
                    "bbox_visib": bbox_visib,
                }
            )
        scene_gt_info[im_id] = infos

    save_json(info_path, scene_gt_info)
    renderer.delete()
    print(f"filled {chunk_dir.name}: {len(scene_gt)} frames")


def main() -> int:
    args = parse_args()
    dataset = args.dataset.resolve()
    models_dir = dataset / "models"
    train_pbr = dataset / "train_pbr"
    if not train_pbr.is_dir():
        raise FileNotFoundError(train_pbr)

    # Apply OpenGL bytes/str safety if needed
    try:
        from OpenGL.extensions import ExtensionQuerier
        from OpenGL._bytes import as_8_bit

        def _safe_call(self, specifier):
            specifier = as_8_bit(specifier).replace(as_8_bit("."), as_8_bit("_"))
            prefix = as_8_bit(getattr(self, "prefix", None) or b"")
            version_prefix = as_8_bit(getattr(self, "version_prefix", None) or b"")
            if not specifier.startswith(prefix):
                return None
            if version_prefix and specifier.startswith(version_prefix):
                version_spec = [
                    int(x)
                    for x in specifier[len(version_prefix) :].split(as_8_bit("_"))
                ]
                if version_spec[:2] <= self.assumed_version:
                    return True
                version = self.getVersion()
                if not version:
                    return version
                return version_spec <= version
            extensions = self.getExtensions()
            return bool(extensions) and specifier in extensions

        ExtensionQuerier.__call__ = _safe_call
    except Exception:
        pass

    meshes = load_meshes(models_dir)
    chunks = sorted([p for p in train_pbr.iterdir() if p.is_dir()])
    for chunk in chunks:
        process_chunk(chunk, meshes, args.delta, args.m2mm, args.force)
    print(f"DONE {dataset} chunks={len(chunks)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
