#!/usr/bin/env python3
"""Audit Step 1 images and mesh before synthetic-data generation."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from pathlib import Path

import cv2
import numpy as np
import trimesh


OFFICIAL_DIMS_MM = np.array([70.5, 32.8, 44.2], dtype=np.float64)
AXES = ("x", "y", "z")
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Check Action 4 source photos and generated mesh quality."
    )
    parser.add_argument(
        "--product-photos",
        type=Path,
        default=Path("data/00_raw/photos_product"),
    )
    parser.add_argument(
        "--handheld-photos",
        type=Path,
        default=Path("data/00_raw/photos_handheld"),
    )
    parser.add_argument(
        "--mesh",
        type=Path,
        default=Path("data/01_mesh/selected/mesh.obj"),
    )
    parser.add_argument("--output-json", type=Path)
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit non-zero when the current mesh fails the Step 1 gate.",
    )
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def audit_image(path: Path) -> dict:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        return {"path": str(path), "readable": False}

    height, width = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    # Normalize very large images so the sharpness score remains comparable.
    scale = min(1.0, 1280.0 / max(height, width))
    if scale < 1.0:
        gray = cv2.resize(
            gray,
            (round(width * scale), round(height * scale)),
            interpolation=cv2.INTER_AREA,
        )
    return {
        "path": str(path),
        "readable": True,
        "width": width,
        "height": height,
        "megapixels": round(width * height / 1_000_000, 3),
        "brightness_mean": round(float(gray.mean()), 3),
        "sharpness_laplacian_var": round(
            float(cv2.Laplacian(gray, cv2.CV_64F).var()), 3
        ),
        "sha256": sha256(path),
    }


def audit_photo_folder(path: Path) -> dict:
    images = sorted(
        candidate
        for candidate in path.iterdir()
        if candidate.is_file() and candidate.suffix.lower() in IMAGE_SUFFIXES
    )
    records = [audit_image(image) for image in images]
    hashes = [record.get("sha256") for record in records if record.get("sha256")]
    return {
        "path": str(path),
        "count": len(records),
        "duplicate_count": len(hashes) - len(set(hashes)),
        "images": records,
    }


def best_axis_mapping(raw_extents: np.ndarray) -> dict:
    best = None
    for permutation in itertools.permutations(range(3)):
        mapped = raw_extents[list(permutation)]
        scale = float(np.exp(np.mean(np.log(OFFICIAL_DIMS_MM / mapped))))
        fitted = mapped * scale
        relative_error = np.abs(fitted - OFFICIAL_DIMS_MM) / OFFICIAL_DIMS_MM
        score = float(np.mean(relative_error**2))
        candidate = {
            "canonical_axis_sources": {
                AXES[index]: AXES[source]
                for index, source in enumerate(permutation)
            },
            "source_axis_indices": list(permutation),
            "uniform_scale_to_mm": scale,
            "uniformly_scaled_extents_mm": fitted.round(4).tolist(),
            "relative_error_percent": (relative_error * 100).round(2).tolist(),
            "score": score,
        }
        if best is None or candidate["score"] < best["score"]:
            best = candidate
    return best


def audit_mesh(path: Path) -> dict:
    mesh = trimesh.load(path, force="mesh", process=False)
    if not isinstance(mesh, trimesh.Trimesh):
        raise TypeError(f"{path} did not load as a single mesh")

    extents = np.asarray(mesh.extents, dtype=np.float64)
    mapping = best_axis_mapping(extents)
    relative_error = np.asarray(mapping["relative_error_percent"])
    visual_kind = getattr(mesh.visual, "kind", None)
    issues = []
    if not mesh.is_watertight:
        issues.append("mesh is not watertight")
    if not mesh.is_winding_consistent:
        issues.append("face winding is inconsistent")
    if len(mesh.split(only_watertight=False)) != 1:
        issues.append("mesh has multiple disconnected components")
    if float(relative_error.max()) > 15.0:
        issues.append(
            "shape proportions differ from official dimensions by more than 15%"
        )

    return {
        "path": str(path),
        "vertices": int(len(mesh.vertices)),
        "faces": int(len(mesh.faces)),
        "bounds": np.asarray(mesh.bounds).round(6).tolist(),
        "raw_extents": extents.round(6).tolist(),
        "centroid": np.asarray(mesh.centroid).round(6).tolist(),
        "watertight": bool(mesh.is_watertight),
        "winding_consistent": bool(mesh.is_winding_consistent),
        "components": int(len(mesh.split(only_watertight=False))),
        "visual_kind": visual_kind,
        "official_coordinate_convention": {
            "x": "camera body left-right / length",
            "y": "camera front-back / depth",
            "z": "camera bottom-top / height",
        },
        "official_extents_xyz_mm": OFFICIAL_DIMS_MM.tolist(),
        "best_uniform_axis_fit": mapping,
        "issues": issues,
        "passes_geometry_gate": not issues,
    }


def main() -> int:
    args = parse_args()
    report = {
        "official_dimensions_source": "https://www.dji.com/osmo-action-4/specs",
        "official_dimensions_lwh_mm": [70.5, 44.2, 32.8],
        "product_photos": audit_photo_folder(args.product_photos),
        "handheld_photos": audit_photo_folder(args.handheld_photos),
        "mesh": audit_mesh(args.mesh),
        "manual_photo_gate": [
            "all reconstruction images must show the same physical camera",
            "no hand or accessory may occlude the camera silhouette",
            "front, rear, left, right, top, and bottom must all be covered",
            "exposure and focus must be stable and the full object must remain visible",
            "include a ruler or measured dimensions for scale verification",
        ],
    }

    text = json.dumps(report, indent=2, ensure_ascii=False)
    print(text)
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(text + "\n", encoding="utf-8")

    if args.strict and not report["mesh"]["passes_geometry_gate"]:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
