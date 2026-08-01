#!/usr/bin/env python3
"""Convert a generated mesh into a reproducible, dimensioned BOP model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial.distance import pdist


AXIS_INDEX = {"x": 0, "y": 1, "z": 2}
DEFAULT_DIMS = np.array([70.5, 32.8, 44.2], dtype=np.float64)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Center, orient, and scale a mesh to the Action 4 physical dimensions. "
            "Output coordinates are X=left-right, Y=front-back, Z=bottom-top."
        )
    )
    parser.add_argument("input_mesh", type=Path)
    parser.add_argument("output_dataset", type=Path)
    parser.add_argument(
        "--alignment",
        choices=("pca", "axis-map"),
        default="pca",
        help=(
            "pca aligns the three principal shape directions before scaling. "
            "axis-map only permutes already-aligned source axes."
        ),
    )
    parser.add_argument(
        "--axis-map",
        default="y,x,z",
        help=(
            "For --alignment axis-map: source axes mapped to output X,Y,Z."
        ),
    )
    parser.add_argument(
        "--pca-signs",
        type=float,
        nargs=3,
        metavar=("X", "Y", "Z"),
        default=[1.0, 1.0, 1.0],
        help=(
            "For PCA alignment: optional +/-1 direction flips for output X,Y,Z. "
            "Use the axis preview to make front=-Y and top=+Z."
        ),
    )
    parser.add_argument(
        "--dimensions-mm",
        type=float,
        nargs=3,
        metavar=("X", "Y", "Z"),
        default=DEFAULT_DIMS.tolist(),
    )
    parser.add_argument("--obj-id", type=int, default=1)
    parser.add_argument(
        "--uniform-scale",
        action="store_true",
        help=(
            "Preserve generated proportions and only match the X dimension. "
            "The default applies per-axis calibration to match all physical dimensions."
        ),
    )
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def parse_axis_map(value: str) -> tuple[list[int], list[float], list[str]]:
    tokens = [token.strip().lower() for token in value.split(",")]
    if len(tokens) != 3:
        raise ValueError("--axis-map must have three comma-separated axes")

    indices = []
    signs = []
    normalized = []
    for token in tokens:
        sign = -1.0 if token.startswith("-") else 1.0
        axis = token.lstrip("+-")
        if axis not in AXIS_INDEX:
            raise ValueError(f"invalid axis {token!r}; use x, y, z with optional sign")
        indices.append(AXIS_INDEX[axis])
        signs.append(sign)
        normalized.append(("-" if sign < 0 else "") + axis)
    if len(set(indices)) != 3:
        raise ValueError("--axis-map must use each source axis exactly once")
    return indices, signs, normalized


def model_diameter(mesh: trimesh.Trimesh) -> float:
    hull_vertices = np.asarray(mesh.convex_hull.vertices)
    if len(hull_vertices) > 5000:
        indices = np.linspace(0, len(hull_vertices) - 1, 5000).astype(int)
        hull_vertices = hull_vertices[indices]
    return float(pdist(hull_vertices).max())


def bbox_corners(bounds: np.ndarray) -> list[list[float]]:
    minimum, maximum = bounds
    bits = np.array(
        [
            [0, 0, 0],
            [0, 1, 0],
            [1, 1, 0],
            [1, 0, 0],
            [0, 0, 1],
            [0, 1, 1],
            [1, 1, 1],
            [1, 0, 1],
        ],
        dtype=np.float64,
    )
    return (minimum + bits * (maximum - minimum)).round(6).tolist()


def ensure_writable(paths: list[Path], force: bool) -> None:
    existing = [path for path in paths if path.exists()]
    if existing and not force:
        joined = "\n  ".join(str(path) for path in existing)
        raise FileExistsError(
            f"refusing to overwrite existing outputs without --force:\n  {joined}"
        )


def main() -> int:
    args = parse_args()
    dimensions = np.asarray(args.dimensions_mm, dtype=np.float64)
    if np.any(dimensions <= 0):
        raise ValueError("all dimensions must be positive")

    mesh = trimesh.load(args.input_mesh, force="mesh", process=False)
    if not isinstance(mesh, trimesh.Trimesh):
        raise TypeError(f"{args.input_mesh} did not load as a mesh")

    source_bounds = np.asarray(mesh.bounds, dtype=np.float64)
    source_vertices = np.asarray(mesh.vertices, dtype=np.float64)
    source_centered = source_vertices - source_vertices.mean(axis=0)

    if args.alignment == "pca":
        pca_signs = np.asarray(args.pca_signs, dtype=np.float64)
        if not np.all(np.isin(pca_signs, [-1.0, 1.0])):
            raise ValueError("--pca-signs values must each be +1 or -1")
        eigenvalues, eigenvectors = np.linalg.eigh(
            np.cov(source_centered, rowvar=False)
        )
        principal = eigenvectors[:, np.argsort(eigenvalues)[::-1]]
        # Physical variance order is length > height > depth.
        # Output convention is X=length, Y=depth, Z=height.
        basis = principal[:, [0, 2, 1]]
        vertices = (source_centered @ basis) * pca_signs
        orientation_matrix = basis * pca_signs
        alignment_details = {
            "method": "pca",
            "principal_eigenvalues_descending": eigenvalues[
                np.argsort(eigenvalues)[::-1]
            ].tolist(),
            "principal_to_output_order": [0, 2, 1],
            "pca_signs_xyz": pca_signs.tolist(),
            "source_to_output_basis_columns": orientation_matrix.tolist(),
        }
    else:
        indices, signs, normalized_axis_map = parse_axis_map(args.axis_map)
        signs_array = np.asarray(signs, dtype=np.float64)
        vertices = source_centered[:, indices] * signs_array
        orientation_matrix = np.zeros((3, 3), dtype=np.float64)
        for output_axis, (source_axis, sign) in enumerate(zip(indices, signs)):
            orientation_matrix[source_axis, output_axis] = sign
        alignment_details = {
            "method": "axis-map",
            "axis_map_output_xyz_from_source": normalized_axis_map,
            "source_to_output_basis_columns": orientation_matrix.tolist(),
        }

    vertices -= (vertices.min(axis=0) + vertices.max(axis=0)) / 2.0

    before_scale_extents = vertices.max(axis=0) - vertices.min(axis=0)
    if args.uniform_scale:
        scales = np.repeat(dimensions[0] / before_scale_extents[0], 3)
    else:
        scales = dimensions / before_scale_extents
    vertices *= scales
    vertices -= (vertices.min(axis=0) + vertices.max(axis=0)) / 2.0

    mesh.vertices = vertices
    # An odd permutation/reflection reverses handedness; repair face winding.
    if np.linalg.det(orientation_matrix) < 0:
        mesh.faces = np.asarray(mesh.faces)[:, ::-1]
    mesh.fix_normals()

    models_dir = args.output_dataset / "models"
    model_path = models_dir / f"obj_{args.obj_id:06d}.ply"
    info_path = models_dir / "models_info.json"
    corners_path = models_dir / "bbox_corners_mm.json"
    provenance_path = args.output_dataset / "README_preprocess.json"
    ensure_writable(
        [model_path, info_path, corners_path, provenance_path], args.force
    )
    models_dir.mkdir(parents=True, exist_ok=True)

    bounds = np.asarray(mesh.bounds, dtype=np.float64)
    extents = np.asarray(mesh.extents, dtype=np.float64)
    info = {
        str(args.obj_id): {
            "diameter": model_diameter(mesh),
            "min_x": float(bounds[0, 0]),
            "min_y": float(bounds[0, 1]),
            "min_z": float(bounds[0, 2]),
            "max_x": float(bounds[1, 0]),
            "max_y": float(bounds[1, 1]),
            "max_z": float(bounds[1, 2]),
            "size_x": float(extents[0]),
            "size_y": float(extents[1]),
            "size_z": float(extents[2]),
        }
    }
    corners = {
        "obj_id": args.obj_id,
        "unit": "mm",
        "coordinate_convention": {
            "x": "camera body left-right / length",
            "y": "camera front-back / depth",
            "z": "camera bottom-top / height",
        },
        "corner_order": (
            "0-3 are the lower-Z rectangle and 4-7 are the upper-Z rectangle; "
            "within each loop: (-X,-Y), (-X,+Y), (+X,+Y), (+X,-Y)"
        ),
        "corners": bbox_corners(bounds),
    }
    provenance = {
        "source_mesh": str(args.input_mesh.resolve()),
        "source_bounds": source_bounds.tolist(),
        "obj_id": args.obj_id,
        "unit": "mm",
        "output_dimensions_xyz_mm": extents.tolist(),
        "requested_dimensions_xyz_mm": dimensions.tolist(),
        "alignment": alignment_details,
        "per_output_axis_scale": scales.tolist(),
        "uniform_scale": bool(args.uniform_scale),
        "watertight": bool(mesh.is_watertight),
        "winding_consistent": bool(mesh.is_winding_consistent),
        "note": (
            "Dimensions use the DJI specification 70.5 x 44.2 x 32.8 mm "
            "(L x W x H), represented here as X=70.5, Y=32.8, Z=44.2. "
            "Source: https://www.dji.com/osmo-action-4/specs"
        ),
    }

    mesh.export(model_path)
    info_path.write_text(
        json.dumps(info, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    corners_path.write_text(
        json.dumps(corners, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    provenance_path.write_text(
        json.dumps(provenance, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"model: {model_path}")
    print(f"extents_xyz_mm: {extents.tolist()}")
    print(f"watertight: {mesh.is_watertight}")
    print(f"models_info: {info_path}")
    print(f"bbox corners: {corners_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
