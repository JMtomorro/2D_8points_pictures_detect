#!/usr/bin/env python3
"""Build a dimensionally exact Action 4 proxy for geometry pipeline tests."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import trimesh


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/01_mesh/reference/action4_proxy_mm.ply"),
    )
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    metadata_path = args.output.with_suffix(".json")
    if not args.force:
        existing = [path for path in (args.output, metadata_path) if path.exists()]
        if existing:
            raise FileExistsError(
                "refusing to overwrite without --force: "
                + ", ".join(str(path) for path in existing)
            )

    # Canonical convention: X left-right, Y front-back, Z bottom-top.
    overall = np.array([70.5, 32.8, 44.2], dtype=np.float64)
    body_depth = 24.8
    lens_depth = overall[1] - body_depth

    body = trimesh.creation.box(extents=[overall[0], body_depth, overall[2]])
    body.visual.face_colors = [35, 38, 40, 255]

    lens = trimesh.creation.cylinder(radius=13.5, height=lens_depth, sections=96)
    # Cylinder is created along Z. Rotate its axis to Y.
    rotation = trimesh.transformations.rotation_matrix(np.pi / 2.0, [1, 0, 0])
    lens.apply_transform(rotation)
    front_y = -body_depth / 2.0
    lens.apply_translation([17.0, front_y - lens_depth / 2.0, 2.0])
    lens.visual.face_colors = [15, 17, 18, 255]

    glass = trimesh.creation.cylinder(radius=10.8, height=0.8, sections=96)
    glass.apply_transform(rotation)
    glass.apply_translation(
        [17.0, front_y - lens_depth + 0.4, 2.0]
    )
    glass.visual.face_colors = [20, 45, 55, 255]

    proxy = trimesh.util.concatenate([body, lens, glass])
    proxy.vertices -= (proxy.bounds[0] + proxy.bounds[1]) / 2.0
    proxy.fix_normals()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    proxy.export(args.output)
    metadata = {
        "purpose": (
            "Dimension and coordinate-system reference only. "
            "This is not the generated Step 1 final mesh."
        ),
        "official_dimensions_source": "https://www.dji.com/osmo-action-4/specs",
        "official_dimensions_lwh_mm": [70.5, 44.2, 32.8],
        "extents_xyz_mm": np.asarray(proxy.extents).round(6).tolist(),
        "coordinate_convention": {
            "x": "camera body left-right / length",
            "y": "camera front-back / depth",
            "z": "camera bottom-top / height",
        },
        "approximate_parts": {
            "body_depth_mm": body_depth,
            "lens_radius_mm": 13.5,
            "lens_depth_mm": lens_depth,
        },
    }
    metadata_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"proxy: {args.output}")
    print(f"extents_xyz_mm: {proxy.extents.tolist()}")
    print(f"metadata: {metadata_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
