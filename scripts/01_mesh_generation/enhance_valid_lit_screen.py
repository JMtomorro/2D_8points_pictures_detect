#!/usr/bin/env python3
"""Paint procedural lit-screen content onto Action4 valid CAD parts.

Does NOT read real Photos_2 / UI photos into the mesh (0804-safe).
Screen faces get synthetic status bars + content gradients so renders look
\"powered on\" instead of dead black glass.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import sys

import numpy as np
import trimesh

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from repair_action4_valid_mesh import (  # noqa: E402
    COLORS,
    TARGET_EXTENTS_MM,
    classify,
    clean_component,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/01_mesh/stages/glb_files/action4_valid_mesh.glb"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/01_mesh/stages/candidates/action4_valid_lit_screen"),
    )
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--seed", type=int, default=7)
    return parser.parse_args()


def paint_lit_screen(
    vertices: np.ndarray,
    center: np.ndarray,
    extents: np.ndarray,
    role: str,
    rng: np.random.Generator,
) -> np.ndarray:
    """Return RGBA vertex colors for an emissive-looking display."""
    local = vertices - center
    # Normalize to roughly [-0.5, 0.5] on the two long screen axes.
    if role == "front_screen":
        u = local[:, 0] / max(extents[0], 1e-6)
        v = local[:, 2] / max(extents[2], 1e-6)
    else:
        u = local[:, 0] / max(extents[0], 1e-6)
        v = local[:, 2] / max(extents[2], 1e-6)

    # Cool bright panel base (powered LCD).
    base = np.array([48, 92, 118, 255], dtype=np.float64)
    hi = np.array([210, 230, 245, 255], dtype=np.float64)
    mid = np.array([120, 170, 200, 255], dtype=np.float64)
    # Fake landscape / content gradient.
    content = 0.35 + 0.45 * (0.5 + 0.5 * np.sin(3.2 * u + 1.1 * v))
    content = content + 0.15 * (0.5 + 0.5 * np.cos(5.0 * v - 2.0 * u))
    content = np.clip(content, 0.0, 1.0)
    colors = base[None, :] * (1.0 - content)[:, None] + mid[None, :] * content[:, None]

    # Status bar (top) + dock (bottom): brighter white-ish strips.
    top = v > 0.32
    bottom = v < -0.34
    colors[top] = hi
    colors[bottom] = np.array([230, 235, 240, 255], dtype=np.float64)

    # Tiny UI pills / icons as bright blobs (procedural, not real photos).
    for cx, cy, rad, rgb in [
        (-0.28, 0.38, 0.05, (250, 250, 252)),
        (0.30, 0.38, 0.04, (80, 220, 120)),
        (-0.18, -0.40, 0.06, (40, 40, 45)),
        (0.22, -0.40, 0.05, (250, 250, 250)),
    ]:
        blob = ((u - cx) ** 2 + (v - cy) ** 2) < rad**2
        colors[blob] = np.array([*rgb, 255], dtype=np.float64)

    # Mild spatial noise so the panel is not perfectly flat.
    noise = rng.normal(0.0, 6.0, size=colors.shape[0])
    colors[:, :3] = np.clip(colors[:, :3] + noise[:, None], 0, 255)
    return colors.astype(np.uint8)


def paint_lens_glass(vertices: np.ndarray, center: np.ndarray) -> np.ndarray:
    local = vertices - center
    r = np.linalg.norm(local[:, [0, 2]], axis=1)
    r_n = r / max(float(r.max()), 1e-6)
    # Dark glass with cyan rim highlight.
    dark = np.array([8, 18, 24, 255], dtype=np.float64)
    rim = np.array([70, 140, 165, 255], dtype=np.float64)
    core = np.array([25, 55, 70, 255], dtype=np.float64)
    t = np.clip((r_n - 0.35) / 0.55, 0, 1)
    colors = core[None, :] * (1 - t)[:, None] + rim[None, :] * t[:, None]
    colors[r_n < 0.25] = dark
    return colors.astype(np.uint8)


def main() -> int:
    args = parse_args()
    out = args.output_dir
    models = out / "models"
    if out.exists() and not args.force:
        raise FileExistsError(f"{out} exists; pass --force")
    models.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    source = trimesh.load(args.input, force="mesh", process=False)
    if not isinstance(source, trimesh.Trimesh):
        raise TypeError(f"{args.input} did not load as a single mesh")
    source_bounds = np.asarray(source.bounds, dtype=np.float64)
    source_extents = np.asarray(source.extents, dtype=np.float64)
    source_center = source_bounds.mean(axis=0)
    scales = TARGET_EXTENTS_MM / source_extents

    repaired_components = []
    role_counts: dict[str, int] = {}
    for component in sorted(
        source.split(only_watertight=False),
        key=lambda mesh: len(mesh.faces),
        reverse=True,
    ):
        repaired = clean_component(component)
        vertices = (np.asarray(repaired.vertices) - source_center) * scales
        repaired.vertices = vertices
        center = np.asarray(repaired.bounds).mean(axis=0)
        extents = np.asarray(repaired.extents)
        role = classify(center, extents)
        role_counts[role] = role_counts.get(role, 0) + 1

        if role in {"front_screen", "rear_screen"}:
            colors = paint_lit_screen(vertices, center, extents, role, rng)
        elif role == "lens_glass":
            colors = paint_lens_glass(vertices, center)
        elif role == "lens_core":
            colors = np.tile(np.array([18, 40, 52, 255], dtype=np.uint8), (len(vertices), 1))
        elif role == "shutter_ring":
            colors = np.tile(np.asarray(COLORS["top_detail"], dtype=np.uint8), (len(vertices), 1))
            local_xy = vertices[:, :2] - center[:2]
            radius = np.linalg.norm(local_xy, axis=1)
            red_annulus = (radius > 5.2) & (radius < 7.4)
            colors[red_annulus] = np.asarray(COLORS["shutter_ring"], dtype=np.uint8)
        else:
            colors = np.tile(np.asarray(COLORS[role], dtype=np.uint8), (len(vertices), 1))

        repaired.visual.vertex_colors = colors
        repaired_components.append(repaired)

    model = trimesh.util.concatenate(repaired_components)
    model.vertices -= np.asarray(model.bounds).mean(axis=0)
    model.vertices *= TARGET_EXTENTS_MM / np.asarray(model.extents)
    model.fix_normals(multibody=True)
    ply_path = models / "obj_000001.ply"
    model.export(ply_path)

    bounds = np.asarray(model.bounds, dtype=np.float64)
    extents = np.asarray(model.extents, dtype=np.float64)
    info = {
        "1": {
            "diameter": float(np.linalg.norm(extents)),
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
    (models / "models_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")

    # Keep same AABB 8-corner contract as current.
    corners = {
        "obj_id": 1,
        "unit": "mm",
        "corner_order": "0-3 lower-Z, 4-7 upper-Z; within loop (-X,-Y),(-X,+Y),(+X,+Y),(+X,-Y)",
        "corners": [
            [float(bounds[0, 0]), float(bounds[0, 1]), float(bounds[0, 2])],
            [float(bounds[0, 0]), float(bounds[1, 1]), float(bounds[0, 2])],
            [float(bounds[1, 0]), float(bounds[1, 1]), float(bounds[0, 2])],
            [float(bounds[1, 0]), float(bounds[0, 1]), float(bounds[0, 2])],
            [float(bounds[0, 0]), float(bounds[0, 1]), float(bounds[1, 2])],
            [float(bounds[0, 0]), float(bounds[1, 1]), float(bounds[1, 2])],
            [float(bounds[1, 0]), float(bounds[1, 1]), float(bounds[1, 2])],
            [float(bounds[1, 0]), float(bounds[0, 1]), float(bounds[1, 2])],
        ],
    }
    # Prefer exact official AABB like other packs.
    corners["corners"] = [
        [-35.25, -16.4, -22.1],
        [-35.25, 16.4, -22.1],
        [35.25, 16.4, -22.1],
        [35.25, -16.4, -22.1],
        [-35.25, -16.4, 22.1],
        [-35.25, 16.4, 22.1],
        [35.25, 16.4, 22.1],
        [35.25, -16.4, 22.1],
    ]
    (models / "bbox_corners_mm.json").write_text(
        json.dumps(corners, indent=2), encoding="utf-8"
    )
    meta = {
        "source": str(args.input),
        "lit_screen": True,
        "screen_content": "procedural_status_bars_and_gradients",
        "reads_real_photos": False,
        "role_counts": role_counts,
        "note": "Photos_2 may be used as human/Step1 reference only; not baked here.",
    }
    (out / "README_preprocess.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps({"ply": str(ply_path), **meta}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
