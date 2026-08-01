#!/usr/bin/env python3
"""Render four axis-aware point previews for a mesh."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/action4-matplotlib-cache")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import trimesh


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("mesh", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--points", type=int, default=30_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--use-mesh-colors",
        action="store_true",
        help="Use sampled face colors instead of the default gray.",
    )
    return parser.parse_args()


def draw_bbox(ax, bounds: np.ndarray) -> None:
    minimum, maximum = bounds
    corners = np.array(
        [
            [minimum[0], minimum[1], minimum[2]],
            [minimum[0], maximum[1], minimum[2]],
            [maximum[0], maximum[1], minimum[2]],
            [maximum[0], minimum[1], minimum[2]],
            [minimum[0], minimum[1], maximum[2]],
            [minimum[0], maximum[1], maximum[2]],
            [maximum[0], maximum[1], maximum[2]],
            [maximum[0], minimum[1], maximum[2]],
        ]
    )
    edges = [
        (0, 1),
        (1, 2),
        (2, 3),
        (3, 0),
        (4, 5),
        (5, 6),
        (6, 7),
        (7, 4),
        (0, 4),
        (1, 5),
        (2, 6),
        (3, 7),
    ]
    for start, end in edges:
        ax.plot(
            corners[[start, end], 0],
            corners[[start, end], 1],
            corners[[start, end], 2],
            color="#e45756",
            linewidth=0.8,
        )


def main() -> int:
    args = parse_args()
    mesh = trimesh.load(args.mesh, force="mesh", process=False)
    if not isinstance(mesh, trimesh.Trimesh):
        raise TypeError(f"{args.mesh} did not load as a mesh")

    np.random.seed(args.seed)
    points, face_indices = trimesh.sample.sample_surface(mesh, args.points)
    point_colors = "#4c566a"
    if args.use_mesh_colors:
        face_colors = np.asarray(mesh.visual.face_colors)
        if len(face_colors) == len(mesh.faces):
            point_colors = face_colors[face_indices, :3].astype(np.float64) / 255.0
    views = [
        ("front (-Y)", 0, -90),
        ("back (+Y)", 0, 90),
        ("right (+X)", 0, 0),
        ("top (+Z)", 90, -90),
    ]
    figure = plt.figure(figsize=(12, 9), dpi=150)
    maximum_extent = float(np.max(mesh.extents))
    center = np.asarray(mesh.bounds).mean(axis=0)

    for index, (title, elevation, azimuth) in enumerate(views, start=1):
        axis = figure.add_subplot(2, 2, index, projection="3d")
        axis.scatter(
            points[:, 0],
            points[:, 1],
            points[:, 2],
            s=0.25,
            c=point_colors,
            alpha=0.75,
            depthshade=True,
        )
        draw_bbox(axis, np.asarray(mesh.bounds))
        axis.view_init(elev=elevation, azim=azimuth)
        half = maximum_extent * 0.6
        axis.set_xlim(center[0] - half, center[0] + half)
        axis.set_ylim(center[1] - half, center[1] + half)
        axis.set_zlim(center[2] - half, center[2] + half)
        axis.set_box_aspect((1, 1, 1))
        axis.set_xlabel("X")
        axis.set_ylabel("Y")
        axis.set_zlabel("Z")
        axis.set_title(title)

    figure.suptitle(
        f"{args.mesh}\nextents XYZ = {np.asarray(mesh.extents).round(3).tolist()}",
        fontsize=11,
    )
    figure.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, bbox_inches="tight")
    plt.close(figure)
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
