#!/usr/bin/env python3
"""Build an asymmetric, dimensioned Action 4 mesh from multi-view references."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import trimesh
from skimage import measure


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "data/01_mesh/candidates/action4_structured_reference/"
            "action4_structured_reference_mm.ply"
        ),
    )
    parser.add_argument("--pitch-mm", type=float, default=0.45)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def colorize(mesh: trimesh.Trimesh, rgba: tuple[int, int, int, int]) -> trimesh.Trimesh:
    mesh.visual.vertex_colors = np.tile(
        np.asarray(rgba, dtype=np.uint8), (len(mesh.vertices), 1)
    )
    return mesh


def rounded_box(
    extents: tuple[float, float, float],
    radius: float,
    pitch: float,
) -> trimesh.Trimesh:
    """Create a watertight rounded cuboid with a signed-distance isosurface."""
    extents_array = np.asarray(extents, dtype=np.float64)
    half = extents_array / 2.0
    lower = -half - pitch
    upper = half + pitch
    axes = [
        np.arange(lower[index], upper[index] + pitch * 0.5, pitch)
        for index in range(3)
    ]
    x, y, z = np.meshgrid(*axes, indexing="ij")
    points = np.stack([x, y, z], axis=-1)
    q = np.abs(points) - (half - radius)
    outside = np.linalg.norm(np.maximum(q, 0.0), axis=-1)
    inside = np.minimum(np.max(q, axis=-1), 0.0)
    sdf = outside + inside - radius
    vertices, faces, _, _ = measure.marching_cubes(
        sdf.astype(np.float32),
        level=0.0,
        spacing=(pitch, pitch, pitch),
    )
    vertices += np.asarray([axis[0] for axis in axes])
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=True)
    mesh.update_faces(mesh.nondegenerate_faces())
    mesh.merge_vertices()
    mesh.remove_unreferenced_vertices()
    trimesh.repair.fill_holes(mesh)
    mesh.apply_scale(extents_array / mesh.extents)
    return mesh


def box(
    extents: tuple[float, float, float],
    center: tuple[float, float, float],
    rgba: tuple[int, int, int, int],
) -> trimesh.Trimesh:
    mesh = trimesh.creation.box(extents=extents)
    mesh.apply_translation(center)
    return colorize(mesh, rgba)


def cylinder_y(
    radius: float,
    depth: float,
    center: tuple[float, float, float],
    rgba: tuple[int, int, int, int],
    sections: int = 128,
) -> trimesh.Trimesh:
    mesh = trimesh.creation.cylinder(radius=radius, height=depth, sections=sections)
    mesh.apply_transform(
        trimesh.transformations.rotation_matrix(np.pi / 2.0, [1.0, 0.0, 0.0])
    )
    mesh.apply_translation(center)
    return colorize(mesh, rgba)


def cylinder_z(
    radius: float,
    height: float,
    center: tuple[float, float, float],
    rgba: tuple[int, int, int, int],
    sections: int = 96,
) -> trimesh.Trimesh:
    mesh = trimesh.creation.cylinder(radius=radius, height=height, sections=sections)
    mesh.apply_translation(center)
    return colorize(mesh, rgba)


def main() -> int:
    args = parse_args()
    metadata_path = args.output.with_suffix(".json")
    if not args.force:
        existing = [path for path in (args.output, metadata_path) if path.exists()]
        if existing:
            raise FileExistsError(
                "拒绝覆盖已有文件，请使用 --force：" + ", ".join(map(str, existing))
            )

    # Canonical coordinates:
    # X = left/right (70.5 mm), Y = front/back depth (32.8 mm),
    # Z = bottom/top (44.2 mm), front points toward -Y.
    overall = np.array([70.5, 32.8, 44.2], dtype=np.float64)
    body_depth = 24.8
    body_center_y = (overall[1] - body_depth) / 2.0
    body = rounded_box(
        (overall[0], body_depth, overall[2]),
        radius=3.3,
        pitch=args.pitch_mm,
    )
    body.apply_translation([0.0, body_center_y, 0.0])
    colorize(body, (31, 34, 36, 255))

    front_y = body_center_y - body_depth / 2.0
    back_y = body_center_y + body_depth / 2.0
    lens_depth = overall[1] - body_depth
    lens_center = (19.2, front_y - lens_depth / 2.0, 5.2)

    parts = [
        body,
        # Lens housing, metallic ring and glass.
        cylinder_y(13.8, lens_depth, lens_center, (19, 21, 22, 255)),
        cylinder_y(
            12.1,
            0.65,
            (lens_center[0], -overall[1] / 2.0 + 0.325, lens_center[2]),
            (84, 76, 50, 255),
        ),
        cylinder_y(
            10.6,
            0.35,
            (lens_center[0], -overall[1] / 2.0 + 0.175, lens_center[2]),
            (12, 29, 38, 255),
        ),
        cylinder_y(
            3.4,
            0.38,
            (lens_center[0], -overall[1] / 2.0 + 0.19, lens_center[2]),
            (32, 70, 78, 255),
        ),
        # Front and rear screens are inset within the official depth bounds.
        box(
            (26.0, 0.35, 26.0),
            (-15.4, front_y + 0.15, 1.5),
            (9, 16, 20, 255),
        ),
        box(
            (22.0, 0.38, 4.8),
            (18.8, front_y + 0.16, -12.2),
            (43, 45, 46, 255),
        ),
        box(
            (55.0, 0.35, 33.0),
            (0.0, back_y - 0.15, 0.0),
            (8, 15, 18, 255),
        ),
        # Top shutter button and its red ring.
        cylinder_z(6.2, 0.4, (14.5, 1.0, overall[2] / 2.0 - 0.2), (42, 44, 44, 255)),
        cylinder_z(4.25, 0.42, (14.5, 1.0, overall[2] / 2.0 - 0.19), (150, 25, 28, 255)),
        cylinder_z(3.35, 0.44, (14.5, 1.0, overall[2] / 2.0 - 0.18), (48, 49, 49, 255)),
        # Side door/button cues and bottom magnetic mount cue.
        box(
            (0.35, 10.0, 7.0),
            (-overall[0] / 2.0 + 0.15, 4.0, -8.0),
            (48, 50, 50, 255),
        ),
        box(
            (0.35, 12.0, 20.0),
            (overall[0] / 2.0 - 0.15, 3.5, -1.0),
            (24, 27, 28, 255),
        ),
        box(
            (17.0, 10.0, 0.35),
            (0.0, 5.0, -overall[2] / 2.0 + 0.15),
            (48, 50, 51, 255),
        ),
    ]

    assembled = trimesh.util.concatenate(parts)
    assembled.vertices -= (assembled.bounds[0] + assembled.bounds[1]) / 2.0
    assembled.fix_normals()

    # Merge overlapping closed parts into one watertight component. The result
    # is deliberately voxel-remeshed because external boolean engines are not a
    # guaranteed project dependency.
    voxel_grid = assembled.voxelized(pitch=args.pitch_mm).fill()
    model = voxel_grid.marching_cubes
    model.apply_transform(voxel_grid.transform)
    model.vertices -= (model.bounds[0] + model.bounds[1]) / 2.0
    model.apply_scale(overall / model.extents)
    model.fix_normals()

    # Restore stable asymmetric appearance cues after the union. These colors
    # are spatial labels derived from the reference views, not photorealistic
    # textures.
    vertices = np.asarray(model.vertices)
    colors = np.tile(
        np.asarray([31, 34, 36, 255], dtype=np.uint8),
        (len(vertices), 1),
    )
    lens_x, lens_z = lens_center[0], lens_center[2]
    lens_radius = np.sqrt(
        (vertices[:, 0] - lens_x) ** 2 + (vertices[:, 2] - lens_z) ** 2
    )
    lens_front = vertices[:, 1] < -15.4
    colors[lens_front & (lens_radius <= 13.0)] = [84, 76, 50, 255]
    colors[lens_front & (lens_radius <= 10.7)] = [12, 29, 38, 255]
    colors[lens_front & (lens_radius <= 3.5)] = [32, 70, 78, 255]

    front_screen = (
        (vertices[:, 1] < -7.8)
        & (vertices[:, 0] > -28.5)
        & (vertices[:, 0] < -2.3)
        & (vertices[:, 2] > -11.6)
        & (vertices[:, 2] < 14.6)
    )
    colors[front_screen] = [8, 15, 19, 255]
    rear_screen = (
        (vertices[:, 1] > 15.6)
        & (np.abs(vertices[:, 0]) < 27.7)
        & (np.abs(vertices[:, 2]) < 16.7)
    )
    colors[rear_screen] = [8, 15, 18, 255]
    top_button_radius = np.sqrt(
        (vertices[:, 0] - 14.5) ** 2 + (vertices[:, 1] - 1.0) ** 2
    )
    colors[(vertices[:, 2] > 21.5) & (top_button_radius < 6.4)] = [
        48,
        49,
        49,
        255,
    ]
    colors[(vertices[:, 2] > 21.5) & (top_button_radius < 4.4)] = [
        150,
        25,
        28,
        255,
    ]
    colors[(vertices[:, 2] > 21.5) & (top_button_radius < 3.4)] = [
        48,
        49,
        49,
        255,
    ]
    model.visual.vertex_colors = colors

    args.output.parent.mkdir(parents=True, exist_ok=True)
    model.export(args.output)
    metadata = {
        "用途": "基于十张全方位产品参考图构造的非对称位姿训练代理模型",
        "限制": (
            "结构尺寸和部件位置为工程近似，不是摄影测量或厂家CAD；"
            "用于替代错误单图几何并推进HCCEPose流程。"
        ),
        "参考图片目录": (
            "data/00_raw/photos_reconstruction/DJI_Action_4_real"
        ),
        "官方尺寸来源": "https://www.dji.com/osmo-action-4/specs",
        "官方尺寸_长宽高_mm": [70.5, 44.2, 32.8],
        "输出坐标尺寸_XYZ_mm": np.asarray(model.extents).round(6).tolist(),
        "坐标约定": {
            "X": "机身左右/长度",
            "Y": "机身前后/深度，正面为-Y",
            "Z": "机身上下/高度",
        },
        "顶点数": int(len(model.vertices)),
        "三角面数": int(len(model.faces)),
        "连通部件数": 1,
        "合并方式": f"{args.pitch_mm} mm体素并集后重新提取封闭表面",
        "近似部件": {
            "机身圆角半径_mm": 3.3,
            "机身主体深度_mm": body_depth,
            "镜头外圈半径_mm": 13.8,
            "镜头中心_XZ_mm": [lens_center[0], lens_center[2]],
            "前屏尺寸_mm": [26.0, 26.0],
            "后屏尺寸_mm": [55.0, 33.0],
        },
    }
    metadata_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(metadata, indent=2, ensure_ascii=False))
    print(f"mesh: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
