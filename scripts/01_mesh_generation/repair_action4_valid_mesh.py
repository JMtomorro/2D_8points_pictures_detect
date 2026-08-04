#!/usr/bin/env python3
"""把 Action 4 CAD 白模整理成可复现的 BOP 彩色候选模型。

该脚本刻意保留镜头、屏幕、按钮等松散 CAD 零件，不对全模型做高精度
体素并集。对于 RGB 光栅化渲染，语义零件比强制单连通更有价值；几何审计会
明确记录它仍不是封闭体，后续渲染探针必须另外检查掩码质量。
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial.distance import pdist


TARGET_EXTENTS_MM = np.array([70.5, 32.8, 44.2], dtype=np.float64)
COLORS = {
    # Closer to real Action4: near-black matte body, darker screens, cooler lens glass.
    "body_shell": (18, 19, 21, 255),
    "front_shell": (22, 23, 25, 255),
    "rear_frame": (14, 15, 17, 255),
    "front_screen": (4, 8, 10, 255),
    "rear_screen": (3, 6, 8, 255),
    "lens_outer": (40, 42, 44, 255),
    "lens_housing": (16, 17, 19, 255),
    "lens_glass": (20, 48, 58, 255),
    "lens_core": (45, 95, 110, 255),
    "shutter_ring": (168, 32, 36, 255),
    "top_detail": (42, 44, 46, 255),
    "side_detail": (34, 36, 38, 255),
    "bottom_detail": (28, 30, 32, 255),
    "front_detail": (12, 13, 15, 255),
}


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
        default=Path(
            "data/01_mesh/stages/candidates/action4_valid_repaired"
        ),
    )
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def model_diameter(mesh: trimesh.Trimesh) -> float:
    hull_vertices = np.asarray(mesh.convex_hull.vertices)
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


def clean_component(component: trimesh.Trimesh) -> trimesh.Trimesh:
    cleaned = component.copy()
    cleaned.update_faces(cleaned.nondegenerate_faces())
    cleaned.update_faces(cleaned.unique_faces())
    cleaned.remove_unreferenced_vertices()
    cleaned.merge_vertices()
    cleaned.update_faces(cleaned.nondegenerate_faces())
    cleaned.remove_unreferenced_vertices()
    cleaned.fix_normals(multibody=True)
    return cleaned


def classify(center: np.ndarray, extents: np.ndarray) -> str:
    """按规范坐标识别 CAD 零件，正面固定为 -Y。"""
    cx, cy, cz = center
    ex, ey, ez = extents

    # 镜头中心由原 CAD 的多层同心组件稳定估计而来。
    lens_distance = float(np.hypot(cx - 19.25, cz - 6.25))
    if lens_distance < 4.0 and cy < 5.0 and max(ex, ez) < 7.0:
        return "lens_core"
    if lens_distance < 5.0 and cy < 5.0 and max(ex, ez) < 13.0:
        return "lens_glass"
    if lens_distance < 6.0 and cy < 5.0 and max(ex, ez) < 22.0:
        return "lens_housing"
    if lens_distance < 7.0 and cy < 5.0 and max(ex, ez) <= 34.0:
        return "lens_outer"

    # 前后屏幕是两个大面积、近似平面的独立组件。
    if (
        cy < -8.0
        and cx < -5.0
        and 25.0 < ex < 40.0
        and 25.0 < ez < 40.0
    ):
        return "front_screen"
    if cy > 14.0 and 45.0 < ex < 67.0 and 25.0 < ez < 41.0:
        return "rear_screen"

    # 顶部左侧的大圆环是快门键，另一侧薄片保留为顶部结构提示。
    if cz > 19.0 and cx < -8.0 and ex > 10.0 and ey > 8.0:
        return "shutter_ring"
    if cz > 19.0:
        return "top_detail"
    if abs(cx) > 30.0:
        return "side_detail"
    if cz < -19.0:
        return "bottom_detail"
    if cy > 12.0:
        return "rear_frame"
    if cy < -8.0 and ex > 50.0:
        return "front_shell"
    if cy < -8.0:
        return "front_detail"
    return "body_shell"


def ensure_output_paths(output_dir: Path, force: bool) -> dict[str, Path]:
    paths = {
        "model": output_dir / "models" / "obj_000001.ply",
        "models_info": output_dir / "models" / "models_info.json",
        "corners": output_dir / "models" / "bbox_corners_mm.json",
        "preprocess": output_dir / "README_preprocess.json",
        "audit": output_dir / "audit.json",
        "readme": output_dir / "README.md",
    }
    existing = [path for path in paths.values() if path.exists()]
    if existing and not force:
        raise FileExistsError(
            "拒绝覆盖已有输出，请使用 --force：" + ", ".join(map(str, existing))
        )
    for path in paths.values():
        path.parent.mkdir(parents=True, exist_ok=True)
    return paths


def main() -> int:
    args = parse_args()
    paths = ensure_output_paths(args.output_dir, args.force)

    source = trimesh.load(args.input, force="mesh", process=False)
    if not isinstance(source, trimesh.Trimesh):
        raise TypeError(f"{args.input} 未加载为单个网格")
    source_bounds = np.asarray(source.bounds, dtype=np.float64)
    source_extents = np.asarray(source.extents, dtype=np.float64)
    source_center = source_bounds.mean(axis=0)
    scales = TARGET_EXTENTS_MM / source_extents

    source_components = sorted(
        source.split(only_watertight=False),
        key=lambda mesh: len(mesh.faces),
        reverse=True,
    )
    repaired_components = []
    component_records = []
    for index, component in enumerate(source_components):
        before_vertices = int(len(component.vertices))
        before_faces = int(len(component.faces))
        repaired = clean_component(component)
        vertices = (np.asarray(repaired.vertices) - source_center) * scales
        repaired.vertices = vertices
        center = np.asarray(repaired.bounds).mean(axis=0)
        extents = np.asarray(repaired.extents)
        role = classify(center, extents)
        color = np.asarray(COLORS[role], dtype=np.uint8)
        vertex_colors = np.tile(color, (len(repaired.vertices), 1))
        if role == "shutter_ring":
            # CAD将整个顶部快门保存成一个零件。真实外观应是深灰按钮配窄红环，
            # 不能把整块按钮染红，否则网络会学习不真实的颜色捷径。
            local_xy = vertices[:, :2] - center[:2]
            radius = np.linalg.norm(local_xy, axis=1)
            vertex_colors[:] = np.asarray(COLORS["top_detail"], dtype=np.uint8)
            red_annulus = (radius > 5.2) & (radius < 7.4)
            vertex_colors[red_annulus] = color
        repaired.visual.vertex_colors = vertex_colors
        repaired_components.append(repaired)
        component_records.append(
            {
                "component_id_by_face_count": index,
                "role": role,
                "color_rgba": color.tolist(),
                "vertices_before_after": [before_vertices, int(len(repaired.vertices))],
                "faces_before_after": [before_faces, int(len(repaired.faces))],
                "center_xyz_mm": center.round(4).tolist(),
                "extents_xyz_mm": extents.round(4).tolist(),
                "watertight": bool(repaired.is_watertight),
                "winding_consistent": bool(repaired.is_winding_consistent),
            }
        )

    model = trimesh.util.concatenate(repaired_components)
    # 再以总包围框消除浮点偏差，严格保持项目现有的毫米尺度与坐标中心。
    model.vertices -= np.asarray(model.bounds).mean(axis=0)
    model.vertices *= TARGET_EXTENTS_MM / np.asarray(model.extents)
    model.fix_normals(multibody=True)
    model.export(paths["model"])

    bounds = np.asarray(model.bounds, dtype=np.float64)
    extents = np.asarray(model.extents, dtype=np.float64)
    output_components = model.split(only_watertight=False)
    roles = Counter(record["role"] for record in component_records)
    unique_colors = np.unique(np.asarray(model.visual.vertex_colors), axis=0)
    finite = bool(
        np.isfinite(model.vertices).all()
        and np.isfinite(model.face_normals).all()
    )
    exact_dimensions = bool(np.allclose(extents, TARGET_EXTENTS_MM, atol=1e-4))
    centered = bool(np.allclose(bounds.mean(axis=0), 0.0, atol=1e-4))
    no_face_loss = len(model.faces) >= int(len(source.faces) * 0.99)
    render_candidate_gate = bool(
        exact_dimensions
        and centered
        and finite
        and model.is_winding_consistent
        and len(unique_colors) >= 6
        and no_face_loss
    )

    info = {
        "1": {
            "diameter": model_diameter(model),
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
        "obj_id": 1,
        "unit": "mm",
        "coordinate_convention": {
            "x": "机身左右/长度",
            "y": "机身前后/深度，正面（镜头侧）为 -Y",
            "z": "机身上下/高度",
        },
        "corner_order": (
            "0-3为下层矩形、4-7为上层矩形；每层依次为"
            "(-X,-Y)、(-X,+Y)、(+X,+Y)、(+X,-Y)"
        ),
        "corners": bbox_corners(bounds),
    }
    provenance = {
        "source_mesh": str(args.input.resolve()),
        "source_sha256": sha256(args.input),
        "source_format_finding": "GLB内单一STL来源白模；无材质、UV或纹理",
        "source_bounds": source_bounds.tolist(),
        "source_extents": source_extents.tolist(),
        "source_components": len(source_components),
        "coordinate_transform": {
            "translation_before_scale": (-source_center).tolist(),
            "per_axis_scale_to_mm": scales.tolist(),
            "target_extents_xyz_mm": TARGET_EXTENTS_MM.tolist(),
            "front_direction": "-Y",
            "alignment": "保留原CAD轴向，不使用PCA",
        },
        "repair_strategy": [
            "逐连通部件删除退化面和重复面",
            "合并部件内部重复顶点并删除未引用顶点",
            "修复各部件法线绕序",
            "保留34个有组织的CAD松散零件，不做破坏细节的全体素并集",
            "根据规范坐标和零件空间位置分配结构化顶点颜色",
        ],
        "limitations": [
            "输出仍是多部件、非封闭的RGB渲染候选，不是物理仿真实体",
            "正式训练前必须通过HCCEPose RGB/深度/掩码小规模渲染审计",
            "模型来源和许可需由数据提供者补充确认",
        ],
    }
    audit = {
        "source": {
            "path": str(args.input),
            "sha256": sha256(args.input),
            "vertices": int(len(source.vertices)),
            "faces": int(len(source.faces)),
            "components": len(source_components),
            "watertight": bool(source.is_watertight),
        },
        "output": {
            "path": str(paths["model"]),
            "vertices": int(len(model.vertices)),
            "faces": int(len(model.faces)),
            "bounds": bounds.round(6).tolist(),
            "extents_xyz_mm": extents.round(6).tolist(),
            "components": len(output_components),
            "watertight": bool(model.is_watertight),
            "winding_consistent": bool(model.is_winding_consistent),
            "finite_vertices_and_normals": finite,
            "unique_vertex_colors": int(len(unique_colors)),
            "role_counts": dict(sorted(roles.items())),
        },
        "gates": {
            "exact_dimensions": exact_dimensions,
            "centered_at_origin": centered,
            "finite_geometry": finite,
            "winding_consistent": bool(model.is_winding_consistent),
            "at_least_6_semantic_colors": len(unique_colors) >= 6,
            "no_material_face_loss": no_face_loss,
            "passes_rgb_render_candidate_gate": render_candidate_gate,
            "passes_final_replacement_gate": False,
        },
        "why_final_gate_is_false": (
            "尚未完成HCCEPose小规模RGB、深度、掩码和真实视频A/B训练复核"
        ),
        "components": component_records,
    }
    readme = f"""# Action 4 高细节白模修复候选

本目录由 `scripts/01_mesh_generation/repair_action4_valid_mesh.py` 生成。
它是隔离候选，不覆盖 `data/01_mesh/current`。

## 当前状态

- 输入：`{args.input}`
- 输出：`models/obj_000001.ply`
- 尺寸：`70.5 × 32.8 × 44.2 mm`
- 坐标：X左右、Y前后（镜头侧为-Y）、Z上下
- 保留34个有组织的CAD松散零件；未进行破坏细节的全体素融合
- 已完成退化/重复面清理、法线修复、中心化和结构化顶点着色
- 已通过RGB渲染候选几何守门：`{render_candidate_gate}`
- 尚未通过正式替换守门：需要完成HCCEPose掩码探针和真实视频A/B训练

## 文件

- `models/obj_000001.ply`：用于下一步渲染探针的彩色高细节模型
- `models/models_info.json`：BOP模型尺寸信息
- `models/bbox_corners_mm.json`：项目统一的八角点定义
- `README_preprocess.json`：来源和处理方法
- `audit.json`：逐部件审计和阶段守门结果
- `preview_axes.png`：六方向中的四个主方向及八角框预览（运行后生成）

## 重要边界

该模型当前只能称为“RGB渲染候选”。多部件和非封闭本身不妨碍光栅化，
但可能影响深度与掩码，因此不能仅凭外观预览提升为 `current`。
"""

    paths["models_info"].write_text(
        json.dumps(info, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    paths["corners"].write_text(
        json.dumps(corners, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    paths["preprocess"].write_text(
        json.dumps(provenance, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    paths["audit"].write_text(
        json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    paths["readme"].write_text(readme, encoding="utf-8")

    print(json.dumps(audit["output"], indent=2, ensure_ascii=False))
    print(json.dumps(audit["gates"], indent=2, ensure_ascii=False))
    return 0 if render_candidate_gate else 2


if __name__ == "__main__":
    raise SystemExit(main())
