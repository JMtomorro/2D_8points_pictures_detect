#!/usr/bin/env python3
"""Reload every delivered GLB and report scene-level bounds and mesh health."""
from __future__ import annotations

import json
import hashlib
import math
import sys
from pathlib import Path

import bpy
from mathutils import Vector


ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "01_models"
OUT = ROOT / "03_metadata" / "geometry_reload_qa.json"
ACTION4 = Path(
    "/home/sjm/桌面/3D_rebuild/3D-VISION_project/data/01_mesh/stages/0812/"
    "06_lens_v2/01_model/action4_photoreal_0812_lens_v2_screen_on.glb"
)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def finite(values):
    return all(math.isfinite(float(v)) for v in values)


def inspect(path):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(path))
    bpy.context.view_layer.update()
    meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    curves = [o for o in bpy.context.scene.objects if o.type == "CURVE"]
    points = []
    vertices = triangles = 0
    for obj in meshes:
        vertices += len(obj.data.vertices)
        triangles += sum(max(0, len(p.vertices) - 2) for p in obj.data.polygons)
        for corner in obj.bound_box:
            points.append(obj.matrix_world @ Vector(corner))
    if not points:
        raise RuntimeError(f"no mesh bounds: {path}")
    lo = [min(p[i] for p in points) for i in range(3)]
    hi = [max(p[i] for p in points) for i in range(3)]
    ext = [hi[i] - lo[i] for i in range(3)]
    return {
        "path": str(path.relative_to(ROOT)),
        "reload_ok": True,
        "mesh_objects": len(meshes),
        "curve_objects": len(curves),
        "materials": len(bpy.data.materials),
        "vertices": vertices,
        "triangles": triangles,
        "bounds_min_m": lo,
        "bounds_max_m": hi,
        "extents_m": ext,
        "finite_bounds": finite(lo + hi + ext),
        "nonzero_extent": all(v > 1e-6 for v in ext),
    }


def main():
    reports = [inspect(path) for path in sorted(MODEL_DIR.glob("*.glb"))]
    result = {
        "blender": bpy.app.version_string,
        "all_reload_ok": all(r["reload_ok"] for r in reports),
        "all_finite_nonzero": all(r["finite_bounds"] and r["nonzero_extent"] for r in reports),
        "assets": reports,
    }
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    files = sorted(
        p for p in ROOT.rglob("*")
        if p.is_file() and p.name != "build_manifest.json" and "__pycache__" not in p.parts
    )
    manifest = {
        "blender": bpy.app.version_string,
        "source_video_usage": "visual structure/distribution reference only; no pixels copied",
        "action4_sha256": sha256(ACTION4),
        "files": [
            {"path": str(p.relative_to(ROOT)), "bytes": p.stat().st_size, "sha256": sha256(p)}
            for p in files
        ],
    }
    (ROOT / "03_metadata" / "build_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
