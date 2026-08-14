#!/usr/bin/env python3
"""Render fixed V2 validation views as high-quality 2x masters."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import bpy
from mathutils import Vector


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "00_hq_master"
OUT.mkdir(parents=True, exist_ok=True)

VIEWS = [
    {
        "name": "hq_01_ego_close",
        "camera": [0.0, -0.82, 0.70],
        "target": [0.0, -0.04, 0.08],
        "lens_mm": 28.0,
        "visible": "demo",
    },
    {
        "name": "hq_02_denim_grid_close",
        "camera": [0.0, -0.38, 0.77],
        "target": [0.07, 0.24, 0.005],
        "lens_mm": 46.0,
        "visible": "background",
    },
    {
        "name": "hq_03_grid_wrinkle_oblique",
        "camera": [0.50, -0.48, 0.24],
        "target": [0.10, 0.02, -0.018],
        "lens_mm": 52.0,
        "visible": "background",
    },
]


def look_at(camera, point):
    camera.rotation_euler = (Vector(point) - camera.location).to_track_quat("-Z", "Y").to_euler()


def set_visible(mode):
    collections = bpy.data.collections
    left = collections.get("wrist_left")
    right = collections.get("wrist_right")
    background = collections.get("background_context_set_v2")
    demo = collections.get("demo_video_like_scene")
    if not all((left, right, background, demo)):
        raise RuntimeError("expected V2 collections are missing")
    left.hide_render = True
    right.hide_render = True
    background.hide_render = False
    demo.hide_render = mode != "demo"


def main():
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 256
    scene.cycles.use_denoising = True
    scene.cycles.preview_samples = 32
    scene.render.resolution_x = 2560
    scene.render.resolution_y = 1952
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.color_depth = "16"
    scene.render.film_transparent = False
    scene.view_settings.look = "AgX - Medium High Contrast"
    scene.view_settings.exposure = -0.85

    camera = bpy.data.objects.get("PreviewCamera")
    if camera is None:
        raise RuntimeError("PreviewCamera missing")
    scene.camera = camera
    camera.data.sensor_width = 36.0

    records = []
    for view in VIEWS:
        set_visible(view["visible"])
        camera.location = view["camera"]
        camera.data.lens = view["lens_mm"]
        look_at(camera, view["target"])
        path = OUT / f'{view["name"]}.png'
        scene.render.filepath = str(path)
        bpy.ops.render.render(write_still=True)
        records.append({**view, "path": str(path.relative_to(ROOT)), "resolution": [2560, 1952], "samples": 256})

    manifest = {
        "blender": bpy.app.version_string,
        "source_blend": bpy.data.filepath,
        "renderer": "Cycles CPU",
        "color_management": {"view": scene.view_settings.view_transform, "look": scene.view_settings.look, "exposure": scene.view_settings.exposure},
        "masters": records,
    }
    (ROOT / "04_metadata/hq_render_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"status": "ok", "renders": len(records)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
