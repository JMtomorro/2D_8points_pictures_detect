#!/usr/bin/env python3
"""Render ten deterministic high-quality studio views of the 0812 GLB."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import bpy
from mathutils import Vector


VIEWS = {
    "front": (0.0, -1.0, 0.03),
    "front_left": (-0.58, -1.0, 0.18),
    "left": (-1.0, 0.0, 0.08),
    "back_left": (-0.58, 1.0, 0.18),
    "back": (0.0, 1.0, 0.03),
    "back_right": (0.58, 1.0, 0.18),
    "right": (1.0, 0.0, 0.08),
    "front_right": (0.58, -1.0, 0.18),
    "top": (0.12, -0.22, 1.0),
    "bottom": (0.12, -0.22, -1.0),
}


def args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    parser = argparse.ArgumentParser()
    parser.add_argument("glb", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--resolution", type=int, default=768)
    parser.add_argument("--samples", type=int, default=48)
    return parser.parse_args(argv)


def area_light(name, location, energy, size, center):
    data = bpy.data.lights.new(name, "AREA")
    data.energy = energy
    data.shape = "DISK"
    data.size = size
    obj = bpy.data.objects.new(name, data)
    bpy.context.collection.objects.link(obj)
    obj.location = location
    obj.rotation_euler = (center - Vector(location)).to_track_quat("-Z", "Y").to_euler()


def main() -> int:
    options = args()
    options.out.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(options.glb.resolve()))
    objects = [obj for obj in bpy.data.objects if obj.type == "MESH"]
    if not objects:
        raise RuntimeError("GLB contains no meshes")
    points = [obj.matrix_world @ Vector(corner) for obj in objects for corner in obj.bound_box]
    lo = Vector(tuple(min(point[index] for point in points) for index in range(3)))
    hi = Vector(tuple(max(point[index] for point in points) for index in range(3)))
    center = (lo + hi) * 0.5
    diagonal = (hi - lo).length

    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE_NEXT"
    scene.eevee.taa_render_samples = options.samples
    scene.render.resolution_x = options.resolution
    scene.render.resolution_y = options.resolution
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.film_transparent = False
    scene.view_settings.look = "AgX - Medium High Contrast"
    scene.view_settings.exposure = 1.15
    scene.render.image_settings.color_depth = "8"

    world = bpy.data.worlds.new("A4_0812_StudioWorld")
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs[0].default_value = (0.105, 0.125, 0.155, 1)
    world.node_tree.nodes["Background"].inputs[1].default_value = 0.78
    scene.world = world
    radius = diagonal * 1.35
    area_light("Softbox_Key", center + Vector((-radius, -radius, radius * 1.15)), 4100, diagonal * 1.05, center)
    area_light("Softbox_Fill", center + Vector((radius, -radius * 0.35, radius * 0.38)), 2050, diagonal * 0.9, center)
    area_light("Softbox_Rim", center + Vector((radius * 0.2, radius, radius)), 3350, diagonal * 0.7, center)
    area_light("Lens_Strip", center + Vector((-radius * 0.2, -radius * 0.7, radius * 0.15)), 850, diagonal * 0.28, center)

    camera_data = bpy.data.cameras.new("A4_0812_Camera")
    camera_data.lens = 62
    camera = bpy.data.objects.new("A4_0812_Camera", camera_data)
    bpy.context.collection.objects.link(camera)
    scene.camera = camera

    rows = []
    for name, raw in VIEWS.items():
        direction = Vector(raw).normalized()
        camera.location = center + direction * diagonal * 1.55
        camera.rotation_euler = (center - camera.location).to_track_quat("-Z", "Y").to_euler()
        scene.render.filepath = str((options.out / f"{name}.png").resolve())
        bpy.ops.render.render(write_still=True)
        rows.append({"name": name, "direction": list(raw)})
        print(f"rendered {name}", flush=True)
    (options.out / "render_manifest.json").write_text(json.dumps({
        "asset": str(options.glb.resolve()),
        "renderer": scene.render.engine,
        "resolution": [options.resolution, options.resolution],
        "requested_samples": options.samples,
        "bounds_min": list(lo),
        "bounds_max": list(hi),
        "views": rows,
    }, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
