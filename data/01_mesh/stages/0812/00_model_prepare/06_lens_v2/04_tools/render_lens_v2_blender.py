#!/usr/bin/env python3
"""Render explicitly labelled model-only views with lens-focused studio cards."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import bpy
from mathutils import Vector


VIEWS = {
    "MODEL_RENDER_front": (0.0, -1.0, 0.035),
    "MODEL_RENDER_front_left": (-0.48, -1.0, 0.15),
    "MODEL_RENDER_front_right": (0.48, -1.0, 0.15),
    "MODEL_RENDER_lens_high": (0.30, -1.0, 0.40),
    "MODEL_RENDER_lens_low": (-0.32, -1.0, -0.27),
    "MODEL_RENDER_right": (1.0, -0.08, 0.10),
}


def arguments():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    parser = argparse.ArgumentParser()
    parser.add_argument("glb", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--resolution", type=int, default=900)
    parser.add_argument("--samples", type=int, default=20)
    return parser.parse_args(argv)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def add_area(name, location, energy, size, center, color):
    data = bpy.data.lights.new(name, "AREA")
    data.energy = energy
    data.shape = "RECTANGLE"
    data.size = size
    data.size_y = size * 0.26
    data.color = color
    obj = bpy.data.objects.new(name, data)
    bpy.context.collection.objects.link(obj)
    obj.location = location
    obj.rotation_euler = (center - Vector(location)).to_track_quat("-Z", "Y").to_euler()


def main():
    options = arguments()
    source = options.glb.resolve()
    options.out.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(source))
    objects = [obj for obj in bpy.data.objects if obj.type == "MESH"]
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
    scene.view_settings.look = "AgX - Medium High Contrast"
    scene.view_settings.exposure = 1.05
    world = bpy.data.worlds.new("LensV2Studio")
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs[0].default_value = (0.065, 0.077, 0.095, 1)
    world.node_tree.nodes["Background"].inputs[1].default_value = 0.60
    scene.world = world

    radius = diagonal * 1.22
    add_area("KeyNeutral", center + Vector((-radius, -radius, radius)), 3600, diagonal * 0.88, center, (1.0, 0.90, 0.80))
    add_area("FrontReflectionCard", center + Vector((radius * 0.08, -radius * 1.08, radius * 0.24)), 2300, diagonal * 0.72, center, (0.62, 0.84, 1.0))
    add_area("LensStripCool", center + Vector((radius * 0.55, -radius * 0.80, radius * 0.42)), 2550, diagonal * 0.56, center, (0.48, 0.72, 1.0))
    add_area("LensStripWarm", center + Vector((-radius * 0.48, -radius * 0.65, -radius * 0.12)), 1450, diagonal * 0.36, center, (1.0, 0.48, 0.22))
    add_area("Rim", center + Vector((radius * 0.15, radius, radius * 0.85)), 2700, diagonal * 0.62, center, (0.70, 0.82, 1.0))

    camera_data = bpy.data.cameras.new("MODEL_RENDER_Camera")
    camera_data.lens = 72
    camera = bpy.data.objects.new("MODEL_RENDER_Camera", camera_data)
    bpy.context.collection.objects.link(camera)
    scene.camera = camera
    rows = []
    for name, raw in VIEWS.items():
        direction = Vector(raw).normalized()
        camera.location = center + direction * diagonal * 1.42
        camera.rotation_euler = (center - camera.location).to_track_quat("-Z", "Y").to_euler()
        output = options.out / f"{name}.png"
        scene.render.filepath = str(output.resolve())
        bpy.ops.render.render(write_still=True)
        rows.append({"file": output.name, "view_direction": list(raw), "source": "Blender render from the GLB; not a source photograph"})
        print(f"rendered {name}", flush=True)
    (options.out / "MODEL_RENDER_manifest.json").write_text(json.dumps({
        "statement": "Every PNG listed below was rendered by Blender from the referenced GLB. No full-frame source photograph is included.",
        "screen_note": "The screen planes use product-image crops as their emissive/base-color texture.",
        "asset": "../../01_model/" + source.name,
        "asset_sha256": sha256(source),
        "blender_version": bpy.app.version_string,
        "renderer": scene.render.engine,
        "resolution": [options.resolution, options.resolution],
        "views": rows,
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
