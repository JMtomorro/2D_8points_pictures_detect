#!/usr/bin/env python3
"""Render a traceable 24-view turntable from the final lens_v2 GLB."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import bpy
from mathutils import Vector


def arguments():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    parser = argparse.ArgumentParser()
    parser.add_argument("glb", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--resolution", type=int, default=720)
    parser.add_argument("--samples", type=int, default=10)
    return parser.parse_args(argv)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def add_area(name, location, energy, size, center, color=(1.0, 1.0, 1.0), shape="DISK"):
    data = bpy.data.lights.new(name, "AREA")
    data.energy = energy
    data.shape = shape
    data.size = size
    obj = bpy.data.objects.new(name, data)
    bpy.context.collection.objects.link(obj)
    obj.location = location
    obj.rotation_euler = (center - Vector(location)).to_track_quat("-Z", "Y").to_euler()


def view_label(azimuth):
    cardinal = {0: "FRONT", 90: "RIGHT", 180: "BACK", 270: "LEFT"}
    return cardinal.get(azimuth, "TURN")


def main():
    options = arguments()
    source = options.glb.resolve()
    output = options.out.resolve()
    output.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(source))
    objects = [obj for obj in bpy.data.objects if obj.type == "MESH"]
    if len(objects) != 34:
        raise RuntimeError(f"expected 34 meshes, got {len(objects)}")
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
    scene.view_settings.exposure = 1.05
    world = bpy.data.worlds.new("Turntable24Studio")
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs[0].default_value = (0.078, 0.092, 0.115, 1)
    world.node_tree.nodes["Background"].inputs[1].default_value = 0.68
    scene.world = world

    radius = diagonal * 1.32
    add_area("FrontKey", center + Vector((-0.72 * radius, -radius, 0.92 * radius)), 3600, diagonal * 0.92, center, (1.0, 0.90, 0.80))
    add_area("FrontLensCard", center + Vector((0.18 * radius, -1.05 * radius, 0.28 * radius)), 2100, diagonal * 0.66, center, (0.55, 0.78, 1.0), "RECTANGLE")
    add_area("BackKey", center + Vector((0.58 * radius, radius, 0.82 * radius)), 3150, diagonal * 0.82, center, (0.82, 0.90, 1.0))
    add_area("LeftFill", center + Vector((-radius, 0.15 * radius, 0.30 * radius)), 1900, diagonal * 0.68, center, (0.88, 0.94, 1.0))
    add_area("RightFill", center + Vector((radius, -0.18 * radius, 0.36 * radius)), 2050, diagonal * 0.70, center, (1.0, 0.82, 0.70))
    add_area("TopSoft", center + Vector((0.0, 0.0, 1.25 * radius)), 1650, diagonal * 0.78, center, (1.0, 1.0, 1.0))

    camera_data = bpy.data.cameras.new("MODEL_RENDER_TurntableCamera")
    camera_data.lens = 66
    camera = bpy.data.objects.new("MODEL_RENDER_TurntableCamera", camera_data)
    bpy.context.collection.objects.link(camera)
    scene.camera = camera
    rows = []
    elevation = 0.13
    for index in range(24):
        azimuth = index * 15
        radians = math.radians(azimuth)
        direction = Vector((math.sin(radians), -math.cos(radians), elevation)).normalized()
        camera.location = center + direction * diagonal * 1.52
        camera.rotation_euler = (center - camera.location).to_track_quat("-Z", "Y").to_euler()
        filename = f"MODEL_RENDER_AZ{azimuth:03d}_{view_label(azimuth)}.png"
        scene.render.filepath = str(output / filename)
        bpy.ops.render.render(write_still=True)
        rows.append({
            "index": index,
            "file": filename,
            "azimuth_deg": azimuth,
            "elevation_ratio": elevation,
            "view_direction": [round(value, 8) for value in direction],
            "source": "Blender render from final lens_v2 GLB; not a source photograph",
        })
        print(f"rendered {filename}", flush=True)
    manifest = {
        "statement": "All 24 PNG files were rendered by Blender from the referenced GLB at 15-degree azimuth intervals.",
        "screen_note": "The screen plane uses a product-image crop as a texture; full-frame geometry, perspective, lighting and occlusion are rendered.",
        "asset": "../../../01_model/" + source.name,
        "asset_sha256": sha256(source),
        "blender_version": bpy.app.version_string,
        "renderer": scene.render.engine,
        "resolution": [options.resolution, options.resolution],
        "samples": options.samples,
        "view_convention": "AZ000=front(-Y), AZ090=right(+X), AZ180=back(+Y), AZ270=left(-X)",
        "views": rows,
    }
    (output / "MODEL_RENDER_turntable_24_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
