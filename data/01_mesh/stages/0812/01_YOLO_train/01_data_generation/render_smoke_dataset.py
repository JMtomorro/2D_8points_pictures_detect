#!/usr/bin/env python3
"""Render deterministic dual-wrist Action4 smoke scenes and exact YOLO boxes.

Run with Blender 4.2.8:
  blender -b <master.blend> --python render_smoke_dataset.py -- --output <dir>
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path

import bpy
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Vector


def arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--count", type=int, default=60)
    parser.add_argument("--train-count", type=int, default=48)
    parser.add_argument("--seed", type=int, default=812)
    parser.add_argument("--pose-mode", choices=("normal", "wide"), default="normal")
    parser.add_argument("--negative-probability", type=float, default=0.0)
    parser.add_argument("--start-index", type=int, default=0)
    return parser.parse_args(sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else [])


def look_at(camera, target):
    camera.rotation_euler = (Vector(target) - camera.location).to_track_quat("-Z", "Y").to_euler()


def descendants(root):
    return [obj for obj in bpy.context.scene.objects if obj.parent == root]


def projected_target_box(objects, camera, scene):
    xs, ys = [], []
    for obj in objects:
        if obj.type != "MESH" or obj.hide_render:
            continue
        for corner in obj.bound_box:
            ndc = world_to_camera_view(scene, camera, obj.matrix_world @ Vector(corner))
            if ndc.z > 0:
                xs.append(ndc.x)
                ys.append(1.0 - ndc.y)
    if not xs:
        return None
    x1, y1 = max(0.0, min(xs)), max(0.0, min(ys))
    x2, y2 = min(1.0, max(xs)), min(1.0, max(ys))
    if x2 <= x1 or y2 <= y1:
        return None
    return [x1, y1, x2, y2]


def yolo_line(box):
    x1, y1, x2, y2 = box
    return f"0 {(x1+x2)/2:.8f} {(y1+y2)/2:.8f} {x2-x1:.8f} {y2-y1:.8f}"


def main():
    args = arguments()
    rng = random.Random(args.seed)
    root = Path(args.output)
    rgb = root / "source_renders/images"
    labels = root / "source_renders/labels"
    rgb.mkdir(parents=True, exist_ok=True)
    labels.mkdir(parents=True, exist_ok=True)

    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE_NEXT"
    scene.eevee.taa_render_samples = 8
    scene.eevee.taa_samples = 4
    scene.eevee.volumetric_samples = 8
    scene.render.resolution_x = 640
    scene.render.resolution_y = 488
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.film_transparent = False
    scene.render.image_settings.color_depth = "8"
    scene.render.resolution_percentage = 100
    scene.render.image_settings.compression = 30
    scene.render.use_file_extension = True
    scene.render.engine = "BLENDER_EEVEE_NEXT"
    scene.view_settings.look = "AgX - Medium High Contrast"

    for name in ("wrist_left", "wrist_right"):
        bpy.data.collections[name].hide_render = True
    bpy.data.collections["background_context_set_v2"].hide_render = False
    bpy.data.collections["demo_video_like_scene"].hide_render = False

    camera = bpy.data.objects["PreviewCamera"]
    camera.data.sensor_width = 36.0
    scene.camera = camera
    left = bpy.data.objects["demo_left_root"]
    right = bpy.data.objects["demo_right_root"]
    roots = (left, right)
    base = {
        left.name: {"location": Vector(left.location), "rotation": tuple(left.rotation_euler), "scale": tuple(left.scale)},
        right.name: {"location": Vector(right.location), "rotation": tuple(right.rotation_euler), "scale": tuple(right.scale)},
    }
    child_map = {root_obj.name: descendants(root_obj) for root_obj in roots}
    target_map = {
        root_obj.name: [o for o in child_map[root_obj.name] if o.get("semantic_role") == "target_action4"]
        for root_obj in roots
    }
    background = bpy.data.collections["background_context_set_v2"]
    denim = [o for o in background.objects if str(o.get("semantic_role", "")).startswith("background_denim")]
    grid = [o for o in background.objects if str(o.get("semantic_role", "")).startswith("background_grid")]
    lights = [o for o in scene.objects if o.type == "LIGHT"]

    records = []
    for index in range(args.count):
        # Real smoke video always shows both wrists; retain a small single-target minority.
        negative = rng.random() < args.negative_probability
        single = (not negative) and rng.random() < (0.24 if args.pose_mode == "wide" else 0.12)
        hidden_side = rng.choice((0, 1)) if single else None
        separation = rng.uniform(0.285, 0.385)
        for side, root_obj in enumerate(roots):
            sign = -1.0 if side == 0 else 1.0
            root_obj.location = (
                sign * separation / 2 + rng.uniform(-0.018, 0.018),
                -0.36 + rng.uniform(-0.040, 0.035),
                0.14 + rng.uniform(-0.018, 0.025),
            )
            if args.pose_mode == "wide":
                root_obj.rotation_euler = (
                    base[root_obj.name]["rotation"][0] + math.radians(rng.uniform(-18.0, 20.0)),
                    math.radians(rng.uniform(-32.0, 32.0)),
                    sign * math.radians(rng.uniform(-8.0, 38.0)),
                )
            else:
                root_obj.rotation_euler = (
                    base[root_obj.name]["rotation"][0] + math.radians(rng.uniform(-4.0, 5.0)),
                    math.radians(rng.uniform(-7.0, 7.0)),
                    sign * math.radians(rng.uniform(1.0, 11.0)),
                )
            root_obj.scale = base[root_obj.name]["scale"]
            for obj in child_map[root_obj.name]:
                obj.hide_render = negative or side == hidden_side
                role = str(obj.get("semantic_role", ""))
                if not obj.hide_render and role == "occluder_sleeve":
                    obj.hide_render = rng.random() > 0.60
                if not obj.hide_render and role == "occluder_hand":
                    obj.hide_render = rng.random() > 0.93

        show_denim = rng.random() < 0.78
        show_grid = rng.random() < 0.92
        for obj in denim:
            obj.hide_render = not show_denim
        for obj in grid:
            obj.hide_render = not show_grid

        camera.location = (
            rng.uniform(-0.075, 0.075),
            rng.uniform(-0.89, -0.73),
            rng.uniform(0.62, 0.76),
        )
        look_at(camera, (rng.uniform(-0.035, 0.035), rng.uniform(-0.02, 0.10), rng.uniform(0.045, 0.115)))
        camera.data.lens = rng.uniform(25.0, 31.0)
        scene.view_settings.exposure = rng.uniform(-1.30, -0.45)
        for light in lights:
            if "base_energy" not in light:
                light["base_energy"] = light.data.energy
            light.data.energy = float(light["base_energy"]) * rng.uniform(0.72, 1.22)
            light.data.color = (
                rng.uniform(0.88, 1.0), rng.uniform(0.89, 1.0), rng.uniform(0.88, 1.0)
            )

        bpy.context.view_layer.update()
        boxes = []
        for side, root_obj in enumerate(roots):
            if negative or side == hidden_side:
                continue
            box = projected_target_box(target_map[root_obj.name], camera, scene)
            print(f"SMOKE_PROJECT scene={index} side={side} box={box}")
            if box is not None and (box[2] - box[0]) >= 0.020 and (box[3] - box[1]) >= 0.020:
                boxes.append(box)
        expected = 0 if negative else (1 if single else 2)
        if len(boxes) != expected:
            raise RuntimeError(f"scene {index}: projected {len(boxes)} boxes")

        stem = f"scene_{args.start_index + index:04d}"
        scene.render.filepath = str(rgb / f"{stem}.png")
        bpy.ops.render.render(write_still=True)
        (labels / f"{stem}.txt").write_text("\n".join(yolo_line(b) for b in boxes) + "\n", encoding="utf-8")
        records.append({
            "scene": stem,
            "split": "train" if index < args.train_count else "val",
            "boxes_xyxy_norm": boxes,
            "target_count": len(boxes),
            "negative": negative,
            "pose_mode": args.pose_mode,
            "camera_location": list(camera.location),
            "camera_lens_mm": camera.data.lens,
            "exposure_ev": scene.view_settings.exposure,
            "denim": show_denim,
            "grid": show_grid,
        })
        print(f"SMOKE_RENDER {index + 1}/{args.count} {stem} boxes={len(boxes)}")

    (root / "source_renders/manifest.json").write_text(
        json.dumps({"seed": args.seed, "resolution": [640, 488], "records": records}, indent=2) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
