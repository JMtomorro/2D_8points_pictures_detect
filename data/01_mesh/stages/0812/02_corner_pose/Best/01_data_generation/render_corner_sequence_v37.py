#!/usr/bin/env python3
"""Render SYNTH_ONLY continuous Action4 clips in the installed wrist context.

Run Blender with the frozen V26 prepared scene as the input .blend.  A clip
keeps installation, lighting and background identity fixed while wrists,
observer camera and synthetic finger occluders move smoothly through time.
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


TARGET_ROLE = "target_action4"
STAGE_ROOT = Path(__file__).resolve().parents[2]
CORNER_SCHEMA = STAGE_ROOT / "00_model_prepare/01_model/bbox_corners_mm.json"


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--clips", type=int, default=12)
    parser.add_argument("--clip-length", type=int, default=5)
    parser.add_argument("--train-clips", type=int, default=10)
    parser.add_argument("--seed", type=int, default=20260837)
    parser.add_argument(
        "--profile", choices=(
            "v37_legacy", "v46_v44_directional", "v51_scaled_temporal",
        ),
        default="v37_legacy",
    )
    values = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    return parser.parse_args(values)


def descendants(root) -> list:
    result, stack = [], list(root.children)
    while stack:
        obj = stack.pop()
        result.append(obj)
        stack.extend(obj.children)
    return result


def look_at(camera, target: Vector) -> None:
    camera.rotation_euler = (target - camera.location).to_track_quat("-Z", "Y").to_euler()


def smoothstep(value: float) -> float:
    value = min(max(float(value), 0.0), 1.0)
    return value * value * (3.0 - 2.0 * value)


def canonical_projection(anchor, corners_mm, camera, scene):
    width, height = scene.render.resolution_x, scene.render.resolution_y
    pixels, worlds = [], []
    for corner in corners_mm:
        world = anchor.matrix_world @ Vector(corner)
        ndc = world_to_camera_view(scene, camera, world)
        pixels.append([float(ndc.x * width), float((1.0 - ndc.y) * height)])
        worlds.append(world)
    return pixels, worlds


def corner_visibility(scene, camera, worlds, pixels,
                      target_names: set[str] | None = None) -> list[bool]:
    depsgraph = bpy.context.evaluated_depsgraph_get()
    origin = camera.matrix_world.translation
    width, height = scene.render.resolution_x, scene.render.resolution_y
    result = []
    for world, pixel in zip(worlds, pixels):
        inside = 0 <= pixel[0] < width and 0 <= pixel[1] < height
        if not inside:
            result.append(False)
            continue
        ray = world - origin
        distance = ray.length
        hit, location, _normal, _face, hit_obj, _matrix = scene.ray_cast(
            depsgraph, origin, ray.normalized(), distance=distance + 0.003
        )
        if not hit or hit_obj is None:
            result.append(True)
        else:
            same_target = (
                hit_obj.get("semantic_role") == TARGET_ROLE
                and (target_names is None or hit_obj.name in target_names)
            )
            result.append(same_target or (location - origin).length >= distance - 0.002)
    return result


def make_occluder(name: str, collection, material):
    bpy.ops.mesh.primitive_uv_sphere_add(segments=24, ring_count=12, location=(0, 0, -2))
    obj = bpy.context.object
    obj.name = name
    obj.data.materials.append(material)
    for current in list(obj.users_collection):
        current.objects.unlink(obj)
    collection.objects.link(obj)
    obj["semantic_role"] = "occluder_hand"
    obj.hide_render = True
    return obj


def main() -> None:
    args = arguments()
    directional = args.profile in ("v46_v44_directional", "v51_scaled_temporal")
    scaled_temporal = args.profile == "v51_scaled_temporal"
    if args.clip_length < 3 or args.clip_length % 2 == 0:
        raise ValueError("clip-length must be odd and >=3")
    if not 0 < args.train_clips < args.clips:
        raise ValueError("train-clips must leave at least one held-out clip")
    rng = random.Random(args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    rgb_dir = args.output / "rgb"
    rgb_dir.mkdir(parents=True, exist_ok=True)
    corners_mm = json.loads(CORNER_SCHEMA.read_text(encoding="utf-8"))["corners"]

    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE_NEXT"
    scene.eevee.taa_render_samples = 8
    scene.eevee.taa_samples = 4
    scene.render.resolution_x = 640
    scene.render.resolution_y = 488
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.color_depth = "8"
    scene.render.image_settings.compression = 35
    scene.view_settings.look = "AgX - Medium High Contrast"
    bpy.data.collections["wrist_left"].hide_render = True
    bpy.data.collections["wrist_right"].hide_render = True
    bpy.data.collections["demo_video_like_scene"].hide_render = False
    bpy.data.collections["background_context_set_v2"].hide_render = False

    roots = [bpy.data.objects["demo_left_root"], bpy.data.objects["demo_right_root"]]
    pivot_name_pairs = (
        ("v7_rigid_camera_pivot_left", "v7_rigid_camera_pivot_right"),
        ("v39_contract_anchor_left", "v39_contract_anchor_right"),
    )
    pivot_names = next(
        (names for names in pivot_name_pairs if all(name in bpy.data.objects for name in names)),
        None,
    )
    if pivot_names is None:
        raise RuntimeError("no supported frozen Action4 contract anchors in source blend")
    pivots = [bpy.data.objects[name] for name in pivot_names]
    target_objects = [
        [obj for obj in descendants(root) if obj.get("semantic_role") == TARGET_ROLE]
        for root in roots
    ]
    if any(len(objects) < 20 for objects in target_objects):
        raise RuntimeError("prepared installed Action4 target hierarchy is incomplete")

    if directional:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import render_corner_bop_v26_targeted as v26

        texture_dir = STAGE_ROOT / "02_corner_pose/02_textures/v43_screen_realistic_synth"
        screen_materials = {}
        for side, side_name in enumerate(("left", "right")):
            front_obj = next(obj for obj in target_objects[side] if "FrontScreen" in obj.name)
            rear_obj = next(obj for obj in target_objects[side] if "RearScreen" in obj.name)
            front = v26.create_v43_screen_material(
                front_obj.data.materials[0], f"v46_{side_name}_front_live",
                texture_dir / "screen_front_live.png",
            )
            tag_id = 18 if side == 0 else 19
            rear = v26.create_v43_screen_material(
                rear_obj.data.materials[0], f"v46_{side_name}_rear_id{tag_id}",
                texture_dir / f"screen_rear_{side_name}_id{tag_id}.png",
            )
            screen_materials[side] = (front, rear)
        for side, objects in enumerate(target_objects):
            front, rear = screen_materials[side]
            for obj in objects:
                if "FrontScreen" in obj.name and obj.data.materials:
                    obj.data.materials[0] = front
                elif "RearScreen" in obj.name and obj.data.materials:
                    obj.data.materials[0] = rear

    camera = bpy.data.objects["PreviewCamera"]
    camera.data.sensor_width = 36.0
    scene.camera = camera
    lights = [obj for obj in scene.objects if obj.type == "LIGHT"]
    base_light_energy = {obj.name: float(obj.data.energy) for obj in lights}

    material = bpy.data.materials.new("v37_synth_skin_occluder")
    material.use_nodes = True
    bsdf = next(node for node in material.node_tree.nodes if node.type == "BSDF_PRINCIPLED")
    bsdf.inputs["Base Color"].default_value = (0.34, 0.19, 0.13, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.78
    collection = bpy.data.collections["demo_video_like_scene"]
    occluders = [
        make_occluder(f"v37_temporal_finger_{side}", collection, material)
        for side in range(2)
    ]

    denim = [obj for obj in bpy.data.collections["background_context_set_v2"].objects
             if "denim" in obj.name.lower()]
    grid = [obj for obj in bpy.data.collections["background_context_set_v2"].objects
            if "grid" in obj.name.lower()]
    records = []
    v44_view_cycle = (
        "wrist_priority_side", "rear_screen", "wrist_priority_side",
        "rear_oblique", "rear_screen", "wrist_priority_side",
        "rear_screen", "wrist_priority_side", "rear_oblique",
        "rear_screen", "wrist_priority_side", "opposite_side",
    )
    v44_yaw_ranges = {
        "rear_screen": (8, 28), "wrist_priority_side": (48, 72),
        "rear_oblique": (28, 48), "opposite_side": (50, 70),
    }
    v44_pitch_ranges = {
        "rear_screen": (-24, 24), "wrist_priority_side": (-22, 22),
        "rear_oblique": (-26, 26), "opposite_side": (-22, 22),
    }
    v44_roll_ranges = {
        "rear_screen": (-28, 28), "wrist_priority_side": (-26, 26),
        "rear_oblique": (-30, 30), "opposite_side": (-26, 26),
    }
    for clip_index in range(args.clips):
        split = "train" if clip_index < args.train_clips else "val"
        interaction_mode = (
            ("independent", "cross_hands", "touching", "fast_motion", "cross_hands")
            [clip_index % 5]
            if scaled_temporal else "independent"
        )
        if interaction_mode == "cross_hands":
            separation = rng.uniform(0.16, 0.27)
        elif interaction_mode == "touching":
            separation = rng.uniform(0.13, 0.23)
        else:
            separation = rng.uniform(0.25, 0.43)
        root_base = []
        root_delta = []
        view_modes = []
        for side in range(2):
            sign = -1.0 if side == 0 else 1.0
            if directional:
                view_mode = v44_view_cycle[(clip_index + 6 * side) % len(v44_view_cycle)]
                yaw_abs = rng.uniform(*v44_yaw_ranges[view_mode])
                priority_sign = 1.0 if side == 0 else -1.0
                if view_mode == "wrist_priority_side":
                    yaw = priority_sign * yaw_abs
                elif view_mode == "opposite_side":
                    yaw = -priority_sign * yaw_abs
                else:
                    yaw = rng.choice((-1.0, 1.0)) * yaw_abs
                pitch = rng.uniform(*v44_pitch_ranges[view_mode])
                roll = rng.uniform(*v44_roll_ranges[view_mode])
            else:
                view_mode = "legacy_random"
                yaw = rng.choice((-1, 1)) * rng.uniform(24, 68)
                pitch = rng.uniform(-24, 24)
                roll = rng.uniform(-32, 32)
            view_modes.append(view_mode)
            root_base.append((
                Vector((sign * separation * 0.5 + rng.uniform(-0.018, 0.018),
                        rng.uniform(-0.40, -0.32), rng.uniform(0.125, 0.165))),
                Vector((
                    -math.pi / 2 + math.radians(pitch),
                    math.radians(yaw),
                    (math.radians(-5 if side == 0 else 5)
                     + math.radians(roll)),
                )),
            ))
            root_delta.append((
                Vector((rng.uniform(-0.018, 0.018), rng.uniform(-0.014, 0.014),
                        rng.uniform(-0.012, 0.012))),
                Vector(tuple(math.radians(rng.uniform(
                    -16 if interaction_mode == "fast_motion" else (-7 if directional else -14),
                    16 if interaction_mode == "fast_motion" else (7 if directional else 14),
                )) for _ in range(3))),
            ))
        show_denim = rng.random() < 0.72
        show_grid = rng.random() < 0.86
        for obj in denim:
            obj.hide_render = not show_denim
        for obj in grid:
            obj.hide_render = not show_grid
        occlusion_mode = (
            interaction_mode if scaled_temporal else
            "none" if directional else
            rng.choices(("none", "left", "right", "both"), weights=(18, 28, 28, 26))[0]
        )
        exposure_base = rng.uniform(
            -0.55 if directional else -1.35, 0.15
        )
        lens = rng.uniform(22.0, 35.0)
        camera.data.lens = lens
        light_scale = rng.uniform(
            0.68 if directional else 0.42, 1.18
        )
        for light in lights:
            light.data.energy = base_light_energy[light.name] * light_scale
            light.data.color = (
                rng.uniform(0.78, 1.0), rng.uniform(0.82, 1.0), rng.uniform(0.74, 1.0)
            )

        for timestep in range(args.clip_length):
            phase = timestep / max(args.clip_length - 1, 1)
            motion = smoothstep(phase) - 0.5
            micro = math.sin(phase * math.pi * 2.0) * 0.12
            for side, root in enumerate(roots):
                base_location, base_rotation = root_base[side]
                delta_location, delta_rotation = root_delta[side]
                root.location = base_location + delta_location * motion
                root.rotation_euler = base_rotation + delta_rotation * (motion + micro)
                if scaled_temporal:
                    sign = -1.0 if side == 0 else 1.0
                    approach = math.sin(phase * math.pi)
                    if interaction_mode == "cross_hands":
                        root.location.x += -sign * 0.085 * approach
                        root.location.y += (-0.030 if side == 0 else 0.018) * approach
                        root.location.z += (0.010 if side == 0 else -0.008) * approach
                    elif interaction_mode == "touching":
                        root.location.x += -sign * 0.055 * approach
                        root.location.y += (-0.018 if side == 1 else 0.010) * approach
            bpy.context.view_layer.update()
            aim = (pivots[0].matrix_world.translation + pivots[1].matrix_world.translation) * 0.5
            distance = rng.uniform(0.48, 0.72) if timestep == 0 else distance
            height = rng.uniform(0.24, 0.42) if timestep == 0 else height
            camera.location = Vector((
                aim.x + rng.uniform(-0.045, 0.045) + 0.025 * math.sin(phase * math.pi),
                aim.y - distance + 0.025 * motion,
                aim.z + height + 0.018 * math.sin(phase * math.pi * 2.0),
            ))
            look_at(camera, aim + Vector((0.018 * motion, 0.0, 0.012 * micro)))
            scene.view_settings.exposure = exposure_base + 0.08 * math.sin(phase * math.pi)
            bpy.context.view_layer.update()

            camera_right = camera.matrix_world.to_quaternion() @ Vector((1, 0, 0))
            camera_up = camera.matrix_world.to_quaternion() @ Vector((0, 1, 0))
            for side, occluder in enumerate(occluders):
                active = occlusion_mode in (("left" if side == 0 else "right"), "both")
                occluder.hide_render = not active
                if active:
                    target = pivots[side].matrix_world.translation
                    toward_camera = (camera.location - target).normalized()
                    crossing = (phase - 0.5) * (0.095 if side == 0 else -0.095)
                    occluder.location = (
                        target + toward_camera * rng.uniform(0.014, 0.024)
                        + camera_right * crossing + camera_up * (0.006 * math.sin(phase * math.pi))
                    )
                    occluder.rotation_euler = camera.rotation_euler
                    occluder.rotation_euler.rotate_axis("Z", rng.uniform(-0.45, 0.45))
                    occluder.scale = (0.014, 0.052, 0.010)
            bpy.context.view_layer.update()

            image_path = rgb_dir / f"clip_{clip_index:04d}_f{timestep:02d}.png"
            scene.render.filepath = str(image_path)
            bpy.ops.render.render(write_still=True)
            for side, pivot in enumerate(pivots):
                # The imported mesh object carries the authoritative
                # 0.001 metre-per-mm scale; the parent pivot intentionally
                # remains unit-scale and is only the rigid installation anchor.
                pixels, worlds = canonical_projection(
                    target_objects[side][0], corners_mm, camera, scene
                )
                visibility = corner_visibility(
                    scene, camera, worlds, pixels,
                    {obj.name for obj in target_objects[side]},
                )
                xs, ys = [p[0] for p in pixels], [p[1] for p in pixels]
                full_side = max(max(xs) - min(xs), max(ys) - min(ys))
                sequence_prefix = (
                    "v51" if scaled_temporal else ("v46" if directional else "v37")
                )
                records.append({
                    "sequence_id": f"{sequence_prefix}_{clip_index:04d}_{'L' if side == 0 else 'R'}",
                    "clip_index": clip_index,
                    "timestep": timestep,
                    "clip_length": args.clip_length,
                    "split": split,
                    "side": "L" if side == 0 else "R",
                    "wrist_roi_index": side,
                    "image": str(image_path.resolve()),
                    "corners_2d": pixels,
                    "visibility": visibility,
                    "in_frame": [0 <= x < 640 and 0 <= y < 488 for x, y in pixels],
                    "projected_max_side_px": full_side,
                    "occlusion_mode": occlusion_mode,
                    "interaction_mode": interaction_mode,
                    "view_mode": view_modes[side],
                    "lens_mm": lens,
                    "context": {"denim": show_denim, "grid": show_grid},
                    "corner_id_policy": "fixed_0_to_7",
                    "installation_contract": "v7_rigid_pivot_plus_v2_wrist_context",
                    "render_profile": args.profile,
                    "screen_contract": (
                        "v43_realistic_upper_left_tag_with_2p5mm_bezel"
                        if directional else "legacy_source"
                    ),
                    "compliance": "SYNTH_ONLY",
                })

    manifest = args.output / "source_sequence_manifest.jsonl"
    with manifest.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    summary = {
        "version": (
            "V51_scaled_aligned_temporal_synth"
            if scaled_temporal else "V46_v44_directional_continuous_synth"
            if directional
            else "V37_installed_context_continuous_synth"
        ),
        "compliance": "SYNTH_ONLY",
        "clips": args.clips,
        "clip_length": args.clip_length,
        "instances": len(records),
        "train_clips": args.train_clips,
        "val_clips": args.clips - args.train_clips,
        "seed": args.seed,
        "profile": args.profile,
        "contract_anchors": list(pivot_names),
        "procedural_skin_occluders": not directional,
        "source_blend": bpy.data.filepath,
    }
    (args.output / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
