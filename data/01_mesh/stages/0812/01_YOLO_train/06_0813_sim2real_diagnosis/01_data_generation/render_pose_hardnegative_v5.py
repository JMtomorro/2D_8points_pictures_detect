#!/usr/bin/env python3
"""Render V5 pose-diverse, hard-negative synthetic Action4 scenes.

The real smoke video is used only to choose broad distributions (camera height,
target scale, darker exposure, vertical/side views). No real pixels are read or
composited by this script.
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
CONTEXT_ROLES = {
    "occluder_skin", "occluder_sleeve", "occluder_hand", "wrist_band",
    "wrist_trim", "wrist_module", "mount_contact", "mount_support",
    "mount_hinge", "mount_fastener", "cable",
}


def arguments():
    p = argparse.ArgumentParser()
    p.add_argument("--output", required=True)
    p.add_argument("--count", type=int, default=420)
    p.add_argument("--train-count", type=int, default=350)
    p.add_argument("--seed", type=int, default=81350)
    return p.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])


def look_at(camera, target):
    camera.rotation_euler = (Vector(target) - camera.location).to_track_quat("-Z", "Y").to_euler()


def projected_box(objects, camera, scene):
    xs, ys = [], []
    for obj in objects:
        if obj.type != "MESH" or obj.hide_render:
            continue
        for corner in obj.bound_box:
            ndc = world_to_camera_view(scene, camera, obj.matrix_world @ Vector(corner))
            if ndc.z > 0:
                xs.append(float(ndc.x)); ys.append(float(1.0 - ndc.y))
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


def descendants(root):
    result = []
    stack = list(root.children)
    while stack:
        obj = stack.pop()
        result.append(obj)
        stack.extend(obj.children)
    return result


def make_target_pivot(root, target_objects, suffix):
    # Pivot at the target world-space centre, expressed in wrist-root local space.
    centre = sum((o.matrix_world.translation for o in target_objects), Vector()) / len(target_objects)
    pivot = bpy.data.objects.new(f"v5_target_pivot_{suffix}", None)
    bpy.context.collection.objects.link(pivot)
    pivot.parent = root
    pivot.matrix_world.translation = centre
    worlds = {o.name: o.matrix_world.copy() for o in target_objects}
    for obj in target_objects:
        obj.parent = pivot
        obj.matrix_world = worlds[obj.name]
    return pivot


def principled(material):
    return next(n for n in material.node_tree.nodes if n.type == "BSDF_PRINCIPLED")


def create_screen_material(source, name, base, roughness, coat):
    mat = source.copy(); mat.name = name
    bsdf = principled(mat)
    for socket_name in ("Base Color", "Emission Color"):
        sock = bsdf.inputs[socket_name]
        for link in list(sock.links):
            mat.node_tree.links.remove(link)
    bsdf.inputs["Base Color"].default_value = (*base, 1.0)
    bsdf.inputs["Emission Color"].default_value = (*base, 1.0)
    bsdf.inputs["Emission Strength"].default_value = 0.0
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Coat Weight"].default_value = coat
    return mat


def create_qr_material(source, name, seed):
    # Deterministic QR-like synthetic pattern: visual proxy only, no real pixels.
    size = 29; rng = random.Random(seed); cells = [[rng.random() > .53 for _ in range(size)] for _ in range(size)]
    def finder(x0, y0):
        for y in range(7):
            for x in range(7): cells[y0+y][x0+x] = x in (0,6) or y in (0,6) or (2 <= x <= 4 and 2 <= y <= 4)
    finder(1,1); finder(size-8,1); finder(1,size-8)
    scale=4; w=h=size*scale; image=bpy.data.images.new(name+'_image',width=w,height=h)
    pixels=[]
    for y in range(h):
        for x in range(w):
            v=.94 if not cells[y//scale][x//scale] else .015; pixels.extend((v,v,v,1.0))
    image.pixels.foreach_set(pixels); image.pack()
    mat=source.copy(); mat.name=name; bsdf=principled(mat)
    for socket_name in ("Base Color","Emission Color"):
        sock=bsdf.inputs[socket_name]
        for link in list(sock.links): mat.node_tree.links.remove(link)
    tex=mat.node_tree.nodes.new("ShaderNodeTexImage"); tex.image=image; tex.interpolation='Closest'
    mat.node_tree.links.new(tex.outputs['Color'],bsdf.inputs['Base Color']); mat.node_tree.links.new(tex.outputs['Color'],bsdf.inputs['Emission Color'])
    bsdf.inputs['Emission Strength'].default_value=.12; bsdf.inputs['Roughness'].default_value=.24; bsdf.inputs['Coat Weight'].default_value=.55
    return mat


def build_distractors(collection):
    mats = []
    for name, color, rough in (
        ("v3_distractor_black", (0.008, 0.010, 0.013, 1), 0.34),
        ("v3_distractor_grey", (0.20, 0.22, 0.23, 1), 0.48),
        ("v3_distractor_white", (0.65, 0.67, 0.65, 1), 0.55),
    ):
        m = bpy.data.materials.new(name); m.diffuse_color = color; m.use_nodes = True
        b = principled(m); b.inputs["Base Color"].default_value = color; b.inputs["Roughness"].default_value = rough
        mats.append(m)
    objects = []
    for i in range(6):
        bpy.ops.mesh.primitive_cube_add(location=(0, 0, -2))
        o = bpy.context.object; o.name = f"v3_hard_distractor_{i:02d}"; o.data.materials.append(mats[i % len(mats)])
        bevel = o.modifiers.new("small_real_edges", "BEVEL"); bevel.width = 0.003; bevel.segments = 2
        # Move from the default collection into the explicit scene collection.
        for c in list(o.users_collection): c.objects.unlink(o)
        collection.objects.link(o); o.hide_render = True; objects.append(o)
    return objects


def build_offset_mount(root, collection, suffix):
    mat = bpy.data.materials.get("wrist_left_black_polymer") or bpy.data.materials.get("A4_0812_BlackPolymer")
    parts = []
    for part, scale in (("arm", (0.05, 0.008, 0.011)), ("end_block", (0.015, 0.014, 0.017))):
        bpy.ops.mesh.primitive_cube_add(location=(0, 0, -2))
        obj = bpy.context.object; obj.name = f"v5_offset_mount_{suffix}_{part}"; obj.data.materials.append(mat)
        bevel = obj.modifiers.new("rounded_mount_edges", "BEVEL"); bevel.width = 0.003; bevel.segments = 2
        for c in list(obj.users_collection): c.objects.unlink(obj)
        collection.objects.link(obj); obj.parent = root; obj.location = (0, 0, 0); obj.scale = scale
        obj["semantic_role"] = "mount_support"; parts.append(obj)
    return parts


def main():
    args = arguments(); rng = random.Random(args.seed); output = Path(args.output)
    images = output / "source_renders/images"; labels = output / "source_renders/labels"
    images.mkdir(parents=True, exist_ok=True); labels.mkdir(parents=True, exist_ok=True)

    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE_NEXT"
    scene.eevee.taa_render_samples = 8
    scene.eevee.taa_samples = 4
    scene.eevee.volumetric_samples = 16
    scene.render.resolution_x = 640; scene.render.resolution_y = 488; scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"; scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.color_depth = "8"; scene.render.image_settings.compression = 25
    scene.render.film_transparent = False; scene.view_settings.look = "AgX - Medium High Contrast"

    bpy.data.collections["wrist_left"].hide_render = True
    bpy.data.collections["wrist_right"].hide_render = True
    bpy.data.collections["background_context_set_v2"].hide_render = False
    bpy.data.collections["demo_video_like_scene"].hide_render = False

    roots = [bpy.data.objects["demo_left_root"], bpy.data.objects["demo_right_root"]]
    sides = []
    for side, root in enumerate(roots):
        children = descendants(root)
        targets = [o for o in children if o.get("semantic_role") == TARGET_ROLE]
        contexts = [o for o in children if str(o.get("semantic_role", "")) in CONTEXT_ROLES]
        pivot = make_target_pivot(root, targets, "left" if side == 0 else "right")
        offset_mount = build_offset_mount(root, bpy.data.collections["demo_video_like_scene"], "left" if side == 0 else "right")
        contexts.extend(offset_mount)
        sides.append({"root": root, "target": targets, "context": contexts, "pivot": pivot,
                      "pivot_base_rotation": tuple(pivot.rotation_euler),
                      "pivot_base_location": Vector(pivot.location), "offset_mount": offset_mount})

    screen_on = {}
    screen_off = {}; screen_reflect = {}; screen_qr = {}
    for side_name, suffix in (("left", ""), ("right", ".001")):
        front = bpy.data.materials[f"A4_0812_FrontScreenOn{suffix}"]
        rear = bpy.data.materials[f"A4_0812_RearScreenOn{suffix}"]
        screen_on[side_name] = (front, rear)
        screen_off[side_name] = (
            create_screen_material(front, f"v3_{side_name}_front_off", (0.006, 0.009, 0.012), 0.22, 0.52),
            create_screen_material(rear, f"v3_{side_name}_rear_off", (0.006, 0.009, 0.012), 0.22, 0.52),
        )
        screen_reflect[side_name] = (
            create_screen_material(front, f"v3_{side_name}_front_reflect", (0.018, 0.030, 0.040), 0.08, 0.82),
            create_screen_material(rear, f"v3_{side_name}_rear_reflect", (0.018, 0.030, 0.040), 0.08, 0.82),
        )
        screen_qr[side_name] = (
            create_qr_material(front, f"v4_{side_name}_front_qr", 81340 + (0 if side_name=='left' else 1)),
            create_qr_material(rear, f"v4_{side_name}_rear_qr", 81342 + (0 if side_name=='left' else 1)),
        )

    background = bpy.data.collections["background_context_set_v2"]
    denim = [o for o in background.objects if str(o.get("semantic_role", "")).startswith("background_denim") or o.name.startswith("denim_")]
    grid = [o for o in background.objects if str(o.get("semantic_role", "")).startswith("background_grid") or o.name.startswith("grid_")]
    black_lap = bpy.data.objects.get("black_lap_occluder")
    distractors = build_distractors(background)
    camera = bpy.data.objects["PreviewCamera"]; camera.data.sensor_width = 36.0; scene.camera = camera
    lights = [o for o in scene.objects if o.type == "LIGHT"]
    for light in lights: light["v3_base_energy"] = float(light.data.energy)

    base_root_rot = [tuple(s["root"].rotation_euler) for s in sides]
    records = []
    for index in range(args.count):
        # 50% context-only hard negatives, 20% one target, 30% two targets.
        # This explicitly breaks the shortcut "wrist/mount implies Action4".
        composition = index % 10
        target_visible = [False, False] if composition < 5 else ([True, False] if composition == 5 else [False, True]) if composition < 7 else [True, True]
        separation = rng.uniform(0.26, 0.48)
        screen_modes = []
        inplane_angles = []
        for side, data in enumerate(sides):
            sign = -1.0 if side == 0 else 1.0
            root = data["root"]
            root.location = (sign * separation / 2 + rng.uniform(-0.035, 0.035), rng.uniform(-0.42, -0.29), rng.uniform(0.115, 0.175))
            root.rotation_euler = (
                base_root_rot[side][0] + math.radians(rng.uniform(-17, 19)),
                math.radians(rng.uniform(-24, 24)),
                sign * math.radians(rng.uniform(-18, 32)),
            )
            # Multi-modal body pose: horizontal, vertical, reversed and oblique.
            # Broad side/back exposure matters more than tiny continuous jitter.
            pose_centres = (0.0, 90.0, -90.0, 180.0, 45.0, -45.0)
            pose_cluster = (index * 2 + side) % len(pose_centres)
            angle = pose_centres[pose_cluster] + rng.uniform(-18.0, 18.0)
            base_pivot = data["pivot_base_rotation"]
            base_location = data["pivot_base_location"]
            # Real installation uses a horizontal arm that places the camera inboard,
            # away from the wrist centre. Randomize that offset and mount height.
            inboard = rng.uniform(0.030, 0.110)
            foreaft = rng.uniform(-0.024, 0.025)
            lift = rng.uniform(-0.022, 0.030)
            data["pivot"].location = base_location + Vector(((-sign) * inboard, foreaft, lift))
            target_location = data["pivot"].location
            arm, end_block = data["offset_mount"]
            anchor = Vector((0.0, 0.050, 0.0))
            midpoint = (anchor + target_location) * 0.5
            arm.location = midpoint
            arm.scale = (abs(target_location.x) * 0.5 + 0.012, 0.008, 0.011)
            end_block.location = Vector((target_location.x, target_location.y - 0.022, target_location.z))
            end_block.scale = (0.014, 0.014, 0.017)
            # Root local Y is normal to the wrist plane after the root's -90deg X setup.
            data["pivot"].rotation_euler = (
                base_pivot[0] + math.radians(rng.uniform(-36, 36)),
                base_pivot[1] + math.radians(angle),
                base_pivot[2] + math.radians(rng.uniform(-42, 42)),
            )
            inplane_angles.append(angle)

            # Context always remains. Hands/sleeves change coherently, not per mesh piece.
            show_hand = rng.random() < 0.84; show_sleeve = rng.random() < 0.76
            for obj in data["context"]:
                role = str(obj.get("semantic_role", ""))
                obj.hide_render = (role == "occluder_hand" and not show_hand) or (role == "occluder_sleeve" and not show_sleeve)
            for obj in data["target"]: obj.hide_render = not target_visible[side]

            mode_pick = rng.random(); mode = "off" if mode_pick < 0.58 else "reflective" if mode_pick < 0.76 else "qr" if mode_pick < 0.91 else "on"
            screen_modes.append(mode); side_name = "left" if side == 0 else "right"
            mats = screen_off[side_name] if mode == "off" else screen_reflect[side_name] if mode == "reflective" else screen_qr[side_name] if mode == "qr" else screen_on[side_name]
            for obj in data["target"]:
                if "FrontScreen" in obj.name: obj.data.materials[0] = mats[0]
                elif "RearScreen" in obj.name: obj.data.materials[0] = mats[1]
            if mode == "on":
                for mat in mats:
                    bsdf = principled(mat); bsdf.inputs["Emission Strength"].default_value = rng.uniform(0.03, 0.24)
                    bsdf.inputs["Roughness"].default_value = rng.uniform(0.14, 0.36)

        show_denim = rng.random() < 0.88; show_grid = rng.random() < 0.86
        for obj in denim: obj.hide_render = not show_denim
        for obj in grid: obj.hide_render = not show_grid
        if black_lap: black_lap.hide_render = rng.random() > 0.78

        # Procedural non-target black/grey/white boxes break the "dark rectangle" shortcut.
        distractor_count = rng.choices((0, 1, 2, 3), weights=(0.26, 0.35, 0.27, 0.12))[0]
        for j, obj in enumerate(distractors):
            obj.hide_render = j >= distractor_count
            if not obj.hide_render:
                obj.location = (rng.uniform(-0.42, 0.42), rng.uniform(-0.03, 0.42), rng.uniform(-0.002, 0.016))
                obj.scale = (rng.uniform(0.018, 0.055), rng.uniform(0.012, 0.045), rng.uniform(0.004, 0.014))
                obj.rotation_euler = (rng.uniform(-0.12, 0.12), rng.uniform(-0.12, 0.12), rng.uniform(-math.pi, math.pi))

        camera.location = (rng.uniform(-0.10, 0.10), rng.uniform(-0.98, -0.71), rng.uniform(0.60, 0.82))
        look_at(camera, (rng.uniform(-0.05, 0.05), rng.uniform(-0.01, 0.12), rng.uniform(0.035, 0.12)))
        camera.data.lens = rng.uniform(24.0, 32.0)
        scene.view_settings.exposure = rng.uniform(-2.55, -1.05)
        for light in lights:
            light.data.energy = float(light["v3_base_energy"]) * rng.uniform(0.38, 0.92)
            light.data.color = (rng.uniform(0.82, 1.0), rng.uniform(0.84, 1.0), rng.uniform(0.82, 1.0))

        bpy.context.view_layer.update()
        boxes = []
        for side, data in enumerate(sides):
            if target_visible[side]:
                # The real annotation includes the immediately attached end block
                # when the camera is viewed edge-on or partly occluded.
                box = projected_box(data["target"] + [data["offset_mount"][1]], camera, scene)
                if box is None or (box[2]-box[0]) < 0.025 or (box[3]-box[1]) < 0.025:
                    raise RuntimeError(f"scene {index} side {side}: invalid projected target {box}")
                boxes.append(box)
        stem = f"v5_{index:04d}"
        scene.render.filepath = str(images / f"{stem}.png")
        bpy.ops.render.render(write_still=True)
        (labels / f"{stem}.txt").write_text("\n".join(yolo_line(b) for b in boxes) + ("\n" if boxes else ""), encoding="utf-8")
        records.append({
            "scene": stem, "split": "train" if index < args.train_count else "val",
            "boxes_xyxy_norm": boxes, "target_count": len(boxes), "target_visible": target_visible,
            "screen_modes": screen_modes, "target_inplane_degrees": inplane_angles,
            "mount_style": "offset_inboard_arm_with_labeled_end_block",
            "camera_location": list(camera.location), "camera_lens_mm": camera.data.lens,
            "exposure_ev": scene.view_settings.exposure, "denim": show_denim, "grid": show_grid,
            "distractor_count": distractor_count,
        })
        print(f"V5_RENDER {index+1}/{args.count} {stem} targets={len(boxes)} modes={screen_modes}")

    manifest = {
        "seed": args.seed, "resolution": [640, 488], "records": records,
        "real_pixel_policy": "synthetic-only; no real image is read or composited",
        "counterfactual_policy": "50% empty wrist/mount hard negatives; pose-clustered target visibility independent of context",
    }
    (output / "source_renders/manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
