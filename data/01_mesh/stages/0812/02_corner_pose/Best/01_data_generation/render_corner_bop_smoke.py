#!/usr/bin/env python3
"""Render current V13 wrist scenes with BOP pose and fixed eight-corner labels.

The real smoke video is used only to choose broad distributions (camera height,
target scale, darker exposure, vertical/side views). No real pixels are read or
composited by this script.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import sys
from pathlib import Path

import bpy
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Matrix, Vector


TARGET_ROLE = "target_action4"
STAGE_ROOT = Path(__file__).resolve().parents[2]
CORNER_SCHEMA = STAGE_ROOT / "00_model_prepare/01_model/bbox_corners_mm.json"
MODEL_INFO = STAGE_ROOT / "00_model_prepare/01_model/models_info.json"
BOP_MESH = STAGE_ROOT / "00_model_prepare/01_model/obj_000001.ply"
CONTEXT_ROLES = {
    "occluder_skin", "occluder_sleeve", "occluder_hand", "wrist_band",
    "wrist_trim", "wrist_module", "mount_contact", "mount_support",
    "mount_hinge", "mount_fastener", "cable",
}


def arguments():
    p = argparse.ArgumentParser()
    p.add_argument("--output", required=True)
    p.add_argument("--count", type=int, default=500)
    p.add_argument("--train-count", type=int, default=420)
    p.add_argument("--seed", type=int, default=81470)
    p.add_argument("--profile", choices=("hard",), default="hard")
    return p.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])


def look_at(camera, target):
    camera.rotation_euler = (Vector(target) - camera.location).to_track_quat("-Z", "Y").to_euler()


def projected_box(objects, camera, scene, clip=True):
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
    x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
    if clip:
        x1, y1 = max(0.0, x1), max(0.0, y1)
        x2, y2 = min(1.0, x2), min(1.0, y2)
    if x2 <= x1 or y2 <= y1:
        return None
    return [x1, y1, x2, y2]


def yolo_line(box):
    x1, y1, x2, y2 = box
    return f"0 {(x1+x2)/2:.8f} {(y1+y2)/2:.8f} {x2-x1:.8f} {y2-y1:.8f}"


def camera_intrinsics(scene, camera):
    width = scene.render.resolution_x * scene.render.resolution_percentage / 100.0
    height = scene.render.resolution_y * scene.render.resolution_percentage / 100.0
    fx = camera.data.lens * width / camera.data.sensor_width
    fy = fx * scene.render.pixel_aspect_x / scene.render.pixel_aspect_y
    return [[fx, 0.0, width * 0.5], [0.0, fy, height * 0.5], [0.0, 0.0, 1.0]]


def canonical_projection(anchor, corners_mm, camera, scene):
    width, height = scene.render.resolution_x, scene.render.resolution_y
    pixels, depths, worlds = [], [], []
    camera_inverse = camera.matrix_world.inverted()
    for corner in corners_mm:
        world = anchor.matrix_world @ Vector(corner)
        ndc = world_to_camera_view(scene, camera, world)
        camera_point = camera_inverse @ world
        pixels.append([float(ndc.x * width), float((1.0 - ndc.y) * height)])
        depths.append(float(-camera_point.z * 1000.0))
        worlds.append(world)
    return pixels, depths, worlds


def bop_object_pose(anchor, camera):
    model_to_blender_camera = camera.matrix_world.inverted() @ anchor.matrix_world
    linear = model_to_blender_camera.to_3x3()
    scales = [linear.col[i].length for i in range(3)]
    scale = sum(scales) / 3.0
    rotation_blender = Matrix((linear.col[0] / scales[0], linear.col[1] / scales[1],
                               linear.col[2] / scales[2])).transposed()
    blender_to_cv = Matrix(((1.0, 0.0, 0.0), (0.0, -1.0, 0.0), (0.0, 0.0, -1.0)))
    rotation_cv = blender_to_cv @ rotation_blender
    translation_cv = blender_to_cv @ model_to_blender_camera.translation
    return [float(v) for row in rotation_cv for v in row], \
        [float(v * 1000.0) for v in translation_cv], float(scale)


def corner_visibility(scene, camera, worlds, in_frame):
    depsgraph = bpy.context.evaluated_depsgraph_get()
    origin = camera.matrix_world.translation
    visible = []
    for world, inside in zip(worlds, in_frame):
        if not inside:
            visible.append(False)
            continue
        ray = world - origin
        distance = ray.length
        if distance <= 1e-7:
            visible.append(False)
            continue
        hit, location, _normal, _face, hit_obj, _matrix = scene.ray_cast(
            depsgraph, origin, ray.normalized(), distance=distance + 0.002
        )
        if not hit or hit_obj is None:
            visible.append(True)
            continue
        role = str(hit_obj.get("semantic_role", ""))
        hit_distance = (location - origin).length
        visible.append(role == TARGET_ROLE or hit_distance >= distance - 0.002)
    return visible


def bbox_from_pixels(pixels, width, height):
    xs = [min(max(point[0], 0.0), width - 1.0) for point in pixels]
    ys = [min(max(point[1], 0.0), height - 1.0) for point in pixels]
    x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
    return [int(round(x1)), int(round(y1)), int(round(max(0.0, x2 - x1))),
            int(round(max(0.0, y2 - y1)))]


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
    pivot = bpy.data.objects.new(f"v7_rigid_camera_pivot_{suffix}", None)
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
            v=.30 if not cells[y//scale][x//scale] else .012; pixels.extend((v,v,v,1.0))
    image.pixels.foreach_set(pixels); image.pack()
    mat=source.copy(); mat.name=name; bsdf=principled(mat)
    for socket_name in ("Base Color","Emission Color"):
        sock=bsdf.inputs[socket_name]
        for link in list(sock.links): mat.node_tree.links.remove(link)
    tex=mat.node_tree.nodes.new("ShaderNodeTexImage"); tex.image=image; tex.interpolation='Closest'
    mat.node_tree.links.new(tex.outputs['Color'],bsdf.inputs['Base Color']); mat.node_tree.links.new(tex.outputs['Color'],bsdf.inputs['Emission Color'])
    bsdf.inputs['Emission Strength'].default_value=0.0; bsdf.inputs['Roughness'].default_value=.32; bsdf.inputs['Coat Weight'].default_value=.28
    return mat


def create_live_ui_material(source, name, seed, tint):
    """Procedural illuminated live-view UI; contains no real pixels."""
    width, height = 160, 112; rng = random.Random(seed)
    image = bpy.data.images.new(name+'_image', width=width, height=height)
    pixels=[]
    for y in range(height):
        for x in range(width):
            horizon = y / max(height-1, 1)
            noise = rng.uniform(-.025, .025)
            base = .025 + .10 * horizon
            r = max(0.0, min(1.0, base*tint[0] + noise))
            g = max(0.0, min(1.0, base*tint[1] + noise))
            b = max(0.0, min(1.0, base*tint[2] + noise))
            # Status bar, exposure bar and focus rectangle-like UI geometry.
            if y < 7 or (height-12 < y < height-8): r,g,b = .42,.45,.44
            if 18 < x < 23 and 22 < y < height-20: r,g,b = .12,.52,.34
            if (45 < x < 115 and y in (31,32,76,77)) or (x in (45,46,114,115) and 31 < y < 78): r,g,b = .48,.50,.48
            pixels.extend((r,g,b,1.0))
    image.pixels.foreach_set(pixels); image.pack()
    mat=source.copy(); mat.name=name; bsdf=principled(mat)
    for socket_name in ("Base Color","Emission Color"):
        sock=bsdf.inputs[socket_name]
        for link in list(sock.links): mat.node_tree.links.remove(link)
    tex=mat.node_tree.nodes.new("ShaderNodeTexImage"); tex.image=image; tex.interpolation='Linear'
    mat.node_tree.links.new(tex.outputs['Color'],bsdf.inputs['Base Color']); mat.node_tree.links.new(tex.outputs['Color'],bsdf.inputs['Emission Color'])
    bsdf.inputs['Emission Strength'].default_value=.10; bsdf.inputs['Roughness'].default_value=.34; bsdf.inputs['Coat Weight'].default_value=.24
    return mat


def solid_material(name, color, roughness=.65, metallic=0.0):
    mat=bpy.data.materials.new(name); mat.use_nodes=True; mat.diffuse_color=(*color,1.0)
    bsdf=principled(mat); bsdf.inputs['Base Color'].default_value=(*color,1.0); bsdf.inputs['Roughness'].default_value=roughness; bsdf.inputs['Metallic'].default_value=metallic
    return mat


def cube_part(name, collection, parent, material, location, scale, bevel=.0025):
    bpy.ops.mesh.primitive_cube_add(location=(0,0,-2)); obj=bpy.context.object; obj.name=name; obj.data.materials.append(material)
    modifier=obj.modifiers.new('soft_manufactured_edges','BEVEL'); modifier.width=bevel; modifier.segments=3
    for current in list(obj.users_collection): current.objects.unlink(obj)
    collection.objects.link(obj); obj.parent=parent; obj.location=location; obj.scale=scale; return obj


def build_rigid_assembly(root, collection, pivot, suffix, direction, target_x):
    """One fixed assembly. Camera, clamp, arm and base never move independently."""
    polymer=solid_material(f'v7_mount_polymer_{suffix}',(0.010,0.012,0.014),.72)
    bolt_mat=solid_material(f'v7_bolt_{suffix}',(0.035,0.038,0.040),.38,.35)
    base=cube_part(f'v7_{suffix}_wrist_base',collection,root,polymer,(0.0,.052,0.0),(.029,.006,.022),.003)
    arm_start=direction*.026; camera_near=target_x-direction*.034
    arm_mid=(arm_start+camera_near)*.5; arm_half=abs(camera_near-arm_start)*.5
    arm=cube_part(f'v7_{suffix}_rigid_arm',collection,root,polymer,(arm_mid,.070,0.0),(arm_half,.0045,.006),.002)
    clamp_x=target_x-direction*.030
    clamp=cube_part(f'v7_{suffix}_camera_clamp',collection,root,polymer,(clamp_x,.071,0.0),(.009,.011,.018),.0025)
    jaw_top=cube_part(f'v7_{suffix}_clamp_jaw_top',collection,root,polymer,(clamp_x,.083,.018),(.011,.004,.005),.0015)
    jaw_bottom=cube_part(f'v7_{suffix}_clamp_jaw_bottom',collection,root,polymer,(clamp_x,.083,-.018),(.011,.004,.005),.0015)
    bpy.ops.mesh.primitive_cylinder_add(vertices=32,radius=.004,depth=.014,location=(0,0,-2)); bolt=bpy.context.object; bolt.name=f'v7_{suffix}_clamp_bolt'; bolt.data.materials.append(bolt_mat)
    for current in list(bolt.users_collection): current.objects.unlink(bolt)
    collection.objects.link(bolt); bolt.parent=root; bolt.location=(clamp_x,.087,0.0); bolt.rotation_euler=(math.pi/2,0,0)
    for obj in (base,arm,clamp,jaw_top,jaw_bottom,bolt): obj['semantic_role']='mount_support'
    # Small matte-white DJI-like identity patch: structural cue, no real pixels.
    white=solid_material(f'v7_logo_white_{suffix}',(.46,.48,.47),.58)
    logo=cube_part(f'v7_{suffix}_synthetic_dji_mark',collection,pivot,white,(-.020,-.012,-.0114),(.010,.004,.00045),.0007)
    logo['semantic_role']='target_action4'
    return {'base':base,'arm':arm,'clamp':clamp,'jaws':[jaw_top,jaw_bottom],'bolt':bolt,'logo':logo}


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


def main():
    args = arguments(); rng = random.Random(args.seed); output = Path(args.output)
    images = output / "source_renders/images"; labels = output / "source_renders/labels"
    images.mkdir(parents=True, exist_ok=True); labels.mkdir(parents=True, exist_ok=True)
    bop_scene = output / "train_pbr/000000"
    bop_rgb = bop_scene / "rgb"
    bop_rgb.mkdir(parents=True, exist_ok=True)
    corners_mm = json.loads(CORNER_SCHEMA.read_text(encoding="utf-8"))["corners"]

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
        side_name = "left" if side == 0 else "right"
        pivot = make_target_pivot(root, targets, side_name)
        direction = 1.0 if side == 0 else -1.0
        target_x = direction * 0.078
        pivot.location = Vector((target_x, 0.082, 0.0))
        # Fixed 90-degree in-plane camera mounting. All further viewpoint change
        # comes from the wrist root and observer camera, never from loose parts.
        pivot.rotation_euler = (0.0, math.radians(90.0), 0.0)
        assembly = build_rigid_assembly(root, bpy.data.collections["demo_video_like_scene"], pivot, side_name, direction, target_x)
        contexts.extend([assembly['base'],assembly['arm'],assembly['clamp'],*assembly['jaws'],assembly['bolt']])
        for target in targets:
            target.pass_index = side + 1
        sides.append({"root": root, "target": targets, "context": contexts, "pivot": pivot,
                      "assembly": assembly,
                      "labeled_target": targets})

    # Suppress clean-CG material shortcuts. Important lens geometry is retained,
    # while body, red-ring/detail atlas and screens become matte/low-contrast.
    for mat in bpy.data.materials:
        if not mat.use_nodes: continue
        if 'BlackPolymer' in mat.name:
            bsdf=principled(mat); bsdf.inputs['Base Color'].default_value=(.006,.008,.010,1); bsdf.inputs['Roughness'].default_value=.72; bsdf.inputs['Coat Weight'].default_value=.08
        elif 'AtlasDetails' in mat.name or 'RubberControls' in mat.name:
            bsdf=principled(mat)
            for link in list(bsdf.inputs['Base Color'].links): mat.node_tree.links.remove(link)
            bsdf.inputs['Base Color'].default_value=(.010,.012,.014,1); bsdf.inputs['Roughness'].default_value=.69

    screen_on = {}; screen_live = {}; screen_live_warm = {}
    screen_off = {}; screen_reflect = {}; screen_qr = {}
    for side_name, suffix in (("left", ""), ("right", ".001")):
        front = bpy.data.materials[f"A4_0812_FrontScreenOn{suffix}"]
        rear = bpy.data.materials[f"A4_0812_RearScreenOn{suffix}"]
        screen_on[side_name] = (front, rear)
        screen_live[side_name] = (
            create_live_ui_material(front, f"v10_{side_name}_front_live", 81500 + (0 if side_name=='left' else 1), (0.72, 0.92, 1.12)),
            create_live_ui_material(rear, f"v10_{side_name}_rear_live", 81502 + (0 if side_name=='left' else 1), (0.72, 0.92, 1.12)),
        )
        screen_live_warm[side_name] = (
            create_live_ui_material(front, f"v10_{side_name}_front_live_warm", 81504 + (0 if side_name=='left' else 1), (1.12, 0.86, 0.66)),
            create_live_ui_material(rear, f"v10_{side_name}_rear_live_warm", 81506 + (0 if side_name=='left' else 1), (1.12, 0.86, 0.66)),
        )
        screen_off[side_name] = (
            create_screen_material(front, f"v3_{side_name}_front_off", (0.006, 0.009, 0.012), 0.22, 0.52),
            create_screen_material(rear, f"v3_{side_name}_rear_off", (0.006, 0.009, 0.012), 0.22, 0.52),
        )
        screen_reflect[side_name] = (
            create_screen_material(front, f"v3_{side_name}_front_reflect", (0.010, 0.015, 0.020), 0.16, 0.62),
            create_screen_material(rear, f"v3_{side_name}_rear_reflect", (0.010, 0.015, 0.020), 0.16, 0.62),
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

    # Save a reusable asset after the final body/screen/mount materials exist,
    # but before any per-frame pose or visibility randomisation is applied.
    models=output/'models'; models.mkdir(parents=True,exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(models/'action4_pose_scale_occlusion_v13.blend'))

    base_root_rot = [tuple(s["root"].rotation_euler) for s in sides]

    pose_ranges = {
        # These deliberately fill the views rejected or under-sampled by V10.
        "three_quarter": ((-42, 42), (28, 58), (-32, 32)),
        "edge_side": ((-30, 30), (68, 87), (-38, 38)),
        "corner_multi_face": ((28, 58), (42, 72), (-42, 42)),
        "heavy_occlusion": ((-48, 48), (20, 72), (-45, 45)),
        "scale_extreme": ((-38, 38), (18, 68), (-36, 36)),
    }

    def sample_root_pose(side, data, separation, pose_category):
        sign = -1.0 if side == 0 else 1.0
        root = data["root"]
        root.location = (sign * separation / 2 + rng.uniform(-0.035, 0.035), rng.uniform(-0.42, -0.29), rng.uniform(0.115, 0.175))
        pitch_range, yaw_range, roll_range = pose_ranges[pose_category]
        pitch = rng.uniform(*pitch_range)
        yaw = rng.choice((-1.0, 1.0)) * rng.uniform(*yaw_range)
        roll = rng.uniform(*roll_range)
        root.rotation_euler = (
            base_root_rot[side][0] + math.radians(pitch),
            math.radians(yaw),
            base_root_rot[side][2] + math.radians(roll),
        )
        return {"pitch": pitch, "yaw": yaw, "roll": roll}

    # Camera-facing cards approximate a finger or sleeve crossing the device.
    occluder_skin = solid_material("v13_occluder_skin", (.22, .115, .075), .82)
    occluder_dark = solid_material("v13_occluder_dark", (.008, .010, .012), .86)
    occluder_cards = []
    for side in range(2):
        cards = []
        for card_index in range(2):
            card = cube_part(f"v13_occluder_{side}_{card_index}", background, None,
                             occluder_skin if card_index == 0 else occluder_dark,
                             (0, 0, -2), (.02, .02, .002), .001)
            card.hide_render = True
            cards.append(card)
        occluder_cards.append(cards)

    def place_occluders(side, data, category):
        cards = occluder_cards[side]
        for card in cards:
            card.hide_render = True
        probability = .88 if category == "heavy_occlusion" else .38 if category in {"corner_multi_face", "edge_side"} else .18
        if rng.random() > probability:
            return 0
        target = data["pivot"].matrix_world.translation
        camera_vector = camera.location - target
        right = camera.matrix_world.to_quaternion() @ Vector((1, 0, 0))
        up = camera.matrix_world.to_quaternion() @ Vector((0, 1, 0))
        count = 2 if category == "heavy_occlusion" and rng.random() < .70 else 1
        for card_index in range(count):
            card = cards[card_index]
            card.hide_render = False
            card.location = target + camera_vector.normalized() * rng.uniform(.018, .034)
            card.location += right * rng.uniform(-.027, .027) + up * rng.uniform(-.022, .022)
            card.rotation_euler = camera.rotation_euler
            if category == "heavy_occlusion":
                card.scale = (rng.uniform(.024, .045), rng.uniform(.012, .032), .002)
            else:
                card.scale = (rng.uniform(.016, .032), rng.uniform(.010, .024), .002)
        return count

    records = []
    scene_camera, scene_gt, scene_gt_info, scene_corners, scene_context = {}, {}, {}, {}, {}
    for index in range(args.count):
        # Hard positives dominate, while empty rigid-mount negatives remain.
        composition = index % 10
        target_visible = [False, False] if composition == 0 else ([True,False] if composition in (1,2) else [False,True]) if composition in (3,4) else [True,True]
        separation = rng.uniform(0.24, 0.52)
        screen_modes = []
        pose_categories = []
        pose_angles = []
        for side, data in enumerate(sides):
            category = rng.choices(
                ("three_quarter", "edge_side", "corner_multi_face", "heavy_occlusion", "scale_extreme"),
                weights=(28, 23, 22, 17, 10),
            )[0]
            pose_categories.append(category)
            pose_angles.append(sample_root_pose(side, data, separation, category))

            # Context always remains. Hands/sleeves change coherently, not per mesh piece.
            show_hand = rng.random() < 0.84; show_sleeve = rng.random() < 0.76
            for obj in data["context"]:
                role = str(obj.get("semantic_role", ""))
                obj.hide_render = (role == "occluder_hand" and not show_hand) or (role == "occluder_sleeve" and not show_sleeve)
            for obj in data["target"]+[data['assembly']['logo']]: obj.hide_render = not target_visible[side]

            mode_pick = rng.random(); mode = "on" if mode_pick < 0.60 else "live" if mode_pick < 0.85 else "live_warm"
            screen_modes.append(mode); side_name = "left" if side == 0 else "right"
            mats = screen_live[side_name] if mode == "live" else screen_live_warm[side_name] if mode == "live_warm" else screen_on[side_name]
            for obj in data["target"]:
                if "FrontScreen" in obj.name: obj.data.materials[0] = mats[0]
                elif "RearScreen" in obj.name: obj.data.materials[0] = mats[1]
            if mode in {"on", "live", "live_warm"}:
                for mat in mats:
                    bsdf = principled(mat); bsdf.inputs["Emission Strength"].default_value = rng.uniform(0.07, 0.18)
                    bsdf.inputs["Roughness"].default_value = rng.uniform(0.26, 0.46)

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

        scale_mode = rng.choices(("far", "mid", "near"), weights=(25, 50, 25))[0]
        if scale_mode == "far":
            camera.location = (rng.uniform(-.14,.14), rng.uniform(-1.34,-1.02), rng.uniform(.76,1.02)); camera.data.lens = rng.uniform(20,28)
        elif scale_mode == "near":
            camera.location = (rng.uniform(-.13,.13), rng.uniform(-.74,-.56), rng.uniform(.44,.62)); camera.data.lens = rng.uniform(28,40)
        else:
            camera.location = (rng.uniform(-.13,.13), rng.uniform(-1.02,-.72), rng.uniform(.57,.82)); camera.data.lens = rng.uniform(23,34)
        edge_offset = rng.choice((-1,1))*rng.uniform(.16,.28) if rng.random() < .18 else rng.uniform(-.07,.07)
        look_at(camera, (edge_offset, rng.uniform(-.03,.13), rng.uniform(.02,.15)))
        scene.view_settings.exposure = rng.uniform(-2.75, -1.50)
        for light in lights:
            light.data.energy = float(light["v3_base_energy"]) * rng.uniform(0.30, 0.70)
            light.data.color = (rng.uniform(0.82, 1.0), rng.uniform(0.84, 1.0), rng.uniform(0.82, 1.0))

        bpy.context.view_layer.update()
        occluder_counts = [place_occluders(side, data, pose_categories[side]) if target_visible[side] else 0 for side, data in enumerate(sides)]
        bpy.context.view_layer.update()
        boxes = []
        frame_gt, frame_info, frame_corners = [], [], []
        truncation_visible_fractions = []
        for side, data in enumerate(sides):
            if target_visible[side]:
                box = projected_box(data["labeled_target"], camera, scene)
                full_box = projected_box(data["labeled_target"], camera, scene, clip=False)
                if box is None or full_box is None or (box[2]-box[0]) < 0.012 or (box[3]-box[1]) < 0.012:
                    target_visible[side] = False
                    for obj in data["target"]+[data['assembly']['logo']]: obj.hide_render = True
                    for card in occluder_cards[side]: card.hide_render = True
                    continue
                boxes.append(box)
                full_area=max((full_box[2]-full_box[0])*(full_box[3]-full_box[1]),1e-9)
                truncation_visible_fractions.append(((box[2]-box[0])*(box[3]-box[1]))/full_area)
        stem = f"v13_{args.profile}_{index:04d}"
        scene.render.filepath = str(images / f"{stem}.png")
        scene.frame_set(index)
        bpy.ops.render.render(write_still=True)
        shutil.copy2(scene.render.filepath, bop_rgb / f"{index:06d}.png")

        K = camera_intrinsics(scene, camera)
        scene_camera[str(index)] = {"cam_K": [float(v) for row in K for v in row], "depth_scale": 1.0}
        hidden_anchors = []
        for side, data in enumerate(sides):
            if target_visible[side]:
                continue
            pixels, depths, _ = canonical_projection(data["target"][0], corners_mm, camera, scene)
            if any(depth > 0.0 and 0.0 <= pixel[0] < scene.render.resolution_x
                   and 0.0 <= pixel[1] < scene.render.resolution_y
                   for pixel, depth in zip(pixels, depths)):
                hidden_anchors.append({
                    "wrist_side": "left" if side == 0 else "right",
                    "corners_2d_counterfactual": pixels,
                    "depth_mm": depths,
                    "purpose": "mount_only_hard_negative_anchor",
                })
        scene_context[str(index)] = {"hidden_target_anchors": hidden_anchors}
        gt_index = 0
        for side, data in enumerate(sides):
            if not target_visible[side]:
                continue
            pixels, depths, worlds = canonical_projection(data["target"][0], corners_mm, camera, scene)
            in_frame = [0.0 <= p[0] < scene.render.resolution_x and 0.0 <= p[1] < scene.render.resolution_y
                        and depth > 0.0 for p, depth in zip(pixels, depths)]
            visible = corner_visibility(scene, camera, worlds, in_frame)
            rotation, translation, model_scale = bop_object_pose(data["target"][0], camera)
            bbox = bbox_from_pixels(pixels, scene.render.resolution_x, scene.render.resolution_y)
            frame_gt.append({"cam_R_m2c": rotation, "cam_t_m2c": translation, "obj_id": 1})
            frame_info.append({"bbox_obj": bbox, "bbox_visib": bbox,
                               "px_count_visib": None, "visib_fract": sum(visible) / 8.0})
            frame_corners.append({
                "obj_id": 1, "gt_index": gt_index, "wrist_side": "left" if side == 0 else "right",
                "corners_3d_mm": corners_mm, "corners_2d": pixels, "depth_mm": depths,
                "corner_in_frame": in_frame, "corner_visible": visible,
                "mask_visib": None, "corner_visibility_source": "blender_ray_cast",
                "model_scale_m_per_mm": model_scale,
            })
            gt_index += 1
        scene_gt[str(index)] = frame_gt
        scene_gt_info[str(index)] = frame_info
        scene_corners[str(index)] = frame_corners
        (labels / f"{stem}.txt").write_text("\n".join(yolo_line(b) for b in boxes) + ("\n" if boxes else ""), encoding="utf-8")
        records.append({
            "scene": stem, "split": "train" if index < args.train_count else "val",
            "boxes_xyxy_norm": boxes, "target_count": len(boxes), "target_visible": target_visible,
            "screen_modes": screen_modes, "pose_categories": pose_categories, "pose_angles_degrees": pose_angles,
            "scale_mode": scale_mode, "occluder_counts": occluder_counts,
            "truncation_visible_fractions": truncation_visible_fractions,
            "mount_style": "single-rigid-root camera+clamp+arm+wrist-base; label excludes long arm",
            "camera_location": list(camera.location), "camera_lens_mm": camera.data.lens,
            "exposure_ev": scene.view_settings.exposure, "denim": show_denim, "grid": show_grid,
            "distractor_count": distractor_count,
            "profile": args.profile,
        })
        print(f"V13_RENDER {index+1}/{args.count} {stem} targets={len(boxes)} poses={pose_categories} scale={scale_mode}")

    manifest = {
        "seed": args.seed, "resolution": [640, 488], "records": records,
        "real_pixel_policy": "synthetic-only; no real image is read or composited",
        "profile": args.profile,
        "screen_policy": "positive Action4 screens are always illuminated; no black-screen positive",
        "counterfactual_policy": "empty rigid-mount negatives retained; camera never moves relative to clamp/arm/base",
        "pose_policy": "three-quarter, edge-side, multi-face corner and heavy-occlusion views; no V10 near-square rejection",
    }
    (output / "source_renders/manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (bop_scene / "scene_camera.json").write_text(json.dumps(scene_camera, indent=2) + "\n")
    (bop_scene / "scene_gt.json").write_text(json.dumps(scene_gt, indent=2) + "\n")
    (bop_scene / "scene_gt_info.json").write_text(json.dumps(scene_gt_info, indent=2) + "\n")
    (bop_scene / "scene_corners.json").write_text(json.dumps(scene_corners, indent=2) + "\n")
    (bop_scene / "scene_context.json").write_text(json.dumps(scene_context, indent=2) + "\n")
    model_dir = output / "models"; model_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(CORNER_SCHEMA, model_dir / CORNER_SCHEMA.name)
    shutil.copy2(MODEL_INFO, model_dir / MODEL_INFO.name)
    shutil.copy2(BOP_MESH, model_dir / BOP_MESH.name)
    first_K = next(iter(scene_camera.values()))["cam_K"] if scene_camera else []
    (output / "camera.json").write_text(json.dumps({
        "width": scene.render.resolution_x, "height": scene.render.resolution_y,
        "cam_K": first_K, "depth_scale": 1.0,
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
