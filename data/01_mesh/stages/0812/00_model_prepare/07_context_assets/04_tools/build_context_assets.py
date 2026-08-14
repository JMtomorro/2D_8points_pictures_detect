#!/usr/bin/env python3
"""Build reusable synthetic-only Action4 wrist/context assets in Blender 4.2.

Coordinates for each wrist asset: metres, +Z from elbow to hand, +Y wrist-outward.
The Action4 reference uses the frozen bottom-only mount transform:
translation (0, 0.082, 0) m and Euler XYZ (-90 deg, 0, 0).
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

import bpy
from mathutils import Matrix, Vector


ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "01_models"
PRESET_DIR = ROOT / "02_presets"
META_DIR = ROOT / "03_metadata"
RESULT_DIR = ROOT / "05_result"
ACTION4 = Path(
    "/home/sjm/桌面/3D_rebuild/3D-VISION_project/data/01_mesh/stages/0812/"
    "06_lens_v2/01_model/action4_photoreal_0812_lens_v2_screen_on.glb"
)

for directory in (MODEL_DIR, PRESET_DIR, META_DIR, RESULT_DIR):
    directory.mkdir(parents=True, exist_ok=True)


def set_bsdf(bsdf, names, value):
    for name in names:
        if name in bsdf.inputs:
            bsdf.inputs[name].default_value = value
            return


def material(name, color, rough=0.5, metallic=0.0):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (*color, 1.0)
    bsdf.inputs["Roughness"].default_value = rough
    bsdf.inputs["Metallic"].default_value = metallic
    return mat


def textured_material(name, color, rough, scale, bump_strength, bump_distance, fabric=False):
    mat = material(name, color, rough)
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    bsdf = nodes.get("Principled BSDF")
    noise = nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = scale
    noise.inputs["Detail"].default_value = 5.0 if not fabric else 2.5
    noise.inputs["Roughness"].default_value = 0.72
    ramp = nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = tuple(max(0.0, c * 0.72) for c in color) + (1.0,)
    ramp.color_ramp.elements[1].color = tuple(min(1.0, c * 1.12) for c in color) + (1.0,)
    bump = nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = bump_strength
    bump.inputs["Distance"].default_value = bump_distance
    links.new(noise.outputs["Fac"], ramp.inputs["Fac"])
    links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
    links.new(noise.outputs["Fac"], bump.inputs["Height"])
    links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    if fabric:
        set_bsdf(bsdf, ("Sheen Weight", "Sheen"), 0.16)
    else:
        set_bsdf(bsdf, ("Subsurface Weight", "Subsurface"), 0.045)
    return mat


def put_in(obj, collection):
    for c in list(obj.users_collection):
        c.objects.unlink(obj)
    collection.objects.link(obj)
    return obj


def tag(obj, role, source="procedural_synth_only"):
    obj["semantic_role"] = role
    obj["source_policy"] = source
    obj["units"] = "metre"
    return obj


def smooth_bevel(obj, width=0.001, segments=3, smooth=True):
    if obj.type == "MESH" and smooth:
        for polygon in obj.data.polygons:
            polygon.use_smooth = True
    if obj.type == "MESH" and width > 0:
        bevel = obj.modifiers.new("edge_softening", "BEVEL")
        bevel.width = width
        bevel.segments = segments
    return obj


def box(collection, name, dims, loc=(0, 0, 0), rot=(0, 0, 0), mat=None, bevel=0.0015, role="context"):
    bpy.ops.mesh.primitive_cube_add(size=1, location=loc, rotation=rot)
    obj = bpy.context.object
    obj.name = name
    obj.dimensions = dims
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    smooth_bevel(obj, min(bevel, min(dims) * 0.22), 3, False)
    put_in(obj, collection)
    if mat:
        obj.data.materials.append(mat)
    return tag(obj, role)


def cylinder(collection, name, radius, depth, loc=(0, 0, 0), rot=(0, 0, 0), mat=None, bevel=0.0008, role="context", vertices=48):
    bpy.ops.mesh.primitive_cylinder_add(vertices=vertices, radius=radius, depth=depth, location=loc, rotation=rot)
    obj = bpy.context.object
    obj.name = name
    smooth_bevel(obj, bevel, 3, True)
    put_in(obj, collection)
    if mat:
        obj.data.materials.append(mat)
    return tag(obj, role)


def uv_sphere(collection, name, loc, scale, mat, role="occluder"):
    bpy.ops.mesh.primitive_uv_sphere_add(segments=48, ring_count=24, radius=1.0, location=loc)
    obj = bpy.context.object
    obj.name = name
    obj.scale = scale
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    smooth_bevel(obj, 0.00025, 2, True)
    put_in(obj, collection)
    obj.data.materials.append(mat)
    return tag(obj, role)


def capsule_between(collection, name, a, b, radius, mat, role="occluder"):
    a, b = Vector(a), Vector(b)
    vec = b - a
    mid = (a + b) * 0.5
    obj = cylinder(collection, name + "_shaft", radius, vec.length, mid, mat=mat, bevel=radius * 0.16, role=role, vertices=40)
    obj.rotation_mode = "QUATERNION"
    obj.rotation_quaternion = Vector((0, 0, 1)).rotation_difference(vec.normalized())
    for suffix, p in (("_a", a), ("_b", b)):
        uv_sphere(collection, name + suffix, p, (radius, radius, radius), mat, role)
    return obj


def elliptic_ring(collection, name, outer_rx, outer_ry, inner_rx, inner_ry, depth, loc=(0, 0, 0), mat=None, role="wrist_band", segments=96):
    verts, faces = [], []
    for z in (-depth / 2, depth / 2):
        for rx, ry in ((outer_rx, outer_ry), (inner_rx, inner_ry)):
            for j in range(segments):
                angle = 2 * math.pi * j / segments
                verts.append((rx * math.cos(angle), ry * math.sin(angle), z))
    oo, io, ot, it = 0, segments, 2 * segments, 3 * segments
    for j in range(segments):
        k = (j + 1) % segments
        faces.extend(((oo+j, oo+k, ot+k, ot+j), (io+k, io+j, it+j, it+k),
                      (ot+j, ot+k, it+k, it+j), (oo+k, oo+j, io+j, io+k)))
    mesh = bpy.data.meshes.new(name + "_mesh")
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    collection.objects.link(obj)
    obj.location = loc
    smooth_bevel(obj, 0.0008, 3, True)
    if mat:
        obj.data.materials.append(mat)
    return tag(obj, role)


def make_forearm(collection, prefix, skin, sleeve_mat):
    profile = [
        (-0.255, 0.049, 0.039, 0.000), (-0.190, 0.047, 0.037, 0.001),
        (-0.115, 0.043, 0.034, -0.001), (-0.060, 0.040, 0.032, 0.000),
        (0.000, 0.037, 0.030, 0.001), (0.080, 0.035, 0.0285, 0.000),
        (0.145, 0.036, 0.029, -0.001), (0.185, 0.042, 0.030, 0.001),
    ]
    seg = 80
    verts, faces = [], []
    for z, rx, ry, dx in profile:
        for j in range(seg):
            a = 2 * math.pi * j / seg
            verts.append((dx + rx * math.cos(a), ry * math.sin(a), z))
    for i in range(len(profile) - 1):
        a0, b0 = i * seg, (i + 1) * seg
        for j in range(seg):
            k = (j + 1) % seg
            faces.append((a0+j, a0+k, b0+k, b0+j))
    faces.append(tuple(reversed(range(seg))))
    top = (len(profile) - 1) * seg
    faces.append(tuple(top + j for j in range(seg)))
    mesh = bpy.data.meshes.new(prefix + "_forearm_mesh")
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    arm = bpy.data.objects.new(prefix + "_forearm", mesh)
    collection.objects.link(arm)
    arm.data.materials.append(skin)
    tag(arm, "occluder_skin")
    smooth_bevel(arm, 0.0004, 2, True)

    # Sleeve cuff is deliberately separate for visibility randomisation.
    elliptic_ring(collection, prefix + "_sleeve_cuff", 0.052, 0.043, 0.045, 0.0365, 0.085,
                  loc=(0, 0, -0.218), mat=sleeve_mat, role="occluder_sleeve")
    return arm


def make_hand(collection, prefix, skin, side_sign):
    palm = uv_sphere(collection, prefix + "_palm", (0, 0, 0.214), (0.048, 0.025, 0.065), skin, "occluder_hand")
    palm.rotation_euler[0] = math.radians(-4)
    # Four bent fingers and thumb; local poses approximate an open working hand.
    finger_x = (-0.029, -0.010, 0.010, 0.029)
    lengths = (0.076, 0.088, 0.084, 0.070)
    radii = (0.0090, 0.0095, 0.0092, 0.0082)
    for idx, (x, length, radius) in enumerate(zip(finger_x, lengths, radii)):
        base = Vector((x, 0.001 + abs(x) * 0.05, 0.252))
        mid = base + Vector((x * 0.10, -0.002, length * 0.55))
        tip = mid + Vector((x * 0.10, -0.006, length * 0.45))
        capsule_between(collection, f"{prefix}_finger{idx}_prox", base, mid, radius, skin, "occluder_hand")
        capsule_between(collection, f"{prefix}_finger{idx}_dist", mid, tip, radius * 0.88, skin, "occluder_hand")
        nail = uv_sphere(collection, f"{prefix}_nail{idx}", tip + Vector((0, -radius * 0.63, 0.001)),
                         (radius * 0.60, radius * 0.22, radius * 0.82), NAIL, "occluder_hand")
        nail.rotation_euler[0] = math.radians(6)
    thumb_a = Vector((side_sign * 0.039, -0.001, 0.223))
    thumb_b = thumb_a + Vector((side_sign * 0.038, -0.006, 0.020))
    thumb_c = thumb_b + Vector((side_sign * 0.022, -0.010, 0.018))
    capsule_between(collection, prefix + "_thumb_prox", thumb_a, thumb_b, 0.0105, skin, "occluder_hand")
    capsule_between(collection, prefix + "_thumb_dist", thumb_b, thumb_c, 0.0092, skin, "occluder_hand")
    return palm


def import_action4(collection, prefix):
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=str(ACTION4))
    imported = [obj for obj in bpy.data.objects if obj not in before]
    meshes = [obj for obj in imported if obj.type == "MESH"]
    if not meshes:
        raise RuntimeError("Action4 GLB imported without meshes")
    transform = Matrix.Translation(Vector((0.0, 0.082, 0.0))) @ Matrix.Rotation(-math.pi / 2, 4, "X") @ Matrix.Diagonal((0.001, 0.001, 0.001, 1.0))
    world_mats = {obj: transform @ obj.matrix_world.copy() for obj in meshes}
    for obj in imported:
        if obj.type != "MESH":
            bpy.data.objects.remove(obj, do_unlink=True)
    for index, obj in enumerate(meshes):
        obj.parent = None
        obj.matrix_world = world_mats[obj]
        obj.name = f"{prefix}_action4_{index:02d}_{obj.name}"
        put_in(obj, collection)
        tag(obj, "target_action4", "existing_0812_lens_v2")
    return meshes


def make_mount(collection, prefix, side_sign, mats):
    black, steel, contact = mats
    parts = []
    # Top exactly at y=0.0599 m; Action4 CAD bottom is the only intended contact.
    parts.append(box(collection, prefix + "_bottom_contact_pad", (0.058, 0.004, 0.024),
                     (0, 0.0579, 0), mat=contact, bevel=0.001, role="mount_contact"))
    parts.append(box(collection, prefix + "_support_bridge", (0.020, 0.018, 0.018),
                     (0, 0.0469, 0), mat=black, bevel=0.002, role="mount_support"))
    for x in (-0.022, 0.022):
        parts.append(box(collection, prefix + f"_rail_{'l' if x < 0 else 'r'}", (0.006, 0.016, 0.020),
                         (x, 0.0479, 0), mat=black, bevel=0.001, role="mount_support"))
    parts.append(cylinder(collection, prefix + "_knuckle", 0.016, 0.026, (0, 0.034, 0),
                          (0, math.pi / 2, 0), black, role="mount_hinge"))
    parts.append(cylinder(collection, prefix + "_pivot", 0.0065, 0.038, (0, 0.034, 0),
                          (0, math.pi / 2, 0), steel, role="mount_fastener"))
    for x in (-0.0205, 0.0205):
        parts.append(cylinder(collection, prefix + f"_pivot_cap_{x:+.3f}", 0.009, 0.003, (x, 0.034, 0),
                              (0, math.pi / 2, 0), steel, role="mount_fastener"))
    for x in (-0.011, 0.011):
        parts.append(cylinder(collection, prefix + f"_pad_screw_{x:+.3f}", 0.0032, 0.002,
                              (x, 0.0558, -0.006), (math.pi / 2, 0, 0), steel, role="mount_fastener"))
    # Side connector and short strain relief lead into the cable.
    x = side_sign * 0.042
    parts.append(box(collection, prefix + "_cable_connector", (0.014, 0.018, 0.012),
                     (x, 0.082, -0.006), mat=black, bevel=0.0018, role="cable"))
    parts.append(cylinder(collection, prefix + "_strain_relief", 0.0054, 0.018,
                          (side_sign * 0.052, 0.082, -0.006), (0, math.pi / 2, 0), black, role="cable"))
    return parts


def make_cable(collection, prefix, side_sign, black):
    curve = bpy.data.curves.new(prefix + "_cable_curve", "CURVE")
    curve.dimensions = "3D"
    curve.resolution_u = 18
    curve.bevel_depth = 0.0037
    curve.bevel_resolution = 4
    spline = curve.splines.new("BEZIER")
    spline.bezier_points.add(6)
    points = [
        (side_sign * 0.061, 0.082, -0.006), (side_sign * 0.073, 0.072, -0.030),
        (side_sign * 0.078, 0.045, -0.070), (side_sign * 0.073, 0.010, -0.115),
        (side_sign * 0.060, -0.010, -0.165), (side_sign * 0.048, -0.015, -0.215),
        (side_sign * 0.041, -0.012, -0.260),
    ]
    for bp, co in zip(spline.bezier_points, points):
        bp.co = co
        bp.handle_left_type = "AUTO"
        bp.handle_right_type = "AUTO"
    obj = bpy.data.objects.new(prefix + "_cable", curve)
    collection.objects.link(obj)
    obj.data.materials.append(black)
    tag(obj, "cable")
    return obj


def build_wrist(name, side_sign, skin_color):
    collection = bpy.data.collections.new(name)
    bpy.context.scene.collection.children.link(collection)
    skin = textured_material(name + "_skin", skin_color, 0.60, 36.0, 0.14, 0.0003)
    cuff = textured_material(name + "_band_fabric", (0.29, 0.31, 0.31), 0.87, 170.0, 0.24, 0.00045, True)
    sleeve = textured_material(name + "_sleeve", (0.025, 0.030, 0.034), 0.92, 115.0, 0.27, 0.00055, True)
    green = material(name + "_green_trim", (0.32, 0.95, 0.055), 0.34)
    white = material(name + "_module_shell", (0.78, 0.82, 0.83), 0.38)
    module_face = material(name + "_module_face", (0.90, 0.92, 0.92), 0.28)
    black = material(name + "_black_polymer", (0.012, 0.014, 0.017), 0.43)
    steel = material(name + "_steel", (0.20, 0.22, 0.24), 0.24, 0.82)
    contact = material(name + "_contact_pad", (0.12, 0.14, 0.15), 0.31, 0.62)

    make_forearm(collection, name, skin, sleeve)
    make_hand(collection, name, skin, side_sign)
    elliptic_ring(collection, name + "_grey_wrist_band", 0.051, 0.043, 0.0375, 0.0380, 0.052,
                  mat=cuff, role="wrist_band")
    elliptic_ring(collection, name + "_green_edge_elbow", 0.0525, 0.0445, 0.0368, 0.0373, 0.004,
                  loc=(0, 0, -0.026), mat=green, role="wrist_trim")
    elliptic_ring(collection, name + "_green_edge_hand", 0.0525, 0.0445, 0.0368, 0.0373, 0.004,
                  loc=(0, 0, 0.026), mat=green, role="wrist_trim")
    box(collection, name + "_band_closure", (0.044, 0.010, 0.034),
        (side_sign * 0.008, -0.043, 0), mat=cuff, bevel=0.003, role="wrist_band")
    module_x = side_sign * 0.018
    box(collection, name + "_white_module", (0.030, 0.016, 0.037),
        (module_x, -0.0485, 0.009), mat=white, bevel=0.004, role="wrist_module")
    cylinder(collection, name + "_white_module_face", 0.010, 0.0035,
             (module_x, -0.0580, 0.009), (math.pi / 2, 0, 0), module_face, role="wrist_module")
    cylinder(collection, name + "_white_module_button", 0.0032, 0.002,
             (module_x, -0.0608, 0.009), (math.pi / 2, 0, 0), steel, role="wrist_module")
    make_mount(collection, name, side_sign, (black, steel, contact))
    make_cable(collection, name, side_sign, black)
    action4 = import_action4(collection, name)
    return collection, action4


def make_background():
    collection = bpy.data.collections.new("background_context_set")
    bpy.context.scene.collection.children.link(collection)
    mat_white = textured_material("grid_mat_white", (0.78, 0.80, 0.79), 0.72, 55, 0.10, 0.0002)
    mat_grid = material("grid_lines_blue_grey", (0.075, 0.095, 0.105), 0.64)
    mat_wood = textured_material("wood_table", (0.24, 0.105, 0.045), 0.56, 4.0, 0.12, 0.001)
    mat_denim = textured_material("denim_blue", (0.14, 0.22, 0.34), 0.91, 190, 0.31, 0.0007, True)
    mat_denim_light = textured_material("denim_seams", (0.39, 0.49, 0.61), 0.88, 155, 0.22, 0.0005, True)
    mat_metal = material("jacket_buttons", (0.48, 0.50, 0.51), 0.30, 0.75)
    mat_black = textured_material("black_lap_fabric", (0.012, 0.014, 0.017), 0.94, 120, 0.24, 0.0007, True)
    mat_card = textured_material("cardboard", (0.34, 0.22, 0.12), 0.86, 38, 0.15, 0.0008)

    box(collection, "grid_workmat_base", (1.20, 0.86, 0.012), (0, 0.06, -0.022), mat=mat_white, bevel=0.004, role="background_grid_mat")
    for x_idx in range(-12, 13):
        x = x_idx * 0.05
        box(collection, f"grid_v_{x_idx:+03d}", (0.0018, 0.855, 0.0011), (x, 0.06, -0.0154), mat=mat_grid, bevel=0.0002, role="background_grid_line")
    for y_idx in range(-8, 10):
        y = 0.06 + y_idx * 0.05
        box(collection, f"grid_h_{y_idx:+03d}", (1.195, 0.0018, 0.0011), (0, y, -0.0154), mat=mat_grid, bevel=0.0002, role="background_grid_line")
    box(collection, "wood_table", (1.58, 1.18, 0.055), (0, 0.06, -0.064), mat=mat_wood, bevel=0.008, role="background_table")
    # Camera-side black lap and left clutter edge seen repeatedly in the test video.
    box(collection, "black_lap_occluder", (0.55, 0.30, 0.075), (0, -0.56, -0.012), mat=mat_black, bevel=0.035, role="background_hard_negative")
    box(collection, "left_cardboard_clutter", (0.22, 0.22, 0.25), (-0.73, 0.17, 0.05), rot=(0.08, -0.10, 0.18), mat=mat_card, bevel=0.012, role="background_clutter")
    box(collection, "left_black_clutter", (0.18, 0.34, 0.16), (-0.74, -0.20, 0.02), rot=(0.0, 0.10, -0.10), mat=mat_black, bevel=0.012, role="background_clutter")

    # Simplified denim jacket silhouette with seams, pockets, collar and buttons.
    z = -0.006
    box(collection, "denim_torso", (0.43, 0.48, 0.015), (0.07, 0.20, z), mat=mat_denim, bevel=0.028, role="background_denim")
    for side in (-1, 1):
        sleeve = box(collection, f"denim_sleeve_{side:+d}", (0.31, 0.13, 0.014),
                     (0.07 + side * 0.34, 0.25, z + 0.002), rot=(0, 0, side * math.radians(14)), mat=mat_denim, bevel=0.035, role="background_denim")
        box(collection, f"denim_pocket_{side:+d}", (0.115, 0.095, 0.007),
            (0.07 + side * 0.115, 0.275, z + 0.012), rot=(0, 0, side * math.radians(2)), mat=mat_denim_light, bevel=0.010, role="background_denim_detail")
        box(collection, f"denim_collar_{side:+d}", (0.145, 0.075, 0.009),
            (0.07 + side * 0.070, 0.455, z + 0.017), rot=(0, 0, side * math.radians(25)), mat=mat_denim_light, bevel=0.008, role="background_denim_detail")
    box(collection, "denim_center_placket", (0.034, 0.43, 0.009), (0.07, 0.19, z + 0.016), mat=mat_denim_light, bevel=0.004, role="background_denim_detail")
    for idx in range(5):
        cylinder(collection, f"denim_button_{idx}", 0.010, 0.004, (0.07, 0.04 + idx * 0.085, z + 0.024), mat=mat_metal, bevel=0.0005, role="background_denim_detail")
    return collection


def collection_objects_recursive(collection):
    out = list(collection.objects)
    for child in collection.children:
        out.extend(collection_objects_recursive(child))
    return out


def export_objects(objects, path):
    bpy.ops.object.select_all(action="DESELECT")
    exportable = []
    for obj in objects:
        if obj.type in {"MESH", "CURVE"}:
            obj.select_set(True)
            exportable.append(obj)
    if not exportable:
        raise RuntimeError(f"nothing to export: {path}")
    bpy.context.view_layer.objects.active = exportable[0]
    bpy.ops.export_scene.gltf(filepath=str(path), export_format="GLB", use_selection=True,
                              export_apply=True, export_yup=True, export_extras=True,
                              export_materials="EXPORT")


def duplicate_collection(source, target, root, role_filter=None):
    copies = []
    for obj in collection_objects_recursive(source):
        if role_filter is not None and obj.get("semantic_role") not in role_filter:
            continue
        if obj.type not in {"MESH", "CURVE"}:
            continue
        copy = obj.copy()
        if obj.data:
            copy.data = obj.data.copy()
        target.objects.link(copy)
        copy.parent = root
        copy.matrix_parent_inverse = Matrix.Identity(4)
        copy.matrix_basis = obj.matrix_world.copy()
        copies.append(copy)
    return copies


def look_at(camera, point):
    camera.rotation_euler = (Vector(point) - camera.location).to_track_quat("-Z", "Y").to_euler()


def render(path, camera_loc, target, lens=32, res=(960, 720)):
    scene = bpy.context.scene
    cam = bpy.data.objects.get("PreviewCamera")
    cam.location = camera_loc
    cam.data.lens = lens
    look_at(cam, target)
    scene.render.resolution_x, scene.render.resolution_y = res
    scene.render.resolution_percentage = 100
    scene.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)


def set_collection_render(collection, visible):
    collection.hide_render = not visible


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    scene.unit_settings.length_unit = "METERS"
    # CPU Cycles is slower than Eevee but works reliably in this headless host
    # where no EGL render context is available.
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 24
    scene.cycles.use_denoising = True
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.film_transparent = False
    scene.render.resolution_percentage = 100
    scene.render.image_settings.color_depth = "8"
    scene.render.fps = 30
    scene.view_settings.look = "AgX - Medium High Contrast"

    world = bpy.data.worlds.new("neutral_studio_world")
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.025, 0.030, 0.035, 1)
    world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.12
    scene.world = world

    global NAIL
    NAIL = material("nail_keratin", (0.63, 0.39, 0.30), 0.39)
    left, left_action4 = build_wrist("wrist_left", -1.0, (0.53, 0.28, 0.17))
    right, right_action4 = build_wrist("wrist_right", 1.0, (0.58, 0.32, 0.20))
    background = make_background()

    # Export canonical components before making the posed demo copies.
    export_objects(collection_objects_recursive(left), MODEL_DIR / "action4_wrist_left_complete.glb")
    export_objects(collection_objects_recursive(right), MODEL_DIR / "action4_wrist_right_complete.glb")
    mount_roles = {"mount_contact", "mount_support", "mount_hinge", "mount_fastener", "cable"}
    export_objects([o for o in collection_objects_recursive(right) if o.get("semantic_role") in mount_roles],
                   MODEL_DIR / "action4_bottom_mount_and_cable.glb")
    occ_roles = {"occluder_skin", "occluder_hand", "occluder_sleeve", "wrist_band", "wrist_trim", "wrist_module"}
    export_objects([o for o in collection_objects_recursive(left) if o.get("semantic_role") in occ_roles],
                   MODEL_DIR / "wrist_hand_occluder_left.glb")
    export_objects([o for o in collection_objects_recursive(right) if o.get("semantic_role") in occ_roles],
                   MODEL_DIR / "wrist_hand_occluder_right.glb")
    export_objects(collection_objects_recursive(background), MODEL_DIR / "video_context_background_set.glb")

    # Source collections are canonical assets. Demo copies are posed like the head-camera video.
    left.hide_render = True
    right.hide_render = True
    background.hide_render = False
    demo = bpy.data.collections.new("demo_video_like_scene")
    scene.collection.children.link(demo)
    roots = []
    for name, source, x, yaw in (
        ("demo_left_root", left, -0.165, math.radians(-5)),
        ("demo_right_root", right, 0.165, math.radians(5)),
    ):
        root = bpy.data.objects.new(name, None)
        demo.objects.link(root)
        root.location = (x, -0.36, 0.14)
        # local +Z -> world +Y; local +Y -> world +Z via X rotation and mirror on local Y.
        root.rotation_euler = (math.radians(-90), 0, yaw)
        root.scale = (1.0, -1.0, 1.0)
        duplicate_collection(source, demo, root)
        roots.append(root)

    # Preview camera and three soft lights.
    bpy.ops.object.camera_add(location=(0, -1.08, 0.92))
    cam = bpy.context.object
    cam.name = "PreviewCamera"
    cam.data.lens = 25
    cam.data.sensor_width = 36
    scene.camera = cam
    look_at(cam, (0, 0.04, 0.02))
    for name, loc, energy, size, color in (
        ("key_softbox", (-0.55, -0.40, 1.35), 230, 0.85, (1.0, 0.91, 0.82)),
        ("fill_softbox", (0.65, -0.10, 0.90), 120, 0.65, (0.78, 0.88, 1.0)),
        ("top_softbox", (0.0, 0.55, 1.40), 170, 0.70, (1.0, 1.0, 1.0)),
    ):
        bpy.ops.object.light_add(type="AREA", location=loc)
        light = bpy.context.object
        light.name = name
        light.data.energy = energy
        light.data.shape = "DISK"
        light.data.size = size
        light.data.color = color
        light.rotation_euler = ((Vector((0, 0.02, 0.04)) - light.location).to_track_quat("-Z", "Y").to_euler())

    # Master is the convenient editable scene; original asset collections stay canonical.
    master = MODEL_DIR / "action4_wrist_context_master.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(master), compress=True)

    # Video-like wide and orbit views of the posed dual-wrist scene.
    render(RESULT_DIR / "01_ego_dual_wrist_wide.png", (0, -1.10, 0.93), (0, 0.05, 0.015), 25, (960, 720))
    render(RESULT_DIR / "02_ego_dual_wrist_close.png", (0, -0.82, 0.70), (0, -0.04, 0.08), 31, (960, 720))
    render(RESULT_DIR / "03_dual_wrist_left_oblique.png", (-0.66, -0.72, 0.58), (0, -0.05, 0.09), 38, (960, 720))
    render(RESULT_DIR / "04_dual_wrist_right_oblique.png", (0.66, -0.72, 0.58), (0, -0.05, 0.09), 38, (960, 720))
    render(RESULT_DIR / "05_top_context_and_occlusion.png", (0, -0.10, 1.28), (0, 0.05, 0.0), 39, (960, 720))

    # Canonical close-ups: source right only, no background or demo.
    background.hide_render = True
    demo.hide_render = True
    right.hide_render = False
    render(RESULT_DIR / "06_mount_contact_macro.png", (0.17, 0.38, 0.02), (0, 0.052, 0), 70, (960, 720))
    render(RESULT_DIR / "07_band_module_side.png", (-0.30, -0.30, 0.02), (0, 0, 0.01), 62, (960, 720))
    render(RESULT_DIR / "08_hand_occluder_front.png", (0.0, 0.76, 0.22), (0, 0.0, 0.06), 46, (960, 720))

    # Restore convenient demo state and save again.
    right.hide_render = True
    background.hide_render = False
    demo.hide_render = False
    demo.hide_render = True
    render(RESULT_DIR / "09_background_only_reference.png", (0, -1.10, 1.18), (0, 0.08, -0.02), 32, (960, 720))
    demo.hide_render = False
    bpy.ops.wm.save_as_mainfile(filepath=str(master), compress=True)

    # Machine-readable integration contract.
    preset = {
        "asset_version": "0812_context_v1",
        "units": "metre",
        "canonical_axes": {"wrist_axis": "+Z elbow_to_hand", "outward_surface": "+Y", "lateral": "+X"},
        "action4_source": str(ACTION4),
        "action4_import_scale": 0.001,
        "mount_translation_m": [0.0, 0.082, 0.0],
        "mount_euler_xyz_rad": [-math.pi / 2, 0.0, 0.0],
        "contact_contract": {
            "contact_surface": "Action4 CAD bottom only",
            "action4_bottom_y_m": 0.0599,
            "pad_top_y_m": 0.0599,
            "pad_dimensions_m": [0.058, 0.004, 0.024],
            "nonpad_body_clearance_m": 0.004,
        },
        "render_randomisation": {
            "arm_separation_m": [0.22, 0.46], "wrist_yaw_deg": [-22, 22],
            "wrist_roll_deg": [-15, 15], "wrist_pitch_deg": [-12, 20],
            "hand_visibility_probability": 0.82, "sleeve_visibility_probability": 0.58,
            "denim_background_probability": 0.62, "grid_background_probability": 0.78,
            "partial_occlusion_target_fraction": [0.0, 0.42],
            "lighting_kelvin": [3400, 6800], "exposure_ev": [-1.0, 1.1],
            "motion_blur_shutter_fraction": [0.0, 0.35], "focal_length_mm": [20, 38],
        },
        "training_policy": "SYNTH_ONLY; test_raw_video.mp4 was used only for structural/distribution inspection; no video pixels are embedded.",
    }
    (PRESET_DIR / "context_integration_and_randomisation.json").write_text(json.dumps(preset, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    files = sorted([p for p in ROOT.rglob("*") if p.is_file() and p.name != "build_manifest.json"])
    manifest = {
        "blender": bpy.app.version_string,
        "source_video_usage": "visual structure/distribution reference only; no pixels copied",
        "action4_sha256": sha256(ACTION4),
        "files": [{"path": str(p.relative_to(ROOT)), "bytes": p.stat().st_size, "sha256": sha256(p)} for p in files],
    }
    (META_DIR / "build_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "ok", "root": str(ROOT), "files": len(files)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
