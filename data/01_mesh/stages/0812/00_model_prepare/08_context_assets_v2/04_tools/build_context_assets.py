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
DENIM_TEX = ROOT / "01_models/textures/denim_twill_albedo_synth_v2.png"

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
    ramp.color_ramp.elements[0].color = tuple(max(0.0, c * 0.82) for c in color) + (1.0,)
    ramp.color_ramp.elements[1].color = tuple(min(1.0, c * 1.04) for c in color) + (1.0,)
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
        set_bsdf(bsdf, ("Subsurface Weight", "Subsurface"), 0.025)
    return mat


def denim_material(name, dark=(0.035, 0.075, 0.14), light=(0.18, 0.30, 0.46)):
    """Use a synthetic textile scan plus procedural dye/fibre variation."""
    mat = material(name, dark, 0.88)
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    bsdf = nodes.get("Principled BSDF")
    tex = nodes.new("ShaderNodeTexCoord")
    broad = nodes.new("ShaderNodeTexNoise")
    broad.inputs["Scale"].default_value = 3.2
    broad.inputs["Detail"].default_value = 3.0
    broad.inputs["Roughness"].default_value = 0.64
    ramp = nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.28
    ramp.color_ramp.elements[0].color = (0.52, 0.52, 0.52, 1.0)
    ramp.color_ramp.elements[1].position = 0.78
    ramp.color_ramp.elements[1].color = (1.0, 1.0, 1.0, 1.0)
    image_map = nodes.new("ShaderNodeMapping")
    image_map.inputs["Scale"].default_value = (3.4, 3.4, 3.4)
    image_tex = nodes.new("ShaderNodeTexImage")
    image_tex.image = bpy.data.images.load(str(DENIM_TEX), check_existing=True)
    image_tex.extension = "REPEAT"
    image_tex.interpolation = "Linear"
    dye_mix = nodes.new("ShaderNodeMixRGB")
    dye_mix.blend_type = "MULTIPLY"
    dye_mix.inputs[0].default_value = 0.32
    denim_grade = nodes.new("ShaderNodeHueSaturation")
    denim_grade.inputs["Hue"].default_value = 0.5
    denim_grade.inputs["Saturation"].default_value = 0.86
    denim_grade.inputs["Value"].default_value = 0.46
    map_a = nodes.new("ShaderNodeMapping")
    map_b = nodes.new("ShaderNodeMapping")
    map_a.inputs["Rotation"].default_value[2] = math.radians(43)
    map_b.inputs["Rotation"].default_value[2] = math.radians(-43)
    wave_a = nodes.new("ShaderNodeTexWave")
    wave_b = nodes.new("ShaderNodeTexWave")
    for wave in (wave_a, wave_b):
        wave.wave_type = "BANDS"
        wave.bands_direction = "X"
        wave.inputs["Scale"].default_value = 210.0
        wave.inputs["Distortion"].default_value = 1.8
        wave.inputs["Detail"].default_value = 2.0
        wave.inputs["Detail Scale"].default_value = 1.3
    crossed = nodes.new("ShaderNodeMixRGB")
    crossed.blend_type = "MULTIPLY"
    crossed.inputs[0].default_value = 0.68
    fine = nodes.new("ShaderNodeTexNoise")
    fine.inputs["Scale"].default_value = 310.0
    fine.inputs["Detail"].default_value = 2.0
    fibre_mix = nodes.new("ShaderNodeMixRGB")
    fibre_mix.blend_type = "MULTIPLY"
    fibre_mix.inputs[0].default_value = 0.38
    bump = nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.38
    bump.inputs["Distance"].default_value = 0.00045
    links.new(tex.outputs["Generated"], broad.inputs["Vector"])
    links.new(tex.outputs["Generated"], image_map.inputs["Vector"])
    links.new(image_map.outputs["Vector"], image_tex.inputs["Vector"])
    links.new(tex.outputs["Generated"], map_a.inputs["Vector"])
    links.new(tex.outputs["Generated"], map_b.inputs["Vector"])
    links.new(map_a.outputs["Vector"], wave_a.inputs["Vector"])
    links.new(map_b.outputs["Vector"], wave_b.inputs["Vector"])
    links.new(tex.outputs["Generated"], fine.inputs["Vector"])
    links.new(broad.outputs["Fac"], ramp.inputs["Fac"])
    links.new(image_tex.outputs["Color"], dye_mix.inputs[1])
    links.new(ramp.outputs["Color"], dye_mix.inputs[2])
    links.new(dye_mix.outputs["Color"], denim_grade.inputs["Color"])
    links.new(denim_grade.outputs["Color"], bsdf.inputs["Base Color"])
    links.new(wave_a.outputs["Color"], crossed.inputs[1])
    links.new(wave_b.outputs["Color"], crossed.inputs[2])
    links.new(crossed.outputs["Color"], fibre_mix.inputs[1])
    links.new(fine.outputs["Fac"], fibre_mix.inputs[2])
    links.new(fibre_mix.outputs["Color"], bump.inputs["Height"])
    links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    set_bsdf(bsdf, ("Sheen Weight", "Sheen"), 0.22)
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
    cuff = textured_material(name + "_band_fabric", (0.105, 0.120, 0.125), 0.87, 170.0, 0.24, 0.00045, True)
    sleeve = textured_material(name + "_sleeve", (0.025, 0.030, 0.034), 0.92, 115.0, 0.27, 0.00055, True)
    green = material(name + "_green_trim", (0.11, 0.62, 0.018), 0.38)
    white = material(name + "_module_shell", (0.40, 0.44, 0.46), 0.40)
    module_face = material(name + "_module_face", (0.54, 0.57, 0.58), 0.30)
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


def cloth_height(x, y, width, height, amplitude=0.003):
    """Deterministic low-frequency folds plus slight edge curling."""
    ripple = amplitude * (
        0.48 * math.sin(13.0 * x + 4.7 * y)
        + 0.31 * math.sin(23.0 * y - 5.0 * x + 0.8)
        + 0.18 * math.sin(37.0 * (x + y) + 1.7)
    )
    diagonal_fold = amplitude * 1.35 * math.exp(-((x + 0.65 * y - 0.06) / 0.055) ** 2)
    diagonal_fold -= amplitude * 0.85 * math.exp(-((x + 0.65 * y - 0.105) / 0.050) ** 2)
    nx, ny = abs(x) / max(width * 0.5, 1e-6), abs(y) / max(height * 0.5, 1e-6)
    edge = amplitude * 0.9 * (max(nx - 0.82, 0.0) ** 2 + max(ny - 0.82, 0.0) ** 2) * 22.0
    return ripple + diagonal_fold + edge


def cloth_panel(collection, name, width, height, loc, mat, role, nx=48, ny=36,
                amplitude=0.003, rot_z=0.0, taper=0.0):
    verts, faces = [], []
    for iy in range(ny + 1):
        fy = iy / ny
        y = (fy - 0.5) * height
        row_width = width * (1.0 - taper * (fy - 0.5))
        for ix in range(nx + 1):
            x = (ix / nx - 0.5) * row_width
            z = cloth_height(x, y, width, height, amplitude)
            verts.append((x, y, z))
    for iy in range(ny):
        for ix in range(nx):
            a = iy * (nx + 1) + ix
            b = a + 1
            c = b + nx + 1
            d = a + nx + 1
            faces.append((a, b, c, d))
    mesh = bpy.data.meshes.new(name + "_mesh")
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    collection.objects.link(obj)
    obj.location = loc
    obj.rotation_euler[2] = rot_z
    obj.data.materials.append(mat)
    solid = obj.modifiers.new("cloth_thickness", "SOLIDIFY")
    solid.thickness = 0.0018
    solid.offset = -0.25
    smooth_bevel(obj, 0.0007, 2, True)
    return tag(obj, role)


def poly_curve(collection, name, points, mat, radius=0.00075, role="background_detail", cyclic=False):
    curve = bpy.data.curves.new(name + "_curve", "CURVE")
    curve.dimensions = "3D"
    curve.resolution_u = 2
    curve.bevel_depth = radius
    curve.bevel_resolution = 2
    spline = curve.splines.new("POLY")
    spline.points.add(len(points) - 1)
    for point, co in zip(spline.points, points):
        point.co = (*co, 1.0)
    spline.use_cyclic_u = cyclic
    obj = bpy.data.objects.new(name, curve)
    collection.objects.link(obj)
    obj.data.materials.append(mat)
    return tag(obj, role)


def transformed_outline(loc, width, height, rot_z, z, inset=0.0):
    c, s = math.cos(rot_z), math.sin(rot_z)
    pts = []
    for x, y in ((-width/2+inset, -height/2+inset), (width/2-inset, -height/2+inset),
                 (width/2-inset, height/2-inset), (-width/2+inset, height/2-inset)):
        pts.append((loc[0] + c*x - s*y, loc[1] + s*x + c*y, z))
    return pts


def make_background():
    collection = bpy.data.collections.new("background_context_set_v2")
    bpy.context.scene.collection.children.link(collection)
    mat_cloth = textured_material("grid_cloth_warm_grey", (0.34, 0.36, 0.355), 0.91, 92, 0.18, 0.00028, True)
    mat_grid = material("grid_ink_charcoal", (0.030, 0.038, 0.043), 0.82)
    mat_wood = textured_material("wood_table_v2", (0.085, 0.030, 0.010), 0.64, 5.0, 0.16, 0.0012)
    mat_denim = denim_material("denim_indigo_v2", (0.010, 0.024, 0.052), (0.055, 0.105, 0.185))
    mat_denim_faded = denim_material("denim_faded_v2", (0.020, 0.040, 0.075), (0.085, 0.150, 0.235))
    mat_thread = material("denim_worn_thread", (0.14, 0.115, 0.070), 0.92)
    mat_metal = material("jacket_buttons_v2", (0.12, 0.135, 0.145), 0.27, 0.82)
    mat_black = textured_material("black_lap_fabric_v2", (0.008, 0.010, 0.013), 0.96, 135, 0.25, 0.00065, True)
    mat_card = textured_material("cardboard_v2", (0.115, 0.055, 0.022), 0.90, 45, 0.17, 0.0008)
    mat_wall = textured_material("room_wall_grey", (0.19, 0.20, 0.205), 0.93, 28, 0.08, 0.0004)

    # The real surface is a cloth grid, so the base and every ink line share
    # the same height function instead of floating as perfectly straight bars.
    grid_w, grid_h, grid_cy, grid_z = 1.20, 0.86, 0.06, -0.022
    cloth_panel(collection, "wrinkled_grid_cloth", grid_w, grid_h, (0, grid_cy, grid_z),
                mat_cloth, "background_grid_mat", 72, 54, 0.0028)
    for x_idx in range(-12, 13):
        x = x_idx * 0.05
        points = []
        for step in range(73):
            y_local = -grid_h/2 + grid_h * step/72
            z = grid_z + cloth_height(x, y_local, grid_w, grid_h, 0.0028) + 0.0012
            x_warp = x + 0.0011 * math.sin(10.0 * y_local + x_idx * 0.37)
            points.append((x_warp, grid_cy + y_local, z))
        poly_curve(collection, f"grid_v_{x_idx:+03d}", points, mat_grid, 0.00062, "background_grid_line")
    for y_idx in range(-8, 10):
        y_local = y_idx * 0.05
        points = []
        for step in range(97):
            x = -grid_w/2 + grid_w * step/96
            z = grid_z + cloth_height(x, y_local, grid_w, grid_h, 0.0028) + 0.0012
            y_warp = y_local + 0.0011 * math.sin(9.0 * x + y_idx * 0.41)
            points.append((x, grid_cy + y_warp, z))
        poly_curve(collection, f"grid_h_{y_idx:+03d}", points, mat_grid, 0.00062, "background_grid_line")

    box(collection, "wood_table", (1.58, 1.18, 0.055), (0, 0.06, -0.067), mat=mat_wood, bevel=0.008, role="background_table")
    box(collection, "room_wall_backdrop", (3.2, 0.04, 1.25), (0, 0.76, 0.45), mat=mat_wall, bevel=0.008, role="background_room")
    box(collection, "black_lap_occluder", (0.55, 0.30, 0.075), (0, -0.56, -0.012), mat=mat_black, bevel=0.035, role="background_hard_negative")
    box(collection, "left_cardboard_clutter", (0.22, 0.22, 0.25), (-0.73, 0.17, 0.05), rot=(0.08, -0.10, 0.18), mat=mat_card, bevel=0.012, role="background_clutter")
    box(collection, "left_black_clutter", (0.18, 0.34, 0.16), (-0.74, -0.20, 0.02), rot=(0.0, 0.10, -0.10), mat=mat_black, bevel=0.012, role="background_clutter")

    # Jacket panels carry real mesh displacement. Separate seams and double
    # stitch lines provide high-frequency interference similar to the video.
    torso_loc, torso_w, torso_h, z = (0.07, 0.20, 0.000), 0.44, 0.48, 0.014
    cloth_panel(collection, "denim_torso_wrinkled", torso_w, torso_h, torso_loc,
                mat_denim, "background_denim", 54, 52, 0.0062)
    poly_curve(collection, "denim_torso_outer_stitch",
               transformed_outline(torso_loc, torso_w, torso_h, 0, z, 0.010), mat_thread, 0.00065,
               "background_denim_stitch", True)
    for side in (-1, 1):
        sleeve_loc = (0.07 + side * 0.345, 0.255, 0.004)
        sleeve_rot = side * math.radians(14)
        cloth_panel(collection, f"denim_sleeve_wrinkled_{side:+d}", 0.36, 0.135, sleeve_loc,
                    mat_denim, "background_denim", 44, 18, 0.0052, sleeve_rot, 0.16 * side)
        poly_curve(collection, f"denim_sleeve_stitch_{side:+d}",
                   transformed_outline(sleeve_loc, 0.36, 0.135, sleeve_rot, z, 0.008), mat_thread,
                   0.00060, "background_denim_stitch", True)
        pocket_loc = (0.07 + side * 0.120, 0.285, 0.021)
        cloth_panel(collection, f"denim_pocket_{side:+d}", 0.112, 0.100, pocket_loc,
                    mat_denim_faded, "background_denim_detail", 18, 16, 0.0020, side * math.radians(2))
        poly_curve(collection, f"denim_pocket_stitch_{side:+d}",
                   transformed_outline(pocket_loc, 0.112, 0.100, side * math.radians(2), 0.025, 0.007),
                   mat_thread, 0.00058, "background_denim_stitch", True)
        collar_loc = (0.07 + side * 0.072, 0.446, 0.026)
        box(collection, f"denim_collar_{side:+d}", (0.145, 0.076, 0.006), collar_loc,
            rot=(0, side * math.radians(4), side * math.radians(25)), mat=mat_denim_faded,
            bevel=0.006, role="background_denim_detail")
    box(collection, "denim_center_placket", (0.032, 0.425, 0.007), (0.07, 0.19, 0.021),
        mat=mat_denim_faded, bevel=0.004, role="background_denim_detail")
    for side in (-1, 1):
        x = 0.07 + side * 0.0105
        poly_curve(collection, f"denim_placket_stitch_{side:+d}", [(x, -0.01, 0.029), (x, 0.395, 0.029)],
                   mat_thread, 0.00052, "background_denim_stitch")
    for idx in range(5):
        cylinder(collection, f"denim_button_{idx}", 0.009, 0.004, (0.07, 0.025 + idx * 0.086, 0.031),
                 mat=mat_metal, bevel=0.0005, role="background_denim_detail")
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
    scene.cycles.samples = 32
    scene.cycles.use_denoising = True
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.film_transparent = False
    scene.render.resolution_percentage = 100
    scene.render.image_settings.color_depth = "8"
    scene.render.fps = 30
    scene.view_settings.look = "AgX - Medium High Contrast"
    scene.view_settings.exposure = -0.85

    # Mild wide-angle distortion removes the perfectly rectilinear CG camera
    # look while staying far below action-camera fisheye levels.
    scene.use_nodes = True
    nodes = scene.node_tree.nodes
    links = scene.node_tree.links
    nodes.clear()
    render_layers = nodes.new("CompositorNodeRLayers")
    lens_distortion = nodes.new("CompositorNodeLensdist")
    lens_distortion.inputs["Distortion"].default_value = -0.028
    lens_distortion.inputs["Dispersion"].default_value = 0.0015
    composite = nodes.new("CompositorNodeComposite")
    links.new(render_layers.outputs["Image"], lens_distortion.inputs["Image"])
    links.new(lens_distortion.outputs["Image"], composite.inputs["Image"])

    world = bpy.data.worlds.new("neutral_studio_world")
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.055, 0.060, 0.065, 1)
    world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.055
    scene.world = world

    global NAIL
    NAIL = material("nail_keratin", (0.24, 0.105, 0.072), 0.42)
    left, left_action4 = build_wrist("wrist_left", -1.0, (0.25, 0.080, 0.038))
    right, right_action4 = build_wrist("wrist_right", 1.0, (0.29, 0.095, 0.044))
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
    cam.data.lens = 22
    cam.data.sensor_width = 36
    scene.camera = cam
    look_at(cam, (0, 0.04, 0.02))
    for name, loc, energy, size, color in (
        ("key_softbox", (-0.55, -0.40, 1.35), 110, 0.95, (1.0, 0.91, 0.82)),
        ("fill_softbox", (0.65, -0.10, 0.90), 48, 0.75, (0.78, 0.88, 1.0)),
        ("top_softbox", (0.0, 0.55, 1.40), 72, 0.85, (1.0, 1.0, 1.0)),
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

    # Video-like wide and orbit views of the posed dual-wrist scene.
    render(RESULT_DIR / "01_ego_dual_wrist_wide.png", (0, -1.10, 0.93), (0, 0.05, 0.015), 22, (960, 720))
    render(RESULT_DIR / "02_ego_dual_wrist_close.png", (0, -0.82, 0.70), (0, -0.04, 0.08), 28, (960, 720))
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
    render(RESULT_DIR / "10_denim_grid_interference_close.png", (0.0, -0.38, 0.77), (0.07, 0.24, 0.005), 46, (960, 720))
    render(RESULT_DIR / "11_grid_wrinkle_oblique.png", (0.50, -0.48, 0.24), (0.10, 0.02, -0.018), 52, (960, 720))
    demo.hide_render = False
    bpy.ops.file.pack_all()
    bpy.ops.wm.save_as_mainfile(filepath=str(master), compress=True)

    # Machine-readable integration contract.
    preset = {
        "asset_version": "0812_context_v2_denim_grid_realism",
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
            "lighting_kelvin": [3400, 6800], "exposure_ev": [-1.7, 0.35],
            "motion_blur_shutter_fraction": [0.0, 0.35], "focal_length_mm": [20, 38],
            "grid_cloth_wrinkle_amplitude_m": [0.0005, 0.0055],
            "denim_fold_amplitude_m": [0.0015, 0.0090],
            "preview_lens_distortion": -0.028,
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
