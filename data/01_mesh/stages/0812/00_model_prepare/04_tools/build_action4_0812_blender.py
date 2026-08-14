#!/usr/bin/env python3
"""Build the scale-correct, self-contained Action 4 photoreal 0812 assets."""

from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

import bmesh
import bpy
from mathutils import Vector


def config_path() -> Path:
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    if len(argv) != 1:
        raise SystemExit("build_config.json required")
    return Path(argv[0]).resolve()


def bounds(objects):
    points = [obj.matrix_world @ Vector(corner) for obj in objects for corner in obj.bound_box]
    lo = Vector(tuple(min(point[index] for point in points) for index in range(3)))
    hi = Vector(tuple(max(point[index] for point in points) for index in range(3)))
    return lo, hi


def load_image(path: str, non_color: bool = False):
    result = bpy.data.images.load(str(Path(path).resolve()), check_existing=True)
    if non_color:
        result.colorspace_settings.name = "Non-Color"
    return result


def principled_material(name: str):
    material = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    material.use_nodes = True
    nodes = material.node_tree.nodes
    nodes.clear()
    output = nodes.new("ShaderNodeOutputMaterial")
    shader = nodes.new("ShaderNodeBsdfPrincipled")
    material.node_tree.links.new(shader.outputs["BSDF"], output.inputs["Surface"])
    return material, nodes, material.node_tree.links, shader


def atlas_material(name, base_image, orm_image, normal_image, roughness_bias=0.0, coat=0.08):
    material, nodes, links, shader = principled_material(name)
    base = nodes.new("ShaderNodeTexImage"); base.name = "BaseColor_4K"; base.image = base_image
    orm = nodes.new("ShaderNodeTexImage"); orm.name = "ORM_4K"; orm.image = orm_image
    split = nodes.new("ShaderNodeSeparateColor")
    normal_texture = nodes.new("ShaderNodeTexImage"); normal_texture.name = "Normal_4K"; normal_texture.image = normal_image
    normal = nodes.new("ShaderNodeNormalMap"); normal.inputs["Strength"].default_value = 0.34
    links.new(base.outputs["Color"], shader.inputs["Base Color"])
    links.new(orm.outputs["Color"], split.inputs["Color"])
    links.new(split.outputs["Green"], shader.inputs["Roughness"])
    links.new(split.outputs["Blue"], shader.inputs["Metallic"])
    links.new(normal_texture.outputs["Color"], normal.inputs["Color"])
    links.new(normal.outputs["Normal"], shader.inputs["Normal"])
    shader.inputs["Roughness"].default_value = 0.56 + roughness_bias
    shader.inputs["IOR"].default_value = 1.46
    shader.inputs["Coat Weight"].default_value = coat
    shader.inputs["Coat Roughness"].default_value = 0.22
    material["pbr_contract"] = "embedded 4K baseColor + ORM + tangent normal"
    return material


def simple_material(name, color, metallic, roughness, coat=0.0, transmission=0.0, ior=1.46, alpha=1.0):
    material, _nodes, _links, shader = principled_material(name)
    shader.inputs["Base Color"].default_value = color
    shader.inputs["Metallic"].default_value = metallic
    shader.inputs["Roughness"].default_value = roughness
    shader.inputs["Coat Weight"].default_value = coat
    shader.inputs["Coat Roughness"].default_value = max(roughness * 0.5, 0.03)
    shader.inputs["Transmission Weight"].default_value = transmission
    shader.inputs["IOR"].default_value = ior
    shader.inputs["Alpha"].default_value = alpha
    if alpha < 1.0:
        material.surface_render_method = "DITHERED"
    return material


def screen_material(name, image_value, emission):
    material, nodes, links, shader = principled_material(name)
    texture = nodes.new("ShaderNodeTexImage"); texture.name = "ScreenImage"; texture.image = image_value
    links.new(texture.outputs["Color"], shader.inputs["Base Color"])
    links.new(texture.outputs["Color"], shader.inputs["Emission Color"])
    shader.inputs["Emission Strength"].default_value = emission
    shader.inputs["Roughness"].default_value = 0.16
    shader.inputs["Coat Weight"].default_value = 0.42
    shader.inputs["Coat Roughness"].default_value = 0.065
    shader.inputs["IOR"].default_value = 1.48
    return material


def semantic_role(obj):
    value = str(obj.get("semantic_role", ""))
    if value == "FrontScreen" or obj.name == "FrontScreen":
        return "front_screen"
    if value == "RearScreen" or obj.name == "RearScreen":
        return "rear_screen"
    return value or "side_bottom_detail"


def assign(obj, material):
    obj.data.materials.clear()
    obj.data.materials.append(material)


def clean_mesh(obj):
    mesh = bmesh.new()
    mesh.from_mesh(obj.data)
    bmesh.ops.triangulate(mesh, faces=list(mesh.faces))
    bad = [face for face in mesh.faces if not math.isfinite(face.calc_area()) or face.calc_area() <= 1e-6]
    count = len(bad)
    if bad:
        bmesh.ops.delete(mesh, geom=bad, context="FACES")
    bmesh.ops.recalc_face_normals(mesh, faces=list(mesh.faces))
    mesh.to_mesh(obj.data)
    obj.data.update()
    mesh.free()
    return count


def geometry_signature(objects):
    digest = hashlib.sha256()
    for obj in sorted(objects, key=lambda item: item.name):
        digest.update(obj.name.encode("utf-8"))
        for vertex in obj.data.vertices:
            digest.update(("%.8f,%.8f,%.8f;" % tuple(vertex.co)).encode("ascii"))
        for polygon in obj.data.polygons:
            digest.update((",".join(str(index) for index in polygon.vertices) + ";").encode("ascii"))
    return digest.hexdigest()


def export_glb(objects, path):
    bpy.ops.object.select_all(action="DESELECT")
    for obj in objects:
        obj.select_set(True)
    bpy.context.view_layer.objects.active = objects[0]
    bpy.ops.export_scene.gltf(
        filepath=str(path), export_format="GLB", use_selection=True,
        export_texcoords=True, export_normals=True, export_tangents=True,
        export_materials="EXPORT", export_image_format="AUTO",
        export_yup=True, export_extras=True, export_apply=False,
    )


def main() -> int:
    config = json.loads(config_path().read_text(encoding="utf-8"))
    stage = Path(config["stage"])
    textures = config["textures"]
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.import_scene.gltf(filepath=config["source_glb"])
    objects = [obj for obj in bpy.data.objects if obj.type == "MESH"]
    if len(objects) != 34:
        raise RuntimeError(f"expected 34 meshes, got {len(objects)}")
    before_lo, before_hi = bounds(objects)
    target = Vector(config["target_extents_mm"])
    if any(abs((before_hi - before_lo)[index] - target[index]) > 2e-4 for index in range(3)):
        raise RuntimeError(f"source violates canonical dimensions: {tuple(before_hi - before_lo)}")

    removed = {obj.name: clean_mesh(obj) for obj in objects}
    base = load_image(textures["body_basecolor"])
    orm = load_image(textures["body_orm"], True)
    normal = load_image(textures["body_normal"], True)
    polymer = atlas_material("A4_0812_BlackPolymer", base, orm, normal, 0.02, 0.07)
    controls = atlas_material("A4_0812_RubberControls", base, orm, normal, 0.10, 0.02)
    details = atlas_material("A4_0812_AtlasDetails", base, orm, normal, -0.03, 0.10)
    ring = simple_material("A4_0812_AnodizedLensRing", (0.027, 0.031, 0.034, 1), 0.72, 0.23, 0.22)
    glass_outer = simple_material("A4_0812_LensGlassOuter", (0.006, 0.019, 0.026, 1), 0.03, 0.055, 0.62, 0.62, 1.52, 0.32)
    glass_inner = simple_material("A4_0812_LensGlassInner", (0.006, 0.033, 0.045, 1), 0.08, 0.11, 0.44, 0.34, 1.61, 0.54)
    lens_optics = atlas_material("A4_0812_LensOptics", base, orm, normal, -0.22, 0.46)
    silk = simple_material("A4_0812_LensSilk", (0.36, 0.34, 0.23, 1), 0.58, 0.24, 0.12)

    roles = {}
    for obj in objects:
        role = semantic_role(obj)
        roles[obj.name] = role
        obj["semantic_role"] = role
        obj["canonical_unit"] = "millimetre-valued coordinates"
        obj["canonical_front"] = "-Y"
        if role in {"body_shell", "front_shell", "rear_frame", "front_screen_frame"}:
            material = polymer
        elif role == "controls":
            material = controls
        elif role == "lens_ring":
            material = ring
        elif role == "lens_silk":
            material = silk
        elif role == "lens_glass":
            if obj.name in {"GLASS", "JISHEN_024"}:
                material = glass_outer
            elif obj.name in {"JISHEN_025", "lens01"}:
                material = glass_inner
            else:
                material = lens_optics
        elif role in {"front_screen", "rear_screen"}:
            continue
        else:
            material = details
        assign(obj, material)

    front = bpy.data.objects.get("FrontScreen")
    rear = bpy.data.objects.get("RearScreen")
    if front is None or rear is None:
        raise RuntimeError("editable screen meshes are missing")
    signature = geometry_signature(objects)
    outputs = {}

    front_on = screen_material("A4_0812_FrontScreenOn", load_image(textures["screen_front_on"]), 0.36)
    rear_on = screen_material("A4_0812_RearScreenOn", load_image(textures["screen_rear_on"]), 0.42)
    assign(front, front_on); assign(rear, rear_on)
    front["screen_mode"] = "on"; rear["screen_mode"] = "on"
    bpy.ops.file.pack_all()
    master = stage / "01_model/action4_photoreal_0812_master.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(master))
    screen_on = stage / "01_model/action4_photoreal_0812_screen_on.glb"
    export_glb(objects, screen_on)
    outputs["primary_screen_on"] = str(screen_on.relative_to(stage))

    front_off = screen_material("A4_0812_FrontScreenOff", load_image(textures["screen_front_off"]), 0.004)
    rear_off = screen_material("A4_0812_RearScreenOff", load_image(textures["screen_rear_off"]), 0.004)
    assign(front, front_off); assign(rear, rear_off)
    front["screen_mode"] = "off"; rear["screen_mode"] = "off"
    if geometry_signature(objects) != signature:
        raise RuntimeError("screen mode changed geometry")
    screen_off = stage / "01_model/action4_photoreal_0812_screen_off.glb"
    export_glb(objects, screen_off)
    outputs["domain_variant_screen_off"] = str(screen_off.relative_to(stage))

    lo, hi = bounds(objects)
    report = {
        "status": "BUILT_PENDING_REIMPORT_QA",
        "source": config["source_glb"],
        "blender_version": bpy.app.version_string,
        "object_count": len(objects),
        "bounds_mm": [list(lo), list(hi)],
        "extents_mm": list(hi - lo),
        "geometry_signature_sha256": signature,
        "degenerate_faces_removed": removed,
        "degenerate_faces_removed_total": sum(removed.values()),
        "roles": roles,
        "outputs": outputs,
        "editable_master": str(master.relative_to(stage)),
    }
    (stage / "03_metadata/build_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
