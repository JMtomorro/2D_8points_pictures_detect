#!/usr/bin/env python3
"""Improve only the optical materials of the verified Action 4 0812 GLBs."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import bpy


LENS_OBJECTS = {
    "GLASS": "outer_cover",
    "JISHEN_024": "inner_element_green",
    "JISHEN_025": "front_element",
    "JISHEN_026": "inner_element_blue",
    "JISHEN_027": "inner_element_green",
    "JISHEN_028": "inner_element_deep",
    "lens01": "front_element",
    "lens02": "inner_element_blue",
    "lens03": "inner_element_deep",
}


def arguments():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    if len(argv) != 2:
        raise SystemExit("SOURCE_DIR OUTPUT_DIR required")
    return Path(argv[0]).resolve(), Path(argv[1]).resolve()


def geometry_signature(objects):
    digest = hashlib.sha256()
    for obj in sorted(objects, key=lambda item: item.name):
        digest.update(obj.name.encode("utf-8"))
        for vertex in obj.data.vertices:
            digest.update(("%.8f,%.8f,%.8f;" % tuple(vertex.co)).encode("ascii"))
        for polygon in obj.data.polygons:
            digest.update((",".join(str(index) for index in polygon.vertices) + ";").encode("ascii"))
    return digest.hexdigest()


def optical_material(name, color, roughness, transmission, coat, thin_film_nm, film_ior, specular=0.52, metallic=0.04, alpha=1.0):
    material = bpy.data.materials.new(name)
    material.use_nodes = True
    material.diffuse_color = (*color, alpha)
    shader = material.node_tree.nodes.get("Principled BSDF")
    shader.inputs["Base Color"].default_value = (*color, 1.0)
    shader.inputs["Metallic"].default_value = metallic
    shader.inputs["Roughness"].default_value = roughness
    shader.inputs["IOR"].default_value = 1.52
    shader.inputs["Specular IOR Level"].default_value = specular
    shader.inputs["Specular Tint"].default_value = (0.20, 0.42, 0.52, 1.0)
    shader.inputs["Transmission Weight"].default_value = transmission
    shader.inputs["Coat Weight"].default_value = coat
    shader.inputs["Coat Roughness"].default_value = max(0.012, roughness * 0.58)
    shader.inputs["Coat IOR"].default_value = 1.46
    shader.inputs["Coat Tint"].default_value = (0.22, 0.50, 0.58, 1.0)
    shader.inputs["Thin Film Thickness"].default_value = thin_film_nm
    shader.inputs["Thin Film IOR"].default_value = film_ior
    shader.inputs["Alpha"].default_value = alpha
    if alpha < 1.0:
        material.surface_render_method = "DITHERED"
    material["optical_role"] = name
    material["lens_v2_contract"] = "dark optical glass + AR thin-film + layered roughness"
    return material


def anodized_ring(name):
    material = bpy.data.materials.new(name)
    material.use_nodes = True
    shader = material.node_tree.nodes.get("Principled BSDF")
    shader.inputs["Base Color"].default_value = (0.010, 0.014, 0.017, 1.0)
    shader.inputs["Metallic"].default_value = 0.82
    shader.inputs["Roughness"].default_value = 0.235
    shader.inputs["Anisotropic"].default_value = 0.22
    shader.inputs["Coat Weight"].default_value = 0.20
    shader.inputs["Coat Roughness"].default_value = 0.11
    return material


def bronze_silk(name):
    material = bpy.data.materials.new(name)
    material.use_nodes = True
    shader = material.node_tree.nodes.get("Principled BSDF")
    shader.inputs["Base Color"].default_value = (0.16, 0.125, 0.052, 1.0)
    shader.inputs["Metallic"].default_value = 0.78
    shader.inputs["Roughness"].default_value = 0.26
    shader.inputs["Coat Weight"].default_value = 0.18
    shader.inputs["Coat Roughness"].default_value = 0.12
    return material


def assign(obj, material):
    obj.data.materials.clear()
    obj.data.materials.append(material)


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


def enhance(source, output, save_master=False):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.import_scene.gltf(filepath=str(source))
    objects = [obj for obj in bpy.data.objects if obj.type == "MESH"]
    before = geometry_signature(objects)
    materials = {
        # Low transmission remains stable in Blender, glTF viewers and HCCEPose.
        "outer_cover": optical_material("A4_LensV2_Outer_AR", (0.010, 0.040, 0.055), 0.022, 0.0, 0.98, 380.0, 1.38, 0.72, 0.02, 0.065),
        "front_element": optical_material("A4_LensV2_FrontElement", (0.009, 0.038, 0.064), 0.036, 0.0, 0.78, 445.0, 1.42, 0.62, 0.03, 0.38),
        "inner_element_blue": optical_material("A4_LensV2_InnerBlue", (0.006, 0.028, 0.080), 0.050, 0.0, 0.60, 315.0, 1.37, 0.58, 0.02, 0.55),
        "inner_element_green": optical_material("A4_LensV2_InnerGreen", (0.006, 0.062, 0.040), 0.060, 0.0, 0.52, 520.0, 1.41, 0.54, 0.02, 0.48),
        "inner_element_deep": optical_material("A4_LensV2_DeepElement", (0.003, 0.012, 0.020), 0.080, 0.0, 0.38, 285.0, 1.35, 0.48, 0.02, 1.0),
    }
    ring = anodized_ring("A4_LensV2_AnodizedRing")
    silk = bronze_silk("A4_LensV2_BronzeSilk")
    changed = {}
    for obj in objects:
        if obj.name in LENS_OBJECTS:
            role = LENS_OBJECTS[obj.name]
            old = [item.name for item in obj.data.materials]
            assign(obj, materials[role])
            obj["lens_v2_role"] = role
            changed[obj.name] = {"old_materials": old, "new_material": materials[role].name}
        elif str(obj.get("semantic_role", "")) == "lens_ring":
            old = [item.name for item in obj.data.materials]
            assign(obj, ring)
            changed[obj.name] = {"old_materials": old, "new_material": ring.name}
        elif str(obj.get("semantic_role", "")) == "lens_silk":
            old = [item.name for item in obj.data.materials]
            assign(obj, silk)
            changed[obj.name] = {"old_materials": old, "new_material": silk.name}
    after = geometry_signature(objects)
    if before != after:
        raise RuntimeError("lens material edit changed geometry")
    if save_master:
        bpy.ops.file.pack_all()
        bpy.ops.wm.save_as_mainfile(filepath=str(output.with_suffix(".blend")))
    export_glb(objects, output)
    return {
        "source": str(source), "output": str(output), "object_count": len(objects),
        "geometry_signature_before": before, "geometry_signature_after": after,
        "geometry_unchanged": before == after, "changed_objects": changed,
    }


def main():
    source_dir, output_dir = arguments()
    output_dir.mkdir(parents=True, exist_ok=True)
    on = enhance(source_dir / "action4_photoreal_0812_screen_on.glb", output_dir / "action4_photoreal_0812_lens_v2_screen_on.glb", True)
    off = enhance(source_dir / "action4_photoreal_0812_screen_off.glb", output_dir / "action4_photoreal_0812_lens_v2_screen_off.glb")
    (output_dir.parent / "03_metadata/build_lens_v2_report.json").write_text(
        json.dumps({"status": "BUILT", "screen_on": on, "screen_off": off}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
