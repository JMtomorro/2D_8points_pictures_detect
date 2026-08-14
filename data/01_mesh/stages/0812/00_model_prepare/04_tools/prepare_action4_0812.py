#!/usr/bin/env python3
"""Prepare and finalize the self-contained Action 4 0812 asset package."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance


ROOT = Path("/home/sjm/桌面/3D_rebuild/3D-VISION_project")
R2 = ROOT / "data/01_mesh/stages/action4_photoreal_r2"
RAW = ROOT / "data/00_raw/3D_rebuild_for_compute/3D_rebuild/selected_inputs"
CURRENT = ROOT / "data/01_mesh/current/models"
HERE = Path(__file__).resolve().parent


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def rgba_resized(path: Path, size: tuple[int, int]) -> Image.Image:
    return Image.open(path).convert("RGBA").resize(size, Image.Resampling.LANCZOS)


def prepare(output: Path) -> None:
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"refusing to overwrite non-empty output: {output}")
    for name in ("00_source_refs", "01_model", "02_textures", "03_metadata", "04_tools", "05_result/angles"):
        (output / name).mkdir(parents=True, exist_ok=True)

    source_embedded = R2 / "lineage/source_embedded_images"
    base_src = source_embedded / "AC203_SP_0530_jishen_BaseColor.png"
    orm_src = source_embedded / "AC203_SP_0530_jishen_AO-AC203_SP_0530_jishen_Roughness-AC203_SP.png"
    normal_src = R2 / "textures/body_normal.png"
    tex = output / "02_textures"

    base = np.asarray(rgba_resized(base_src, (4096, 4096)), dtype=np.uint8).copy()
    occupied = (base[:, :, 3] > 0) & (base[:, :, :3].max(axis=2) > 2)
    calibrated = base[:, :, :3].astype(np.float32)
    calibrated[occupied] = np.clip(calibrated[occupied] * 1.06 + 1.5, 0, 255)
    base[:, :, :3] = calibrated.astype(np.uint8)
    Image.fromarray(base, "RGBA").save(tex / "body_basecolor_4k.png", optimize=True)
    del base, calibrated, occupied
    gc.collect()

    orm = np.asarray(rgba_resized(orm_src, (4096, 4096)), dtype=np.uint8)
    ao = orm[:, :, 0]
    roughness = np.clip(orm[:, :, 1].astype(np.float32) * 0.55 + 82.0, 102, 210).astype(np.uint8)
    metallic = np.zeros_like(roughness)
    packed = np.dstack((ao, roughness, metallic, np.full_like(ao, 255)))
    Image.fromarray(packed, "RGBA").save(tex / "body_orm_4k.png", optimize=True)
    del orm, ao, roughness, metallic, packed
    gc.collect()

    # A 2K tangent normal map already exceeds the useful detail at target-video
    # object sizes; keeping it 2K also avoids needlessly inflating the GLB.
    source_normal = rgba_resized(normal_src, (2048, 2048)).convert("RGB")
    flat = Image.new("RGB", source_normal.size, (128, 128, 255))
    subtle_normal = Image.blend(flat, source_normal, 0.16)
    subtle_normal.save(tex / "body_normal_4k.png", optimize=True)

    front_ref = Image.open(RAW / "view_01_front.png").convert("RGB")
    rear_ref = Image.open(RAW / "view_05_back.png").convert("RGB")
    front_on = front_ref.crop((230, 145, 520, 470)).resize((1024, 1152), Image.Resampling.LANCZOS)
    rear_on = rear_ref.crop((210, 122, 818, 480)).resize((2048, 1200), Image.Resampling.LANCZOS)
    front_on = ImageEnhance.Contrast(front_on).enhance(1.03)
    rear_on = ImageEnhance.Contrast(rear_on).enhance(1.03)
    front_on.save(tex / "screen_front_on.png", optimize=True)
    rear_on.save(tex / "screen_rear_on.png", optimize=True)
    rgba_resized(R2 / "textures/screen_front_dark.png", (1024, 1152)).convert("RGB").save(
        tex / "screen_front_off.png", optimize=True
    )
    rgba_resized(R2 / "textures/screen_rear_dark.png", (2048, 1200)).convert("RGB").save(
        tex / "screen_rear_off.png", optimize=True
    )

    for name in ("obj_000001.ply", "models_info.json", "bbox_corners_mm.json"):
        shutil.copy2(CURRENT / name, output / "01_model" / name)
    shutil.copy2(RAW / "MANIFEST.json", output / "00_source_refs/input_selection_manifest.json")
    shutil.copy2(HERE / "build_action4_0812_blender.py", output / "04_tools/build_action4_0812_blender.py")
    shutil.copy2(HERE / "render_action4_0812_blender.py", output / "04_tools/render_action4_0812_blender.py")

    inputs = [
        R2 / "models/action4_photoreal_r2.glb",
        base_src,
        orm_src,
        normal_src,
        RAW / "view_01_front.png",
        RAW / "view_05_back.png",
    ]
    write_json(output / "00_source_refs/source_lineage.json", {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "target": "DJI Osmo Action 4",
        "geometry_source": str(inputs[0]),
        "reference_policy": "product/reference images only; test_raw_video pixels are not baked into geometry or textures",
        "screen_crops_xyxy": {
            "front": {"source": str(inputs[4]), "box": [230, 145, 520, 470]},
            "rear": {"source": str(inputs[5]), "box": [210, 122, 818, 480]},
        },
        "input_sha256": {str(path.relative_to(ROOT)): sha256(path) for path in inputs},
        "rights": "Internal research/evaluation asset. Upstream online-model redistribution rights are not established.",
    })

    config = {
        "stage": str(output.resolve()),
        "source_glb": str((R2 / "models/action4_photoreal_r2.glb").resolve()),
        "target_extents_mm": [70.5, 32.8, 44.2],
        "textures": {
            "body_basecolor": str((tex / "body_basecolor_4k.png").resolve()),
            "body_orm": str((tex / "body_orm_4k.png").resolve()),
            "body_normal": str((tex / "body_normal_4k.png").resolve()),
            "screen_front_on": str((tex / "screen_front_on.png").resolve()),
            "screen_rear_on": str((tex / "screen_rear_on.png").resolve()),
            "screen_front_off": str((tex / "screen_front_off.png").resolve()),
            "screen_rear_off": str((tex / "screen_rear_off.png").resolve()),
        },
    }
    write_json(output / "03_metadata/build_config.json", config)


def contact_sheet(output: Path) -> None:
    angles = output / "05_result/angles"
    order = ["front", "front_left", "left", "back_left", "back", "back_right", "right", "front_right", "top", "bottom"]
    tiles = []
    for name in order:
        path = angles / f"{name}.png"
        if not path.is_file():
            continue
        image = Image.open(path).convert("RGB")
        image.thumbnail((520, 520), Image.Resampling.LANCZOS)
        tile = Image.new("RGB", (540, 565), (30, 32, 35))
        tile.paste(image, ((540 - image.width) // 2, 10))
        ImageDraw.Draw(tile).text((16, 535), name, fill=(235, 235, 235))
        tiles.append(tile)
    if not tiles:
        raise RuntimeError("no angle renders found")
    cols = 5
    rows = (len(tiles) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * 540, rows * 565), (22, 24, 27))
    for index, tile in enumerate(tiles):
        sheet.paste(tile, ((index % cols) * 540, (index // cols) * 565))
    sheet.save(output / "05_result/action4_photoreal_0812_contact_sheet.jpg", quality=94, subsampling=0)


def finalize(output: Path) -> None:
    contact_sheet(output)
    expected = [
        output / "01_model/action4_photoreal_0812_master.blend",
        output / "01_model/action4_photoreal_0812_screen_on.glb",
        output / "01_model/action4_photoreal_0812_screen_off.glb",
        output / "03_metadata/build_report.json",
        output / "03_metadata/reimport_screen_on.json",
        output / "05_result/action4_photoreal_0812_contact_sheet.jpg",
    ]
    missing = [str(path) for path in expected if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"missing deliverables: {missing}")
    report = json.loads((output / "03_metadata/build_report.json").read_text(encoding="utf-8"))
    audit = json.loads((output / "03_metadata/reimport_screen_on.json").read_text(encoding="utf-8"))
    target = [70.5, 32.8, 44.2]
    checks = {
        "object_count_34": audit.get("object_count") == 34,
        "dimensions_within_0.01mm": all(abs(float(a) - b) <= 0.01 for a, b in zip(audit.get("extents", []), target)),
        "materials_present": int(audit.get("material_count", 0)) >= 8,
        "embedded_images_present": int(audit.get("image_count", 0)) >= 5,
        "zero_area_triangles_0": audit.get("totals", {}).get("zero_area_triangles") == 0,
        "loose_vertices_0": audit.get("totals", {}).get("loose_vertices") == 0,
        "nonfinite_vertices_0": audit.get("totals", {}).get("nonfinite_vertices") == 0,
        "all_meshes_have_uv": all(bool(item.get("uv_layers")) for item in audit.get("objects", [])),
        "no_negative_scale": all(not item.get("negative_scale") for item in audit.get("objects", [])),
    }
    audit["qa_checks"] = checks
    audit["all_pass"] = all(checks.values())
    audit["source"] = "01_model/action4_photoreal_0812_screen_on.glb"
    write_json(output / "03_metadata/reimport_screen_on.json", audit)
    off_audit_path = output / "03_metadata/reimport_screen_off.json"
    off_audit = json.loads(off_audit_path.read_text(encoding="utf-8"))
    off_audit["source"] = "01_model/action4_photoreal_0812_screen_off.glb"
    write_json(off_audit_path, off_audit)
    build_config_path = output / "03_metadata/build_config.json"
    build_config = json.loads(build_config_path.read_text(encoding="utf-8"))
    build_config["stage"] = "."
    build_config["textures"] = {
        key: f"02_textures/{Path(value).name}" for key, value in build_config["textures"].items()
    }
    write_json(build_config_path, build_config)
    render_manifest_path = output / "05_result/angles/render_manifest.json"
    render_manifest = json.loads(render_manifest_path.read_text(encoding="utf-8"))
    render_manifest["asset"] = "01_model/action4_photoreal_0812_screen_on.glb"
    write_json(render_manifest_path, render_manifest)
    write_json(output / "03_metadata/delivery_manifest.json", {
        "status": "PASS" if audit.get("all_pass") else "FAIL",
        "primary_model": "01_model/action4_photoreal_0812_screen_on.glb",
        "domain_variant": "01_model/action4_photoreal_0812_screen_off.glb",
        "editable_master": "01_model/action4_photoreal_0812_master.blend",
        "bop_geometry": "01_model/obj_000001.ply",
        "canonical_contract": {"unit": "mm", "extents_xyz": [70.5, 32.8, 44.2], "front": "-Y", "up": "+Z", "right": "+X"},
        "object_count": report.get("object_count"),
        "geometry_signature_sha256": report.get("geometry_signature_sha256"),
        "qa": audit,
        "recommended_use": "Randomly sample screen_on/off for synthetic RGB; keep obj_000001.ply and bbox_corners_mm.json for the frozen pose/corner contract.",
    })
    (output / "README.md").write_text(
        "# DJI Action 4 · photoreal 0812\n\n"
        "主模型：`01_model/action4_photoreal_0812_screen_on.glb`；关屏域变体："
        "`01_model/action4_photoreal_0812_screen_off.glb`；可编辑工程："
        "`01_model/action4_photoreal_0812_master.blend`。\n\n"
        "坐标约定：毫米值坐标，尺寸 70.5 × 32.8 × 44.2 mm，前方 -Y，上方 +Z，右方 +X。"
        "YOLO/位姿合成时建议随机抽取亮屏和关屏版本，并继续使用 `obj_000001.ply`、"
        "`bbox_corners_mm.json` 保持八角点定义不变。\n\n"
        "验收图在 `05_result/`；构建、回导审计、血缘和校验和在 `03_metadata/`。"
        "该资产继承网上模型源，仅用于内部科研/考核，未确认二次分发权。\n",
        encoding="utf-8",
    )
    files = sorted(path for path in output.rglob("*") if path.is_file() and path.name != "SHA256SUMS")
    checksum_text = "".join(f"{sha256(path)}  {path.relative_to(output)}\n" for path in files)
    (output / "03_metadata/SHA256SUMS").write_text(checksum_text, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--finalize", action="store_true")
    args = parser.parse_args()
    output = args.output.resolve()
    if args.finalize:
        finalize(output)
    else:
        prepare(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
