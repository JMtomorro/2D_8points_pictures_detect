#!/usr/bin/env python3
"""Finalize lens_v2 QA, provenance and checksums."""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path


root = Path(sys.argv[1]).resolve()
audit_path = root / "03_metadata/reimport_lens_v2_screen_on.json"
audit = json.loads(audit_path.read_text(encoding="utf-8"))
target = [70.5, 32.8, 44.2]
checks = {
    "object_count_34": audit.get("object_count") == 34,
    "dimensions_within_0.01mm": all(abs(float(a) - b) <= 0.01 for a, b in zip(audit.get("extents", []), target)),
    "triangles_50913": audit.get("totals", {}).get("triangles") == 50913,
    "zero_area_triangles_0": audit.get("totals", {}).get("zero_area_triangles") == 0,
    "loose_vertices_0": audit.get("totals", {}).get("loose_vertices") == 0,
    "nonfinite_vertices_0": audit.get("totals", {}).get("nonfinite_vertices") == 0,
    "all_meshes_have_uv": all(bool(item.get("uv_layers")) for item in audit.get("objects", [])),
    "no_negative_scale": all(not item.get("negative_scale") for item in audit.get("objects", [])),
}
audit["source"] = "01_model/action4_photoreal_0812_lens_v2_screen_on.glb"
audit["qa_checks"] = checks
audit["all_pass"] = all(checks.values())
audit_path.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

off_path = root / "03_metadata/reimport_lens_v2_screen_off.json"
off = json.loads(off_path.read_text(encoding="utf-8"))
off["source"] = "01_model/action4_photoreal_0812_lens_v2_screen_off.glb"
off_path.write_text(json.dumps(off, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

report_path = root / "03_metadata/build_lens_v2_report.json"
report = json.loads(report_path.read_text(encoding="utf-8"))
for mode in ("screen_on", "screen_off"):
    entry = report[mode]
    entry["source"] = "../01_model/action4_photoreal_0812_" + ("screen_on.glb" if mode == "screen_on" else "screen_off.glb")
    entry["output"] = "01_model/action4_photoreal_0812_lens_v2_" + ("screen_on.glb" if mode == "screen_on" else "screen_off.glb")
report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

model = root / "01_model/action4_photoreal_0812_lens_v2_screen_on.glb"
digest = hashlib.sha256(model.read_bytes()).hexdigest()
manifest_path = root / "05_result/model_renders/MODEL_RENDER_manifest.json"
render_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
if render_manifest["asset_sha256"] != digest:
    raise RuntimeError("render manifest does not match final GLB")

(root / "RENDER_ORIGIN.md").write_text(
    "# 图片来源说明\n\n"
    "## 确定为三维模型渲染的图片\n\n"
    "- 本目录 `05_result/model_renders/MODEL_RENDER_*.png`：全部由 Blender 回导 "
    "`action4_photoreal_0812_lens_v2_screen_on.glb` 后从不同相机方向渲染。\n"
    "- 本目录 `05_result/MODEL_RENDER_contact_sheet_lens_v2.jpg`：仅由上述模型渲染 PNG 拼接。\n"
    "- 上一级 `05_result/angles/*.png`：全部由 Blender 回导原 0812 GLB 后渲染。\n"
    "- 上一级 `05_result/action4_photoreal_0812_contact_sheet.jpg`：仅由上一级十张模型渲染图拼接。\n\n"
    "每张新版 PNG 的文件名带 `MODEL_RENDER`。`MODEL_RENDER_manifest.json` 记录了 GLB SHA-256、"
    "Blender 版本、相机方向和声明，可验证它们不是直接复制的产品照片。\n\n"
    "## 图中哪些局部来自二维参考\n\n"
    "亮屏模型的前后屏幕矩形使用产品图裁剪作为屏幕材质；机身轮廓、镜头、按键、透视、遮挡、"
    "光照和整张图像均来自三维场景渲染。`00_source_refs` 与 `02_textures` 是输入/材质，不是验收截图。\n",
    encoding="utf-8",
)

(root / "README.md").write_text(
    "# Action 4 lens_v2\n\n"
    "此版本只增强镜头相关材质，未编辑几何、尺度、UV、屏幕位置或八角点定义。"
    "主模型为 `01_model/action4_photoreal_0812_lens_v2_screen_on.glb`，关屏域变体为 "
    "`01_model/action4_photoreal_0812_lens_v2_screen_off.glb`，可编辑工程为 "
    "`01_model/action4_photoreal_0812_lens_v2_screen_on.blend`。\n\n"
    "镜头增强包括：暗色多层光学玻璃、蓝绿 AR 镀膜、不同深度镜组粗糙度、低反射外盖片、"
    "阳极氧化镜头圈和暗青铜丝印。推荐用亮屏/关屏模型随机化合成训练。\n\n"
    "截图来源请看 `RENDER_ORIGIN.md`；质量结果请看 `03_metadata/delivery_lens_v2.json`。\n",
    encoding="utf-8",
)

delivery = {
    "status": "PASS" if audit["all_pass"] else "FAIL",
    "primary_model": "01_model/action4_photoreal_0812_lens_v2_screen_on.glb",
    "primary_sha256": digest,
    "screen_off_variant": "01_model/action4_photoreal_0812_lens_v2_screen_off.glb",
    "editable_master": "01_model/action4_photoreal_0812_lens_v2_screen_on.blend",
    "scope": "lens materials only; geometry/scale/UV/corner contract unchanged",
    "canonical_contract": {"unit": "mm", "extents_xyz": target, "front": "-Y", "up": "+Z", "right": "+X"},
    "qa": {"extents": audit["extents"], "object_count": audit["object_count"], "totals": audit["totals"], "checks": checks},
    "render_provenance": "05_result/model_renders/MODEL_RENDER_manifest.json",
}
(root / "03_metadata/delivery_lens_v2.json").write_text(json.dumps(delivery, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

files = sorted(path for path in root.rglob("*") if path.is_file() and path.name != "SHA256SUMS")
lines = []
for path in files:
    lines.append(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.relative_to(root)}\n")
(root / "03_metadata/SHA256SUMS").write_text("".join(lines), encoding="utf-8")
