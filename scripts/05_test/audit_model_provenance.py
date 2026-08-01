#!/usr/bin/env python3
"""生成正式/研究模型的可复核来源与哈希审计。"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import urllib.request
from collections import Counter
from pathlib import Path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--output",
        type=Path,
        default=Path("data/05_test/COMPARE_B6_provenance_audit.json"),
    )
    return p.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def glb_json(path: Path) -> dict:
    with path.open("rb") as handle:
        magic, version, total_length = struct.unpack("<4sII", handle.read(12))
        if magic != b"glTF" or version != 2:
            raise ValueError(f"not GLB v2: {path}")
        chunk_length, chunk_type = struct.unpack("<II", handle.read(8))
        if chunk_type != 0x4E4F534A:
            raise ValueError(f"first GLB chunk is not JSON: {path}")
        payload = handle.read(chunk_length).rstrip(b" \t\r\n\0")
    data = json.loads(payload)
    data["_glb_total_length"] = total_length
    return data


def sketchfab_public_metadata(uid: str) -> dict:
    url = f"https://api.sketchfab.com/v3/models/{uid}"
    try:
        with urllib.request.urlopen(url, timeout=15) as response:
            data = json.load(response)
        return {
            "api_url": url,
            "uid": data.get("uid"),
            "name": data.get("name"),
            "author": (data.get("user") or {}).get("username"),
            "isDownloadable": data.get("isDownloadable"),
            "license": data.get("license"),
            "vertexCount": data.get("vertexCount"),
            "faceCount": data.get("faceCount"),
            "viewerUrl": data.get("viewerUrl"),
        }
    except Exception as exc:  # noqa: BLE001
        return {"api_url": url, "error": str(exc)}


def manifest_audit(path: Path) -> dict:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    roots = Counter()
    for row in rows:
        parts = Path(row["crop_image"]).parts
        roots["/".join(parts[:4])] += 1
    return {
        "path": str(path),
        "n": len(rows),
        "split_counts": dict(Counter(str(row.get("split")) for row in rows)),
        "source_counts": dict(Counter(str(row.get("source")) for row in rows)),
        "crop_roots": dict(roots),
        "contains_glb_path": any("glb" in row["crop_image"].lower() for row in rows),
    }


def main() -> int:
    args = parse_args()
    glb_path = Path("data/01_mesh/stages/glb_files/download")
    current_path = Path("data/01_mesh/current/models/obj_000001.ply")
    b3b_path = Path("data/04_train/corner_heatmap_v2_resnet_b3b_geo/best.pt")
    glb_weight = Path("data/04_train/corner_heatmap_v2_resnet_glb_b3style/best.pt")
    manifest = Path("data/03_network/real_corner_mix_v1/manifest.jsonl")

    gltf = glb_json(glb_path)
    mesh_extras = ((gltf.get("meshes") or [{}])[0].get("extras") or {})
    report = {
        "purpose": "0731 formal/current vs research/GLB provenance audit",
        "formal_delivery": {
            "mesh": str(current_path),
            "mesh_sha256": sha256(current_path),
            "corner_weight": str(b3b_path),
            "corner_weight_sha256": sha256(b3b_path),
            "training_manifest": manifest_audit(manifest),
            "decision": "formal delivery; no GLB path in B3b manifest",
        },
        "research_only": {
            "glb": str(glb_path),
            "glb_sha256": sha256(glb_path),
            "glb_generator": (gltf.get("asset") or {}).get("generator"),
            "glb_mesh_extras": mesh_extras,
            "corner_weight": str(glb_weight),
            "corner_weight_sha256": sha256(glb_weight),
            "decision": (
                "research only: embedded metadata identifies Hunyuan3D-2mv; "
                "official community license restricts using outputs to improve other AI models"
            ),
        },
        "sketchfab_reference": sketchfab_public_metadata("ee31b9457749484ca12642f8459175e1"),
        "license_links": {
            "hunyuan_official": "https://github.com/Tencent-Hunyuan/Hunyuan3D-2/blob/main/LICENSE",
            "hunyuan_2mv": "https://huggingface.co/tencent/Hunyuan3D-2mv/blob/main/LICENSE",
            "ultralytics": "https://www.ultralytics.com/license",
        },
        "note": "Engineering audit, not legal advice. User must confirm rights to supplied images/video.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "winner": "formal_delivery/current+B3b"}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
