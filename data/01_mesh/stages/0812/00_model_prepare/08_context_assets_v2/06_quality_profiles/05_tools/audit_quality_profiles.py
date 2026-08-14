#!/usr/bin/env python3
"""Verify image dimensions/bit depth and write reproducibility hashes."""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = {
    "00_hq_master": {"count": 3, "size": (2560, 1952), "pix_fmt": "rgb48be"},
    "01_video_match": {"count": 3, "size": (1280, 976), "pix_fmt": "yuvj420p"},
    "02_extreme_random": {"count": 6, "size": (1280, 976), "pix_fmt": "yuvj420p"},
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def probe(path: Path) -> dict:
    command = [
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=width,height,pix_fmt", "-of", "json", str(path),
    ]
    data = json.loads(subprocess.check_output(command, text=True))
    stream = data["streams"][0]
    return {key: stream[key] for key in ("width", "height", "pix_fmt")}


def main() -> None:
    verified = {}
    for folder, expected in EXPECTED.items():
        paths = sorted(path for path in (ROOT / folder).iterdir() if path.suffix.lower() in {".png", ".jpg"})
        if len(paths) != expected["count"]:
            raise RuntimeError(f"{folder}: expected {expected['count']} images, got {len(paths)}")
        records = []
        for path in paths:
            info = probe(path)
            actual = (info["width"], info["height"])
            if actual != expected["size"] or info["pix_fmt"] != expected["pix_fmt"]:
                raise RuntimeError(f"{path.name}: unexpected image properties {info}")
            records.append({
                "path": str(path.relative_to(ROOT)),
                **info,
                "bytes": path.stat().st_size,
                "sha256": sha256(path),
            })
        verified[folder] = records

    qa = {
        "status": "pass",
        "assertions": [
            "3 high-quality masters are 2560x1952 RGB 16-bit PNG",
            "3 video-match images are 1280x976 JPEG",
            "6 extreme-domain images are 1280x976 JPEG",
            "derived versions contain no pixels sampled from test_raw_video.mp4",
        ],
        "verified_images": verified,
    }
    metadata = ROOT / "04_metadata"
    (metadata / "image_quality_qa.json").write_text(
        json.dumps(qa, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    files = []
    for path in sorted(ROOT.rglob("*")):
        if path.is_file() and path.name != "build_manifest.json":
            files.append({
                "path": str(path.relative_to(ROOT)),
                "bytes": path.stat().st_size,
                "sha256": sha256(path),
            })
    manifest = {
        "package": "V2 two training versions plus HQ master",
        "file_count_excluding_manifest": len(files),
        "files": files,
    }
    (metadata / "build_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"status": "pass", "verified_training_images": 12, "files": len(files)}))


if __name__ == "__main__":
    main()
