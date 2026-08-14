#!/usr/bin/env python3
"""Create a labelled 6x4 sheet and add image hashes to the manifest."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


root = Path(sys.argv[1]).resolve()
paths = sorted(root.glob("MODEL_RENDER_AZ*.png"))
if len(paths) != 24:
    raise SystemExit(f"expected 24 images, got {len(paths)}")
font = ImageFont.load_default(size=18)
title_font = ImageFont.load_default(size=24)
tile_size = 320
label_height = 32
header_height = 62
sheet = Image.new("RGB", (tile_size * 6, header_height + (tile_size + label_height) * 4), (17, 19, 23))
draw = ImageDraw.Draw(sheet)
draw.text((18, 10), "MODEL RENDER ONLY - lens_v2 24-view turntable", fill=(245, 245, 245), font=title_font)
draw.text((18, 38), "AZ000=front, AZ090=right, AZ180=back, AZ270=left", fill=(120, 215, 255), font=font)
hashes = {}
for index, path in enumerate(paths):
    image = Image.open(path).convert("RGB")
    image.thumbnail((tile_size, tile_size), Image.Resampling.LANCZOS)
    x = (index % 6) * tile_size
    y = header_height + (index // 6) * (tile_size + label_height)
    sheet.paste(image, (x + (tile_size - image.width) // 2, y + (tile_size - image.height) // 2))
    draw.text((x + 8, y + tile_size + 5), path.stem.replace("MODEL_RENDER_", ""), fill=(235, 235, 235), font=font)
    hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
sheet_path = root.parent / "MODEL_RENDER_turntable_24_contact_sheet.jpg"
sheet.save(sheet_path, quality=95, subsampling=0)
manifest_path = root / "MODEL_RENDER_turntable_24_manifest.json"
manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
manifest["image_sha256"] = hashes
manifest["contact_sheet"] = "../" + sheet_path.name
manifest["contact_sheet_sha256"] = hashlib.sha256(sheet_path.read_bytes()).hexdigest()
manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
checksum_files = paths + [manifest_path, sheet_path]
lines = []
for path in checksum_files:
    relative = path.relative_to(root) if path.is_relative_to(root) else Path("..") / path.name
    lines.append(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {relative}\n")
(root / "SHA256SUMS").write_text("".join(lines), encoding="utf-8")
