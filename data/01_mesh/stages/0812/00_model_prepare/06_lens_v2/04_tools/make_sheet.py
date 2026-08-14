#!/usr/bin/env python3
"""Make an unmistakably labelled contact sheet from Blender renders."""

from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import sys


root = Path(sys.argv[1]).resolve()
paths = sorted(root.glob("MODEL_RENDER_*.png"))
if not paths:
    raise SystemExit("no MODEL_RENDER PNG files")
font = ImageFont.load_default(size=26)
small = ImageFont.load_default(size=18)
tiles = []
for path in paths:
    image = Image.open(path).convert("RGB")
    image.thumbnail((600, 600), Image.Resampling.LANCZOS)
    tile = Image.new("RGB", (620, 670), (24, 27, 31))
    tile.paste(image, ((620 - image.width) // 2, 8))
    draw = ImageDraw.Draw(tile)
    draw.text((16, 615), path.stem, fill=(240, 240, 240), font=small)
    draw.text((16, 642), "Rendered by Blender from the GLB", fill=(110, 215, 255), font=small)
    tiles.append(tile)
sheet = Image.new("RGB", (1860, 1430), (16, 18, 22))
draw = ImageDraw.Draw(sheet)
draw.text((24, 18), "MODEL RENDER ONLY — DJI Action 4 lens_v2", fill=(255, 255, 255), font=font)
draw.text((24, 52), "All views are rendered from the GLB. Screen planes use product-image crop textures.", fill=(160, 220, 255), font=small)
for index, tile in enumerate(tiles):
    sheet.paste(tile, ((index % 3) * 620, 90 + (index // 3) * 670))
sheet.save(root.parent / "MODEL_RENDER_contact_sheet_lens_v2.jpg", quality=95, subsampling=0)
