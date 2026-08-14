#!/usr/bin/env python3
"""Combine synthetic-only V3 and V7 datasets without changing pixels/labels."""
from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path


def link_or_copy(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--v3", required=True)
    parser.add_argument("--v7", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    output = Path(args.output)
    report = {"sources": {}, "policy": "synthetic-only V3+V7 union; no real pixels"}
    for source_name, root_arg in (("v3", args.v3), ("v7", args.v7)):
        root = Path(root_arg)
        source_counts = {}
        for split in ("train", "val"):
            images = sorted((root / "images" / split).glob("*.jpg"))
            source_counts[split] = len(images)
            for image in images:
                label = root / "labels" / split / f"{image.stem}.txt"
                if not label.exists():
                    raise FileNotFoundError(label)
                stem = f"{source_name}_{image.stem}"
                link_or_copy(image, output / "images" / split / f"{stem}.jpg")
                link_or_copy(label, output / "labels" / split / f"{stem}.txt")
        report["sources"][source_name] = source_counts
    report["totals"] = {
        split: sum(values[split] for values in report["sources"].values())
        for split in ("train", "val")
    }
    (output / "dataset.yaml").write_text(
        f"path: {output.resolve()}\ntrain: images/train\nval: images/val\nnames:\n  0: action4\n",
        encoding="utf-8",
    )
    (output / "build_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
