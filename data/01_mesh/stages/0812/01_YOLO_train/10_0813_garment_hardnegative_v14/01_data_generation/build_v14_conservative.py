#!/usr/bin/env python3
"""Create conservative V14b: V13 base plus one mined garment negative per source."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-dataset", required=True)
    parser.add_argument("--mined-dataset", required=True)
    parser.add_argument("--mined-report", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    base, mined, output = Path(args.base_dataset), Path(args.mined_dataset), Path(args.output)
    dataset = output / "dataset"
    report = json.loads(Path(args.mined_report).read_text(encoding="utf-8"))
    records = {item["scene"]: item for item in report["records"]}
    counts = {}
    selected_records = []
    for split in ("train", "val"):
        for kind in ("images", "labels"):
            destination = dataset / kind / split
            destination.mkdir(parents=True, exist_ok=True)
            for source in sorted((base / kind / split).glob("*")):
                shutil.copy2(source, destination / source.name)
        selected = sorted((mined / "images" / split).glob(f"v14_garment_hn_{split}_*_0.jpg"))
        for source in selected:
            shutil.copy2(source, dataset / "images" / split / source.name)
            label = mined / "labels" / split / f"{source.stem}.txt"
            if label.read_text(encoding="utf-8").strip():
                raise RuntimeError(f"Mined hard negative must have empty label: {label}")
            shutil.copy2(label, dataset / "labels" / split / label.name)
            selected_records.append(records[source.stem])
        images = list((dataset / "images" / split).glob("*"))
        labels = list((dataset / "labels" / split).glob("*.txt"))
        counts[split] = {
            "images": len(images),
            "labels": len(labels),
            "negative": sum(not path.read_text(encoding="utf-8").strip() for path in labels),
            "boxes": sum(len([line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]) for path in labels),
            "mined_added": len(selected),
        }
    (dataset / "dataset.yaml").write_text(
        f"path: {dataset.resolve()}\ntrain: images/train\nval: images/val\nnames:\n  0: action4\n", encoding="utf-8"
    )
    output_report = {
        "counts": counts,
        "policy": "synthetic-only conservative subset of audited V14 mined hard negatives; copy_index=0 only",
        "source_report": str(Path(args.mined_report).resolve()),
        "records": selected_records,
    }
    (output / "dataset_build_report.json").write_text(json.dumps(output_report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"counts": counts, "policy": output_report["policy"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
