#!/usr/bin/env python3
"""Audit every V14 dataset image against synthetic scene/derivation records."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--v10-manifest", required=True)
    parser.add_argument("--v13-manifest", required=True)
    parser.add_argument("--v14-report", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    dataset = Path(args.dataset)
    manifests = [Path(args.v10_manifest), Path(args.v13_manifest)]
    declared, policies = {}, []
    for path in manifests:
        content = json.loads(path.read_text(encoding="utf-8"))
        policies.append(content.get("real_pixel_policy", ""))
        for record in content["records"]:
            declared[record["scene"]] = record["split"]
    v14 = json.loads(Path(args.v14_report).read_text(encoding="utf-8"))
    derived = {record["scene"]: record for record in v14["records"]}
    failures, records = [], []
    for split in ("train", "val"):
        for image in sorted((dataset / "images" / split).glob("*")):
            stem, issue, lineage = image.stem, None, None
            label = dataset / "labels" / split / f"{stem}.txt"
            if stem.startswith("v14_garment_hn_"):
                info = derived.get(stem)
                if info is None:
                    issue = "missing V14 derivation record"
                elif info["split"] != split or info["derived_sha256"] != sha256(image):
                    issue = "V14 split/hash mismatch"
                elif not info["source_relative"].startswith("images/"):
                    issue = "invalid synthetic source path"
                lineage = "V14 derived synthetic garment hard negative"
            else:
                scene = stem.removesuffix("_lowoptics")
                if scene not in declared:
                    issue = "base image not declared in V10/V13 synthetic manifests"
                elif declared[scene] != split:
                    issue = "base split mismatch"
                lineage = "V10/V13 Blender synthetic scene"
            if not label.exists():
                issue = issue or "missing label"
            if issue:
                failures.append({"image": str(image), "issue": issue})
            records.append({"image": str(image.relative_to(dataset)), "sha256": sha256(image), "lineage": lineage})
    no_real_args = all(token not in Path(args.v14_report).read_text(encoding="utf-8") for token in ("test_raw_video.mp4", "test_raw_smoke_15s.mp4"))
    passed = not failures and no_real_args and all("synthetic-only" in policy for policy in policies) and "synthetic-only" in v14["policy"]
    report = {
        "result": "PASS" if passed else "FAIL",
        "image_count": len(records),
        "base_manifest_policies": policies,
        "v14_policy": v14["policy"],
        "real_video_names_absent_from_build_report": no_real_args,
        "failures": failures,
        "method": "base images map to V10/V13 synthetic manifests; new images map to V14 source hashes and derivation hashes",
        "records": records,
    }
    Path(args.output).write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: report[key] for key in report if key != "records"}, ensure_ascii=False))
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
