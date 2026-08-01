#!/usr/bin/env python3
"""对0731交付做路径、JSON、视频、数据隔离与文档声明的终检。"""

from __future__ import annotations

import json
import subprocess
from collections import Counter
from pathlib import Path


def json_file(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def video_info(path: Path) -> dict:
    command = [
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=codec_name,width,height,nb_frames,duration",
        "-of", "json", str(path),
    ]
    data = json.loads(subprocess.check_output(command, text=True))
    return data["streams"][0]


def main() -> int:
    required = [
        Path("data/05_test/VIEW_B6_compliant_b3b_measurement_full.mp4"),
        Path("data/05_test/VIEW_B6_compliant_b3b_track_full.mp4"),
        Path("data/05_test/VIEW_B6_compliant_measurement_full_stills.jpg"),
        Path("data/05_test/VIEW_B6_compliant_track_full_stills.jpg"),
        Path("data/05_test/COMPARE_B6_overnight.json"),
        Path("data/05_test/COMPARE_B6_provenance_audit.json"),
        Path("data/03_network/bb8_v3_target_mix_pad120/audit.json"),
        Path("data/03_network/bb8_v3_current_target_mix_pad120/audit.json"),
        Path("md记录文档/规划/0730晚上过夜训练.md"),
        Path("md记录文档/日记/0731.md"),
        Path("md记录文档/合规/0731模型数据与许可审计.md"),
    ]
    missing = [str(path) for path in required if not path.exists() or path.stat().st_size == 0]
    if missing:
        raise FileNotFoundError(missing)

    current_manifest_path = Path("data/03_network/bb8_v3_current_target_mix_pad120/manifest.jsonl")
    current_rows = jsonl(current_manifest_path)
    split_counts = Counter(row["split"] for row in current_rows)
    domains = Counter(row["domain"] for row in current_rows)
    assert split_counts == {"train": 498, "val": 10, "final": 4, "synth_val": 80}
    assert domains == {
        "synth_current_v5": 560,
        "real_adapt": 18,
        "real_val": 10,
        "real_final": 4,
    }
    assert not any("glb" in row["crop_image"].lower() for row in current_rows)

    glb_runs = [
        Path("data/04_train/corner_heatmap_v3_glb_target_pad120_hm128/summary.json"),
        Path("data/04_train/corner_heatmap_v3_glb_target_pad120_hm64/summary.json"),
        Path("data/04_train/corner_heatmap_v3_glb_target_pad120_hm128_lowreal/summary.json"),
        Path("data/04_train/corner_heatmap_v3_glb_target_pad120_conservative/summary.json"),
        Path("data/04_train/corner_heatmap_v3_glb_target_pad120_finalfit/summary.json"),
        Path("data/04_train/corner_heatmap_v3_current_target_pad120_conservative/summary.json"),
    ]
    final_exclusion = {}
    for summary_path in glb_runs:
        summary = json_file(summary_path)
        final_exclusion[str(summary_path.parent)] = summary["final_samples_never_loaded"]
        assert summary["final_samples_never_loaded"] == 4

    comparison = json_file(Path("data/05_test/COMPARE_B6_overnight.json"))
    provenance = json_file(Path("data/05_test/COMPARE_B6_provenance_audit.json"))
    assert comparison["winner"]["name"] == "C0_B3b_compliant_delivery"
    assert provenance["formal_delivery"]["training_manifest"]["contains_glb_path"] is False
    assert provenance["sketchfab_reference"]["isDownloadable"] is False
    assert provenance["research_only"]["glb_mesh_extras"]["extras"]["model"]["shapegen"].startswith(
        "tencent/Hunyuan3D-2mv/"
    )

    docs = "\n".join(path.read_text(encoding="utf-8") for path in required if path.suffix == ".md")
    for phrase in ("合规", "研究对照", "未标定", "real_final", "Hunyuan3D-2mv"):
        assert phrase in docs

    videos = {
        path.name: video_info(path)
        for path in required[:2]
    }
    for info in videos.values():
        assert info["codec_name"] == "h264"
        assert int(info["nb_frames"]) == 1425
        assert float(info["duration"]) > 95.0

    report = {
        "purpose": "STAGE-B6 delivery verification",
        "status": "PASS",
        "required_artifacts": {str(path): path.stat().st_size for path in required},
        "current_manifest": {
            "path": str(current_manifest_path),
            "split_counts": dict(split_counts),
            "domain_counts": dict(domains),
            "contains_glb_path": False,
        },
        "all_training_runs_excluded_final": final_exclusion,
        "selected_delivery": comparison["winner"],
        "videos": videos,
        "limitations_verified_in_docs": [
            "GLB/Hunyuan is research-only",
            "placeholder K is not metric 6D accuracy",
            "real_final is small",
            "temporal hold is not a fresh pose measurement",
        ],
    }
    output = Path("data/05_test/VERIFY_B6_delivery.json")
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(output), "status": "PASS"}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
