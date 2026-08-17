#!/usr/bin/env python3
"""Compare temporal scale/deformation at direct-Tag visibility transitions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def distribution(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {"n": 0, "median": None, "p90": None, "p95": None, "max": None}
    array = np.asarray(values, dtype=np.float64)
    return {
        "n": int(array.size),
        "median": float(np.median(array)),
        "p90": float(np.percentile(array, 90)),
        "p95": float(np.percentile(array, 95)),
        "max": float(array.max()),
    }


def similarity_deformation(previous: np.ndarray, current: np.ndarray) -> float:
    a = previous - previous.mean(axis=0, keepdims=True)
    b = current - current.mean(axis=0, keepdims=True)
    u, singular, vt = np.linalg.svd(a.T @ b)
    rotation = vt.T @ u.T
    if np.linalg.det(rotation) < 0:
        vt[-1] *= -1
        rotation = vt.T @ u.T
    scale = float(singular.sum() / max(np.square(a).sum(), 1e-12))
    residual = np.sqrt(np.square(scale * (a @ rotation.T) - b).sum(axis=1).mean())
    object_rms = np.sqrt(np.square(b).sum(axis=1).mean())
    return float(residual / max(object_rms, 1e-12))


def evaluate(path: Path) -> dict:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    previous: dict[int, tuple[int, np.ndarray, bool]] = {}
    values = {
        "all_scale_log_step": [], "transition_scale_log_step": [],
        "nontransition_scale_log_step": [], "entry_scale_log_step": [],
        "exit_scale_log_step": [], "all_deformation": [],
        "transition_deformation": [], "nontransition_deformation": [],
    }
    transition_keys = []
    for row in rows:
        frame = int(row["frame"])
        for obj in row.get("objects", []):
            if not obj.get("accepted", False):
                continue
            wrist = int(obj["wrist_roi_index"])
            points = np.asarray(obj["corners_frame"], dtype=np.float64)
            tag = bool(obj.get("v32_tag_face_applied", False))
            old = previous.get(wrist)
            if old is not None and old[0] == frame - 1:
                old_points, old_tag = old[1], old[2]
                old_extent = max(float(np.linalg.norm(np.ptp(old_points, axis=0))), 1e-6)
                extent = max(float(np.linalg.norm(np.ptp(points, axis=0))), 1e-6)
                scale_step = abs(float(np.log(extent / old_extent)))
                deformation = similarity_deformation(old_points, points)
                transition = tag != old_tag
                values["all_scale_log_step"].append(scale_step)
                values["all_deformation"].append(deformation)
                branch = "transition" if transition else "nontransition"
                values[f"{branch}_scale_log_step"].append(scale_step)
                values[f"{branch}_deformation"].append(deformation)
                if transition:
                    direction = "entry" if tag else "exit"
                    values[f"{direction}_scale_log_step"].append(scale_step)
                    transition_keys.append({
                        "frame": frame, "wrist_roi_index": wrist,
                        "direction": direction, "scale_log_step": scale_step,
                        "deformation": deformation,
                    })
            previous[wrist] = (frame, points, tag)
    return {
        "prediction_file": str(path),
        "metrics": {key: distribution(item) for key, item in values.items()},
        "transitions": transition_keys,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    baseline = evaluate(args.baseline)
    candidate = evaluate(args.candidate)
    report = {"baseline": baseline, "candidate": candidate}
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "tag_transition_metrics.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    b = baseline["metrics"]
    c = candidate["metrics"]
    rows = []
    for key in (
        "all_scale_log_step", "transition_scale_log_step",
        "entry_scale_log_step", "exit_scale_log_step",
        "all_deformation", "transition_deformation",
    ):
        rows.append(
            f"| `{key}` | {b[key]['n']} | {b[key]['median']:.6f} | {b[key]['p95']:.6f} "
            f"| {c[key]['n']} | {c[key]['median']:.6f} | {c[key]['p95']:.6f} |"
        )
    md = """# V35 hard Tag vs V36 stateful Tag

真实视频仅作 `REAL_EVAL_ONLY` 时序代理，不训练、不调网络权重。scale step 为相邻帧投影包络尺度绝对对数比；deformation 去除了最佳二维相似变换。

| 指标 | V35 n | V35 median | V35 p95 | V36 n | V36 median | V36 p95 |
|---|---:|---:|---:|---:|---:|---:|
""" + "\n".join(rows) + "\n"
    (args.output / "REPORT.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
