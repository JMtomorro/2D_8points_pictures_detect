#!/usr/bin/env python3
"""Build real-photo BB8 ID reference sheets from existing manual labels."""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

COLORS = [
    (0, 255, 255),
    (0, 200, 255),
    (0, 140, 255),
    (0, 80, 255),
    (80, 255, 80),
    (40, 220, 40),
    (255, 180, 0),
    (255, 80, 80),
]
EDGES = [
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 0),
    (4, 5),
    (5, 6),
    (6, 7),
    (7, 4),
    (0, 4),
    (1, 5),
    (2, 6),
    (3, 7),
]


def score(r: dict) -> float:
    gt = np.asarray(r["corners_2d_crop"], float)
    v = np.asarray(r.get("corner_valid", [1] * 8), int)
    mask = (v == 1) & np.isfinite(gt).all(1)
    n = int(mask.sum())
    if n < 6:
        return -1.0
    vis = gt[mask]
    spread = float(np.linalg.norm(vis.max(0) - vis.min(0)))
    return n * 1000.0 + spread


def draw_labeled(img: np.ndarray, gt: np.ndarray, valid: np.ndarray) -> np.ndarray:
    vis = img.copy()
    for a, b in EDGES:
        if (
            valid[a] == 1
            and valid[b] == 1
            and np.isfinite(gt[a]).all()
            and np.isfinite(gt[b]).all()
        ):
            pa = tuple(np.round(gt[a]).astype(int))
            pb = tuple(np.round(gt[b]).astype(int))
            cv2.line(vis, pa, pb, (0, 0, 255), 2, cv2.LINE_AA)
    for j in range(8):
        if valid[j] != 1 or not np.isfinite(gt[j]).all():
            continue
        pt = tuple(np.round(gt[j]).astype(int))
        cv2.circle(vis, pt, 7, COLORS[j], -1, cv2.LINE_AA)
        cv2.putText(
            vis,
            str(j),
            (pt[0] + 6, pt[1] - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            COLORS[j],
            2,
            cv2.LINE_AA,
        )
    return vis


def main() -> int:
    rows = [
        json.loads(l)
        for l in Path(
            "data/03_network/bb8_v3_b8_hard_mix_pad120/real_only_manifest.jsonl"
        )
        .read_text()
        .splitlines()
        if l.strip()
    ]
    picks: list[dict] = []
    for dom in ("real_adapt", "real_val", "real_hard_b8"):
        cand = sorted([r for r in rows if r["domain"] == dom], key=score, reverse=True)
        picks.extend(cand[:4])

    out_dir = Path("data/05_test/VIEW_BB8_real_id_refs")
    out_dir.mkdir(parents=True, exist_ok=True)
    tiles: list[np.ndarray] = []
    for i, r in enumerate(picks):
        img = cv2.imread(str(r["crop_image"]))
        if img is None:
            continue
        if img.shape[:2] != (256, 256):
            img = cv2.resize(img, (256, 256))
        gt = np.asarray(r["corners_2d_crop"], float)
        valid = np.asarray(r.get("corner_valid", [1] * 8), int)
        labeled = draw_labeled(img, gt, valid)
        canvas = np.zeros((286, 256, 3), np.uint8)
        canvas[30:286] = labeled
        title = f"{r['domain'].replace('real_', '')} {Path(r['crop_image']).name[:22]}"
        cv2.putText(
            canvas,
            title,
            (4, 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        cv2.imwrite(str(out_dir / f"ref_{i:02d}_{r['domain']}.jpg"), canvas)
        tiles.append(canvas)

    h, w = 286, 256
    rows_n, cols = 3, 4
    montage = np.full((h * rows_n + 80, w * cols, 3), 20, np.uint8)
    cv2.putText(
        montage,
        "REAL photo BB8 IDs (manual GT) — not schematic; IDs follow object AABB",
        (12, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (0, 220, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        montage,
        "0-3 bottom(Z low)  4-7 top(Z high)  |  use screen/lens/buttons as cues  |  invisible -> v",
        (12, 58),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (200, 200, 200),
        1,
        cv2.LINE_AA,
    )
    for i, t in enumerate(tiles[:12]):
        rr, cc = divmod(i, cols)
        montage[80 + rr * h : 80 + (rr + 1) * h, cc * w : (cc + 1) * w] = t
    out_main = Path("data/05_test/VIEW_BB8_real_id_reference.jpg")
    cv2.imwrite(str(out_main), montage)
    print("wrote", out_main, "tiles", len(tiles))

    adapt = sorted(
        [r for r in rows if r["domain"] == "real_adapt"], key=score, reverse=True
    )[:6]
    strip = []
    for r in adapt:
        img = cv2.imread(str(r["crop_image"]))
        img = cv2.resize(img, (256, 256))
        gt = np.asarray(r["corners_2d_crop"], float)
        valid = np.asarray(r.get("corner_valid", [1] * 8), int)
        strip.append(draw_labeled(img, gt, valid))
    panel = np.concatenate(strip, axis=0)
    nh = int(panel.shape[0] * 440 / panel.shape[1])
    panel = cv2.resize(panel, (440, nh), interpolation=cv2.INTER_AREA)
    out_panel = Path("data/05_test/VIEW_BB8_real_id_panel.jpg")
    cv2.imwrite(str(out_panel), panel)
    print("wrote", out_panel, panel.shape)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
