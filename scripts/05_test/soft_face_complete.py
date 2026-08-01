#!/usr/bin/env python3
"""B9 lite inference: soft face completion for low-evidence corners (no training).

Versions:
  v1  — frozen delivery (VIEW_B9_B8.12a_softface_all8_ema0_full.mp4).
        always-try, weak depth edges allowed, max_alpha=0.85,
        revert only if crossings increase by >1.
  v1.1 — candidate: no weak-e, per-corner displacement cap (failed promote).
  v1.2 — candidate: 40px move cap only (failed promote).
  v1.3 — candidate: adaptive 24px cap on clear frames (failed promote).
  v1.4 — **current delivery**. No hard move-cap; structure-gain gate on
        clear frames (n_high>=6 & collapse=0): large max_disp>28 only if
        cross or collapse improves; also reject collapse increases.
        Full: cross≈v1 (+1%), collapse −11% vs v1.

Backup: ``data/05_test/stages/STAGE-B9_softface_v1_frozen/``
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

FACES = {
    "z-": {"idx": [0, 1, 2, 3], "pairs": [(0, 4), (1, 5), (2, 6), (3, 7)]},
    "z+": {"idx": [4, 5, 6, 7], "pairs": [(4, 0), (5, 1), (6, 2), (7, 3)]},
    "x-": {"idx": [0, 1, 5, 4], "pairs": [(0, 3), (1, 2), (5, 6), (4, 7)]},
    "x+": {"idx": [3, 2, 6, 7], "pairs": [(3, 0), (2, 1), (6, 5), (7, 4)]},
    "y-": {"idx": [0, 3, 7, 4], "pairs": [(0, 1), (3, 2), (7, 6), (4, 5)]},
    "y+": {"idx": [1, 2, 6, 5], "pairs": [(1, 0), (2, 3), (6, 7), (5, 4)]},
}

EDGES = [
    (0, 1), (1, 2), (2, 3), (3, 0),
    (4, 5), (5, 6), (6, 7), (7, 4),
    (0, 4), (1, 5), (2, 6), (3, 7),
]


@dataclass
class SoftCompleteResult:
    corners: np.ndarray
    alpha: np.ndarray
    face: str | None
    e: np.ndarray | None
    face_score: float
    reason: str
    mean_disp: float = 0.0
    max_disp: float = 0.0


def _orient(a, b, c):
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _seg_intersect(a, b, c, d) -> bool:
    if max(a[0], b[0]) < min(c[0], d[0]) - 1e-6:
        return False
    if max(c[0], d[0]) < min(a[0], b[0]) - 1e-6:
        return False
    if max(a[1], b[1]) < min(c[1], d[1]) - 1e-6:
        return False
    if max(c[1], d[1]) < min(a[1], b[1]) - 1e-6:
        return False
    o1, o2 = _orient(a, b, c), _orient(a, b, d)
    o3, o4 = _orient(c, d, a), _orient(c, d, b)
    return (o1 * o2 < 0) and (o3 * o4 < 0)


def count_crossings(corners: np.ndarray) -> int:
    segs = [(corners[i], corners[j], i, j) for i, j in EDGES]
    n = 0
    for i in range(len(segs)):
        for j in range(i + 1, len(segs)):
            a, b, ia, ib = segs[i]
            c, d, ic, id_ = segs[j]
            if len({ia, ib, ic, id_}) < 4:
                continue
            if _seg_intersect(a, b, c, d):
                n += 1
    return n


def count_collapses(corners: np.ndarray, thr: float = 8.0) -> int:
    n = 0
    for i in range(8):
        for j in range(i + 1, 8):
            if np.linalg.norm(corners[i] - corners[j]) < thr:
                n += 1
    return n


def face_area(corners: np.ndarray, idxs: list[int]) -> float:
    pts = corners[idxs]
    x, y = pts[:, 0], pts[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def soft_face_complete(
    corners: np.ndarray,
    peaks: np.ndarray | None = None,
    vis: np.ndarray | None = None,
    peak_thr: float = 0.35,
    vis_thr: float = 0.45,
    min_face_score: float = 0.20,
    max_alpha: float | None = None,
    prev_e: np.ndarray | None = None,
    prev_face: str | None = None,
    e_temporal: float = 0.0,
    version: str = "v1",
    max_corner_move_px: float | None = None,
    allow_weak_e: bool | None = None,
    **_kwargs,
) -> SoftCompleteResult:
    """Soft-complete low-evidence corners from best face + stretch e."""
    version = str(version).lower().strip()
    if version in {"v1.1", "v11", "1.1"}:
        version = "v1.1"
    elif version in {"v1.2", "v12", "1.2"}:
        version = "v1.2"
    elif version in {"v1.3", "v13", "1.3"}:
        version = "v1.3"
    elif version in {"v1.4", "v14", "1.4"}:
        version = "v1.4"
    else:
        version = "v1"

    if max_alpha is None:
        max_alpha = 0.85
    if allow_weak_e is None:
        # v1 / v1.2 / v1.3 / v1.4 keep weak-e; only v1.1 disables it.
        allow_weak_e = version != "v1.1"

    c = np.asarray(corners, dtype=np.float64).copy()
    if peaks is None:
        peaks = np.ones(8, dtype=np.float64)
    else:
        peaks = np.asarray(peaks, dtype=np.float64)
    if vis is None:
        vis = np.ones(8, dtype=np.float64)
    else:
        vis = np.asarray(vis, dtype=np.float64)

    evidence = np.minimum(np.clip(peaks, 0, 1), np.clip(vis, 0, 1))
    high = (peaks >= peak_thr) & (vis >= vis_thr)
    n_high_all = int(high.sum())
    col0 = count_collapses(c, thr=8.0)

    if max_corner_move_px is None:
        if version == "v1.1":
            max_corner_move_px = 28.0
        elif version == "v1.2":
            max_corner_move_px = 40.0
        elif version == "v1.3":
            # Clear/high-confidence & no collapse → gentle cap; hard frames = full v1.
            if n_high_all >= 6 and col0 == 0:
                max_corner_move_px = 24.0
            else:
                max_corner_move_px = 1e9
        else:
            # v1 / v1.4: no hard displacement cap (v1.4 gates after proposal).
            max_corner_move_px = 1e9

    best_face = None
    best_score = -1.0
    for name, face in FACES.items():
        idxs = face["idx"]
        if not all(high[i] for i in idxs):
            if sum(high[i] for i in idxs) < 3:
                continue
        score = float(min(evidence[i] for i in idxs))
        area = face_area(c, idxs)
        if area < 80:
            continue
        if prev_face is not None and name == prev_face:
            score *= 1.08
        score *= min(1.0, area / 2000.0)
        if score > best_score:
            best_score = score
            best_face = name

    alpha = np.zeros(8, dtype=np.float64)
    if best_face is None or best_score < min_face_score:
        return SoftCompleteResult(c, alpha, None, None, float(best_score), "no_reliable_face")

    face = FACES[best_face]
    e_list = []
    w_list = []
    n_strong = 0
    for a, b in face["pairs"]:
        if high[a] and high[b]:
            e_list.append(c[b] - c[a])
            w_list.append(float(evidence[a] * evidence[b]))
            n_strong += 1
        elif allow_weak_e and high[a] and evidence[b] > 0.15:
            e_list.append(c[b] - c[a])
            w_list.append(float(evidence[a] * max(evidence[b], 0.15)) * 0.35)

    if version == "v1.1" and n_strong < 1:
        # v1.1: do not invent e from weak/false peaks alone.
        if prev_e is not None and (prev_face is None or prev_face == best_face):
            e_meas = None
        else:
            return SoftCompleteResult(
                c, alpha, best_face, None, best_score, "need_strong_depth_edge"
            )

    e_meas = None
    if e_list:
        w = np.asarray(w_list, dtype=np.float64)
        e_meas = (np.asarray(e_list) * w[:, None]).sum(axis=0) / max(w.sum(), 1e-6)

    e = None
    if e_meas is not None and prev_e is not None and (
        prev_face is None or prev_face == best_face
    ):
        beta = float(np.clip(e_temporal, 0.0, 0.95))
        e = beta * np.asarray(prev_e, dtype=np.float64) + (1.0 - beta) * e_meas
    elif e_meas is not None:
        e = e_meas
    elif prev_e is not None and (prev_face is None or prev_face == best_face):
        e = np.asarray(prev_e, dtype=np.float64)
    else:
        return SoftCompleteResult(c, alpha, best_face, None, best_score, "no_depth_edge")

    out = c.copy()
    moved = []
    for a, b in face["pairs"]:
        struct_b = c[a] + e
        if high[b] and evidence[b] >= peak_thr:
            continue
        a_i = float(max_alpha) * (1.0 - float(evidence[b]))
        a_i = float(np.clip(a_i, 0.0, float(max_alpha)))
        if a_i < 0.02:
            continue
        if any(
            np.linalg.norm(struct_b - out[j]) < 6.0 and high[j]
            for j in range(8)
            if j != b
        ):
            continue
        new_b = (1.0 - a_i) * c[b] + a_i * struct_b
        disp = float(np.linalg.norm(new_b - c[b]))
        # v1.1: refuse oversized single-corner pulls (opening skew symptom).
        if disp > float(max_corner_move_px):
            continue
        out[b] = new_b
        alpha[b] = a_i
        moved.append(disp)

    if not moved:
        return SoftCompleteResult(
            c, alpha, best_face, e, best_score, "no_corner_moved", 0.0, 0.0
        )

    mean_disp = float(np.mean(moved))
    max_disp = float(np.max(moved))

    cx0 = count_crossings(c)
    cx1 = count_crossings(out)
    col1 = count_collapses(out, thr=8.0)

    if cx1 > cx0 + 1:
        return SoftCompleteResult(
            c, np.zeros(8), best_face, e, best_score, "revert_crossings", 0.0, 0.0
        )

    # v1.4: never accept a soft proposal that increases collapses.
    if version == "v1.4" and col1 > col0:
        return SoftCompleteResult(
            c, np.zeros(8), best_face, e, best_score, "revert_worse_collapse", 0.0, 0.0
        )

    # v1.4: on clear frames, large pulls must buy structure gain.
    # Keeps hard-frame big corrections (where collapse/cross already bad).
    if version == "v1.4":
        clear = n_high_all >= 6 and col0 == 0
        large_thr = 28.0 if max_corner_move_px >= 1e8 else float(max_corner_move_px)
        if clear and max_disp > large_thr:
            gained = (cx1 < cx0) or (col1 < col0)
            if not gained:
                return SoftCompleteResult(
                    c,
                    np.zeros(8),
                    best_face,
                    e,
                    best_score,
                    "revert_clear_no_gain",
                    0.0,
                    0.0,
                )

    return SoftCompleteResult(
        out, alpha, best_face, e, best_score, "applied", mean_disp, max_disp
    )
