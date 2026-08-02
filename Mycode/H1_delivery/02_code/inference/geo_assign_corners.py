#!/usr/bin/env python3
"""Plan A: geometric identity repair for BB8 heatmap peaks.

Design notes
------------
A near-symmetric Action4 box has many poses that fit the same 8 point *set*.
Full unordered RANSAC therefore often picks a wrong absolute orientation and
*destroys* already-correct network IDs (seen on real_adapt).

Correct prior: **trust network channel IDs by default**. Geometry only:
1. searches a crop-space focal length;
2. repairs with a small set of local ID swaps / face flips when network PnP is bad;
3. optionally emits rigid projections when the repaired pose is self-consistent.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment


@dataclass
class GeoAssignResult:
    corners_2d: np.ndarray
    peaks_2d: np.ndarray
    conf: np.ndarray
    projected: np.ndarray
    perm: np.ndarray  # object_corner j <- network channel perm[j]
    reproj_err: float
    n_used: int
    ok: bool
    mode: str
    fx: float = 0.0
    rvec: np.ndarray | None = field(default=None, repr=False)
    tvec: np.ndarray | None = field(default=None, repr=False)
    repaired: bool = False


def make_K(fx: float, crop_size: int = 256) -> np.ndarray:
    c = (crop_size - 1) / 2.0
    return np.array([[fx, 0, c], [0, fx, c], [0, 0, 1]], dtype=np.float64)


def crop_diagnostic_K(crop_size: int = 256) -> np.ndarray:
    return make_K(600.0 * crop_size / 640.0, crop_size)


def solve_pnp(
    pts2: np.ndarray,
    pts3: np.ndarray,
    K: np.ndarray,
) -> tuple[bool, np.ndarray | None, np.ndarray | None, float]:
    pts2 = np.asarray(pts2, dtype=np.float64).reshape(-1, 2)
    pts3 = np.asarray(pts3, dtype=np.float64).reshape(-1, 3)
    if len(pts2) < 4:
        return False, None, None, 1e9
    ok, rvec, tvec = cv2.solvePnP(pts3, pts2, K, None, flags=cv2.SOLVEPNP_EPNP)
    if not ok:
        return False, None, None, 1e9
    ok, rvec, tvec = cv2.solvePnP(
        pts3, pts2, K, None, rvec, tvec, True, flags=cv2.SOLVEPNP_ITERATIVE
    )
    if not ok:
        return False, None, None, 1e9
    proj, _ = cv2.projectPoints(pts3, rvec, tvec, K, None)
    err = float(np.linalg.norm(proj.reshape(-1, 2) - pts2, axis=1).mean())
    return True, rvec, tvec, err


def project_all(corners_3d: np.ndarray, rvec, tvec, K: np.ndarray) -> np.ndarray:
    proj, _ = cv2.projectPoints(
        np.asarray(corners_3d, dtype=np.float64), rvec, tvec, K, None
    )
    return proj.reshape(-1, 2)


def _eval_perm(
    peaks: np.ndarray,
    conf: np.ndarray,
    corners_3d: np.ndarray,
    K: np.ndarray,
    perm: np.ndarray,
    conf_thresh: float,
    min_points: int,
    prev_perm: np.ndarray | None,
    network_bonus: float,
) -> tuple[float, object, object, np.ndarray] | None:
    """Score a channel→object permutation via PnP + reprojection."""
    perm = np.asarray(perm, dtype=int)
    ordered = peaks[perm]
    use = [j for j in range(8) if conf[perm[j]] >= conf_thresh]
    if len(use) < min_points:
        use = list(np.argsort(-conf[perm])[:4])
    ok, rvec, tvec, _ = solve_pnp(ordered[use], corners_3d[use], K)
    if not ok:
        return None
    projected = project_all(corners_3d, rvec, tvec, K)
    score_ids = use
    score = float(np.mean([np.linalg.norm(ordered[j] - projected[j]) for j in score_ids]))
    # Prefer staying close to previous frame's identity.
    if prev_perm is not None and np.asarray(prev_perm).shape == (8,):
        score += 3.0 * float(np.sum(perm != np.asarray(prev_perm)))
    # Prefer network identity (perm = identity) when scores are close.
    if np.array_equal(perm, np.arange(8)):
        score -= float(network_bonus)
    return score, rvec, tvec, projected


def _candidate_perms(prev_perm: np.ndarray | None) -> list[np.ndarray]:
    """Network identity + limited symmetry repairs (not full 8! search)."""
    identity = np.arange(8)
    cands = [identity]

    # Pairwise swaps among corners (common channel confusions).
    for i, j in combinations(range(8), 2):
        p = identity.copy()
        p[i], p[j] = p[j], p[i]
        cands.append(p)

    # Bottom / top face 180° flips (strong symmetry of a box).
    for face in ([0, 1, 2, 3], [4, 5, 6, 7]):
        p = identity.copy()
        p[face[0]], p[face[2]] = p[face[2]], p[face[0]]
        p[face[1]], p[face[3]] = p[face[3]], p[face[1]]
        cands.append(p)

    # Swap entire top↔bottom (Z flip confusion).
    p = identity.copy()
    p[0:4], p[4:8] = p[4:8].copy(), p[0:4].copy()
    cands.append(p)

    # Rotate bottom+top 90° / 270° around Z.
    bot = [0, 1, 2, 3]
    top = [4, 5, 6, 7]
    for k in (1, 3):
        perm = identity.copy()
        for i in range(4):
            perm[bot[i]] = bot[(i - k) % 4]
            perm[top[i]] = top[(i - k) % 4]
        cands.append(perm)

    if prev_perm is not None:
        cands.append(np.asarray(prev_perm, dtype=int).copy())

    # Dedup
    uniq, seen = [], set()
    for p in cands:
        key = tuple(int(x) for x in p)
        if key not in seen:
            seen.add(key)
            uniq.append(np.asarray(p, dtype=int))
    return uniq


def geo_assign_corners(
    peaks_2d: np.ndarray,
    conf: np.ndarray,
    corners_3d: np.ndarray,
    K: np.ndarray | None = None,
    conf_thresh: float = 0.35,
    min_points: int = 4,
    iters: int = 2,
    mode: str = "rigid",
    snap_px: float = 18.0,
    multi_init: bool = False,  # kept for API compat; ignored
    ransac_iters: int = 0,  # kept for API compat; ignored
    focal_grid: tuple[float, ...] | None = None,
    prev_rvec=None,
    prev_tvec=None,
    prev_perm: np.ndarray | None = None,
    network_bonus: float = 6.0,
    repair_trigger: float = 18.0,
    rng: np.random.Generator | None = None,
) -> GeoAssignResult:
    """Repair / rigidify BB8 corners with network-first geometric matching.

    mode:
      - ``rigid``: PnP projections under best repaired perm
      - ``reorder``: peaks reordered by best perm
      - ``snap``: projections, snap to nearby high-conf peak
      - ``hybrid``: reorder/snap only if repair clearly helps; else raw
    """
    del multi_init, ransac_iters, rng  # API compat
    peaks = np.asarray(peaks_2d, dtype=np.float64).reshape(8, 2)
    conf = np.asarray(conf, dtype=np.float64).reshape(8)
    corners_3d = np.asarray(corners_3d, dtype=np.float64).reshape(8, 3)

    if focal_grid is None:
        focal_grid = (320.0, 420.0, 560.0, 720.0, 920.0)

    # 1) Evaluate network identity across focal guesses.
    best = None  # (score, rvec, tvec, projected, perm, fx)
    identity = np.arange(8)

    def consider(pack):
        nonlocal best
        if pack is None:
            return
        if best is None or pack[0] < best[0]:
            best = pack

    for fx in focal_grid if K is None else (0.0,):
        K_try = K if K is not None else make_K(fx)
        # Warm start from previous pose under identity / prev perm.
        if prev_rvec is not None and prev_tvec is not None:
            for perm0 in (identity, prev_perm if prev_perm is not None else identity):
                projected = project_all(corners_3d, prev_rvec, prev_tvec, K_try)
                # Re-solve from projected association via hungarian to peaks
                cost = np.linalg.norm(peaks[:, None, :] - projected[None, :, :], axis=2)
                ri, ci = linear_sum_assignment(cost)
                perm_h = np.full(8, -1, dtype=int)
                for r, c in zip(ri, ci):
                    perm_h[c] = int(r)
                scored = _eval_perm(
                    peaks,
                    conf,
                    corners_3d,
                    K_try,
                    perm_h,
                    conf_thresh,
                    min_points,
                    prev_perm,
                    network_bonus,
                )
                if scored is not None:
                    score, rvec, tvec, projected = scored
                    consider((score, rvec, tvec, projected, perm_h, float(fx or 0)))

        scored = _eval_perm(
            peaks,
            conf,
            corners_3d,
            K_try,
            identity,
            conf_thresh,
            min_points,
            prev_perm,
            network_bonus,
        )
        if scored is not None:
            score, rvec, tvec, projected = scored
            consider((score, rvec, tvec, projected, identity.copy(), float(fx or 0)))

    if best is None:
        return GeoAssignResult(
            corners_2d=peaks.copy(),
            peaks_2d=peaks,
            conf=conf,
            projected=peaks.copy(),
            perm=identity.copy(),
            reproj_err=1e9,
            n_used=0,
            ok=False,
            mode=mode,
        )

    # 2) Only if network pose is inconsistent, try limited repairs.
    net_score = best[0] + (
        network_bonus if np.array_equal(best[4], identity) else 0.0
    )
    repaired = False
    if net_score > repair_trigger:
        fx_best = best[5] if best[5] > 0 else 560.0
        K_try = K if K is not None else make_K(fx_best)
        for perm in _candidate_perms(prev_perm):
            scored = _eval_perm(
                peaks,
                conf,
                corners_3d,
                K_try,
                perm,
                conf_thresh,
                min_points,
                prev_perm,
                network_bonus,
            )
            if scored is None:
                continue
            score, rvec, tvec, projected = scored
            before = best[0]
            consider((score, rvec, tvec, projected, perm, fx_best))
            if best[0] < before - 1.0 and not np.array_equal(best[4], identity):
                repaired = True

        # Optional Hungarian polish from best pose (does not invent new geometry).
        for _ in range(max(iters, 1)):
            score, rvec, tvec, projected, perm, fx = best
            K_try = K if K is not None else make_K(fx if fx > 0 else 560.0)
            cost = np.linalg.norm(peaks[:, None, :] - projected[None, :, :], axis=2)
            for i in range(8):
                if conf[i] < conf_thresh:
                    cost[i, :] += 20.0
            ri, ci = linear_sum_assignment(cost)
            perm2 = np.full(8, -1, dtype=int)
            for r, c in zip(ri, ci):
                perm2[c] = int(r)
            scored = _eval_perm(
                peaks,
                conf,
                corners_3d,
                K_try,
                perm2,
                conf_thresh,
                min_points,
                prev_perm,
                network_bonus,
            )
            if scored is None:
                break
            score2, rvec2, tvec2, projected2 = scored
            if score2 + 0.5 < best[0]:
                best = (score2, rvec2, tvec2, projected2, perm2, fx)
                repaired = True
            else:
                break

    score, rvec, tvec, projected, perm, fx = best
    # Undo bonus for reported reproj_err (physical px).
    report_err = float(score + (network_bonus if np.array_equal(perm, identity) else 0.0))
    if report_err < 0:
        report_err = float(np.mean(np.linalg.norm(peaks[perm] - projected, axis=1)))

    if mode == "reorder":
        out = peaks[perm].copy()
    elif mode == "snap":
        out = projected.copy()
        for j in range(8):
            i = int(perm[j])
            if conf[i] >= conf_thresh and np.linalg.norm(peaks[i] - projected[j]) <= snap_px:
                out[j] = peaks[i]
    elif mode == "hybrid":
        # Keep raw unless we have a clearly consistent repaired/network pose.
        if report_err <= 22.0 and (
            repaired or np.array_equal(perm, identity)
        ):
            out = peaks[perm].copy()
            # Blend toward projection for stability on high-conf corners.
            for j in range(8):
                i = int(perm[j])
                if conf[i] >= conf_thresh and np.linalg.norm(peaks[i] - projected[j]) <= snap_px:
                    out[j] = 0.7 * peaks[i] + 0.3 * projected[j]
        else:
            out = peaks.copy()
            perm = identity.copy()
            projected = peaks.copy()
    else:  # rigid
        # Only trust rigid overlay when pose is self-consistent; else raw.
        if report_err <= 28.0:
            out = projected.copy()
        else:
            out = peaks.copy()
            perm = identity.copy()
            projected = peaks.copy()

    n_used = int(np.sum(conf[perm] >= conf_thresh)) if perm is not None else 0
    return GeoAssignResult(
        corners_2d=out,
        peaks_2d=peaks,
        conf=conf,
        projected=projected,
        perm=np.asarray(perm, dtype=int),
        reproj_err=report_err,
        n_used=n_used,
        ok=True,
        mode=mode,
        fx=float(fx),
        rvec=rvec,
        tvec=tvec,
        repaired=repaired,
    )
