#!/usr/bin/env python3
"""B9.1 selective temporal structure fusion (causal / offline).

Does NOT replace soft-face v1. Call explicitly via --temporal-structure.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from soft_face_complete import (
    FACES,
    EDGES,
    count_collapses,
    count_crossings,
    face_area,
    soft_face_complete,
)

try:
    from ref_shape_prior import RefShapeBank, soft_pull_to_ref
except ImportError:  # pragma: no cover
    RefShapeBank = None  # type: ignore
    soft_pull_to_ref = None  # type: ignore



CROP = 256.0


@dataclass
class FaceBank:
    e: np.ndarray | None = None
    score: float = 0.0
    win_streak: int = 0
    frames_since_update: int = 999


@dataclass
class TrackTemporalState:
    prev_u: np.ndarray | None = None  # 8x2 in [0,1]
    prev_corners: np.ndarray | None = None  # 8x2 crop px
    prev_xyxy: np.ndarray | None = None
    prev_rel: np.ndarray | None = None
    face: str | None = None
    face_bank: dict[str, FaceBank] = field(default_factory=dict)
    state: str = "MEASURED"
    hold_frames: int = 0
    reacquire_ok: int = 0
    last_good_corners: np.ndarray | None = None
    last_good_u: np.ndarray | None = None
    # S9.0 candidate-family hysteresis
    prev_family: str | None = None
    pending_family: str | None = None
    pending_family_frames: int = 0


def candidate_family(name: str) -> str:
    n = str(name)
    if n == "raw":
        return "raw"
    if n == "bg_suppress" or n.startswith("suppress"):
        return "suppress"
    if n == "ref_shape" or n.startswith("ref_"):
        return "reference"
    if n in {"prev_prior", "temp_blend", "single_fix"} or "temp" in n:
        return "temporal"
    if n.startswith("soft") or n.startswith("face_"):
        return "soft"
    return "soft"


@dataclass
class TemporalFuseResult:
    corners: np.ndarray
    reliability: np.ndarray
    state: str
    source: str
    chosen_candidate: str
    chosen_face: str | None
    changed_corner_ids: list[int]
    draw: bool
    alpha: np.ndarray
    candidate_scores: dict[str, float]
    temporal_residual8: np.ndarray
    reason: str
    high_rel_moved: int = 0
    single_outlier: bool = False


def to_norm(corners: np.ndarray) -> np.ndarray:
    return np.asarray(corners, dtype=np.float64) / CROP


def from_norm(u: np.ndarray) -> np.ndarray:
    return np.asarray(u, dtype=np.float64) * CROP


def rule_reliability(
    peaks: np.ndarray,
    vis: np.ndarray,
    top2_margin: np.ndarray | None = None,
    entropy: np.ndarray | None = None,
    calibrated: np.ndarray | None = None,
) -> np.ndarray:
    """Heuristic reliability in [0,1]; optional calibrated override."""
    if calibrated is not None:
        return np.clip(np.asarray(calibrated, dtype=np.float64), 0.0, 1.0)
    peaks = np.clip(np.asarray(peaks, dtype=np.float64), 0, 1)
    vis = np.clip(np.asarray(vis, dtype=np.float64), 0, 1)
    r = np.minimum(peaks, vis)
    if top2_margin is not None:
        m = np.clip(np.asarray(top2_margin, dtype=np.float64), 0, 1)
        r = 0.7 * r + 0.3 * m
    if entropy is not None:
        # lower entropy → higher reliability; entropy ~[0, ~4] for 64x64
        ent = np.asarray(entropy, dtype=np.float64)
        ent_score = np.clip(1.0 - ent / 4.0, 0.0, 1.0)
        r = 0.85 * r + 0.15 * ent_score
    return np.clip(r, 0.0, 1.0)


def heatmap_features(logits_np: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """logits_np: 8xHxW probability or sigmoid heatmap."""
    probs = np.asarray(logits_np, dtype=np.float64)
    flat = probs.reshape(8, -1)
    # top1-top2 margin on flattened map
    part = np.partition(flat, -2, axis=1)
    top1 = part[:, -1]
    top2 = part[:, -2]
    margin = np.clip((top1 - top2) / np.maximum(top1, 1e-6), 0.0, 1.0)
    # entropy of normalized map
    s = flat.sum(axis=1, keepdims=True).clip(min=1e-8)
    p = flat / s
    entropy = -(p * np.log(p + 1e-12)).sum(axis=1)
    return margin.astype(np.float64), entropy.astype(np.float64)


def _soft_one_face(
    corners: np.ndarray,
    peaks: np.ndarray,
    vis: np.ndarray,
    face_name: str,
    e_prior: np.ndarray | None,
    max_alpha: float = 0.85,
    allow_weak_e: bool = True,
    peak_thr: float = 0.35,
    vis_thr: float = 0.45,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, float, str]:
    """Generate soft proposal anchored on a specific face."""
    c = np.asarray(corners, dtype=np.float64).copy()
    peaks = np.asarray(peaks, dtype=np.float64)
    vis = np.asarray(vis, dtype=np.float64)
    evidence = np.minimum(np.clip(peaks, 0, 1), np.clip(vis, 0, 1))
    high = (peaks >= peak_thr) & (vis >= vis_thr)
    face = FACES[face_name]
    idxs = face["idx"]
    n_high_face = sum(int(high[i]) for i in idxs)
    if n_high_face < 3:
        return c, np.zeros(8), None, -1.0, "face_too_weak"
    area = face_area(c, idxs)
    if area < 80:
        return c, np.zeros(8), None, -1.0, "face_area_small"
    score = float(min(evidence[i] for i in idxs)) * min(1.0, area / 2000.0)

    e_list, w_list = [], []
    for a, b in face["pairs"]:
        if high[a] and high[b]:
            e_list.append(c[b] - c[a])
            w_list.append(float(evidence[a] * evidence[b]))
        elif allow_weak_e and high[a] and evidence[b] > 0.15:
            e_list.append(c[b] - c[a])
            w_list.append(float(evidence[a] * max(evidence[b], 0.15)) * 0.35)
    if not e_list and e_prior is None:
        return c, np.zeros(8), None, score, "no_depth_edge"
    if e_list:
        w = np.asarray(w_list, dtype=np.float64)
        e = (np.asarray(e_list) * w[:, None]).sum(axis=0) / max(w.sum(), 1e-6)
        if e_prior is not None:
            e = 0.35 * np.asarray(e_prior, dtype=np.float64) + 0.65 * e
    else:
        e = np.asarray(e_prior, dtype=np.float64)

    out = c.copy()
    alpha = np.zeros(8, dtype=np.float64)
    moved = False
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
        out[b] = (1.0 - a_i) * c[b] + a_i * struct_b
        alpha[b] = a_i
        moved = True
    if not moved:
        return c, alpha, e, score, "no_corner_moved"
    if count_crossings(out) > count_crossings(c) + 1:
        return c, np.zeros(8), e, score, "revert_crossings"
    return out, alpha, e, score, "applied"


def _candidate_cost(
    corners: np.ndarray,
    raw: np.ndarray,
    rel: np.ndarray,
    pred_u: np.ndarray | None,
    face_score: float = 0.0,
) -> float:
    """Lower is better."""
    cx = count_crossings(corners)
    col = count_collapses(corners, thr=8.0)
    # raw fidelity weighted by reliability
    d_raw = np.linalg.norm(corners - raw, axis=1)
    raw_cost = float((rel * d_raw).sum() / CROP)
    temp_cost = 0.0
    if pred_u is not None:
        u = to_norm(corners)
        temp_cost = float(np.linalg.norm(u - pred_u, axis=1).mean())
    struct = 0.15 * cx + 0.35 * col
    # prefer higher face score slightly
    return struct + 1.2 * raw_cost + 0.8 * temp_cost - 0.05 * face_score


def _single_outlier_ids(resid: np.ndarray, rel: np.ndarray) -> list[int]:
    """resid: temporal residual per corner in norm units."""
    med = float(np.median(resid))
    thr = max(2.5 * med, 0.04)  # ~10px on 256
    outliers = []
    for i in range(8):
        if resid[i] > thr and resid[i] > med + 0.03:
            outliers.append(i)
    if 1 <= len(outliers) <= 2:
        # require majority of others small
        others = [resid[j] for j in range(8) if j not in outliers]
        if sum(1 for r in others if r <= med * 1.5 + 0.01) >= 5:
            return outliers
    return []


def fuse_temporal_v2(
    raw_corners: np.ndarray,
    peaks: np.ndarray,
    vis: np.ndarray,
    track: TrackTemporalState,
    *,
    mode: str = "causal_v2",
    top2_margin: np.ndarray | None = None,
    entropy: np.ndarray | None = None,
    calibrated_rel: np.ndarray | None = None,
    det_conf: float = 1.0,
    xyxy: np.ndarray | None = None,
    high_rel_move_frac: float = 0.025,
    improve_margin: float = 0.05,
    face_switch_confirm: int = 3,
    hold_max: int = 8,
    rel_draw_thr: float = 0.20,
    ref_bank: "RefShapeBank | None" = None,
    family_hysteresis: str = "off",
) -> TemporalFuseResult:
    """Selective fusion. mode in {t2,t3,t3.1,t3.2,t3.3,t3.4,causal_v2/t4, offline uses causal path}."""
    mode = mode.lower().strip()
    if mode in {"t31", "t3.1", "t3_1"}:
        mode = "t3.1"
    if mode in {"t32", "t3.2", "t3_2"}:
        mode = "t3.2"
    if mode in {"t33", "t3.3", "t3_3"}:
        mode = "t3.3"
    if mode in {"t34", "t3.4", "t3_4"}:
        mode = "t3.4"
    if mode in {"t4", "causal", "causal_v2"}:
        mode = "causal_v2"
    if mode in {"offline", "offline_v2", "t5"}:
        # online path same as causal; offline smoother applied externally
        mode = "causal_v2"
    use_multiface = mode in {"t3", "t3.1", "t3.2", "t3.3", "t3.4", "causal_v2"}
    use_state = mode == "causal_v2"
    use_guard = mode in {"t2", "t3", "t3.1", "t3.2", "t3.3", "t3.4", "causal_v2"}
    use_bg_gate = mode in {"t3.1", "t3.2", "t3.3", "t3.4"}
    use_break_reset = mode in {"t3.1", "t3.2", "t3.3", "t3.4"}
    soft_suppress_reset = mode in {"t3.2", "t3.3", "t3.4"}
    use_prev_prior = mode in {"t3.3", "t3.4"}
    use_ref_shape = mode == "t3.4" and ref_bank is not None and len(ref_bank) > 0
    hyst = str(family_hysteresis or "off").lower().strip()
    if hyst in {"h1", "0.03_0.06_2"}:
        fam_bonus, fam_margin, fam_confirm = 0.03, 0.06, 2
        use_family_hyst = True
    elif hyst in {"h2", "0.03_0.08_2"}:
        fam_bonus, fam_margin, fam_confirm = 0.03, 0.08, 2
        use_family_hyst = True
    else:
        fam_bonus, fam_margin, fam_confirm = 0.0, improve_margin, 1
        use_family_hyst = False


    raw = np.asarray(raw_corners, dtype=np.float64).copy()
    peaks = np.asarray(peaks, dtype=np.float64)
    vis = np.asarray(vis, dtype=np.float64)
    rel = rule_reliability(peaks, vis, top2_margin, entropy, calibrated_rel)
    n_rel = int((rel >= 0.45).sum())
    peak_mean = float(peaks.mean())
    rel_mean = float(rel.mean())
    u_raw = to_norm(raw)

    # temporal prediction in crop-norm (identity warp: same crop frame)
    pred_u = track.prev_u.copy() if track.prev_u is not None else None
    resid = np.zeros(8, dtype=np.float64)
    if pred_u is not None:
        resid = np.linalg.norm(u_raw - pred_u, axis=1)

    # Track break: huge multi-corner residual → history is wrong (re-acquire / bg jump).
    track_break = False
    if use_break_reset and pred_u is not None:
        med_r = float(np.median(resid))
        n_big = int((resid > 0.10).sum())
        if med_r > 0.07 or n_big >= 4:
            track_break = True
            pred_u = None
            track.prev_u = None
            track.prev_corners = None
            track.face = None
            track.face_bank = {}
            track.prev_family = None
            track.pending_family = None
            track.pending_family_frames = 0
            resid = np.zeros(8, dtype=np.float64)

    outliers = _single_outlier_ids(resid, rel) if pred_u is not None else []
    single_outlier = bool(outliers)

    # T3.3: light prev-frame conditioning — nudge low-rel measurements toward
    # crop-normalized history BEFORE structure candidates (S8-lite, no train).
    meas = raw.copy()
    prior_alpha = np.zeros(8, dtype=np.float64)
    if use_prev_prior and pred_u is not None and not track_break:
        for i in range(8):
            # strong history only when current evidence is weak
            w = float(np.clip((0.55 - rel[i]) / 0.55, 0.0, 0.80))
            if resid[i] > 0.12:
                w *= 0.35  # distrust history on huge jumps
            if w < 0.08:
                continue
            meas[i] = (1.0 - w) * raw[i] + w * from_norm(pred_u[i])
            prior_alpha[i] = w
        # occlusion pattern: majority high-rel stable, few low-rel flying
        n_hi = int((rel >= 0.55).sum())
        n_lo_fly = int(((rel < 0.40) & (resid > 0.05)).sum())
        if n_hi >= 4 and 1 <= n_lo_fly <= 3:
            for i in range(8):
                if rel[i] < 0.40 and resid[i] > 0.04:
                    w = 0.85
                    meas[i] = (1.0 - w) * raw[i] + w * from_norm(pred_u[i])
                    prior_alpha[i] = max(prior_alpha[i], w)

    # --- build candidates ---
    candidates: dict[str, dict[str, Any]] = {
        "raw": {"corners": raw.copy(), "face": None, "face_score": 0.0, "alpha": np.zeros(8)}
    }
    if use_prev_prior and float(prior_alpha.max()) > 0.08:
        candidates["prev_prior"] = {
            "corners": meas.copy(),
            "face": track.face,
            "face_score": 0.25,
            "alpha": prior_alpha.copy(),
        }

    # frozen soft-face v1 as one candidate (on prior-nudged meas for t3.3)
    seed = meas if use_prev_prior else raw
    sc = soft_face_complete(seed, peaks, vis, version="v1", e_temporal=0.0)
    candidates["soft_v1"] = {
        "corners": sc.corners.copy(),
        "face": sc.face,
        "face_score": float(sc.face_score),
        "alpha": sc.alpha.copy(),
    }

    if use_multiface:
        for fname in FACES:
            bank = track.face_bank.get(fname) or FaceBank()
            out, alpha, e, score, reason = _soft_one_face(
                seed, peaks, vis, fname, bank.e
            )
            if reason == "applied":
                candidates[f"face_{fname}"] = {
                    "corners": out,
                    "face": fname,
                    "face_score": score,
                    "alpha": alpha,
                    "e": e,
                }

    # single-point repair / temp blend only if history still coherent
    if outliers and pred_u is not None and not track_break:
        fix = raw.copy()
        alpha = np.zeros(8)
        for i in outliers:
            if rel[i] < 0.75 or resid[i] > 0.08:
                fix[i] = from_norm(pred_u[i])
                alpha[i] = 0.85
        candidates["single_fix"] = {
            "corners": fix,
            "face": track.face,
            "face_score": 0.3,
            "alpha": alpha,
        }

    if pred_u is not None and not track_break:
        blend = raw.copy()
        alpha = np.zeros(8)
        for i in range(8):
            w = float(np.clip(1.0 - rel[i], 0.0, 0.85))
            if w < 0.05:
                continue
            blend[i] = (1.0 - w) * raw[i] + w * from_norm(pred_u[i])
            alpha[i] = w
        candidates["temp_blend"] = {
            "corners": blend,
            "face": track.face,
            "face_score": 0.2,
            "alpha": alpha,
        }

    # T3.4: fixed numbered reference shape prior (S4/S5-lite)
    if use_ref_shape and soft_pull_to_ref is not None:
        pred_ref, meta = ref_bank.predict(seed, rel, min_hi=3, hi_thr=0.45)
        if pred_ref is not None and meta.get("fit_px", 99) < 28.0:
            pulled, a_ref = soft_pull_to_ref(seed, pred_ref, rel, lo_thr=0.55, max_w=0.85)
            seed_s = count_crossings(seed) + 2.0 * count_collapses(seed, thr=8.0)
            pull_s = count_crossings(pulled) + 2.0 * count_collapses(pulled, thr=8.0)
            if pull_s <= seed_s + 0.5:
                candidates["ref_shape"] = {
                    "corners": pulled,
                    "face": track.face,
                    "face_score": 0.55 if pull_s + 0.5 < seed_s else 0.35,
                    "alpha": a_ref,
                    "ref_meta": meta,
                    "struct_gain": float(seed_s - pull_s),
                }

    # score all
    scores = {
        name: _candidate_cost(
            d["corners"], raw, rel, pred_u, d.get("face_score", 0.0)
        )
        for name, d in candidates.items()
    }
    # structure bonus for ref_shape when it cleans wireframe
    if "ref_shape" in candidates:
        gain = float(candidates["ref_shape"].get("struct_gain", 0.0))
        scores["ref_shape"] = scores["ref_shape"] - 0.12 * max(gain, 0.0)

    # S9.0: previous-family cost bonus (lower cost = preferred)
    if use_family_hyst and track.prev_family is not None and not track_break:
        for name in list(scores.keys()):
            if candidate_family(name) == track.prev_family:
                scores[name] = float(scores[name]) - float(fam_bonus)

    raw_score = scores["raw"]
    # choose best that beats raw by margin (unless raw)
    best_name = "raw"
    best_score = raw_score
    margin = improve_margin
    for name, s in scores.items():
        if name == "raw":
            continue
        # T3.3/T3.4: slightly prefer temporal/prior/ref under occlusion pattern
        m = margin
        if use_prev_prior and name in {"prev_prior", "temp_blend", "single_fix", "ref_shape"}:
            m = 0.5 * improve_margin
        if name == "ref_shape":
            m = 0.25 * improve_margin
        if s < best_score - m:
            best_score = s
            best_name = name

    chosen = candidates[best_name]
    out = chosen["corners"].copy()
    alpha = np.asarray(chosen["alpha"], dtype=np.float64).copy()
    chosen_face = chosen.get("face")

    # T3.4 override: if ref cleans structure vs current pick, take it
    if use_ref_shape and "ref_shape" in candidates and best_name != "ref_shape":
        rs = candidates["ref_shape"]["corners"]
        cur_s = count_crossings(out) + 2.0 * count_collapses(out, thr=8.0)
        ref_s = count_crossings(rs) + 2.0 * count_collapses(rs, thr=8.0)
        if ref_s + 0.75 < cur_s:
            hi_move = 0
            for i in range(8):
                if rel[i] >= 0.60 and np.linalg.norm(rs[i] - out[i]) > 0.03 * CROP:
                    hi_move += 1
            if hi_move <= 1:
                out = rs.copy()
                alpha = np.asarray(candidates["ref_shape"]["alpha"], dtype=np.float64).copy()
                chosen_face = candidates["ref_shape"].get("face")
                best_name = "ref_shape"
                chosen = candidates["ref_shape"]

    # face hysteresis
    if use_multiface and chosen_face is not None:
        for fname, bank in list(track.face_bank.items()):
            bank.frames_since_update += 1
        if chosen_face not in track.face_bank:
            track.face_bank[chosen_face] = FaceBank()
        bank = track.face_bank[chosen_face]
        bank.win_streak += 1
        bank.score = float(chosen.get("face_score", 0.0))
        if "e" in chosen and chosen["e"] is not None:
            bank.e = np.asarray(chosen["e"], dtype=np.float64)
            bank.frames_since_update = 0
        if track.face is None:
            track.face = chosen_face
        elif chosen_face != track.face:
            old = track.face_bank.get(track.face) or FaceBank()
            if bank.win_streak >= face_switch_confirm or (
                bank.score >= old.score + 0.12
            ):
                track.face = chosen_face
            else:
                alt = candidates.get(f"face_{track.face}")
                if alt is not None:
                    out = alt["corners"].copy()
                    alpha = np.asarray(alt["alpha"], dtype=np.float64).copy()
                    chosen_face = track.face
                    best_name = f"face_{track.face}"
        for fname, b in track.face_bank.items():
            if fname != chosen_face:
                b.win_streak = 0

    # S9.0 cross-family switch gate (after ref override + face hysteresis)
    if use_family_hyst and track.prev_family is not None and not track_break:
        new_fam = candidate_family(best_name)
        if new_fam != track.prev_family:
            prev_best = None
            prev_name = None
            for name, s in scores.items():
                if candidate_family(name) != track.prev_family:
                    continue
                if prev_best is None or s < prev_best:
                    prev_best, prev_name = float(s), name
            allow = False
            cur_score = float(scores.get(best_name, best_score))
            if prev_best is not None and cur_score < prev_best - float(fam_margin):
                allow = True
            if new_fam == track.pending_family:
                track.pending_family_frames += 1
            else:
                track.pending_family = new_fam
                track.pending_family_frames = 1
            if track.pending_family_frames >= int(fam_confirm):
                allow = True
            if not allow and prev_name is not None and prev_name in candidates:
                best_name = prev_name
                best_score = prev_best
                chosen = candidates[best_name]
                out = chosen["corners"].copy()
                alpha = np.asarray(chosen["alpha"], dtype=np.float64).copy()
                chosen_face = chosen.get("face")
            elif allow:
                track.pending_family = None
                track.pending_family_frames = 0
        else:
            track.pending_family = None
            track.pending_family_frames = 0

    # high-reliability move guard (T2+)
    high_rel_moved = 0
    move_cap = high_rel_move_frac * CROP
    if use_guard:
        for i in range(8):
            disp = float(np.linalg.norm(out[i] - raw[i]))
            if rel[i] >= 0.60 and disp > move_cap:
                if i not in outliers:
                    out[i] = raw[i]
                    alpha[i] = 0.0
                    high_rel_moved += 1
        for i in range(8):
            if alpha[i] < 1e-6:
                continue
            for j in range(8):
                if i == j:
                    continue
                if rel[j] >= 0.60 and np.linalg.norm(out[i] - out[j]) < move_cap:
                    out[i] = raw[i]
                    alpha[i] = 0.0

    changed = [i for i in range(8) if np.linalg.norm(out[i] - raw[i]) > 0.5]

    # state machine (T4 / causal)
    state = "MEASURED"
    source = (
        "raw"
        if best_name == "raw"
        else (
            "temporal"
            if ("temp" in best_name or best_name in {"single_fix", "prev_prior", "ref_shape"})
            else "soft"
        )
    )
    draw = True
    reason_extra = ""

    # T3.1: refuse confident-looking wrong boxes on weak evidence (tablecloth / bg).
    if use_bg_gate:
        cx = count_crossings(out)
        col = count_collapses(out, thr=8.0)
        weak = (peak_mean < 0.38 and float(det_conf) < 0.50) or (
            peak_mean < 0.42 and n_rel <= 2
        )
        messy = cx >= 4 and peak_mean < 0.48
        # box aspect / size sanity via xyxy if present
        tiny_or_huge = False
        if xyxy is not None:
            xyxy = np.asarray(xyxy, dtype=np.float64)
            bw = float(xyxy[2] - xyxy[0])
            bh = float(xyxy[3] - xyxy[1])
            area = bw * bh
            # full frame ~8e6; Action4 crop usually mid. reject absurd
            if area < 80 * 80 or area > 1800 * 1800:
                tiny_or_huge = True
        # Prefer weak∨messy for button/tablecloth (loose); strict AND was too weak.
        suppress = tiny_or_huge or weak or messy or (
            track_break and peak_mean < 0.45 and cx >= 3
        )
        if suppress:
            draw = False
            state = "LOST"
            source = "bg_suppress"
            best_name = "bg_suppress"
            changed = []
            alpha = np.zeros(8)
            reason_extra = f":bg(p={peak_mean:.2f},nrel={n_rel},cx={cx})"
            # Clear corner temporal glue so we do not blend into tablecloth.
            track.prev_u = None
            track.prev_corners = None
            track.prev_family = None
            track.pending_family = None
            track.pending_family_frames = 0
            if soft_suppress_reset:
                # T3.2: keep last_good / face bank so reacquire is smoother.
                pass
            else:
                track.last_good_corners = None
                track.face = None
                track.face_bank = {}

    if use_state and draw:
        if n_rel >= 6 or (chosen_face is not None and n_rel >= 4):
            state = "MEASURED"
            track.hold_frames = 0
            track.reacquire_ok = min(track.reacquire_ok + 1, 3)
            track.last_good_corners = out.copy()
            track.last_good_u = to_norm(out)
        elif n_rel >= 3:
            state = "PARTIAL"
            track.hold_frames = 0
            track.last_good_corners = out.copy()
            track.last_good_u = to_norm(out)
        elif track.last_good_corners is not None and track.hold_frames < hold_max:
            state = "HELD"
            track.hold_frames += 1
            out = track.last_good_corners.copy()
            source = "held"
            best_name = "held"
            changed = []
            alpha = np.zeros(8)
        else:
            state = "LOST"
            track.hold_frames = hold_max + 1
            track.reacquire_ok = 0
            draw = False
            source = "lost"
            best_name = "lost"
            track.prev_family = None
            track.pending_family = None
            track.pending_family_frames = 0
        if track.state == "LOST" and state in {"MEASURED", "PARTIAL"}:
            if track.reacquire_ok < 3:
                draw = False
                state = "LOST"
                source = "reacquire"
                best_name = "reacquire"
                track.prev_family = None
                track.pending_family = None
                track.pending_family_frames = 0
        track.state = state
    elif not use_bg_gate or draw:
        track.state = "MEASURED" if draw else "LOST"
        if draw and n_rel >= 3:
            track.last_good_corners = out.copy()
            track.last_good_u = to_norm(out)
    else:
        track.state = state

    # update track memory from accepted output (if drawing / measured)
    if draw and state != "LOST":
        track.prev_u = to_norm(out)
        track.prev_corners = out.copy()
        track.prev_rel = rel.copy()
        if use_family_hyst and best_name not in {"held", "lost", "reacquire", "bg_suppress"}:
            track.prev_family = candidate_family(best_name)
    elif track.prev_u is None and track.last_good_u is not None and draw:
        track.prev_u = track.last_good_u.copy()
    if xyxy is not None:
        track.prev_xyxy = np.asarray(xyxy, dtype=np.float64)

    return TemporalFuseResult(
        corners=out,
        reliability=rel,
        state=state,
        source=source,
        chosen_candidate=best_name,
        chosen_face=chosen_face,
        changed_corner_ids=changed,
        draw=draw,
        alpha=alpha,
        candidate_scores={k: float(v) for k, v in scores.items()},
        temporal_residual8=resid,
        reason=f"{mode}:{best_name}:{state}{reason_extra}"
        + (":break" if track_break else ""),
        high_rel_moved=high_rel_moved,
        single_outlier=single_outlier,
    )


def offline_smooth_track(
    frames: list[dict],
    window: int = 7,
    hold_max: int = 8,
) -> list[np.ndarray]:
    """Bidirectional Huber-ish smooth of low-reliability corners in crop space.

    frames: list of dicts with keys corners(8x2), rel(8,), state
    Returns list of smoothed corners aligned to frames.
    """
    n = len(frames)
    if n == 0:
        return []
    arr = np.stack([np.asarray(f["corners"], dtype=np.float64) for f in frames], 0)
    rel = np.stack([np.asarray(f["rel"], dtype=np.float64) for f in frames], 0)
    states = [f.get("state", "MEASURED") for f in frames]
    out = arr.copy()
    half = window // 2
    for t in range(n):
        if states[t] == "LOST":
            continue
        # skip long gaps: if surrounding are LOST beyond hold, leave
        lo = max(0, t - half)
        hi = min(n, t + half + 1)
        for i in range(8):
            if rel[t, i] >= 0.60:
                continue  # hard anchor
            vals = []
            ws = []
            for k in range(lo, hi):
                if states[k] == "LOST":
                    continue
                if abs(k - t) > hold_max:
                    continue
                w = float(rel[k, i] + 0.15)
                # Huber-ish: downweight large jumps from center raw
                d = np.linalg.norm(arr[k, i] - arr[t, i])
                w *= 1.0 / (1.0 + (d / 12.0) ** 2)
                vals.append(arr[k, i])
                ws.append(w)
            if not vals:
                continue
            w = np.asarray(ws)[:, None]
            out[t, i] = (np.asarray(vals) * w).sum(axis=0) / max(w.sum(), 1e-6)
    return [out[t] for t in range(n)]
