#!/usr/bin/env python3
"""Minimal fixed-reference shape prior (B9-S4/S5 lite, inference only).

Uses 1–2 clear full-8 numbered crops as identity+shape templates.
High-reliability query corners estimate a similarity transform; low-reliability
corners are softly pulled toward the warped reference shape.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def umeyama_similarity(src: np.ndarray, dst: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Return scale, R(2x2), t(2,) mapping src -> dst (2D)."""
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    assert src.shape == dst.shape and src.shape[1] == 2
    n = src.shape[0]
    mu_s = src.mean(axis=0)
    mu_d = dst.mean(axis=0)
    xs = src - mu_s
    xd = dst - mu_d
    var_s = float((xs**2).sum() / n)
    cov = (xd.T @ xs) / n
    U, S, Vt = np.linalg.svd(cov)
    R = U @ Vt
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = U @ Vt
    scale = float(np.sum(S) / max(var_s, 1e-12))
    t = mu_d - scale * (R @ mu_s)
    return scale, R, t


def apply_sim(pts: np.ndarray, scale: float, R: np.ndarray, t: np.ndarray) -> np.ndarray:
    pts = np.asarray(pts, dtype=np.float64)
    return (scale * (pts @ R.T)) + t


class RefShapeBank:
    def __init__(self, items: list[dict]):
        self.items = []
        for it in items:
            c = np.asarray(it["corners_2d_crop"], dtype=np.float64)
            if c.shape != (8, 2):
                continue
            self.items.append(
                {
                    "id": it.get("id") or it.get("name") or "ref",
                    "corners": c,
                    "u": c / 256.0,
                }
            )

    @classmethod
    def from_json(cls, path: Path) -> "RefShapeBank":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        items = data.get("refs") if isinstance(data, dict) else data
        return cls(list(items))

    def __len__(self) -> int:
        return len(self.items)

    def predict(
        self,
        query_corners: np.ndarray,
        reliability: np.ndarray,
        *,
        min_hi: int = 3,
        hi_thr: float = 0.55,
    ) -> tuple[np.ndarray | None, dict]:
        """Warp best-matching ref into query crop; return predicted 8 corners."""
        q = np.asarray(query_corners, dtype=np.float64)
        rel = np.asarray(reliability, dtype=np.float64)
        hi = np.where(rel >= hi_thr)[0]
        if len(hi) < min_hi or not self.items:
            return None, {"reason": "insufficient_hi", "n_hi": int(len(hi))}

        best = None
        best_meta = {}
        for it in self.items:
            ref = it["corners"]
            try:
                scale, R, t = umeyama_similarity(ref[hi], q[hi])
            except np.linalg.LinAlgError:
                continue
            if not (0.55 <= scale <= 1.85):
                continue
            pred = apply_sim(ref, scale, R, t)
            fit = float(np.linalg.norm(pred[hi] - q[hi], axis=1).mean())
            # prefer tight fit on high-rel anchors
            score = fit
            if best is None or score < best["score"]:
                best = {"pred": pred, "score": score, "id": it["id"], "scale": scale}
                best_meta = {
                    "ref_id": it["id"],
                    "fit_px": fit,
                    "scale": scale,
                    "n_hi": int(len(hi)),
                }
        if best is None:
            return None, {"reason": "no_valid_ref"}
        return best["pred"], best_meta


def soft_pull_to_ref(
    query: np.ndarray,
    pred: np.ndarray,
    reliability: np.ndarray,
    *,
    lo_thr: float = 0.50,
    max_w: float = 0.75,
) -> tuple[np.ndarray, np.ndarray]:
    """Blend low-rel corners toward ref prediction; keep high-rel mostly fixed."""
    q = np.asarray(query, dtype=np.float64).copy()
    p = np.asarray(pred, dtype=np.float64)
    rel = np.asarray(reliability, dtype=np.float64)
    alpha = np.zeros(8, dtype=np.float64)
    for i in range(8):
        w = float(np.clip((lo_thr - rel[i]) / max(lo_thr, 1e-6), 0.0, 1.0)) * max_w
        if w < 0.05:
            continue
        # also don't yank farther than 40px in one shot
        delta = p[i] - q[i]
        dist = float(np.linalg.norm(delta))
        if dist > 40.0:
            delta = delta * (40.0 / dist)
            w = min(w, 0.55)
        q[i] = q[i] + w * delta
        alpha[i] = w
    return q, alpha
