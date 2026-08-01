#!/usr/bin/env python3
"""B9-S2: face-completion Oracle upper-bound audit (no training).

For each sample with a complete supervised 4-point anchor face AND complete
supervised opposite face, measure how well opposite corners can be recovered by:

1) GT anchor + per-image optimal projective stretch q
2) GT anchor + fixed 2D translation e (weak-perspective)
3) optionally B8.12a predicted anchor + optimal q

Gate (256 crop): opposite-face median err <= 5px AND PCK@10 >= 85% on domains
that have enough complete opposite faces. If FAIL → pause hard structure head.
"""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]

FACES = {
    "z-": {"corners": [0, 1, 2, 3], "opposite": "z+", "pairs": [(0, 4), (1, 5), (2, 6), (3, 7)]},
    "z+": {"corners": [4, 5, 6, 7], "opposite": "z-", "pairs": [(4, 0), (5, 1), (6, 2), (7, 3)]},
    "x-": {"corners": [0, 1, 5, 4], "opposite": "x+", "pairs": [(0, 3), (1, 2), (5, 6), (4, 7)]},
    "x+": {"corners": [3, 2, 6, 7], "opposite": "x-", "pairs": [(3, 0), (2, 1), (6, 5), (7, 4)]},
    "y-": {"corners": [0, 3, 7, 4], "opposite": "y+", "pairs": [(0, 1), (3, 2), (7, 6), (4, 5)]},
    "y+": {"corners": [1, 2, 6, 5], "opposite": "y-", "pairs": [(1, 0), (2, 3), (6, 7), (5, 4)]},
}


def load_schema(path: Path) -> dict:
    return json.loads(path.read_text())


def face_uv(corners_3d: np.ndarray, idxs: list[int]) -> np.ndarray:
    """Build planar UV (N,2) from 3D corners of a face (drop the nearly-constant axis)."""
    pts = corners_3d[idxs]
    ranges = pts.max(axis=0) - pts.min(axis=0)
    drop = int(np.argmin(ranges))
    keep = [i for i in range(3) if i != drop]
    return pts[:, keep].astype(np.float64)


def estimate_H(uv: np.ndarray, xy: np.ndarray) -> np.ndarray | None:
    """DLT homography uv(N,2)->xy(N,2), Frobenius-normalized."""
    if uv.shape[0] < 4:
        return None
    H, mask = cv2.findHomography(uv.astype(np.float32), xy.astype(np.float32), method=0)
    if H is None:
        return None
    n = np.linalg.norm(H)
    if n < 1e-12:
        return None
    return H / n


def apply_H(H: np.ndarray, uv: np.ndarray) -> np.ndarray:
    ones = np.ones((uv.shape[0], 1), dtype=np.float64)
    hom = np.concatenate([uv, ones], axis=1)  # (N,3)
    proj = (H @ hom.T).T
    w = proj[:, 2:3]
    w = np.where(np.abs(w) < 1e-9, 1e-9, w)
    return proj[:, :2] / w


def solve_q_optimal(H: np.ndarray, uv: np.ndarray, xy_opp: np.ndarray) -> np.ndarray:
    """Solve q in R^3: π(H u + q) ≈ xy_opp  (d absorbed into q)."""
    # For each point: 2 equations
    A = []
    b = []
    Vu = (H @ np.concatenate([uv, np.ones((len(uv), 1))], axis=1).T).T  # (N,3)
    for i in range(len(uv)):
        vx, vy, vz = Vu[i]
        px, py = xy_opp[i]
        # qx - px qz = px vz - vx
        A.append([1.0, 0.0, -px])
        b.append(px * vz - vx)
        A.append([0.0, 1.0, -py])
        b.append(py * vz - vy)
    A = np.asarray(A, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    q, *_ = np.linalg.lstsq(A, b, rcond=None)
    return q


def complete_with_q(H: np.ndarray, uv: np.ndarray, q: np.ndarray) -> np.ndarray:
    Vu = (H @ np.concatenate([uv, np.ones((len(uv), 1))], axis=1).T).T
    proj = Vu + q[None, :]
    w = proj[:, 2:3]
    w = np.where(np.abs(w) < 1e-9, 1e-9, w)
    return proj[:, :2] / w


def complete_with_e(xy_anchor: np.ndarray, xy_opp_gt: np.ndarray | None = None, e: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    if e is None:
        assert xy_opp_gt is not None
        e = (xy_opp_gt - xy_anchor).mean(axis=0)
    return xy_anchor + e[None, :], e


def edge_crossings(corners: np.ndarray, edges: list[list[int]]) -> int:
    """Count 2D segment intersections among non-adjacent edges (rough illegal-structure proxy)."""
    def orient(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    def intersect(a, b, c, d):
        if max(a[0], b[0]) < min(c[0], d[0]) - 1e-6:
            return False
        if max(c[0], d[0]) < min(a[0], b[0]) - 1e-6:
            return False
        if max(a[1], b[1]) < min(c[1], d[1]) - 1e-6:
            return False
        if max(c[1], d[1]) < min(a[1], b[1]) - 1e-6:
            return False
        o1, o2 = orient(a, b, c), orient(a, b, d)
        o3, o4 = orient(c, d, a), orient(c, d, b)
        return (o1 * o2 < 0) and (o3 * o4 < 0)

    segs = [(corners[i], corners[j], i, j) for i, j in edges]
    n = 0
    for i in range(len(segs)):
        for j in range(i + 1, len(segs)):
            a, b, ia, ib = segs[i]
            c, d, ic, id_ = segs[j]
            share = len({ia, ib, ic, id_}) < 4
            if share:
                continue
            if intersect(a, b, c, d):
                n += 1
    return n


def collapse_count(corners: np.ndarray, thr: float = 8.0) -> int:
    n = 0
    for i in range(8):
        for j in range(i + 1, 8):
            if np.linalg.norm(corners[i] - corners[j]) < thr:
                n += 1
    return n


def errs(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    return np.linalg.norm(pred - gt, axis=1)


def summarize_errors(all_errs: list[float]) -> dict:
    if not all_errs:
        return {"n_points": 0}
    a = np.asarray(all_errs, dtype=np.float64)
    return {
        "n_points": int(a.size),
        "mean": float(a.mean()),
        "median": float(np.median(a)),
        "p95": float(np.percentile(a, 95)),
        "pck@5": float((a <= 5).mean()),
        "pck@10": float((a <= 10).mean()),
        "pck@15": float((a <= 15).mean()),
    }


def get_corners_array(row: dict) -> np.ndarray:
    amodal = row.get("corners_2d_amodal") or row.get("corners_2d_crop")
    out = np.full((8, 2), np.nan, dtype=np.float64)
    for i in range(8):
        xy = amodal[i]
        if xy is not None and xy[0] is not None and xy[1] is not None:
            try:
                x, y = float(xy[0]), float(xy[1])
                if math.isfinite(x) and math.isfinite(y):
                    out[i] = [x, y]
            except Exception:
                pass
    return out


def get_sup(row: dict) -> np.ndarray:
    if "supervision_mask" in row:
        return np.asarray(row["supervision_mask"], dtype=np.int32)
    if "corner_valid" in row:
        return np.asarray(row["corner_valid"], dtype=np.int32)
    c = get_corners_array(row)
    return np.isfinite(c).all(axis=1).astype(np.int32)


def load_pred_ckpt_corners(
    ckpt: Path,
    rows: list[dict],
    device: str = "cuda",
) -> dict[str, np.ndarray]:
    """Run B8.12a on crops; return sample_id -> (8,2) crop coords."""
    import sys

    sys.path.insert(0, str(ROOT / "scripts/05_test"))
    from infer_crop_pose import decode_local_softargmax, load_corner_model

    net, ckpt_obj, has_vis = load_corner_model(str(ckpt), device)
    cfg = ckpt_obj.get("model_config", {}) if isinstance(ckpt_obj, dict) else {}
    hm_size = int(cfg.get("heatmap_size", 64))
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(3, 1, 1)
    out = {}
    net.eval()
    with torch.no_grad():
        for r in rows:
            img = cv2.imread(r["crop_image"], cv2.IMREAD_COLOR)
            if img is None:
                continue
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            t = torch.from_numpy(rgb.transpose(2, 0, 1)).float().to(device) / 255.0
            t = (t - mean) / std
            pred = net(t.unsqueeze(0))
            if isinstance(pred, (tuple, list)):
                logits = pred[0]
            elif isinstance(pred, dict):
                logits = pred["heatmaps"]
            else:
                logits = pred
            corners_hm = decode_local_softargmax(logits)
            h, w = img.shape[:2]
            c = corners_hm[0].detach().cpu().numpy()
            scale_x = (w - 1) / max(hm_size - 1, 1)
            scale_y = (h - 1) / max(hm_size - 1, 1)
            xy = np.stack([c[:, 0] * scale_x, c[:, 1] * scale_y], axis=1)
            out[r["sample_id"]] = xy.astype(np.float64)
            _ = has_vis  # loaded for future peak/vis fusion
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--manifest",
        type=Path,
        default=ROOT / "data/03_network/bb8_b9_label_contract_v1/manifest.jsonl",
    )
    ap.add_argument(
        "--schema",
        type=Path,
        default=ROOT / "data/03_network/action4_bb8_schema_v1.json",
    )
    ap.add_argument(
        "--ckpt",
        type=Path,
        default=ROOT / "data/04_train/corner_heatmap_v3_b8_12a_from11a/best.pt",
    )
    ap.add_argument("--device", default="cuda")
    ap.add_argument(
        "--out-json",
        type=Path,
        default=ROOT / "data/05_test/COMPARE_B9_oracle_face_completion.json",
    )
    ap.add_argument(
        "--out-vis",
        type=Path,
        default=ROOT / "data/05_test/VIEW_B9_oracle_good_bad.jpg",
    )
    ap.add_argument("--skip-pred", action="store_true")
    args = ap.parse_args()

    schema = load_schema(args.schema)
    corners_3d = np.asarray(schema["corners_3d_mm"], dtype=np.float64)
    edges = schema["edges"]
    rows = [json.loads(l) for l in args.manifest.read_text().splitlines() if l.strip()]
    # Prefer real + a capped synth for speed
    real_rows = [r for r in rows if str(r.get("domain", "")).startswith("real")]
    synth_rows = [r for r in rows if str(r.get("domain", "")).startswith("synth")]
    rng = np.random.default_rng(20260731)
    if len(synth_rows) > 120:
        idx = rng.choice(len(synth_rows), size=120, replace=False)
        synth_rows = [synth_rows[i] for i in idx]
    eval_rows = real_rows + synth_rows

    preds = {}
    if not args.skip_pred and args.ckpt.exists():
        print(f"[oracle] running B8.12a predictions on {len(eval_rows)} crops...")
        try:
            preds = load_pred_ckpt_corners(args.ckpt, eval_rows, device=args.device)
        except Exception as e:
            print(f"[oracle] pred failed ({e}); continuing GT-only modes")
            preds = {}

    # collectors: mode -> domain -> face -> list of point errors
    collectors = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    structure_stats = defaultdict(lambda: defaultdict(lambda: {"cross": 0, "collapse": 0, "n": 0}))
    per_sample = []

    for r in eval_rows:
        domain = r["domain"]
        gt = get_corners_array(r)
        sup = get_sup(r)
        pred = preds.get(r["sample_id"])

        for face_name, face in FACES.items():
            idxs = face["corners"]
            pairs = face["pairs"]
            opp_idxs = [b for _, b in pairs]
            if not all(int(sup[i]) == 1 and np.isfinite(gt[i]).all() for i in idxs):
                continue
            if not all(int(sup[i]) == 1 and np.isfinite(gt[i]).all() for i in opp_idxs):
                continue

            uv = face_uv(corners_3d, idxs)
            xy_a = gt[idxs]
            xy_o = gt[opp_idxs]
            H = estimate_H(uv, xy_a)
            if H is None:
                continue

            # Mode 1: GT + optimal q
            q = solve_q_optimal(H, uv, xy_o)
            pred_o_q = complete_with_q(H, uv, q)
            e_q = errs(pred_o_q, xy_o)
            collectors["gt_opt_q"][domain][face_name].extend(e_q.tolist())

            # Mode 2: GT + fixed e
            pred_o_e, _e = complete_with_e(xy_a, xy_o)
            e_e = errs(pred_o_e, xy_o)
            collectors["gt_fixed_e"][domain][face_name].extend(e_e.tolist())

            # Rebuild full 8 for structure checks (opt q)
            full = gt.copy()
            for (a, b), p in zip(pairs, pred_o_q):
                full[b] = p
            structure_stats["gt_opt_q"][domain]["n"] += 1
            structure_stats["gt_opt_q"][domain]["cross"] += edge_crossings(full, edges)
            structure_stats["gt_opt_q"][domain]["collapse"] += collapse_count(full)

            # Mode 3: pred anchor + opt q (fit q to GT opposite for upper bound of structure given noisy anchor)
            if pred is not None and np.isfinite(pred[idxs]).all():
                xy_a_p = pred[idxs]
                Hp = estimate_H(uv, xy_a_p)
                if Hp is not None:
                    qp = solve_q_optimal(Hp, uv, xy_o)  # still oracle q vs GT opp
                    pred_from_pred_anchor = complete_with_q(Hp, uv, qp)
                    collectors["pred_anchor_opt_q"][domain][face_name].extend(
                        errs(pred_from_pred_anchor, xy_o).tolist()
                    )
                    # Also: complete using e estimated from pred? skip
                    # More realistic: use q fitted on GT? already above.
                    # Alternative realistic: e from mean of pred pairs if both predicted - skip for oracle.

            per_sample.append(
                {
                    "sample_id": r["sample_id"],
                    "domain": domain,
                    "face": face_name,
                    "gt_opt_q_mean": float(e_q.mean()),
                    "gt_fixed_e_mean": float(e_e.mean()),
                }
            )

    def pack_mode(mode: str) -> dict:
        out = {}
        for domain, faces in collectors[mode].items():
            face_sum = {}
            all_e = []
            for fn, errs_list in faces.items():
                face_sum[fn] = summarize_errors(errs_list)
                all_e.extend(errs_list)
            out[domain] = {
                "by_face": face_sum,
                "overall": summarize_errors(all_e),
                "structure": structure_stats[mode].get(domain, {}),
            }
        # global
        all_e = []
        for faces in collectors[mode].values():
            for errs_list in faces.values():
                all_e.extend(errs_list)
        out["_all"] = {"overall": summarize_errors(all_e)}
        return out

    report = {
        "purpose": "B9-S2 face completion oracle upper bound",
        "schema_id": schema["schema_id"],
        "n_eval_rows": len(eval_rows),
        "n_real": len(real_rows),
        "n_synth_sampled": len(synth_rows),
        "n_pred_available": len(preds),
        "modes": {
            "gt_opt_q": pack_mode("gt_opt_q"),
            "gt_fixed_e": pack_mode("gt_fixed_e"),
            "pred_anchor_opt_q": pack_mode("pred_anchor_opt_q"),
        },
        "gates": {
            "median_le_5": None,
            "pck10_ge_85": None,
            "note": "Evaluated on domains with overall n_points>=40; hard/spaced often lack full opposite faces.",
        },
    }

    # Gate on synth + legacy full-8 domains primarily
    gate_domains = []
    for d in ["synth_current_v5", "real_adapt", "real_val", "real_final"]:
        ov = report["modes"]["gt_opt_q"].get(d, {}).get("overall", {})
        if ov.get("n_points", 0) >= 40:
            gate_domains.append(d)
    med_ok = all(
        report["modes"]["gt_opt_q"][d]["overall"]["median"] <= 5.0 for d in gate_domains
    ) if gate_domains else False
    pck_ok = all(
        report["modes"]["gt_opt_q"][d]["overall"]["pck@10"] >= 0.85 for d in gate_domains
    ) if gate_domains else False
    report["gates"]["gate_domains"] = gate_domains
    report["gates"]["median_le_5"] = med_ok
    report["gates"]["pck10_ge_85"] = pck_ok

    # hard/spaced note: how many complete opposite faces exist
    coverage = {}
    for d in ["real_hard_b8", "real_hard_holdout", "real_spaced_b86", "real_spaced_holdout"]:
        by = report["modes"]["gt_opt_q"].get(d, {}).get("by_face", {})
        coverage[d] = {fn: by.get(fn, {}).get("n_points", 0) // 4 for fn in FACES}
    report["complete_opposite_face_instances_approx"] = coverage

    if med_ok and pck_ok:
        report["verdict"] = "PASS_STRUCTURE_ORACLE"
        report["decision"] = "Structure head allowed with soft fusion; still require S6 safety."
    else:
        report["verdict"] = "FAIL_OR_INSUFFICIENT"
        report["decision"] = (
            "Pause hard projective structure head. Prefer center+offset soft joint head; "
            "inspect labels / schema / distortion if synth also fails."
        )

    args.out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")

    # Visualization: best/worst GT-opt-q samples
    if per_sample:
        ranked = sorted(per_sample, key=lambda x: x["gt_opt_q_mean"])
        picks = ranked[:3] + ranked[-3:]
        tiles = []
        for p in picks:
            r = next(x for x in eval_rows if x["sample_id"] == p["sample_id"])
            img = cv2.imread(r["crop_image"], cv2.IMREAD_COLOR)
            if img is None:
                continue
            gt = get_corners_array(r)
            face = FACES[p["face"]]
            idxs = face["corners"]
            pairs = face["pairs"]
            uv = face_uv(corners_3d, idxs)
            H = estimate_H(uv, gt[idxs])
            q = solve_q_optimal(H, uv, gt[[b for _, b in pairs]])
            pred_o = complete_with_q(H, uv, q)
            vis = img.copy()
            for i in idxs:
                cv2.circle(vis, (int(gt[i, 0]), int(gt[i, 1])), 4, (0, 255, 0), -1)
            for (a, b), pr in zip(pairs, pred_o):
                cv2.circle(vis, (int(gt[b, 0]), int(gt[b, 1])), 4, (255, 0, 0), -1)
                cv2.circle(vis, (int(pr[0]), int(pr[1])), 4, (0, 255, 255), 2)
                cv2.line(
                    vis,
                    (int(gt[a, 0]), int(gt[a, 1])),
                    (int(pr[0]), int(pr[1])),
                    (0, 200, 255),
                    1,
                )
            cv2.putText(
                vis,
                f"{p['domain'][:12]} {p['face']} q={p['gt_opt_q_mean']:.1f}",
                (8, 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
            tiles.append(vis)
        if tiles:
            # pad to 6
            while len(tiles) < 6:
                tiles.append(np.zeros_like(tiles[0]))
            row1 = np.concatenate(tiles[:3], axis=1)
            row2 = np.concatenate(tiles[3:6], axis=1)
            canvas = np.concatenate([row1, row2], axis=0)
            cv2.imwrite(str(args.out_vis), canvas)

    print(
        json.dumps(
            {
                "out": str(args.out_json),
                "vis": str(args.out_vis),
                "verdict": report["verdict"],
                "gates": report["gates"],
                "gt_opt_q_all": report["modes"]["gt_opt_q"]["_all"],
                "gt_fixed_e_all": report["modes"]["gt_fixed_e"]["_all"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
