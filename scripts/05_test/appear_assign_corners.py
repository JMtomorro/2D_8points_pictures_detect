#!/usr/bin/env python3
"""Plan A appearance ID: match local patches around peaks to a labeled gallery.

Geometry alone cannot break Action4 box symmetry. This module uses appearance:
1. Build a gallery of (feature, corner_id) from labeled real (+ optional synth).
2. At inference, take each heatmap peak's local patch feature.
3. Softmax / kNN vote → cost matrix → Hungarian unique IDs.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from torchvision import models


@dataclass
class AppearAssignResult:
    corners_2d: np.ndarray  # (8,2) peaks reordered to object IDs
    peaks_2d: np.ndarray
    perm: np.ndarray  # object j <- network/peak index perm[j]
    conf: np.ndarray
    ok: bool


class PatchEncoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        m = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        self.stem = torch.nn.Sequential(m.conv1, m.bn1, m.relu, m.maxpool)
        self.layer1 = m.layer1
        self.layer2 = m.layer2
        self.pool = torch.nn.AdaptiveAvgPool2d(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.pool(x).flatten(1)
        return F.normalize(x, dim=1)


def _extract_patches(
    rgb: np.ndarray, xy: np.ndarray, patch: int = 48
) -> np.ndarray:
    """rgb HxWx3 uint8, xy (N,2) in image pixels → (N,3,P,P) float01 ImageNet-norm ready."""
    h, w = rgb.shape[:2]
    half = patch // 2
    out = np.zeros((len(xy), patch, patch, 3), dtype=np.float32)
    for i, (x, y) in enumerate(xy):
        cx, cy = int(round(x)), int(round(y))
        x1, y1 = cx - half, cy - half
        x2, y2 = x1 + patch, y1 + patch
        canvas = np.zeros((patch, patch, 3), dtype=np.uint8)
        sx1, sy1 = max(0, x1), max(0, y1)
        sx2, sy2 = min(w, x2), min(h, y2)
        dx1, dy1 = sx1 - x1, sy1 - y1
        dx2, dy2 = dx1 + (sx2 - sx1), dy1 + (sy2 - sy1)
        if sx2 > sx1 and sy2 > sy1:
            canvas[dy1:dy2, dx1:dx2] = rgb[sy1:sy2, sx1:sx2]
        out[i] = canvas.astype(np.float32) / 255.0
    return out


def _to_tensor(patches: np.ndarray, device: torch.device) -> torch.Tensor:
    # patches N,H,W,3 → N,3,H,W normalized
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 1, 3)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 1, 3)
    x = (patches - mean) / std
    t = torch.from_numpy(x.transpose(0, 3, 1, 2)).float().to(device)
    return t


class AppearanceGallery:
    def __init__(self, feats: np.ndarray, ids: np.ndarray, patch: int = 48):
        self.feats = feats.astype(np.float32)  # (M,D) L2-normalized
        self.ids = ids.astype(int)
        self.patch = patch
        self.prototypes = np.zeros((8, feats.shape[1]), dtype=np.float32)
        for j in range(8):
            mask = self.ids == j
            if mask.any():
                p = self.feats[mask].mean(axis=0)
                self.prototypes[j] = p / (np.linalg.norm(p) + 1e-8)
            else:
                self.prototypes[j] = 0.0

    @classmethod
    def build_from_manifest(
        cls,
        manifest: Path,
        encoder: PatchEncoder,
        device: torch.device,
        patch: int = 48,
        max_synth: int = 400,
        domains_prefix: tuple[str, ...] = ("real",),
    ) -> "AppearanceGallery":
        rows = [
            json.loads(l)
            for l in Path(manifest).read_text().splitlines()
            if l.strip()
        ]
        real = [r for r in rows if str(r.get("domain", "")).startswith(domains_prefix)]
        synth = [r for r in rows if str(r.get("domain", "")).startswith("synth")]
        if len(synth) > max_synth:
            rng = np.random.default_rng(0)
            synth = list(rng.choice(synth, size=max_synth, replace=False))
        use = real + synth
        feats, ids = [], []
        encoder.eval()
        with torch.no_grad():
            for r in use:
                img = cv2.imread(str(r["crop_image"]), cv2.IMREAD_COLOR)
                if img is None:
                    continue
                rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                if rgb.shape[:2] != (256, 256):
                    rgb = cv2.resize(rgb, (256, 256))
                gt = np.asarray(r["corners_2d_crop"], float)
                valid = np.asarray(r.get("corner_valid", [1] * 8), int).astype(bool)
                valid &= np.isfinite(gt).all(axis=1)
                if not valid.any():
                    continue
                xy = gt[valid]
                idv = np.where(valid)[0]
                patches = _extract_patches(rgb, xy, patch=patch)
                t = _to_tensor(patches, device)
                f = encoder(t).cpu().numpy()
                feats.append(f)
                ids.append(idv)
        feats_a = np.concatenate(feats, axis=0)
        ids_a = np.concatenate(ids, axis=0)
        return cls(feats_a, ids_a, patch=patch)

    def assign(
        self,
        rgb: np.ndarray,
        peaks: np.ndarray,
        peak_conf: np.ndarray | None = None,
        encoder: PatchEncoder | None = None,
        device: torch.device | None = None,
        conf_thresh: float = 0.25,
        temperature: float = 0.07,
    ) -> AppearAssignResult:
        assert encoder is not None and device is not None
        peaks = np.asarray(peaks, float).reshape(8, 2)
        conf = (
            np.asarray(peak_conf, float).reshape(8)
            if peak_conf is not None
            else np.ones(8)
        )
        # Use high-conf peaks as candidates; still 8 channels but may be scrambled.
        patches = _extract_patches(rgb, peaks, patch=self.patch)
        with torch.no_grad():
            f = encoder(_to_tensor(patches, device)).cpu().numpy()
        # Cost: negative cosine sim to prototypes (object IDs 0..7)
        sim = f @ self.prototypes.T  # (8 peaks, 8 ids)
        # Softly ignore low-conf peaks by making them expensive for all IDs.
        cost = -sim / temperature
        for i in range(8):
            if conf[i] < conf_thresh:
                cost[i, :] += 5.0 * (conf_thresh - conf[i])
        ri, ci = linear_sum_assignment(cost)
        # perm[object_id] = peak_index
        perm = np.full(8, -1, dtype=int)
        for r, c in zip(ri, ci):
            perm[c] = int(r)
        ordered = peaks[perm]
        return AppearAssignResult(
            corners_2d=ordered,
            peaks_2d=peaks,
            perm=perm,
            conf=conf[perm],
            ok=True,
        )


def main():
    import argparse
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from infer_crop_pose import ResNetFPNCornerNet, decode_local_softargmax

    p = argparse.ArgumentParser()
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--gallery-manifest", type=Path, default=None)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    device = torch.device(
        args.device if args.device != "cpu" and torch.cuda.is_available() else "cpu"
    )
    enc = PatchEncoder().to(device)
    gal_path = args.gallery_manifest or args.manifest
    print("building gallery from", gal_path)
    gallery = AppearanceGallery.build_from_manifest(gal_path, enc, device)
    print("gallery size", len(gallery.ids), "per-id", [int((gallery.ids == j).sum()) for j in range(8)])

    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    hm = int(ckpt.get("model_config", {}).get("heatmap_size", 64))
    model = ResNetFPNCornerNet(hm).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(3, 1, 1)

    rows = [json.loads(l) for l in args.manifest.read_text().splitlines() if l.strip()]
    # Eval only on holdout/final/val — gallery includes train; exclude train domains from fair set.
    eval_domains = {
        "real_val",
        "real_final",
        "real_hard_holdout",
        "real_adapt",
        "real_hard_b8",
    }

    def metrics(items):
        same, hung, non, p10 = [], [], [], []
        for it in items:
            gt = np.asarray(it["gt"], float)
            pr = np.asarray(it["pred"], float)
            valid = np.asarray(it["valid"], bool) & np.isfinite(gt).all(1)
            if not valid.any():
                continue
            d = np.linalg.norm(gt[valid] - pr[valid], axis=1)
            same.append(float(d.mean()))
            p10.extend((d < 10).tolist())
            cost = np.linalg.norm(gt[:, None, :] - pr[None, :, :], axis=2)
            vi = np.where(valid)[0]
            sub = cost[np.ix_(vi, vi)]
            ri, ci = linear_sum_assignment(sub)
            hung.append(float(sub[ri, ci].mean()))
            non.append(0.0 if np.array_equal(ri, ci) else 1.0)
        return {
            "n": len(same),
            "same_id_mean_px": float(np.mean(same)) if same else None,
            "hungarian_mean_px": float(np.mean(hung)) if hung else None,
            "non_id": float(np.mean(non)) if non else None,
            "pck@10": float(np.mean(p10)) if p10 else None,
        }

    buckets = {"raw": [], "appear": [], "appear_no_trainleak": []}
    # For no_trainleak: rebuild gallery without the eval sample's domain train peers — approx: gallery only synth+other
    # Simpler: gallery from synth only for fair appear_no_trainleak.
    gallery_synth = AppearanceGallery.build_from_manifest(
        gal_path, enc, device, domains_prefix=("synth",), max_synth=800
    )

    for r in rows:
        dom = r.get("domain", "unknown")
        if dom not in eval_domains:
            continue
        img = cv2.imread(str(r["crop_image"]), cv2.IMREAD_COLOR)
        if img is None:
            continue
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        if rgb.shape[:2] != (256, 256):
            rgb = cv2.resize(rgb, (256, 256))
        tensor = torch.from_numpy(rgb.transpose(2, 0, 1)).float().to(device) / 255.0
        tensor = ((tensor - mean) / std).unsqueeze(0)
        with torch.no_grad():
            logits = model(tensor)
            peaks = decode_local_softargmax(logits)[0].cpu().numpy() * ((256 - 1) / (hm - 1))
            conf = torch.sigmoid(logits).amax(dim=(-1, -2))[0].cpu().numpy()
        gt = np.asarray(r["corners_2d_crop"], float)
        valid = np.asarray(r.get("corner_valid", [1] * 8), int)
        item_base = {"domain": dom, "gt": gt.tolist(), "valid": valid.tolist()}
        buckets["raw"].append({**item_base, "pred": peaks.tolist()})
        aa = gallery.assign(rgb, peaks, conf, encoder=enc, device=device)
        buckets["appear"].append({**item_base, "pred": aa.corners_2d.tolist()})
        aa2 = gallery_synth.assign(rgb, peaks, conf, encoder=enc, device=device)
        buckets["appear_no_trainleak"].append({**item_base, "pred": aa2.corners_2d.tolist()})

    out = {"checkpoint": str(args.checkpoint), "methods": {}}
    print(f"{'method':22} {'domain':18} {'mean':>8} {'pck10':>8} {'nonid':>8}")
    for name, items in buckets.items():
        out["methods"][name] = {"all": metrics(items), "by_domain": {}}
        for d in sorted({i["domain"] for i in items}):
            m = metrics([i for i in items if i["domain"] == d])
            out["methods"][name]["by_domain"][d] = m
            print(
                f"{name:22} {d:18} {m.get('same_id_mean_px') or 0:8.2f} "
                f"{(m.get('pck@10') or 0)*100:7.1f}% {(m.get('non_id') or 0)*100:7.1f}%"
            )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n")
    print("wrote", args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
