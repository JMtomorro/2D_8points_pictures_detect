#!/usr/bin/env python3
"""S9.3 temporal-conditioned BB8 model (plan §9).

RGB → ResNet18-FPN
Prior 8×HM + 8×rel → PriorEncoder
Fused feature → residual HM / center HM / 8×2 offset / visibility / objectness
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


class ResNetFPNBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        backbone = models.resnet18(weights=None)
        self.stem = nn.Sequential(
            backbone.conv1, backbone.bn1, backbone.relu, backbone.maxpool
        )
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.layer4 = backbone.layer4
        self.lat4 = nn.Conv2d(512, 128, 1)
        self.lat3 = nn.Conv2d(256, 128, 1)
        self.lat2 = nn.Conv2d(128, 128, 1)
        self.lat1 = nn.Conv2d(64, 128, 1)
        self.smooth = nn.Sequential(
            nn.Conv2d(128, 128, 3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        c1 = self.layer1(x)
        c2 = self.layer2(c1)
        c3 = self.layer3(c2)
        c4 = self.layer4(c3)
        p4 = self.lat4(c4)
        p3 = self.lat3(c3) + F.interpolate(p4, size=c3.shape[-2:], mode="nearest")
        p2 = self.lat2(c2) + F.interpolate(p3, size=c2.shape[-2:], mode="nearest")
        p1 = self.lat1(c1) + F.interpolate(p2, size=c1.shape[-2:], mode="nearest")
        return self.smooth(p1)


class PriorEncoder(nn.Module):
    """Encode previous posterior heatmaps + reliability into FPN-scale features."""

    def __init__(self, in_ch: int = 16, out_ch: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, prior: torch.Tensor, feat_hw: tuple[int, int]) -> torch.Tensor:
        # prior: B,16,64,64
        x = self.net(prior)
        if x.shape[-2:] != feat_hw:
            x = F.interpolate(x, size=feat_hw, mode="bilinear", align_corners=True)
        return x


class TemporalCornerNet(nn.Module):
    def __init__(self, heatmap_size: int = 64, n_obj: int = 3, offset_tanh_scale: float = 1.5):
        super().__init__()
        self.heatmap_size = int(heatmap_size)
        self.offset_tanh_scale = float(offset_tanh_scale)
        self.backbone = ResNetFPNBackbone()
        self.prior_enc = PriorEncoder(16, 128)
        self.fuse = nn.Sequential(
            nn.Conv2d(128, 128, 3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
        )
        self.head_corner = nn.Sequential(
            nn.Conv2d(128, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 8, 1),
        )
        self.head_center = nn.Sequential(
            nn.Conv2d(128, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 1, 1),
        )
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.head_offset = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 16),
        )
        self.head_vis = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 8),
        )
        self.head_obj = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, n_obj),
        )
        # S10 G2-lite: per-corner trust logits (optional; old ckpts load with strict=False)
        self.gate_mlp = nn.Sequential(
            nn.Linear(128 + 2, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 1),
        )
        # prefer trusting current measurement initially (avoid laggy prior copy)
        nn.init.constant_(self.gate_mlp[-1].bias, 2.0)
        nn.init.zeros_(self.gate_mlp[-1].weight)

    def gate_logits(self, g: torch.Tensor, peak: torch.Tensor, dist_norm: torch.Tensor) -> torch.Tensor:
        """g: B,128; peak/dist_norm: B,8 → logits B,8."""
        b = g.size(0)
        g_exp = g[:, None, :].expand(-1, 8, -1)
        x = torch.cat([g_exp, peak.unsqueeze(-1), dist_norm.unsqueeze(-1)], dim=-1)
        return self.gate_mlp(x.reshape(b * 8, -1)).view(b, 8)

    def load_backbone_from_b812a(self, state: dict) -> None:
        """Load compatible ResNet-FPN + corner head weights from B8.12a ckpt."""
        bb = self.backbone.state_dict()
        mapped = {}
        for k, v in state.items():
            if k.startswith(("stem", "layer", "lat", "smooth")) and k in bb:
                if bb[k].shape == v.shape:
                    mapped[k] = v
        missing = self.backbone.load_state_dict(mapped, strict=False)
        # optional: init corner head from old head.*
        old_head = {k[5:]: v for k, v in state.items() if k.startswith("head.")}
        if old_head:
            try:
                self.head_corner.load_state_dict(old_head, strict=False)
            except Exception:
                pass
        return missing

    def forward(self, rgb: torch.Tensor, prior16: torch.Tensor | None = None) -> dict:
        feat = self.backbone(rgb)  # B,128,H,W
        if prior16 is None:
            prior16 = torch.zeros(
                rgb.size(0), 16, self.heatmap_size, self.heatmap_size, device=rgb.device, dtype=rgb.dtype
            )
        pfeat = self.prior_enc(prior16, feat.shape[-2:])
        fused = self.fuse(feat + pfeat)
        hm = self.head_corner(fused)
        ctr = self.head_center(fused)
        hm = F.interpolate(
            hm, size=(self.heatmap_size, self.heatmap_size), mode="bilinear", align_corners=True
        )
        ctr = F.interpolate(
            ctr, size=(self.heatmap_size, self.heatmap_size), mode="bilinear", align_corners=True
        )
        g = self.gap(fused).flatten(1)
        # tanh bound prevents video step explosion (|off|<=scale → <= scale*128 px from center)
        offset = torch.tanh(self.head_offset(g).view(-1, 8, 2)) * self.offset_tanh_scale
        vis = self.head_vis(g)
        obj = self.head_obj(g)
        return {
            "heatmap": hm,
            "center": ctr,
            "offset": offset,
            "visibility": vis,
            "objectness": obj,
            "feat": fused,
            "g": g,
        }


def decode_heatmap_peaks(logits: torch.Tensor, crop: float = 256.0) -> torch.Tensor:
    """Hard argmax decode (non-differentiable). Prefer for eval/inference."""
    b, k, h, w = logits.shape
    idx = logits.reshape(b, k, -1).argmax(-1)
    xs = (idx % w).float() * (crop / w)
    ys = (idx // w).float() * (crop / h)
    return torch.stack([xs, ys], dim=-1)


def decode_heatmap_softargmax(
    logits: torch.Tensor,
    crop: float = 256.0,
    temperature: float = 1.0,
) -> torch.Tensor:
    """Differentiable soft-argmax (S10 G1). Returns crop-px coords B×8×2."""
    b, k, h, w = logits.shape
    flat = logits.reshape(b, k, -1) / max(float(temperature), 1e-4)
    prob = F.softmax(flat, dim=-1)
    device = logits.device
    dtype = logits.dtype
    xs = torch.arange(w, device=device, dtype=dtype)
    ys = torch.arange(h, device=device, dtype=dtype)
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
    grid_x = grid_x.reshape(-1)
    grid_y = grid_y.reshape(-1)
    x = (prob * grid_x).sum(dim=-1) * (crop / w)
    y = (prob * grid_y).sum(dim=-1) * (crop / h)
    return torch.stack([x, y], dim=-1)


def decode_center_offset(
    center_logits: torch.Tensor,
    offset: torch.Tensor,
    crop: float = 256.0,
    clamp: float = 1.5,
) -> torch.Tensor:
    """center peak + offset*(crop/2) → 8 corners in crop px."""
    b, _, h, w = center_logits.shape
    flat = center_logits.reshape(b, -1)
    idx = flat.argmax(-1)
    cx = (idx % w).float() * (crop / w)
    cy = (idx // w).float() * (crop / h)
    center = torch.stack([cx, cy], dim=-1)[:, None, :]  # B,1,2
    off = offset.clamp(-clamp, clamp) if clamp is not None else offset
    return center + off * (crop * 0.5)
