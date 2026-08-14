#!/usr/bin/env python3
from __future__ import annotations

import cv2
import numpy as np
import torch
from torch import nn


class ConvBlock(nn.Sequential):
    def __init__(self, cin: int, cout: int, stride: int = 1):
        super().__init__(
            nn.Conv2d(cin, cout, 3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(cout),
            nn.SiLU(inplace=True),
        )


class CropVerifier(nn.Module):
    """Small random-init binary CNN; deliberately has no pretrained backbone."""
    def __init__(self, dropout: float = .25):
        super().__init__()
        self.features = nn.Sequential(
            ConvBlock(3, 24, 2),
            ConvBlock(24, 32, 1),
            ConvBlock(32, 48, 2),
            ConvBlock(48, 64, 1),
            ConvBlock(64, 96, 2),
            ConvBlock(96, 128, 2),
            ConvBlock(128, 160, 2),
            nn.AdaptiveAvgPool2d(1),
        )
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(160, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x)).flatten()


def square_crop(image: np.ndarray, box: list[float], context: float = 1.25, size: int = 128) -> np.ndarray:
    h, w = image.shape[:2]
    x1, y1, x2, y2 = box
    cx, cy = (x1+x2)/2, (y1+y2)/2
    side = max(x2-x1, y2-y1, 8.0) * context
    sx1, sy1 = int(round(cx-side/2)), int(round(cy-side/2))
    sx2, sy2 = int(round(cx+side/2)), int(round(cy+side/2))
    left, top = max(0, -sx1), max(0, -sy1)
    right, bottom = max(0, sx2-w), max(0, sy2-h)
    sx1, sy1, sx2, sy2 = max(0, sx1), max(0, sy1), min(w, sx2), min(h, sy2)
    crop = image[sy1:sy2, sx1:sx2]
    if crop.size == 0:
        crop = np.zeros((size, size, 3), np.uint8)
    elif any((left, top, right, bottom)):
        crop = cv2.copyMakeBorder(crop, top, bottom, left, right, cv2.BORDER_REPLICATE)
    return cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA if crop.shape[0] > size else cv2.INTER_CUBIC)


def image_to_tensor(image_bgr: np.ndarray) -> torch.Tensor:
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    return torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1))).float().div_(127.5).sub_(1.0)


def load_verifier(checkpoint_path: str, device: str | torch.device):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model = CropVerifier(dropout=float(checkpoint.get("dropout", .25)))
    model.load_state_dict(checkpoint["model"])
    model.to(device).eval()
    return model, checkpoint
