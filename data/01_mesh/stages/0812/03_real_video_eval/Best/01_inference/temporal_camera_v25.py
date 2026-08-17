#!/usr/bin/env python3
"""Coordinate transforms and dual-prior construction for V25 temporal cameras."""
from __future__ import annotations

import numpy as np


SHAPE_PARAMETER_MASK = np.asarray(
    [1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1], dtype=np.float64
)


def affine_output_theta(
    theta: np.ndarray, scale_x: float, shift_x: float,
    scale_y: float, shift_y: float,
) -> np.ndarray:
    """Apply u'=scale_x*u+shift_x and v'=scale_y*v+shift_y."""
    theta = np.asarray(theta, dtype=np.float64)
    result = theta.copy()
    depth = theta[..., 8:11]
    result[..., 0:3] = scale_x * theta[..., 0:3] + shift_x * depth
    result[..., 3] = scale_x * theta[..., 3] + shift_x
    result[..., 4:7] = scale_y * theta[..., 4:7] + shift_y * depth
    result[..., 7] = scale_y * theta[..., 7] + shift_y
    return result


def recenter_projective_output(
    theta: np.ndarray, points: np.ndarray, target_center: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Translate a projective cuboid so its 2D centroid matches this-frame output."""
    theta = np.asarray(theta, dtype=np.float64)
    points = np.asarray(points, dtype=np.float64)
    target_center = np.asarray(target_center, dtype=np.float64)
    shift = target_center - points.mean(axis=-2)
    shifted_theta = affine_output_theta(
        theta, 1.0, shift[..., 0], 1.0, shift[..., 1]
    )
    return shifted_theta, points + shift[..., None, :]


def crop_to_frame_theta(
    theta: np.ndarray, box: tuple[int, int, int, int], width: int, height: int,
) -> np.ndarray:
    x1, y1, x2, y2 = box
    scale_x = max(x2 - x1 - 1, 1) / max(width - 1, 1)
    scale_y = max(y2 - y1 - 1, 1) / max(height - 1, 1)
    return affine_output_theta(
        theta, scale_x, x1 / max(width - 1, 1),
        scale_y, y1 / max(height - 1, 1),
    )


def frame_to_crop_theta(
    theta: np.ndarray, box: tuple[int, int, int, int], width: int, height: int,
) -> np.ndarray:
    x1, y1, x2, y2 = box
    scale_x = max(x2 - x1 - 1, 1) / max(width - 1, 1)
    scale_y = max(y2 - y1 - 1, 1) / max(height - 1, 1)
    return affine_output_theta(
        theta, 1.0 / scale_x, -x1 / max(width - 1, 1) / scale_x,
        1.0 / scale_y, -y1 / max(height - 1, 1) / scale_y,
    )


def combine_camera_priors(
    camera_prior: np.ndarray,
    temporal_prior: np.ndarray | None,
    camera_strength: float,
    temporal_shape_strength: float,
) -> tuple[np.ndarray, np.ndarray]:
    camera_prior = np.asarray(camera_prior, dtype=np.float64)
    camera_weight = np.full(11, float(camera_strength), dtype=np.float64)
    if temporal_prior is None or temporal_shape_strength <= 0:
        return camera_prior.copy(), camera_weight
    temporal_weight = SHAPE_PARAMETER_MASK * float(temporal_shape_strength)
    total_weight = camera_weight + temporal_weight
    combined = (
        camera_weight * camera_prior
        + temporal_weight * np.asarray(temporal_prior, dtype=np.float64)
    ) / total_weight
    return combined, total_weight
