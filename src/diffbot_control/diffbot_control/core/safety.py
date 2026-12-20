"""LiDAR-based velocity safety filter (collision avoidance by slowing/stopping).

Looks at the beams inside a sector around the driving direction and scales
the forward speed linearly between ``slow_distance`` and ``stop_distance``.
Turning in place is always allowed, so the planner can steer away.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass
class SafetyConfig:
    stop_distance: float = 0.35  # [m] measured from the LiDAR
    slow_distance: float = 0.80  # [m]
    half_sector: float = math.radians(30.0)  # half-width of the checked cone


def nearest_in_sector(
    ranges: np.ndarray, angles: np.ndarray, center: float, half_width: float
) -> float:
    diff = np.abs((angles - center + math.pi) % (2 * math.pi) - math.pi)
    sel = ranges[(diff <= half_width) & np.isfinite(ranges)]
    return float(sel.min()) if sel.size else math.inf


def speed_scale(distance: float, cfg: SafetyConfig) -> float:
    if distance <= cfg.stop_distance:
        return 0.0
    if distance >= cfg.slow_distance:
        return 1.0
    return (distance - cfg.stop_distance) / (cfg.slow_distance - cfg.stop_distance)


def filter_cmd(
    v: float, w: float, ranges: np.ndarray, angles: np.ndarray, cfg: SafetyConfig
) -> tuple[float, float, float]:
    """Return (v, w, nearest_obstacle_distance) after applying the filter."""
    if v == 0.0:
        return v, w, math.inf
    center = 0.0 if v > 0 else math.pi
    d = nearest_in_sector(ranges, angles, center, cfg.half_sector)
    return v * speed_scale(d, cfg), w, d
