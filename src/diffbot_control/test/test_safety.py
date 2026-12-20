import math

import numpy as np
import pytest

from diffbot_control.core.safety import SafetyConfig, filter_cmd, speed_scale

CFG = SafetyConfig(stop_distance=0.3, slow_distance=0.8, half_sector=math.radians(30))
ANGLES = np.linspace(-math.pi, math.pi, 360, endpoint=False)


def scan_with_obstacle(at_angle: float, dist: float) -> np.ndarray:
    r = np.full(360, np.inf)
    r[np.argmin(np.abs(ANGLES - at_angle))] = dist
    return r


def test_speed_scale_ramp():
    assert speed_scale(0.2, CFG) == 0.0
    assert speed_scale(0.55, CFG) == pytest.approx(0.5)
    assert speed_scale(5.0, CFG) == 1.0


def test_stops_for_obstacle_ahead_but_allows_rotation():
    v, w, d = filter_cmd(0.5, 0.7, scan_with_obstacle(0.0, 0.25), ANGLES, CFG)
    assert v == 0.0 and w == 0.7 and d == pytest.approx(0.25)


def test_ignores_obstacle_behind_when_driving_forward():
    v, _, _ = filter_cmd(0.5, 0.0, scan_with_obstacle(math.pi, 0.1), ANGLES, CFG)
    assert v == 0.5


def test_checks_rear_sector_when_reversing():
    v, _, _ = filter_cmd(-0.3, 0.0, scan_with_obstacle(math.pi, 0.1), ANGLES, CFG)
    assert v == 0.0
