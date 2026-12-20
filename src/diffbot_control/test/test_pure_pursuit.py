import math

import pytest

from diffbot_control.core.kinematics import Pose2D, integrate_pose
from diffbot_control.core.pure_pursuit import PurePursuit, cross_track_error


def run_unicycle(pp: PurePursuit, pose: Pose2D, dt=0.02, t_max=60.0):
    """Ideal kinematic robot (no motor dynamics) to test the control law alone."""
    t, worst = 0.0, 0.0
    while t < t_max and not pp.done:
        out = pp.compute(pose, dt)
        pose = integrate_pose(pose, out.v * dt, out.w * dt)
        worst = max(worst, cross_track_error(pp.path, pose.x, pose.y))
        t += dt
    return pose, t, worst


def test_straight_line_reaches_goal():
    pp = PurePursuit([(0, 0), (3, 0)])
    pose, _, worst = run_unicycle(pp, Pose2D())
    assert pp.done
    assert math.hypot(pose.x - 3, pose.y) <= pp.cfg.goal_tolerance + 1e-6
    assert worst < 1e-6


def test_converges_from_lateral_offset():
    pp = PurePursuit([(0, 0), (5, 0)])
    pose, _, _ = run_unicycle(pp, Pose2D(0.0, 0.5, 0.0))
    assert pp.done and abs(pose.y) < 0.06


def test_turns_in_place_when_path_is_behind():
    pp = PurePursuit([(0, 0), (-2, 0)])
    out = pp.compute(Pose2D(0, 0, 0), 0.02)
    assert out.mode == "rotate" and out.v == 0.0 and out.w != 0.0
    pose, _, _ = run_unicycle(pp, Pose2D())
    assert pp.done and pose.x == pytest.approx(-2.0, abs=0.06)


def test_corner_path_does_not_stall():
    # Regression test: the look-ahead point used to jump back near a corner.
    path = [(0, 0), (2, 0), (3, 1), (3, 3), (0, 3)]
    pp = PurePursuit(path)
    _, t, worst = run_unicycle(pp, Pose2D())
    assert pp.done and t < 30.0
    assert worst < 0.15


def test_speed_limits_respected():
    pp = PurePursuit([(0, 0), (1, 1), (2, 0), (3, 1)])
    pose = Pose2D()
    for _ in range(500):
        out = pp.compute(pose, 0.02)
        assert abs(out.v) <= pp.cfg.max_linear_speed + 1e-9
        assert abs(out.w) <= pp.cfg.max_angular_speed + 1e-9
        pose = integrate_pose(pose, out.v * 0.02, out.w * 0.02)


def test_needs_two_points():
    with pytest.raises(ValueError):
        PurePursuit([(0, 0)])
