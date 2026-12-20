import math

import pytest

from diffbot_control.core.kinematics import (
    DiffDriveGeometry,
    Pose2D,
    WheelOdometry,
    integrate_pose,
    limit_wheel_speeds,
    twist_to_wheels,
    wheels_to_twist,
)

GEO = DiffDriveGeometry(wheel_radius=0.05, wheel_separation=0.30)


@pytest.mark.parametrize("v,w", [(0.5, 0.0), (0.0, 1.0), (0.3, -0.7), (-0.2, 0.4)])
def test_inverse_then_forward_is_identity(v, w):
    wl, wr = twist_to_wheels(v, w, GEO)
    assert wheels_to_twist(wl, wr, GEO) == pytest.approx((v, w))


def test_limit_keeps_curvature():
    v, w = limit_wheel_speeds(2.0, 4.0, GEO, max_wheel_speed=20.0)
    wl, wr = twist_to_wheels(v, w, GEO)
    assert max(abs(wl), abs(wr)) == pytest.approx(20.0)
    assert w / v == pytest.approx(2.0)


def test_integrate_full_circle_returns_to_start():
    pose = Pose2D()
    radius, steps = 1.0, 100
    for _ in range(steps):
        pose = integrate_pose(pose, 2 * math.pi * radius / steps, 2 * math.pi / steps)
    assert (pose.x, pose.y) == pytest.approx((0.0, 0.0), abs=1e-9)


def test_odometry_straight_line():
    odom = WheelOdometry(GEO)
    odom.update(0.0, 0.0, 0.01)
    angle = 1.0 / GEO.wheel_radius  # 1 m of travel
    pose = odom.update(angle, angle, 0.01)
    assert (pose.x, pose.y, pose.theta) == pytest.approx((1.0, 0.0, 0.0))


def test_odometry_spin_in_place():
    odom = WheelOdometry(GEO)
    odom.update(0.0, 0.0, 0.01)
    # quarter turn: each wheel travels (pi/2) * L/2
    arc = (math.pi / 2) * GEO.wheel_separation / 2
    pose = odom.update(-arc / GEO.wheel_radius, arc / GEO.wheel_radius, 0.01)
    assert pose.theta == pytest.approx(math.pi / 2)
    assert (pose.x, pose.y) == pytest.approx((0.0, 0.0), abs=1e-12)


def test_gyro_weight_one_uses_gyro_heading():
    odom = WheelOdometry(GEO)
    odom.update(0.0, 0.0, 0.1)
    pose = odom.update(0.0, 0.0, 0.1, gyro_z=1.0, gyro_weight=1.0)
    assert pose.theta == pytest.approx(0.1)
