"""Differential-drive kinematics and wheel odometry."""
from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass
class Pose2D:
    x: float = 0.0
    y: float = 0.0
    theta: float = 0.0


@dataclass(frozen=True)
class DiffDriveGeometry:
    wheel_radius: float  # [m]
    wheel_separation: float  # distance between wheel contact points [m]

    def __post_init__(self) -> None:
        if self.wheel_radius <= 0 or self.wheel_separation <= 0:
            raise ValueError("wheel_radius and wheel_separation must be positive")


def twist_to_wheels(v: float, w: float, geo: DiffDriveGeometry) -> tuple[float, float]:
    """Body twist (v [m/s], w [rad/s]) -> wheel angular speeds (left, right) [rad/s]."""
    half = geo.wheel_separation / 2.0
    return (v - w * half) / geo.wheel_radius, (v + w * half) / geo.wheel_radius


def wheels_to_twist(w_left: float, w_right: float, geo: DiffDriveGeometry) -> tuple[float, float]:
    """Wheel angular speeds [rad/s] -> body twist (v, w)."""
    r = geo.wheel_radius
    v = r * (w_right + w_left) / 2.0
    w = r * (w_right - w_left) / geo.wheel_separation
    return v, w


def limit_wheel_speeds(
    v: float, w: float, geo: DiffDriveGeometry, max_wheel_speed: float
) -> tuple[float, float]:
    """Scale (v, w) down uniformly so that no wheel exceeds ``max_wheel_speed``.

    Uniform scaling keeps the commanded curvature (w / v), so the robot still
    drives along the same arc, only slower.
    """
    wl, wr = twist_to_wheels(v, w, geo)
    peak = max(abs(wl), abs(wr))
    if peak <= max_wheel_speed or peak == 0.0:
        return v, w
    s = max_wheel_speed / peak
    return v * s, w * s


def integrate_pose(pose: Pose2D, ds: float, dtheta: float) -> Pose2D:
    """Advance a pose by a travelled arc length ``ds`` and heading change ``dtheta``.

    Uses the exact arc solution (falls back to 2nd-order Runge-Kutta for a
    near-straight motion) instead of plain Euler, which drifts on curves.
    """
    if abs(dtheta) < 1e-9:
        mid = pose.theta + dtheta / 2.0
        x = pose.x + ds * math.cos(mid)
        y = pose.y + ds * math.sin(mid)
    else:
        radius = ds / dtheta
        x = pose.x + radius * (math.sin(pose.theta + dtheta) - math.sin(pose.theta))
        y = pose.y - radius * (math.cos(pose.theta + dtheta) - math.cos(pose.theta))
    theta = (pose.theta + dtheta + math.pi) % (2.0 * math.pi) - math.pi
    return Pose2D(x, y, theta)


class WheelOdometry:
    """Dead-reckoning from wheel encoder angles (as published in JointState)."""

    def __init__(self, geo: DiffDriveGeometry) -> None:
        self.geo = geo
        self.pose = Pose2D()
        self._last: tuple[float, float] | None = None
        self.v = 0.0
        self.w = 0.0

    def reset(self, pose: Pose2D | None = None) -> None:
        self.pose = pose or Pose2D()
        self._last = None

    def update(
        self,
        left_angle: float,
        right_angle: float,
        dt: float,
        gyro_z: float | None = None,
        gyro_weight: float = 0.0,
    ) -> Pose2D:
        """Integrate one encoder sample.

        If ``gyro_z`` [rad/s] is given, the heading increment is a weighted
        blend of gyro and wheels (``gyro_weight`` in [0, 1]). Gyro heading is
        immune to wheel-radius errors and slip, which dominate odometry drift.
        """
        if self._last is None:
            self._last = (left_angle, right_angle)
            return self.pose
        dl = (left_angle - self._last[0]) * self.geo.wheel_radius
        dr = (right_angle - self._last[1]) * self.geo.wheel_radius
        self._last = (left_angle, right_angle)
        ds = (dl + dr) / 2.0
        dtheta = (dr - dl) / self.geo.wheel_separation
        if gyro_z is not None and dt > 0:
            dtheta = (1.0 - gyro_weight) * dtheta + gyro_weight * gyro_z * dt
        self.pose = integrate_pose(self.pose, ds, dtheta)
        if dt > 0:
            self.v, self.w = ds / dt, dtheta / dt
        return self.pose
