"""Pure-pursuit path tracking with a PID heading loop for large heading errors.

Control law
-----------
* Find the look-ahead point: the first intersection of a circle of radius
  ``lookahead`` around the robot with the remaining path (progress along the
  path is monotonic, so the robot never "jumps back").
* Pure pursuit curvature: ``kappa = 2 * y_r / L^2`` where ``y_r`` is the lateral
  offset of the look-ahead point in the robot frame.
* If the look-ahead point is far behind/beside the robot (heading error above
  ``rotate_in_place_angle``), the robot stops and turns on the spot using a
  PID on heading error, then resumes pure pursuit.
* Linear speed is reduced on tight curves and when approaching the goal.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from .kinematics import Pose2D
from .pid import PID, PIDGains, wrap_angle


@dataclass
class PurePursuitConfig:
    lookahead: float = 0.4  # [m]
    max_linear_speed: float = 0.5  # [m/s]
    max_angular_speed: float = 1.5  # [rad/s]
    goal_tolerance: float = 0.05  # [m]
    slowdown_distance: float = 0.6  # start slowing down this far from the goal [m]
    min_linear_speed: float = 0.05  # [m/s] floor while approaching goal
    max_lateral_accel: float = 0.4  # v^2 * kappa limit on curves [m/s^2]
    rotate_in_place_angle: float = math.radians(60.0)
    heading_gains: PIDGains = field(default_factory=lambda: PIDGains(2.5, 0.0, 0.1))


@dataclass
class ControlOutput:
    v: float
    w: float
    target: tuple[float, float]
    goal_reached: bool
    mode: str  # "track" | "rotate" | "done"


class PurePursuit:
    def __init__(self, path: list[tuple[float, float]], config: PurePursuitConfig | None = None):
        if len(path) < 2:
            raise ValueError("path needs at least two points")
        self.cfg = config or PurePursuitConfig()
        self.path = [tuple(map(float, p)) for p in path]
        self._seg = 0  # index of the segment the robot is currently progressing on
        self._heading_pid = PID(
            self.cfg.heading_gains,
            out_min=-self.cfg.max_angular_speed,
            out_max=self.cfg.max_angular_speed,
            d_filter_tau=0.05,
        )
        self._rotating = False
        self.done = False

    # ------------------------------------------------------------------ helpers
    @property
    def goal(self) -> tuple[float, float]:
        return self.path[-1]

    def _project(self, px: float, py: float, i: int) -> tuple[float, float]:
        """Return (t, dist) of the projection of point P on segment i, t in [0, 1]."""
        (ax, ay), (bx, by) = self.path[i], self.path[i + 1]
        dx, dy = bx - ax, by - ay
        seg_len2 = dx * dx + dy * dy
        t = 0.0 if seg_len2 == 0 else ((px - ax) * dx + (py - ay) * dy) / seg_len2
        t = min(max(t, 0.0), 1.0)
        cx, cy = ax + t * dx, ay + t * dy
        return t, math.hypot(px - cx, py - cy)

    def _advance_segment(self, px: float, py: float) -> None:
        # Move to the next segment once it is at least as close as the current one.
        while self._seg < len(self.path) - 2:
            t_now, d_now = self._project(px, py, self._seg)
            _, d_next = self._project(px, py, self._seg + 1)
            if d_next <= d_now or t_now >= 1.0:
                self._seg += 1
            else:
                break

    def lookahead_point(self, px: float, py: float) -> tuple[float, float]:
        L = self.cfg.lookahead
        for i in range(self._seg, len(self.path) - 1):
            (ax, ay), (bx, by) = self.path[i], self.path[i + 1]
            dx, dy = bx - ax, by - ay
            fx, fy = ax - px, ay - py
            a = dx * dx + dy * dy
            if a == 0:
                continue
            b = 2 * (fx * dx + fy * dy)
            c = fx * fx + fy * fy - L * L
            disc = b * b - 4 * a * c
            if disc < 0:
                continue
            # Only the larger root is where the path *leaves* the circle going
            # forward; the smaller root lies behind the robot.
            t = (-b + math.sqrt(disc)) / (2 * a)
            if 0.0 <= t <= 1.0:
                return ax + t * dx, ay + t * dy
        # No intersection: the goal is inside the circle (or robot is far off path).
        if math.hypot(self.goal[0] - px, self.goal[1] - py) < L:
            return self.goal
        # Far off the path: aim at the closest point of the current segment.
        (ax, ay), (bx, by) = self.path[self._seg], self.path[self._seg + 1]
        t, _ = self._project(px, py, self._seg)
        return ax + t * (bx - ax), ay + t * (by - ay)

    # ------------------------------------------------------------------ control
    def compute(self, pose: Pose2D, dt: float) -> ControlOutput:
        cfg = self.cfg
        gx, gy = self.goal
        dist_goal = math.hypot(gx - pose.x, gy - pose.y)
        if self.done or (self._seg >= len(self.path) - 2 and dist_goal <= cfg.goal_tolerance):
            self.done = True
            return ControlOutput(0.0, 0.0, self.goal, True, "done")

        self._advance_segment(pose.x, pose.y)
        tx, ty = self.lookahead_point(pose.x, pose.y)

        # Target in the robot frame.
        dx, dy = tx - pose.x, ty - pose.y
        c, s = math.cos(pose.theta), math.sin(pose.theta)
        x_r = c * dx + s * dy
        y_r = -s * dx + c * dy
        heading_err = math.atan2(y_r, x_r)

        # Hysteresis: enter rotate mode above the threshold, leave it at half.
        if abs(heading_err) > cfg.rotate_in_place_angle:
            self._rotating = True
        elif abs(heading_err) < cfg.rotate_in_place_angle / 2:
            if self._rotating:
                self._heading_pid.reset()
            self._rotating = False

        if self._rotating:
            w = self._heading_pid.update(0.0, -heading_err, dt)
            return ControlOutput(0.0, w, (tx, ty), False, "rotate")

        L2 = max(x_r * x_r + y_r * y_r, 1e-6)
        kappa = 2.0 * y_r / L2

        v = cfg.max_linear_speed
        if abs(kappa) > 1e-6:
            v = min(v, math.sqrt(cfg.max_lateral_accel / abs(kappa)))
        if dist_goal < cfg.slowdown_distance:
            v = min(v, max(cfg.min_linear_speed, cfg.max_linear_speed * dist_goal / cfg.slowdown_distance))
        w = v * kappa
        if abs(w) > cfg.max_angular_speed:
            # Keep curvature: scale v down with w.
            scale = cfg.max_angular_speed / abs(w)
            v, w = v * scale, w * scale
        return ControlOutput(v, w, (tx, ty), False, "track")


def cross_track_error(path: list[tuple[float, float]], px: float, py: float) -> float:
    """Shortest distance from a point to a polyline (for evaluation/metrics)."""
    best = math.inf
    for (ax, ay), (bx, by) in zip(path[:-1], path[1:]):
        dx, dy = bx - ax, by - ay
        a = dx * dx + dy * dy
        t = 0.0 if a == 0 else min(max(((px - ax) * dx + (py - ay) * dy) / a, 0.0), 1.0)
        best = min(best, math.hypot(px - (ax + t * dx), py - (ay + t * dy)))
    return best


__all__ = [
    "PurePursuit",
    "PurePursuitConfig",
    "ControlOutput",
    "cross_track_error",
    "wrap_angle",
]
