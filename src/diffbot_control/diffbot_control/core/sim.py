"""Lightweight 2-D differential-drive simulator (no Gazebo needed).

Signal chain, same as on a real robot:

    (v, w) cmd -> inverse kinematics -> wheel PID -> DC motor model
              -> wheel angles -> quantised encoders -> wheel odometry

plus a 2-D LiDAR ray-caster against circular obstacles and an axis-aligned
rectangular arena, and a yaw-rate gyro with white noise.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .kinematics import DiffDriveGeometry, Pose2D, WheelOdometry, integrate_pose, twist_to_wheels
from .motor import DCMotor, MotorParams, WheelVelocityLoop
from .pid import PIDGains


@dataclass
class LidarConfig:
    num_beams: int = 360
    angle_min: float = -math.pi
    angle_max: float = math.pi
    range_min: float = 0.12
    range_max: float = 8.0
    noise_std: float = 0.01  # [m]


@dataclass
class World:
    # Arena is the rectangle [xmin, xmax] x [ymin, ymax]; robot drives inside.
    arena: tuple[float, float, float, float] = (-1.0, 6.0, -3.0, 4.0)
    # Circular obstacles: (x, y, radius)
    obstacles: list[tuple[float, float, float]] = field(default_factory=list)


@dataclass
class SimConfig:
    geometry: DiffDriveGeometry = field(default_factory=lambda: DiffDriveGeometry(0.05, 0.30))
    motor: MotorParams = field(default_factory=MotorParams)
    wheel_gains: PIDGains | None = None  # None -> WheelVelocityLoop.DEFAULT_GAINS
    encoder_cpr: int = 4096  # counts per wheel revolution (after gearbox)
    # Real right wheel radius = nominal * (1 + error). Non-zero shows odometry drift.
    right_wheel_radius_error: float = 0.0
    gyro_noise_std: float = 0.01  # [rad/s]
    gyro_bias: float = 0.002  # constant gyro bias [rad/s]
    gyro_weight: float = 0.0  # 0 = wheel-only odometry, ->1 = trust the gyro for heading
    lidar: LidarConfig = field(default_factory=LidarConfig)
    world: World = field(default_factory=World)
    seed: int = 0


class DiffDriveSim:
    def __init__(self, cfg: SimConfig | None = None, start: Pose2D | None = None):
        self.cfg = cfg or SimConfig()
        self.rng = np.random.default_rng(self.cfg.seed)
        self.left = WheelVelocityLoop(DCMotor(self.cfg.motor), self.cfg.wheel_gains)
        self.right = WheelVelocityLoop(DCMotor(self.cfg.motor), self.cfg.wheel_gains)
        self.true_pose = start or Pose2D()
        self.odom = WheelOdometry(self.cfg.geometry)
        self.odom.reset(Pose2D(self.true_pose.x, self.true_pose.y, self.true_pose.theta))
        self.true_v = 0.0
        self.true_w = 0.0
        self.time = 0.0
        self._cmd = (0.0, 0.0)
        self._last_gyro = 0.0
        self.odom.update(*self.encoder_angles(), 0.0)

    # --------------------------------------------------------------- commands
    def set_cmd(self, v: float, w: float) -> None:
        self._cmd = (v, w)

    def encoder_angles(self) -> tuple[float, float]:
        q = 2.0 * math.pi / self.cfg.encoder_cpr
        return (
            math.floor(self.left.motor.angle / q) * q,
            math.floor(self.right.motor.angle / q) * q,
        )

    def step(self, dt: float) -> None:
        geo = self.cfg.geometry
        wl_ref, wr_ref = twist_to_wheels(*self._cmd, geo)
        al0, ar0 = self.left.motor.angle, self.right.motor.angle
        self.left.step(wl_ref, dt)
        self.right.step(wr_ref, dt)
        # Ground-truth motion uses the *real* wheel radii.
        r_l = geo.wheel_radius
        r_r = geo.wheel_radius * (1.0 + self.cfg.right_wheel_radius_error)
        dl = (self.left.motor.angle - al0) * r_l
        dr = (self.right.motor.angle - ar0) * r_r
        ds, dth = (dl + dr) / 2.0, (dr - dl) / geo.wheel_separation
        self.true_pose = integrate_pose(self.true_pose, ds, dth)
        self.true_v, self.true_w = ds / dt, dth / dt
        self._last_gyro = self.gyro_z()
        self.odom.update(*self.encoder_angles(), dt, self._last_gyro, self.cfg.gyro_weight)
        self.time += dt

    # ---------------------------------------------------------------- sensors
    def gyro_z(self) -> float:
        return self.true_w + self.cfg.gyro_bias + float(self.rng.normal(0.0, self.cfg.gyro_noise_std))

    @property
    def last_gyro(self) -> float:
        """Gyro sample used by the most recent odometry update."""
        return self._last_gyro

    def beam_angles(self) -> np.ndarray:
        lc = self.cfg.lidar
        inc = (lc.angle_max - lc.angle_min) / lc.num_beams
        return lc.angle_min + inc * np.arange(lc.num_beams)

    def scan(self) -> np.ndarray:
        """Return ranges [m] in the robot frame (inf where nothing is hit)."""
        lc = self.cfg.lidar
        p = self.true_pose
        ang = p.theta + self.beam_angles()
        dx, dy = np.cos(ang), np.sin(ang)
        ranges = np.full(lc.num_beams, np.inf)

        # Arena walls (robot is inside the box).
        xmin, xmax, ymin, ymax = self.cfg.world.arena
        with np.errstate(divide="ignore", invalid="ignore"):
            tx = np.where(dx > 0, (xmax - p.x) / dx, np.where(dx < 0, (xmin - p.x) / dx, np.inf))
            ty = np.where(dy > 0, (ymax - p.y) / dy, np.where(dy < 0, (ymin - p.y) / dy, np.inf))
        ranges = np.minimum(ranges, np.minimum(tx, ty))

        # Circles: solve |p + t d - c|^2 = r^2 for the smallest t > 0.
        for cx, cy, r in self.cfg.world.obstacles:
            fx, fy = p.x - cx, p.y - cy
            b = fx * dx + fy * dy
            c = fx * fx + fy * fy - r * r
            disc = b * b - c
            hit = disc >= 0
            t = -b - np.sqrt(np.where(hit, disc, 0.0))
            ranges = np.where(hit & (t > 0), np.minimum(ranges, t), ranges)

        ranges = ranges + self.rng.normal(0.0, lc.noise_std, lc.num_beams)
        ranges[(ranges < lc.range_min) | (ranges > lc.range_max)] = np.inf
        return ranges
