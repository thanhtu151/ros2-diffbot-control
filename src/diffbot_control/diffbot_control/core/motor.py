"""Armature-controlled DC gear-motor model and a wheel velocity loop.

State-space model (referred to the wheel shaft, gearbox lumped into K):

    L di/dt = V - R i - K w
    J dw/dt = K i - b w - tau_load

Integrated with RK4 at a fixed internal step so the electrical time constant
(L/R, a few ms) stays numerically stable regardless of the caller's rate.
The default numbers describe a small 12 V gear motor; they are illustrative,
not identified from a specific product.
"""
from __future__ import annotations

from dataclasses import dataclass

from .pid import PID, PIDGains


@dataclass
class MotorParams:
    J: float = 0.002  # rotor + wheel inertia at the wheel shaft [kg m^2]
    b: float = 0.001  # viscous friction [N m s/rad]
    K: float = 0.25  # torque / back-EMF constant incl. gearbox [N m/A]
    R: float = 2.0  # armature resistance [ohm]
    L: float = 0.005  # armature inductance [H]
    v_max: float = 12.0  # supply voltage [V]


class DCMotor:
    def __init__(self, params: MotorParams | None = None, internal_dt: float = 2.5e-4):
        self.p = params or MotorParams()
        self.internal_dt = internal_dt
        self.reset()

    def reset(self) -> None:
        self.i = 0.0  # current [A]
        self.w = 0.0  # speed [rad/s]
        self.angle = 0.0  # [rad]

    def _deriv(self, i: float, w: float, v: float, load: float) -> tuple[float, float]:
        p = self.p
        di = (v - p.R * i - p.K * w) / p.L
        dw = (p.K * i - p.b * w - load) / p.J
        return di, dw

    def step(self, voltage: float, dt: float, load_torque: float = 0.0) -> float:
        """Apply ``voltage`` (clamped to +-v_max) for ``dt`` seconds; return speed."""
        v = min(max(voltage, -self.p.v_max), self.p.v_max)
        remaining = dt
        while remaining > 1e-12:
            h = min(self.internal_dt, remaining)
            i, w = self.i, self.w
            k1 = self._deriv(i, w, v, load_torque)
            k2 = self._deriv(i + h / 2 * k1[0], w + h / 2 * k1[1], v, load_torque)
            k3 = self._deriv(i + h / 2 * k2[0], w + h / 2 * k2[1], v, load_torque)
            k4 = self._deriv(i + h * k3[0], w + h * k3[1], v, load_torque)
            self.i += h / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
            w_new = w + h / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
            self.angle += h * (w + w_new) / 2
            self.w = w_new
            remaining -= h
        return self.w

    def max_speed(self) -> float:
        p = self.p
        return p.K * p.v_max / (p.R * p.b + p.K * p.K)


class WheelVelocityLoop:
    """PID speed controller around a :class:`DCMotor` (output = voltage)."""

    # Default gains: output of `ros2 run diffbot_control ga_tune` (seed 7),
    # see README "GA-tuned wheel PID".
    DEFAULT_GAINS = PIDGains(kp=0.49, ki=13.85, kd=0.0)

    def __init__(self, motor: DCMotor, gains: PIDGains | None = None):
        self.motor = motor
        self.pid = PID(
            gains or self.DEFAULT_GAINS,
            out_min=-motor.p.v_max,
            out_max=motor.p.v_max,
            d_filter_tau=0.005,
        )
        self.last_voltage = 0.0

    def step(self, w_ref: float, dt: float, load_torque: float = 0.0) -> float:
        self.last_voltage = self.pid.update(w_ref, self.motor.w, dt)
        return self.motor.step(self.last_voltage, dt, load_torque)
