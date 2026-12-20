"""Discrete PID controller with output limits, anti-windup and a filtered derivative.

Kept free of ROS imports so it can be unit-tested and reused offline
(e.g. by the GA tuner in :mod:`diffbot_control.core.ga_tuner`).
"""
from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass
class PIDGains:
    kp: float
    ki: float = 0.0
    kd: float = 0.0


class PID:
    """PID in parallel form: u = kp*e + ki*int(e) + kd*de/dt.

    * Derivative is taken on the measurement (no "derivative kick" on setpoint
      steps) and low-pass filtered with time constant ``d_filter_tau``.
    * Anti-windup by conditional integration: the integrator is frozen while
      the output is saturated and the error would push it further into
      saturation.
    """

    def __init__(
        self,
        gains: PIDGains,
        out_min: float = -math.inf,
        out_max: float = math.inf,
        d_filter_tau: float = 0.0,
    ) -> None:
        if out_min >= out_max:
            raise ValueError("out_min must be < out_max")
        self.gains = gains
        self.out_min = out_min
        self.out_max = out_max
        self.d_filter_tau = max(0.0, d_filter_tau)
        self.reset()

    def reset(self) -> None:
        self._integral = 0.0
        self._prev_measurement: float | None = None
        self._d_state = 0.0

    @property
    def integral(self) -> float:
        return self._integral

    def update(self, setpoint: float, measurement: float, dt: float) -> float:
        if dt <= 0.0:
            raise ValueError("dt must be positive")
        g = self.gains
        error = setpoint - measurement

        # Filtered derivative of the measurement (first-order low-pass).
        if self._prev_measurement is None:
            raw_d = 0.0
        else:
            raw_d = -(measurement - self._prev_measurement) / dt
        self._prev_measurement = measurement
        alpha = dt / (self.d_filter_tau + dt)
        self._d_state += alpha * (raw_d - self._d_state)

        candidate_integral = self._integral + error * dt
        u_unsat = g.kp * error + g.ki * candidate_integral + g.kd * self._d_state
        u = min(max(u_unsat, self.out_min), self.out_max)

        saturated_high = u_unsat > self.out_max and error > 0.0
        saturated_low = u_unsat < self.out_min and error < 0.0
        if not (saturated_high or saturated_low):
            self._integral = candidate_integral
        else:
            # Recompute with the frozen integrator so the output is consistent.
            u_unsat = g.kp * error + g.ki * self._integral + g.kd * self._d_state
            u = min(max(u_unsat, self.out_min), self.out_max)
        return u


def wrap_angle(angle: float) -> float:
    """Wrap an angle to [-pi, pi)."""
    return (angle + math.pi) % (2.0 * math.pi) - math.pi
