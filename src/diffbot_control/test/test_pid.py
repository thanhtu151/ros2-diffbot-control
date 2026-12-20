import math

import pytest

from diffbot_control.core.pid import PID, PIDGains, wrap_angle


def test_proportional_only():
    pid = PID(PIDGains(kp=2.0))
    assert pid.update(1.0, 0.25, 0.01) == pytest.approx(1.5)


def test_integral_accumulates():
    pid = PID(PIDGains(kp=0.0, ki=1.0))
    for _ in range(100):
        u = pid.update(1.0, 0.0, 0.01)
    assert u == pytest.approx(1.0, rel=1e-6)


def test_anti_windup_freezes_integrator_when_saturated():
    pid = PID(PIDGains(kp=1.0, ki=10.0), out_min=-1.0, out_max=1.0)
    for _ in range(1000):
        assert pid.update(10.0, 0.0, 0.01) == pytest.approx(1.0)
    # Without anti-windup the integral would be 100; it must stay small so the
    # controller can come out of saturation quickly once the error flips.
    assert abs(pid.integral) < 1.0
    assert pid.update(0.0, 1.0, 0.01) < 0.0


def test_no_derivative_kick_on_setpoint_step():
    pid = PID(PIDGains(kp=0.0, kd=1.0))
    pid.update(0.0, 0.0, 0.01)
    assert pid.update(100.0, 0.0, 0.01) == pytest.approx(0.0)


def test_rejects_bad_arguments():
    with pytest.raises(ValueError):
        PID(PIDGains(1.0), out_min=1.0, out_max=-1.0)
    with pytest.raises(ValueError):
        PID(PIDGains(1.0)).update(0.0, 0.0, 0.0)


@pytest.mark.parametrize("a,expected", [(0.0, 0.0), (math.pi / 2, math.pi / 2), (3 * math.pi, -math.pi), (-3.5, -3.5 + 2 * math.pi)])
def test_wrap_angle(a, expected):
    assert wrap_angle(a) == pytest.approx(expected)
