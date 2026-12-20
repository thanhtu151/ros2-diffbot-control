"""Closed-loop tests: controller + motor dynamics + encoders, no ROS needed."""
import math

from diffbot_control.core.ga_tuner import GAConfig, simulate_step, tune_pid
from diffbot_control.core.motor import DCMotor, WheelVelocityLoop
from diffbot_control.core.pid import PIDGains
from diffbot_control.core.pure_pursuit import PurePursuit
from diffbot_control.core.sim import DiffDriveSim, SimConfig, World

PATH = [(0, 0), (2, 0), (3, 1), (3, 3), (0, 3)]


def drive(cfg: SimConfig, t_max=60.0):
    sim, pp, dt = DiffDriveSim(cfg), PurePursuit(PATH), 0.02
    while sim.time < t_max and not pp.done:
        out = pp.compute(sim.odom.pose, dt)
        sim.set_cmd(out.v, out.w)
        sim.step(dt)
    return sim, pp


def test_motor_reaches_theoretical_no_load_speed():
    m = DCMotor()
    for _ in range(300):
        m.step(m.p.v_max, 0.01)
    assert math.isclose(m.w, m.max_speed(), rel_tol=1e-3)


def test_wheel_loop_tracks_reference():
    loop = WheelVelocityLoop(DCMotor())
    for _ in range(100):
        w = loop.step(15.0, 0.01)
    assert abs(w - 15.0) < 0.1


def test_full_stack_reaches_goal():
    sim, pp = drive(SimConfig())
    assert pp.done
    gx, gy = PATH[-1]
    assert math.hypot(sim.true_pose.x - gx, sim.true_pose.y - gy) < 0.1


def test_gyro_fusion_reduces_drift_from_wheel_radius_error():
    gx, gy = PATH[-1]
    sim_wheels, _ = drive(SimConfig(right_wheel_radius_error=0.01))
    sim_fused, _ = drive(SimConfig(right_wheel_radius_error=0.01, gyro_weight=0.98))
    err_wheels = math.hypot(sim_wheels.true_pose.x - gx, sim_wheels.true_pose.y - gy)
    err_fused = math.hypot(sim_fused.true_pose.x - gx, sim_fused.true_pose.y - gy)
    assert err_fused < 0.5 * err_wheels


def test_lidar_sees_obstacle_ahead():
    sim = DiffDriveSim(SimConfig(world=World(obstacles=[(2.0, 0.0, 0.5)])))
    ranges = sim.scan()
    ahead = ranges[len(ranges) // 2]  # beam at angle 0 (angle_min = -pi)
    assert abs(ahead - 1.5) < 0.05


def test_ga_improves_on_baseline():
    baseline = simulate_step(PIDGains(0.3, 3.0, 0.0)).cost
    res = tune_pid(GAConfig(population=20, generations=10, seed=1))
    assert res.best_cost < baseline
    assert all(b >= a - 1e-12 for a, b in zip(res.history[1:], res.history[:-1]))  # elitism: never worse
