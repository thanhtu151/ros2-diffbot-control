"""Genetic-algorithm tuning of the wheel velocity PID.

Each individual is a gain vector (kp, ki, kd). Fitness is evaluated by
simulating a speed step plus a load-torque disturbance on the DC motor model
and scoring:

    J = ITAE(speed error) + w_os * overshoot + w_u * sum|dV|  (+ penalty if unstable)

GA operators: tournament selection, BLX-alpha crossover, Gaussian mutation,
elitism. The RNG is seeded so results are reproducible.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .motor import DCMotor, MotorParams, WheelVelocityLoop
from .pid import PIDGains


@dataclass
class StepScenario:
    w_ref: float = 20.0  # speed step [rad/s]
    duration: float = 0.8  # [s]
    dt: float = 0.01  # control period [s] (100 Hz)
    load_time: float = 0.5  # time a load torque is applied [s]
    load_torque: float = 0.3  # [N m]
    meas_noise_std: float = 0.3  # speed measurement noise (encoder differentiation) [rad/s]
    noise_seed: int = 1  # same noise sequence for every individual -> fair comparison


@dataclass
class StepResult:
    t: np.ndarray
    w: np.ndarray
    u: np.ndarray
    itae: float
    overshoot: float  # fraction of the step
    settling_time: float  # 2 % band, before the load step [s]
    cost: float


def simulate_step(
    gains: PIDGains,
    scenario: StepScenario | None = None,
    motor_params: MotorParams | None = None,
    w_os: float = 5.0,
    w_u: float = 0.01,
) -> StepResult:
    sc = scenario or StepScenario()
    loop = WheelVelocityLoop(DCMotor(motor_params), gains)
    n = int(round(sc.duration / sc.dt))
    noise = np.random.default_rng(sc.noise_seed).normal(0.0, sc.meas_noise_std, n)
    t = np.arange(1, n + 1) * sc.dt
    w = np.zeros(n)
    u = np.zeros(n)
    for k in range(n):
        load = sc.load_torque if t[k] >= sc.load_time else 0.0
        u[k] = loop.pid.update(sc.w_ref, loop.motor.w + noise[k], sc.dt)
        w[k] = loop.motor.step(u[k], sc.dt, load)
    err = np.abs(sc.w_ref - w)
    itae = float(np.sum(t * err) * sc.dt)
    before_load = t < sc.load_time
    overshoot = max(0.0, float(np.max(w[before_load]) - sc.w_ref) / sc.w_ref)
    outside = np.where(err[before_load] > 0.02 * sc.w_ref)[0]
    settling = float(t[outside[-1]]) if len(outside) else 0.0
    if len(outside) and outside[-1] == np.count_nonzero(before_load) - 1:
        settling = math.inf  # never settled before the load step
    effort = float(np.sum(np.abs(np.diff(u))))
    cost = itae + w_os * overshoot + w_u * effort
    if not np.all(np.isfinite(w)) or np.max(np.abs(w)) > 5 * sc.w_ref:
        cost = 1e6
    elif math.isinf(settling):
        cost += 10.0
    return StepResult(t, w, u, itae, overshoot, settling, cost)


@dataclass
class GAConfig:
    population: int = 40
    generations: int = 40
    bounds: tuple[tuple[float, float], ...] = ((0.0, 5.0), (0.0, 150.0), (0.0, 0.05))
    tournament: int = 3
    crossover_alpha: float = 0.3
    mutation_rate: float = 0.2
    mutation_sigma: float = 0.1  # fraction of each bound's width
    elite: int = 2
    seed: int = 7
    scenario: StepScenario = field(default_factory=StepScenario)


@dataclass
class GAResult:
    best: PIDGains
    best_cost: float
    history: list[float]  # best cost per generation


def tune_pid(cfg: GAConfig | None = None, motor_params: MotorParams | None = None) -> GAResult:
    cfg = cfg or GAConfig()
    rng = np.random.default_rng(cfg.seed)
    lo = np.array([b[0] for b in cfg.bounds])
    hi = np.array([b[1] for b in cfg.bounds])
    width = hi - lo

    def cost(x: np.ndarray) -> float:
        return simulate_step(PIDGains(*x), cfg.scenario, motor_params).cost

    pop = lo + rng.random((cfg.population, 3)) * width
    fit = np.array([cost(x) for x in pop])
    history = [float(fit.min())]

    for _ in range(cfg.generations):
        order = np.argsort(fit)
        new_pop = [pop[i].copy() for i in order[: cfg.elite]]
        while len(new_pop) < cfg.population:
            parents = []
            for _ in range(2):
                idx = rng.choice(cfg.population, cfg.tournament, replace=False)
                parents.append(pop[idx[np.argmin(fit[idx])]])
            p1, p2 = parents
            # BLX-alpha crossover
            cmin, cmax = np.minimum(p1, p2), np.maximum(p1, p2)
            span = cmax - cmin
            child = rng.uniform(cmin - cfg.crossover_alpha * span, cmax + cfg.crossover_alpha * span)
            # Gaussian mutation
            mask = rng.random(3) < cfg.mutation_rate
            child = child + mask * rng.normal(0.0, cfg.mutation_sigma * width)
            new_pop.append(np.clip(child, lo, hi))
        pop = np.array(new_pop)
        fit = np.array([cost(x) for x in pop])
        history.append(float(fit.min()))

    best = pop[int(np.argmin(fit))]
    return GAResult(PIDGains(*map(float, best)), float(fit.min()), history)
