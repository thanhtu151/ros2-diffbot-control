"""Regenerate the figures and numbers in the README (no ROS needed).

    python3 tools/make_figures.py

Uses exactly the same code as the ROS nodes (diffbot_control.core).
"""
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src", "diffbot_control"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from diffbot_control.core.pure_pursuit import PurePursuit, cross_track_error  # noqa: E402
from diffbot_control.core.sim import DiffDriveSim, SimConfig, World  # noqa: E402
from diffbot_control.ga_tune_cli import main as ga_main  # noqa: E402

DOCS = os.path.join(HERE, "..", "docs")
PATH = [(0, 0), (2, 0), (3, 1), (3, 3), (0, 3)]
OBSTACLES = [(4.5, 1.0, 0.3), (1.5, -1.5, 0.25)]


def run(cfg: SimConfig):
    sim, pp, dt = DiffDriveSim(cfg), PurePursuit(PATH), 0.02
    xs, ys, cte = [], [], []
    while sim.time < 60 and not pp.done:
        out = pp.compute(sim.odom.pose, dt)
        sim.set_cmd(out.v, out.w)
        sim.step(dt)
        xs.append(sim.true_pose.x)
        ys.append(sim.true_pose.y)
        cte.append(cross_track_error(PATH, sim.true_pose.x, sim.true_pose.y))
    goal_err = math.hypot(sim.true_pose.x - PATH[-1][0], sim.true_pose.y - PATH[-1][1])
    return xs, ys, cte, sim.time, goal_err


def main():
    os.makedirs(DOCS, exist_ok=True)
    cases = [
        ("ideal wheels, encoder odometry", SimConfig()),
        ("right wheel +1 % radius, encoder odometry", SimConfig(right_wheel_radius_error=0.01)),
        ("right wheel +1 % radius, encoder + gyro (w=0.98)",
         SimConfig(right_wheel_radius_error=0.01, gyro_weight=0.98)),
    ]
    fig, ax = plt.subplots(figsize=(6.5, 6))
    px, py = zip(*PATH)
    ax.plot(px, py, "k--", lw=1.5, label="reference path")
    print("| case | time to goal [s] | mean CTE [m] | max CTE [m] | final error vs. true goal [m] |")
    print("|---|---|---|---|---|")
    for name, cfg in cases:
        cfg.world = World(obstacles=OBSTACLES)
        xs, ys, cte, t, ge = run(cfg)
        ax.plot(xs, ys, lw=2, label=name)
        print(f"| {name} | {t:.1f} | {sum(cte) / len(cte):.3f} | {max(cte):.3f} | {ge:.3f} |")
    ax.set_aspect("equal")
    ax.set(xlabel="x [m]", ylabel="y [m]", title="Pure pursuit, ground-truth trajectories")
    ax.legend(fontsize=8, loc="center right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(DOCS, "path_tracking.png"), dpi=120)
    print()
    ga_main(["--plot", os.path.join(DOCS, "ga_pid.png")])


if __name__ == "__main__":
    main()
