"""CLI: tune the wheel velocity PID with a genetic algorithm.

    ros2 run diffbot_control ga_tune --generations 40 --seed 7 --plot ga_pid.png
"""
from __future__ import annotations

import argparse

from .core.ga_tuner import GAConfig, StepScenario, simulate_step, tune_pid
from .core.pid import PIDGains


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--generations", type=int, default=40)
    ap.add_argument("--population", type=int, default=40)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--baseline", type=float, nargs=3, default=[0.3, 3.0, 0.0],
                    metavar=("KP", "KI", "KD"), help="gains to compare against")
    ap.add_argument("--plot", help="save step-response comparison to this PNG (needs matplotlib)")
    args = ap.parse_args(argv)

    res = tune_pid(GAConfig(population=args.population, generations=args.generations, seed=args.seed))
    g = res.best
    print(f"best gains: kp={g.kp:.4f} ki={g.ki:.4f} kd={g.kd:.5f}  cost={res.best_cost:.4f}")
    print("best cost per generation:", " ".join(f"{c:.3f}" for c in res.history))

    rows = [("GA-tuned", g), ("baseline", PIDGains(*args.baseline))]
    print(f"{'':10s} {'ITAE':>8s} {'overshoot':>10s} {'settle[s]':>10s} {'cost':>8s}")
    sims = []
    for name, gains in rows:
        s = simulate_step(gains)
        sims.append((name, gains, s))
        print(f"{name:10s} {s.itae:8.4f} {100 * s.overshoot:9.2f}% {s.settling_time:10.2f} {s.cost:8.4f}")
    print(f"\nwheel_pid: [{g.kp:.4f}, {g.ki:.4f}, {g.kd:.5f}]  # paste into diffbot_control/config/demo.yaml")

    if args.plot:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13, 3.6))
        for name, gains, s in sims:
            label = f"{name} (kp={gains.kp:.2f}, ki={gains.ki:.1f}, kd={gains.kd:.3f})"
            ax1.plot(s.t, s.w, label=label)
            ax2.plot(s.t, s.u, label=name)
        sc = StepScenario()
        ax1.axhline(sc.w_ref, color="k", ls=":", lw=1)
        ax1.axvline(sc.load_time, color="gray", ls="--", lw=1)
        ax1.set(title="Wheel speed step + load at 0.5 s", xlabel="t [s]", ylabel="speed [rad/s]")
        ax1.legend(fontsize=7)
        ax2.set(title="Motor voltage", xlabel="t [s]", ylabel="V")
        ax3.plot(res.history, marker=".")
        ax3.set(title="GA convergence", xlabel="generation", ylabel="best cost")
        fig.tight_layout()
        fig.savefig(args.plot, dpi=120)
        print(f"saved {args.plot}")


if __name__ == "__main__":
    main()
