"""
Evaluate a trained GNSS-denied PPO agent and produce a detailed coverage report.

Loads one or more saved .zip checkpoints from plots/ and runs a configurable number
of evaluation episodes. Reports:
  - Per-seed: success rate, crash rate, mean coverage %, mean reward
  - Coverage histogram (how far did each episode get?)
  - Trajectory plot (top-down view of all eval episodes coloured by outcome)
  - Aggregate statistics and a pass/fail verdict against the 90% target

Usage
-----
  # evaluate the default 5 seeds (plots/ppo_seed{0..4}.zip)
  python task/04_gnss_denied_rl/evaluate.py

  # evaluate specific checkpoint(s)
  python task/04_gnss_denied_rl/evaluate.py --checkpoints plots/ppo_seed0.zip plots/ppo_seed3.zip

  # more eval episodes for a tighter estimate
  python task/04_gnss_denied_rl/evaluate.py --n-episodes 100 --seeds 0 1 2 3 4
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_TASK = os.path.dirname(_HERE)
if _TASK not in sys.path:
    sys.path.insert(0, _TASK)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from gnss_denied_env import GNSSDeniedTunnelEnv
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecFrameStack
from train import COVERAGE_GOAL, N_STACK, SUCCESS_TARGET

PLOTS = os.path.join(_HERE, "plots")


# --------------------------------------------------------------------------- helpers
def _make_eval_venv(seed: int, max_steps: int, coverage_goal: float) -> VecFrameStack:
    venv = DummyVecEnv(
        [lambda: GNSSDeniedTunnelEnv(coverage_goal=coverage_goal, max_steps=max_steps, seed=seed)]
    )
    return VecFrameStack(venv, n_stack=N_STACK)


def rollout(model: PPO, seed: int, max_steps: int, coverage_goal: float) -> dict:
    """One deterministic episode; returns full trajectory for plotting."""
    venv = _make_eval_venv(seed, max_steps, coverage_goal)
    obs = venv.reset()
    done = False
    xs, ys, ss, covs = [], [], [], []
    ep_r = 0.0
    info = {}
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, rew, dones, infos = venv.step(action)
        ep_r += float(rew[0])
        done = bool(dones[0])
        info = infos[0]
        xs.append(info.get("x", 0.0))
        ys.append(info.get("y", 0.0))
        ss.append(info.get("s", 0.0))
        covs.append(info.get("coverage_frac", 0.0))
    venv.close()
    return {
        "outcome": info.get("outcome", ""),
        "final_s": float(info.get("s", 0.0)),
        "coverage_frac": float(info.get("coverage_frac", 0.0)),
        "reward": ep_r,
        "xs": xs,
        "ys": ys,
        "ss": ss,
        "covs": covs,
    }


def evaluate_checkpoint(
    ckpt_path: str, n_episodes: int, max_steps: int, coverage_goal: float, seed_offset: int = 30_000
) -> dict:
    """Run n_episodes for a single checkpoint and return stats + episode records."""
    _probe_venv = _make_eval_venv(0, max_steps, coverage_goal)
    model = PPO.load(ckpt_path, env=_probe_venv, device="cpu")
    _probe_venv.close()

    episodes = [
        rollout(model, seed_offset + i, max_steps, coverage_goal) for i in range(n_episodes)
    ]

    outcomes = [e["outcome"] for e in episodes]
    fracs = [e["coverage_frac"] for e in episodes]
    rewards = [e["reward"] for e in episodes]
    succ_rate = sum(o == "success" for o in outcomes) / n_episodes
    crash_rate = sum(o == "crash" for o in outcomes) / n_episodes

    return {
        "checkpoint": ckpt_path,
        "n": n_episodes,
        "success_rate": succ_rate,
        "crash_rate": crash_rate,
        "timeout_rate": 1.0 - succ_rate - crash_rate,
        "mean_coverage_frac": float(np.mean(fracs)),
        "std_coverage_frac": float(np.std(fracs)),
        "p10_coverage_frac": float(np.percentile(fracs, 10)),
        "p50_coverage_frac": float(np.percentile(fracs, 50)),
        "p90_coverage_frac": float(np.percentile(fracs, 90)),
        "mean_reward": float(np.mean(rewards)),
        "episodes": episodes,
    }


# --------------------------------------------------------------------------- plots
def plot_coverage_histogram(all_stats: list[dict], coverage_goal: float, out: str):
    fig, ax = plt.subplots(figsize=(9, 4))
    colours = plt.get_cmap("tab10").colors
    for k, st in enumerate(all_stats):
        label = os.path.basename(st["checkpoint"]).replace(".zip", "")
        fracs = [e["coverage_frac"] for e in st["episodes"]]
        ax.hist(
            np.array(fracs) * 100,
            bins=20,
            range=(0, 105),
            alpha=0.5,
            color=colours[k % 10],
            label=f"{label}  ({st['success_rate'] * 100:.0f}%)",
        )
    ax.axvline(
        coverage_goal * 100,
        ls="--",
        color="k",
        lw=1.5,
        label=f"success threshold ({coverage_goal * 100:.0f}%)",
    )
    ax.set_xlabel("tunnel coverage [%]")
    ax.set_ylabel("episode count")
    ax.set_title("Coverage distribution across eval episodes")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def plot_trajectories(all_stats: list[dict], coverage_goal: float, out: str):
    from tunnel_geometry import TunnelGeometry

    geom = TunnelGeometry()
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(geom.left_wall[:, 0], geom.left_wall[:, 1], "k-", lw=0.8)
    ax.plot(geom.right_wall[:, 0], geom.right_wall[:, 1], "k-", lw=0.8)
    ax.plot(geom.center[:, 0], geom.center[:, 1], "--", color="0.6", lw=0.6, label="centerline")
    # mark 90% threshold
    s_thr = coverage_goal * geom.length
    px = np.interp(s_thr, geom.s, geom.center[:, 0])
    py = np.interp(s_thr, geom.s, geom.center[:, 1])
    ax.axhline(py, ls=":", color="tab:orange", lw=0.8, alpha=0.6)
    ax.plot(
        px,
        py,
        "D",
        color="tab:orange",
        ms=9,
        zorder=6,
        label=f"{coverage_goal * 100:.0f}% threshold",
    )

    colour_map = {"success": "tab:green", "crash": "tab:red", "timeout": "tab:blue"}
    plotted = set()
    for st in all_stats:
        for ep in st["episodes"]:
            oc = ep["outcome"]
            col = colour_map.get(oc, "0.5")
            lbl = oc if oc not in plotted else None
            ax.plot(ep["xs"], ep["ys"], "-", color=col, lw=0.5, alpha=0.35, label=lbl)
            plotted.add(oc)

    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_title("Eval episode trajectories (green=success, red=crash, blue=timeout)")
    handles, labels = ax.get_legend_handles_labels()
    by_label = dict(zip(labels, handles, strict=False))
    ax.legend(by_label.values(), by_label.keys(), fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument(
        "--checkpoints", nargs="+", default=[], help="explicit .zip paths; overrides --seeds"
    )
    ap.add_argument("--n-episodes", type=int, default=50, help="eval episodes per checkpoint")
    ap.add_argument("--max-steps", type=int, default=4000)
    ap.add_argument("--coverage-goal", type=float, default=COVERAGE_GOAL)
    ap.add_argument("--target", type=float, default=SUCCESS_TARGET)
    ap.add_argument(
        "--no-traj",
        action="store_true",
        help="skip trajectory plot (faster when n-episodes is large)",
    )
    args = ap.parse_args()

    checkpoints = args.checkpoints or [os.path.join(PLOTS, f"ppo_seed{s}.zip") for s in args.seeds]
    checkpoints = [c for c in checkpoints if os.path.exists(c)]
    if not checkpoints:
        sys.exit(f"No checkpoints found. Train first:\n  python {os.path.join(_HERE, 'train.py')}")

    print(
        f"Evaluating {len(checkpoints)} checkpoint(s), "
        f"{args.n_episodes} episodes each, "
        f"success = ≥{args.coverage_goal * 100:.0f}% coverage"
    )
    print()

    all_stats = []
    for ckpt in checkpoints:
        print(f"  {os.path.basename(ckpt)} ...", end=" ", flush=True)
        st = evaluate_checkpoint(ckpt, args.n_episodes, args.max_steps, args.coverage_goal)
        all_stats.append(st)
        print(
            f"succ={st['success_rate'] * 100:.1f}%  "
            f"crash={st['crash_rate'] * 100:.1f}%  "
            f"cov={st['mean_coverage_frac'] * 100:.1f}±{st['std_coverage_frac'] * 100:.1f}%  "
            f"R={st['mean_reward']:+.3f}"
        )

    # aggregate across checkpoints
    succs = np.array([s["success_rate"] for s in all_stats])
    covs = np.array([s["mean_coverage_frac"] for s in all_stats])
    target_met = bool(succs.mean() >= args.target)

    print()
    print("─" * 70)
    print(
        f"  AGGREGATE ({len(all_stats)} checkpoints, "
        f"{sum(s['n'] for s in all_stats)} total episodes)"
    )
    print(f"  mean success = {succs.mean() * 100:.1f}% ± {succs.std() * 100:.1f}%")
    print(f"  mean coverage= {covs.mean() * 100:.1f}% ± {covs.std() * 100:.1f}%")
    met = "MET ✓" if target_met else "NOT MET ✗"
    print(f"  {args.target * 100:.0f}% target: {met}")
    print("─" * 70)

    # save summary (strip trajectory arrays for compactness)
    compact = [{k: v for k, v in s.items() if k != "episodes"} for s in all_stats]
    result = {
        "checkpoints": checkpoints,
        "n_episodes": args.n_episodes,
        "coverage_goal": args.coverage_goal,
        "target": args.target,
        "per_checkpoint": compact,
        "aggregate": {
            "mean_success_rate": float(succs.mean()),
            "std_success_rate": float(succs.std()),
            "mean_coverage_frac": float(covs.mean()),
            "target_met": target_met,
        },
    }
    out_json = os.path.join(PLOTS, "eval_report.json")
    with open(out_json, "w") as fh:
        json.dump(result, fh, indent=2)
    print(f"  report → {out_json}")

    # plots
    out_hist = os.path.join(PLOTS, "eval_coverage_hist.png")
    plot_coverage_histogram(all_stats, args.coverage_goal, out_hist)
    print(f"  hist   → {out_hist}")

    if not args.no_traj:
        out_traj = os.path.join(PLOTS, "eval_trajectories.png")
        plot_trajectories(all_stats, args.coverage_goal, out_traj)
        print(f"  traj   → {out_traj}")


if __name__ == "__main__":
    main()
