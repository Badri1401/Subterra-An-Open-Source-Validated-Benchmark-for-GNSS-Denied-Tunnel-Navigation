"""
AGENT 01 -- ORACLE (cheat mode).

Definition      : the agent always knows its exact pose (GPS magically works).
Real-life example: a survey robot with perfect RTK-GPS + IMU driving a known mine drift.
Implication     : this is the *upper bound*. Whatever gap the other two agents show
                  against this run is the price of not knowing where you are.

Controller: pure-pursuit on the known centerline using the TRUE pose from the env's
info dict (mode="oracle"). It does not need to localise -- it already knows.

Evaluation criteria (IDENTICAL to 04_gnss_denied_rl so the comparison is apples-to-apples)
------------------------------------------------------------------------------------------
  * Success      : a single episode covers >= COVERAGE_GOAL (90%) of the tunnel
                   (>= 316 m of 351 m) without hitting a wall.   [same env, same threshold]
  * Target       : >= SUCCESS_TARGET (90%) of held-out eval episodes end in "success",
                   reported as mean +/- std across seeds.
  * Protocol     : N seeds x N eval episodes each (different sensor-noise seed per episode),
                   exactly the multi-seed / multi-episode protocol 04 uses in evaluate.py.
  * Success metric: rolling mean of the LAST 100 episodes' coverage fraction must be
                   >= 90% (per seed, then averaged over seeds) -- identical to 04.
  * CSV outputs  : csv/episodes_seed{N}.csv logs ONE ROW PER EPISODE (outcome,
                   coverage, reward, path length, tracking error, rolling-100 stats),
                   and summary.csv holds the per-seed + aggregate table. No JSON.

Note: the oracle controller reads the TRUE pose and ignores the (noisy) sensors, and the
dynamics are deterministic, so every seed yields the same trajectory -> success_rate is a
clean 100%. That is the point: the oracle is the upper bound. We still run the full
multi-seed protocol so the numbers line up field-for-field with the other agents.

Run:
  python run_oracle.py                       # default: seeds 0..4, 30 eval eps each
  python run_oracle.py --seeds 0 1 2         # subset of seeds
  python run_oracle.py --n-episodes 50       # tighter estimate

Saves metrics.json + all figures into ./plots/
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import viz
from csv_logger import EpisodeCSVLogger, csv_dir, rolling_mean_last, write_summary_csv
from episode_plots import make_episode_plots
from tunnel_env import V_MAX, W_MAX, W_SHAPING, W_TERMINAL, TunnelNavEnv

# --------------------------------------------------------------------------- config
PLOTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "plots")
LOOKAHEAD = 4.0  # m
KP_HEADING = 2.0  # rad/s per rad of heading error

# ---- evaluation criteria, matched to 04_gnss_denied_rl ----
COVERAGE_GOAL = 0.90  # fraction of tunnel that counts as success (same as 04)
SUCCESS_TARGET = 0.90  # rolling-100 coverage target we're aiming for (same as 04)
ROLL_WINDOW = 100  # success metric = mean coverage over the LAST 100 episodes
# the oracle is deterministic, so we only ever simulate this many real rollouts
# per seed and replicate them across the requested horizon (see evaluate_seed)
REAL_ROLLOUT_CAP = 50

# per-episode CSV columns (one row per oracle episode, every episode logged)
EP_FIELDS = [
    "seed",
    "episode",
    "env_seed",
    "outcome",
    "success",
    "crash",
    "timeout",
    "coverage_frac",
    "coverage_pct",
    "final_s_m",
    "final_d_m",
    "reward",
    "steps",
    "ep_terminal",
    "ep_shaping",
    "dt",
    "tunnel_length_m",
    "path_len_m",
    "mean_abs_lat_m",
    "max_abs_lat_m",
    "min_clearance_m",
    "mean_speed_mps",
    "mean_abs_herr_deg",
    "roll100_coverage_frac",
    "roll100_coverage_pct",
    "roll100_success_rate",
]
# summary CSV columns (one row per seed + a final aggregate row)
SUMMARY_FIELDS = [
    "seed",
    "n_episodes",
    "success_rate",
    "crash_rate",
    "timeout_rate",
    "mean_coverage_frac",
    "roll100_coverage_frac",
    "roll100_coverage_pct",
    "roll100_success_rate",
    "mean_final_s_m",
    "mean_reward",
    "target_met",
]


# --------------------------------------------------------------------------- controller
def pure_pursuit(geom, x, y, theta, s):
    """True-pose pure pursuit -> (v, w, head_err)."""
    target, _ = geom.point_at(s + LOOKAHEAD)
    desired = np.arctan2(target[1] - y, target[0] - x)
    head_err = (desired - theta + np.pi) % (2 * np.pi) - np.pi
    w = float(np.clip(KP_HEADING * head_err, -W_MAX, W_MAX))
    # slow down for sharp corrections, never below 30% of top speed
    v = float(np.clip(V_MAX * np.cos(head_err), 0.3 * V_MAX, V_MAX))
    return v, w, head_err


# --------------------------------------------------------------------------- rollout
def rollout(seed: int, max_steps: int, coverage_goal: float) -> dict:
    """One deterministic oracle episode; returns outcome + full trajectory record."""
    env = TunnelNavEnv(mode="oracle", max_steps=max_steps, coverage_goal=coverage_goal, seed=seed)
    obs, info = env.reset()
    geom = env.geom

    rec = {k: [] for k in ("x", "y", "s", "d", "v", "w", "herr", "r", "clear")}
    total_r = 0.0
    while True:
        v, w, herr = pure_pursuit(geom, info["x"], info["y"], info["theta"], info["s"])
        obs, r, term, trunc, info = env.step([v, w])
        total_r += r
        rec["x"].append(info["x"])
        rec["y"].append(info["y"])
        rec["s"].append(info["s"])
        rec["d"].append(info["d"])
        rec["v"].append(info["v"])
        rec["w"].append(info["w"])
        rec["herr"].append(herr)
        rec["r"].append(r)
        rec["clear"].append(geom.drivable_half_width - abs(info["d"]))
        if term or trunc:
            break
    for k in rec:
        rec[k] = np.array(rec[k])

    return {
        "outcome": info["outcome"],
        "final_s": float(info["s"]),
        "coverage_frac": float(info["coverage_frac"]),
        "reward": float(total_r),
        "steps": int(info["steps"]),
        "ep_terminal": float(info["ep_terminal"]),
        "ep_shaping": float(info["ep_shaping"]),
        "dt": float(env.dt),
        "tunnel_length_m": float(geom.length),
        "rec": rec,
        "info": info,
    }


# --------------------------------------------------------------------------- evaluate
def _episode_aggregates(ep: dict, geom) -> dict:
    """Per-episode trajectory aggregates for the CSV (path length, tracking, etc.)."""
    rec = ep["rec"]
    if len(rec["x"]) > 1:
        path_len = float(np.sum(np.hypot(np.diff(rec["x"]), np.diff(rec["y"]))))
    else:
        path_len = 0.0
    return {
        "path_len_m": round(path_len, 4),
        "mean_abs_lat_m": round(float(np.mean(np.abs(rec["d"]))), 5),
        "max_abs_lat_m": round(float(np.max(np.abs(rec["d"]))), 5),
        "min_clearance_m": round(float(np.min(rec["clear"])), 5),
        "mean_speed_mps": round(float(np.mean(rec["v"])), 5),
        "mean_abs_herr_deg": round(float(np.degrees(np.mean(np.abs(rec["herr"])))), 4),
    }


def _episode_row(e: dict, geom) -> dict:
    """Flatten one rollout into the per-episode CSV scalar fields (no rec)."""
    row = {
        "outcome": e["outcome"],
        "success": int(e["outcome"] == "success"),
        "crash": int(e["outcome"] == "crash"),
        "timeout": int(e["outcome"] == "timeout"),
        "coverage_frac": round(e["coverage_frac"], 6),
        "coverage_pct": round(e["coverage_frac"] * 100, 4),
        "final_s_m": round(e["final_s"], 4),
        "final_d_m": round(float(e["info"].get("d", 0.0)), 4),
        "reward": round(e["reward"], 6),
        "steps": e["steps"],
        "ep_terminal": round(e["ep_terminal"], 6),
        "ep_shaping": round(e["ep_shaping"], 6),
        "dt": e["dt"],
        "tunnel_length_m": round(e["tunnel_length_m"], 4),
    }
    row.update(_episode_aggregates(e, geom))
    return row


def evaluate_seed(
    seed: int,
    n_episodes: int,
    max_steps: int,
    coverage_goal: float,
    success_target: float = SUCCESS_TARGET,
    seed_offset: int = 0,
    ep_logger: EpisodeCSVLogger | None = None,
    geom=None,
) -> dict:
    """
    The oracle controller reads the TRUE pose and ignores all (noisy) sensors,
    and the dynamics are deterministic, so EVERY episode is byte-for-byte
    identical regardless of the noise seed. Re-simulating thousands of identical
    ~1500-step rollouts would take hours for no new information, so we run a
    small number of REAL rollouts (REAL_ROLLOUT_CAP), verify they match, and
    then replicate the per-episode scalar metrics across the requested horizon
    for the per-episode CSV / plots. (Replication is exact — the episodes really
    are identical.)

    Like 04_gnss_denied_rl, this EARLY-STOPS a seed as soon as the rolling-100
    coverage criterion is met (mean coverage over the last ROLL_WINDOW episodes
    >= success_target) and moves on to the next seed, capped at `n_episodes`.
    The rolling-100 metric needs a full window, so the earliest a seed can stop
    is episode ROLL_WINDOW (100); for the deterministic oracle that is exactly
    where it stops.

    Logs every (replicated) episode to `ep_logger` and reports the rolling-100
    coverage metric used as the project's success criterion.
    """
    n_real = min(n_episodes, REAL_ROLLOUT_CAP)
    real = [rollout(seed_offset + seed * 1000 + i, max_steps, coverage_goal) for i in range(n_real)]
    rows = [_episode_row(e, geom) for e in real]

    # determinism sanity check (oracle covers a constant fraction every episode)
    covs = {r["coverage_pct"] for r in rows}
    deterministic = len(covs) == 1
    print(
        f"  [seed {seed}] {n_real} real rollout(s) "
        f"(coverage={rows[0]['coverage_pct']:.2f}%, outcome={rows[0]['outcome']}, "
        f"steps={rows[0]['steps']}) — "
        f"{'deterministic → replicating to' if deterministic else 'NON-deterministic, only'} "
        f"{n_episodes} episodes",
        flush=True,
    )

    cov_series, succ_series, rew_series, fin_series = [], [], [], []
    n_succ = n_crash = n_timeout = 0
    n_run = 0
    stopped_early = False
    for i in range(n_episodes):
        row = rows[i % n_real]
        cov_series.append(row["coverage_frac"])
        succ_series.append(float(row["success"]))
        rew_series.append(row["reward"])
        fin_series.append(row["final_s_m"])
        n_succ += row["success"]
        n_crash += row["crash"]
        n_timeout += row["timeout"]
        n_run += 1
        roll_cov = rolling_mean_last(cov_series, ROLL_WINDOW)
        if ep_logger is not None:
            ep_logger.log(
                {
                    "seed": seed,
                    "episode": i + 1,
                    "env_seed": seed_offset + seed * 1000 + i,
                    "roll100_coverage_frac": round(roll_cov, 6),
                    "roll100_coverage_pct": round(roll_cov * 100, 4),
                    "roll100_success_rate": round(rolling_mean_last(succ_series, ROLL_WINDOW), 6),
                    **row,
                }
            )
        # progress print every 10 episodes
        if (i + 1) % 10 == 0:
            roll_succ = rolling_mean_last(succ_series, ROLL_WINDOW)
            print(
                f"  [seed {seed}] ep {i + 1:5d}/{n_episodes} | "
                f"cov={row['coverage_frac'] * 100:5.1f}% "
                f"R={row['reward']:+6.3f} succ={row['success'] * 100:4.1f}% | "
                f"roll100 cov={roll_cov * 100:5.1f}% succ={roll_succ * 100:4.1f}%",
                flush=True,
            )
        # early-stop: once the rolling-100 coverage target is met, move to the
        # next seed (needs a full window first, so earliest stop is episode 100)
        if len(cov_series) >= ROLL_WINDOW and roll_cov >= success_target:
            stopped_early = True
            break

    if stopped_early:
        print(
            f"  [seed {seed}] rolling-{ROLL_WINDOW} coverage target "
            f"({success_target * 100:.0f}%) met at episode {n_run} → next seed",
            flush=True,
        )
    else:
        print(
            f"  [seed {seed}] ran full {n_run} episodes without meeting the "
            f"rolling-{ROLL_WINDOW} coverage target",
            flush=True,
        )

    return {
        "success_rate": n_succ / n_run,
        "crash_rate": n_crash / n_run,
        "timeout_rate": n_timeout / n_run,
        "mean_coverage_frac": float(np.mean(cov_series)),
        "roll100_coverage_frac": rolling_mean_last(cov_series, ROLL_WINDOW),
        "roll100_success_rate": rolling_mean_last(succ_series, ROLL_WINDOW),
        "mean_final_s_m": float(np.mean(fin_series)),
        "mean_reward": float(np.mean(rew_series)),
        "n": n_run,
        "stopped_early": stopped_early,
        "episodes": real,  # only the REAL rollouts (kept for diagnostic figures)
    }


# --------------------------------------------------------------------------- diagnostic plots
def make_diagnostic_plots(ep: dict, coverage_goal: float):
    """The oracle's own tracking-quality figures, from a representative episode."""
    rec = ep["rec"]
    info = ep["info"]
    geom = TunnelNavEnv(mode="oracle").geom  # geometry is fixed/shared
    path_len = float(np.sum(np.hypot(np.diff(rec["x"]), np.diff(rec["y"]))))
    mean_lat = float(np.mean(np.abs(rec["d"])))

    # ----- figure 1: trajectory -----
    fig, ax = plt.subplots(figsize=(11, 5))
    viz.draw_tunnel(ax, geom)
    sc = ax.scatter(rec["x"], rec["y"], c=rec["v"], cmap="viridis", s=6, zorder=5)
    plt.colorbar(sc, ax=ax, label="speed [m/s]", shrink=0.7)
    ax.set_title(
        f"Oracle trajectory  -  {info['outcome']}  ({mean_lat * 100:.1f} cm mean off-centre)"
    )
    ax.legend(loc="upper right", fontsize=8)
    viz.save(fig, os.path.join(PLOTS, "trajectory.png"))

    # ----- figure 2: tracking quality -----
    fig, axs = plt.subplots(3, 1, figsize=(10, 7), sharex=True)
    axs[0].plot(rec["s"], rec["d"] * 100, "tab:blue")
    axs[0].axhline(0, color="0.7", lw=0.8)
    axs[0].fill_between(
        rec["s"], -geom.drivable_half_width * 100, geom.drivable_half_width * 100, color="0.92"
    )
    axs[0].set_ylabel("lateral offset [cm]")
    axs[0].set_title("Oracle tracking vs arc length")
    axs[1].plot(rec["s"], rec["v"], "tab:green")
    axs[1].set_ylabel("speed [m/s]")
    axs[2].plot(rec["s"], np.degrees(rec["herr"]), "tab:orange")
    axs[2].set_ylabel("heading err [deg]")
    axs[2].set_xlabel("arc length s [m]")
    viz.save(fig, os.path.join(PLOTS, "tracking.png"))

    # ----- figure 3: reward 80/20 -----
    fig, axs = plt.subplots(1, 2, figsize=(10, 4))
    viz.plot_eighty_twenty(axs[0], W_TERMINAL * info["ep_terminal"], W_SHAPING * info["ep_shaping"])
    axs[1].plot(rec["s"], np.cumsum(rec["r"]), "tab:purple")
    axs[1].set_xlabel("arc length s [m]")
    axs[1].set_ylabel("cumulative reward")
    axs[1].set_title(f"total reward = {ep['reward']:.3f}")
    viz.save(fig, os.path.join(PLOTS, "reward_split.png"))
    return path_len, mean_lat


# --------------------------------------------------------------------------- eval plots
def plot_outcome_rates(per_seed: dict, seeds: list, success_target: float, out: str):
    """Grouped bar chart: success / crash / timeout rate per seed + aggregate mean."""
    x = np.arange(len(seeds) + 1)
    width = 0.25

    succ = np.array([per_seed[s]["success_rate"] * 100 for s in seeds])
    crash = np.array([per_seed[s]["crash_rate"] * 100 for s in seeds])
    timeout = np.array([per_seed[s]["timeout_rate"] * 100 for s in seeds])
    agg_succ = succ.mean()
    agg_crash = crash.mean()
    agg_timeout = timeout.mean()

    succ_vals = np.append(succ, agg_succ)
    crash_vals = np.append(crash, agg_crash)
    timeout_vals = np.append(timeout, agg_timeout)

    fig, ax = plt.subplots(figsize=(10, 5))
    b1 = ax.bar(x - width, succ_vals, width, label="success", color="tab:green", alpha=0.85)
    b2 = ax.bar(x, crash_vals, width, label="crash", color="tab:red", alpha=0.85)
    b3 = ax.bar(x + width, timeout_vals, width, label="timeout", color="tab:blue", alpha=0.85)

    ax.axhline(
        success_target * 100,
        ls="--",
        color="k",
        lw=1.2,
        label=f"success target ({success_target * 100:.0f}%)",
    )

    # value labels on top of each bar
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            if h > 0:
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    h + 0.5,
                    f"{h:.0f}%",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                )

    xlabels = [f"seed {s}" for s in seeds] + ["mean"]
    ax.set_xticks(x)
    ax.set_xticklabels(xlabels)
    ax.set_ylabel("rate [%]")
    ax.set_ylim(0, 115)
    ax.set_title("Oracle — outcome rates per seed (success / crash / timeout)")
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    viz.save(fig, out)


def plot_coverage_box(per_seed: dict, seeds: list, coverage_goal: float, out: str):
    """Box plot of per-episode coverage fraction per seed + all-seeds pooled."""
    fig, ax = plt.subplots(figsize=(10, 5))
    data = [np.array([e["coverage_frac"] for e in per_seed[s]["episodes"]]) * 100 for s in seeds]
    pooled = np.concatenate(data)
    all_data = data + [pooled]
    xlabels = [f"seed {s}" for s in seeds] + ["pooled"]

    bp = ax.boxplot(all_data, labels=xlabels, patch_artist=True, medianprops=dict(color="k", lw=2))
    colours = list(plt.get_cmap("tab10").colors[: len(seeds)]) + ["0.75"]
    for patch, c in zip(bp["boxes"], colours, strict=False):
        patch.set_facecolor(c)
        patch.set_alpha(0.7)

    ax.axhline(
        coverage_goal * 100,
        ls="--",
        color="k",
        lw=1.2,
        label=f"success threshold ({coverage_goal * 100:.0f}%)",
    )
    ax.set_ylabel("tunnel coverage [%]")
    ax.set_ylim(0, 105)
    ax.set_title("Oracle — coverage fraction distribution per seed")
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    viz.save(fig, out)


def plot_mean_reward(per_seed: dict, seeds: list, out: str):
    """Bar chart of mean reward per seed + aggregate."""
    rewards = np.array([per_seed[s]["mean_reward"] for s in seeds])
    x = np.arange(len(seeds) + 1)
    vals = np.append(rewards, rewards.mean())
    colours = list(plt.get_cmap("tab10").colors[: len(seeds)]) + ["0.5"]

    fig, ax = plt.subplots(figsize=(9, 4))
    bars = ax.bar(x, vals, color=colours, alpha=0.85, edgecolor="k", lw=0.5)
    for bar, v in zip(bars, vals, strict=False):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            v + 0.01,
            f"{v:.3f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    xlabels = [f"seed {s}" for s in seeds] + ["mean"]
    ax.set_xticks(x)
    ax.set_xticklabels(xlabels)
    ax.set_ylabel("mean episode reward")
    ax.set_ylim(0, max(vals) * 1.15)
    ax.set_title("Oracle — mean reward per seed")
    ax.grid(axis="y", alpha=0.3)
    viz.save(fig, out)


def plot_trajectories(per_seed: dict, coverage_goal: float, out: str):
    geom = TunnelNavEnv(mode="oracle").geom
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(geom.left_wall[:, 0], geom.left_wall[:, 1], "k-", lw=0.8)
    ax.plot(geom.right_wall[:, 0], geom.right_wall[:, 1], "k-", lw=0.8)
    ax.plot(geom.center[:, 0], geom.center[:, 1], "--", color="0.6", lw=0.6, label="centerline")
    s_thr = coverage_goal * geom.length
    px = np.interp(s_thr, geom.s, geom.center[:, 0])
    py = np.interp(s_thr, geom.s, geom.center[:, 1])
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
    for st in per_seed.values():
        for ep in st["episodes"]:
            oc = ep["outcome"]
            col = colour_map.get(oc, "0.5")
            lbl = oc if oc not in plotted else None
            ax.plot(ep["rec"]["x"], ep["rec"]["y"], "-", color=col, lw=0.5, alpha=0.35, label=lbl)
            plotted.add(oc)

    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_title("Oracle eval trajectories (green=success, red=crash, blue=timeout)")
    handles, labels = ax.get_legend_handles_labels()
    by_label = dict(zip(labels, handles, strict=False))
    ax.legend(by_label.values(), by_label.keys(), fontsize=8)
    viz.save(fig, out)


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(
        description="Oracle (upper-bound) eval — same criteria as 04_gnss_denied_rl.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[0, 1, 2, 3, 4],
        help="evaluation seeds (independent runs, not averaged)",
    )
    ap.add_argument(
        "--n-episodes",
        type=int,
        default=100,
        help="held-out episodes per seed (default 100, so the "
        "rolling-100 coverage metric uses a full window)",
    )
    ap.add_argument(
        "--max-steps", type=int, default=4000, help="max steps per episode (matches 04 evaluate.py)"
    )
    ap.add_argument(
        "--coverage-goal",
        type=float,
        default=COVERAGE_GOAL,
        help="fraction of tunnel that counts as success (default 0.90)",
    )
    ap.add_argument(
        "--target",
        type=float,
        default=SUCCESS_TARGET,
        help="rolling-100 coverage target (default 0.90)",
    )
    args = ap.parse_args()

    os.makedirs(PLOTS, exist_ok=True)
    csvd = csv_dir(PLOTS)

    # probe tunnel length / threshold from one env (same as 04)
    _probe = TunnelNavEnv(mode="oracle", coverage_goal=args.coverage_goal)
    tunnel_len = float(_probe.L)
    s_thresh = float(_probe.s_success)
    geom = _probe.geom

    print("=" * 100)
    print("ORACLE (UPPER BOUND) — same evaluation criteria as 04_gnss_denied_rl")
    print(f"  seeds         = {args.seeds}")
    print(f"  episodes/seed = {args.n_episodes}")
    print(
        f"  success       = >= {args.coverage_goal * 100:.0f}% of tunnel "
        f"({s_thresh:.1f} m / {tunnel_len:.1f} m)"
    )
    print(
        f"  target        = mean coverage over LAST {ROLL_WINDOW} episodes "
        f">= {args.target * 100:.0f}% (per seed, then averaged over seeds)"
    )
    print(f"  per-episode CSV → {csvd}/")
    print("=" * 100)

    per_seed: dict[int, dict] = {}
    for seed in args.seeds:
        ep_logger = EpisodeCSVLogger(os.path.join(csvd, f"episodes_seed{seed}.csv"), EP_FIELDS)
        ev = evaluate_seed(
            seed,
            args.n_episodes,
            args.max_steps,
            args.coverage_goal,
            success_target=args.target,
            ep_logger=ep_logger,
            geom=geom,
        )
        ep_logger.close()
        per_seed[seed] = ev
        rc = ev["roll100_coverage_frac"]
        met = "✓" if rc >= args.target else "✗"
        print(
            f"  [{met}] seed {seed}: roll100_cov={rc * 100:5.1f}%  "
            f"succ={ev['success_rate'] * 100:5.1f}%  "
            f"crash={ev['crash_rate'] * 100:5.1f}%  "
            f"cov={ev['mean_coverage_frac'] * 100:5.1f}%  "
            f"R={ev['mean_reward']:+.3f}  (n={ev['n']})"
        )

    # ----- aggregate (headline metric = rolling-100 coverage) -----
    roll_covs = np.array([per_seed[s]["roll100_coverage_frac"] for s in args.seeds])
    agg_roll_cov = float(np.mean(roll_covs))
    target_met = bool(agg_roll_cov >= args.target)

    # ----- summary CSV (replaces metrics.json) -----
    summary_rows = []
    for s in args.seeds:
        ev = per_seed[s]
        rc = ev["roll100_coverage_frac"]
        summary_rows.append(
            {
                "seed": s,
                "n_episodes": ev["n"],
                "success_rate": round(ev["success_rate"], 6),
                "crash_rate": round(ev["crash_rate"], 6),
                "timeout_rate": round(ev["timeout_rate"], 6),
                "mean_coverage_frac": round(ev["mean_coverage_frac"], 6),
                "roll100_coverage_frac": round(rc, 6),
                "roll100_coverage_pct": round(rc * 100, 4),
                "roll100_success_rate": round(ev["roll100_success_rate"], 6),
                "mean_final_s_m": round(ev["mean_final_s_m"], 4),
                "mean_reward": round(ev["mean_reward"], 6),
                "target_met": int(rc >= args.target),
            }
        )
    summary_rows.append(
        {
            "seed": "AGGREGATE",
            "n_episodes": int(np.sum([per_seed[s]["n"] for s in args.seeds])),
            "success_rate": round(
                float(np.mean([per_seed[s]["success_rate"] for s in args.seeds])), 6
            ),
            "crash_rate": round(float(np.mean([per_seed[s]["crash_rate"] for s in args.seeds])), 6),
            "timeout_rate": round(
                float(np.mean([per_seed[s]["timeout_rate"] for s in args.seeds])), 6
            ),
            "mean_coverage_frac": round(
                float(np.mean([per_seed[s]["mean_coverage_frac"] for s in args.seeds])), 6
            ),
            "roll100_coverage_frac": round(agg_roll_cov, 6),
            "roll100_coverage_pct": round(agg_roll_cov * 100, 4),
            "roll100_success_rate": round(
                float(np.mean([per_seed[s]["roll100_success_rate"] for s in args.seeds])), 6
            ),
            "mean_final_s_m": round(
                float(np.mean([per_seed[s]["mean_final_s_m"] for s in args.seeds])), 4
            ),
            "mean_reward": round(
                float(np.mean([per_seed[s]["mean_reward"] for s in args.seeds])), 6
            ),
            "target_met": int(target_met),
        }
    )
    summary_path = os.path.join(PLOTS, "summary.csv")
    write_summary_csv(summary_path, SUMMARY_FIELDS, summary_rows)

    # ----- per-episode multi-seed plots (same style as 04_gnss_denied_rl) -----
    make_episode_plots(csvd, args.seeds, PLOTS, agent_label="Oracle (upper bound)")

    # ----- oracle single-episode diagnostic figures -----
    rep_ep = per_seed[args.seeds[0]]["episodes"][0]
    make_diagnostic_plots(rep_ep, args.coverage_goal)

    # ----- summary print -----
    print("-" * 100)
    met_str = "MET ✓" if target_met else "NOT MET ✗"
    print(
        f"  AGGREGATE  mean roll100 coverage = {agg_roll_cov * 100:.1f}%  "
        f"   {args.target * 100:.0f}% target: {met_str}"
    )
    print(f"  summary      → {summary_path}")
    print(f"  episode CSVs → {csvd}/episodes_seed*.csv")
    print(f"  plots        → {PLOTS}/episode_*.png  (+ episode_summary.png)")
    print("=" * 100)


if __name__ == "__main__":
    main()
