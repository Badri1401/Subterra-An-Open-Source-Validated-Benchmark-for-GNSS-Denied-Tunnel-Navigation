#!/usr/bin/env python3
"""
Oracle (01) vs GNSS-Denied RL (04) comparison.
Reads episodes_seedN.csv for seeds 0-4, averages across seeds,
and produces comparison plots saved to this directory.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).parent
TASK_DIR = HERE.parent
ORACLE_CSV_DIR = TASK_DIR / "01_oracle" / "plots" / "csv"
GNSS_CSV_DIR = TASK_DIR / "04_gnss_denied_rl" / "plots" / "csv"
ORACLE_SUM = TASK_DIR / "01_oracle" / "plots" / "summary.csv"
GNSS_SUM = TASK_DIR / "04_gnss_denied_rl" / "plots" / "summary.csv"
OUT_DIR = HERE

SEEDS = [0, 2, 3, 4]  # seed 1 excluded (took 2800 training episodes)
C_ORACLE = "#2196F3"
C_GNSS = "#FF5722"
CI_ALPHA = 0.15

plt.rcParams.update({"figure.dpi": 150, "font.size": 10})


# ── helpers ──────────────────────────────────────────────────────────────────


def load_episode_csvs(csv_dir: Path) -> dict[int, pd.DataFrame]:
    out = {}
    for s in SEEDS:
        p = csv_dir / f"episodes_seed{s}.csv"
        if p.exists():
            out[s] = pd.read_csv(p)
    return out


def per_episode_stats(dfs: dict, col: str, max_ep: int | None = None):
    """Mean ± std across seeds at each episode index."""
    if max_ep is None:
        max_ep = max(len(df) for df in dfs.values())
    mat = np.full((len(dfs), max_ep), np.nan)
    for i, df in enumerate(dfs.values()):
        if col not in df.columns:
            continue
        n = min(len(df), max_ep)
        mat[i, :n] = df[col].values[:n]
    return np.arange(1, max_ep + 1), np.nanmean(mat, axis=0), np.nanstd(mat, axis=0)


def all_values(dfs: dict, col: str, last_n: int | None = None) -> np.ndarray:
    vals = []
    for df in dfs.values():
        if col not in df.columns:
            continue
        d = df[col].values if last_n is None else df[col].values[-last_n:]
        vals.extend(d.tolist())
    return np.array(vals, dtype=float)


def seed_final_scalar(dfs: dict, col: str) -> np.ndarray:
    """Last-row value of `col` for each seed (scalar per seed)."""
    return np.array([df[col].iloc[-1] if col in df.columns else np.nan for df in dfs.values()])


# ── load ─────────────────────────────────────────────────────────────────────

oracle = load_episode_csvs(ORACLE_CSV_DIR)
gnss = load_episode_csvs(GNSS_CSV_DIR)

o_sum = pd.read_csv(ORACLE_SUM)
g_sum = pd.read_csv(GNSS_SUM)

print(f"Oracle: {len(oracle)} seeds, {[len(df) for df in oracle.values()]} episodes each")
print(f"GNSS  : {len(gnss)}   seeds, {[len(df) for df in gnss.values()]} episodes each")


# ════════════════════════════════════════════════════════════════════════════
# 1.  SUMMARY BARS  – final per-agent metrics (mean ± std across seeds)
# ════════════════════════════════════════════════════════════════════════════


def plot_summary_bars():
    pairs = [
        # (oracle col, gnss col, label)
        ("mean_coverage_frac", "roll100_coverage_frac", "Coverage fraction"),
        ("success_rate", "roll100_success_rate", "Success rate"),
        ("crash_rate", "final_eval_crash_rate", "Crash rate"),
        ("mean_reward", "final_eval_mean_reward", "Mean reward"),
        ("mean_final_s_m", "final_eval_mean_coverage_frac", None),  # skip last
    ]
    # only use pairs where both columns exist
    valid = [
        (oc, gc, lbl)
        for oc, gc, lbl in pairs
        if lbl and oc in o_sum.columns and gc in g_sum.columns
    ]

    fig, axes = plt.subplots(1, len(valid), figsize=(4 * len(valid), 4))
    if len(valid) == 1:
        axes = [axes]
    fig.suptitle("Summary: Oracle vs GNSS RL — mean ± std across seeds", fontweight="bold")

    for ax, (oc, gc, lbl) in zip(axes, valid, strict=False):
        ov = o_sum[oc].values
        gv = g_sum[gc].values
        ax.bar(
            ["Oracle", "GNSS RL"],
            [ov.mean(), gv.mean()],
            color=[C_ORACLE, C_GNSS],
            alpha=0.85,
            width=0.5,
        )
        ax.errorbar(
            ["Oracle", "GNSS RL"],
            [ov.mean(), gv.mean()],
            yerr=[ov.std(), gv.std()],
            fmt="none",
            color="black",
            capsize=6,
        )
        ax.set_title(lbl)
        ax.set_ylabel(lbl)
        ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    fig.savefig(OUT_DIR / "01_summary_bars.png")
    plt.close(fig)
    print("  saved 01_summary_bars.png")


# ════════════════════════════════════════════════════════════════════════════
# 2.  PER-EPISODE CURVES  (oracle 100 eps fixed; gnss full training run)
# ════════════════════════════════════════════════════════════════════════════


def plot_per_episode_curves():
    g_max = max(len(df) for df in gnss.values())

    for col, lbl, fname in [
        ("coverage_frac", "Coverage fraction", "02a_coverage.png"),
        ("reward", "Reward", "02b_reward.png"),
    ]:
        fig, ax = plt.subplots(figsize=(9, 5))

        o_eps, o_m, o_s = per_episode_stats(oracle, col, max_ep=100)
        ax.fill_between(o_eps, o_m - o_s, o_m + o_s, alpha=CI_ALPHA, color=C_ORACLE)
        ax.plot(o_eps, o_m, color=C_ORACLE, linewidth=2, label="Oracle")

        g_eps, g_m, g_s = per_episode_stats(gnss, col, max_ep=g_max)
        ax.fill_between(g_eps, g_m - g_s, g_m + g_s, alpha=CI_ALPHA, color=C_GNSS)
        ax.plot(g_eps, g_m, color=C_GNSS, linewidth=1.5, label="GNSS RL")

        ax.set_xlabel("Episode")
        ax.set_ylabel(lbl)
        ax.set_title(f"{lbl} per episode (mean ± std across seeds)")
        ax.legend()
        ax.grid(alpha=0.3)

        plt.tight_layout()
        fig.savefig(OUT_DIR / fname)
        plt.close(fig)
        print(f"  saved {fname}")


# ════════════════════════════════════════════════════════════════════════════
# 3.  GNSS LEARNING CURVES (rolling-100 metrics vs training episode)
# ════════════════════════════════════════════════════════════════════════════


def plot_gnss_learning_curves():
    cols = [
        ("roll100_coverage_frac", "roll100_coverage_frac", "Roll-100 coverage"),
        ("roll100_success_rate", "roll100_success_rate", "Roll-100 success rate"),
        ("roll100_reward", None, "Roll-100 reward"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    fig.suptitle(
        "GNSS RL Training Curves — per seed + cross-seed mean + Oracle reference", fontweight="bold"
    )

    for ax, (g_col, o_ref_col, lbl) in zip(axes, cols, strict=False):
        if g_col not in next(iter(gnss.values())).columns:
            ax.set_visible(False)
            continue

        # individual seeds
        for seed, df in gnss.items():
            ax.plot(
                df["episode"],
                df[g_col],
                linewidth=0.8,
                alpha=0.45,
                color=C_GNSS,
                label=f"seed {seed}",
            )

        # cross-seed mean
        g_max = max(len(df) for df in gnss.values())
        _, g_m, _ = per_episode_stats(gnss, g_col, max_ep=g_max)
        ax.plot(
            np.arange(1, g_max + 1), g_m, color="black", linewidth=2, linestyle="--", label="Mean"
        )

        # oracle reference line
        if o_ref_col and o_ref_col in o_sum.columns:
            ref = o_sum[o_ref_col].mean()
            ax.axhline(ref, color=C_ORACLE, linewidth=2, linestyle=":", label=f"Oracle ({ref:.3f})")
        ax.axhline(0.90, color="green", linewidth=1, linestyle=":", label="Target 0.90")

        ax.set_xlabel("Training episode")
        ax.set_ylabel(lbl)
        ax.set_title(lbl)
        ax.legend(fontsize=7, ncol=2)
        ax.grid(alpha=0.3)

    plt.tight_layout()
    fig.savefig(OUT_DIR / "03_gnss_learning_curves.png")
    plt.close(fig)
    print("  saved 03_gnss_learning_curves.png")


# ════════════════════════════════════════════════════════════════════════════
# 4.  DISTRIBUTION BOX PLOTS  (oracle all eps vs gnss last-100 training eps)
# ════════════════════════════════════════════════════════════════════════════


def plot_distributions():
    metrics = [
        ("coverage_frac", "coverage_frac", "Coverage fraction"),
        ("reward", "reward", "Reward"),
        ("final_s_m", "final_s_m", "Distance covered (m)"),
        ("final_d_m", "final_d_m", "Final lateral dev (m)"),
        ("steps", "ep_len", "Episode length"),
    ]
    # filter to existing columns
    metrics = [
        (oc, gc, lbl)
        for oc, gc, lbl in metrics
        if oc in next(iter(oracle.values())).columns and gc in next(iter(gnss.values())).columns
    ]

    fig, axes = plt.subplots(1, len(metrics), figsize=(4 * len(metrics), 5))
    if len(metrics) == 1:
        axes = [axes]
    fig.suptitle(
        "Distribution: Oracle (all 100 eps) vs GNSS RL (last 100 training eps per seed)",
        fontweight="bold",
    )

    for ax, (oc, gc, lbl) in zip(axes, metrics, strict=False):
        ov = all_values(oracle, oc)
        gv = all_values(gnss, gc, last_n=100)
        data = [ov[~np.isnan(ov)], gv[~np.isnan(gv)]]
        bp = ax.boxplot(
            data, patch_artist=True, widths=0.5, medianprops=dict(color="black", linewidth=2)
        )
        bp["boxes"][0].set_facecolor(C_ORACLE)
        bp["boxes"][1].set_facecolor(C_GNSS)
        ax.set_xticks([1, 2])
        ax.set_xticklabels(["Oracle", "GNSS RL"])
        ax.set_title(lbl)
        ax.set_ylabel(lbl)
        ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    fig.savefig(OUT_DIR / "04_distributions.png")
    plt.close(fig)
    print("  saved 04_distributions.png")


# ════════════════════════════════════════════════════════════════════════════
# 5.  ORACLE-ONLY QUALITY METRICS (lateral, clearance, heading, speed)
# ════════════════════════════════════════════════════════════════════════════


def plot_oracle_quality():
    q_cols = [
        ("mean_abs_lat_m", "Mean |lateral| (m)"),
        ("max_abs_lat_m", "Max |lateral| (m)"),
        ("min_clearance_m", "Min clearance (m)"),
        ("mean_speed_mps", "Mean speed (m/s)"),
        ("mean_abs_herr_deg", "Mean |heading err| (°)"),
        ("path_len_m", "Path length (m)"),
    ]
    o_df = next(iter(oracle.values()))
    q_cols = [(c, lbl) for c, lbl in q_cols if c in o_df.columns]
    if not q_cols:
        return

    fig, axes = plt.subplots(1, len(q_cols), figsize=(3.5 * len(q_cols), 4))
    if len(q_cols) == 1:
        axes = [axes]
    fig.suptitle("Oracle Quality Metrics — mean ± std across seeds", fontweight="bold")

    for ax, (col, lbl) in zip(axes, q_cols, strict=False):
        eps, m, s = per_episode_stats(oracle, col, max_ep=100)
        ax.fill_between(eps, m - s, m + s, alpha=CI_ALPHA, color=C_ORACLE)
        ax.plot(eps, m, color=C_ORACLE, linewidth=2)
        ax.set_xlabel("Episode")
        ax.set_ylabel(lbl)
        ax.set_title(lbl)
        ax.grid(alpha=0.3)

    plt.tight_layout()
    fig.savefig(OUT_DIR / "05_oracle_quality.png")
    plt.close(fig)
    print("  saved 05_oracle_quality.png")


# ════════════════════════════════════════════════════════════════════════════
# 6.  CONVERGENCE: episodes trained + coverage plateau
# ════════════════════════════════════════════════════════════════════════════


def plot_convergence():
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("Convergence: GNSS RL training cost vs Oracle (zero training)", fontweight="bold")

    # bar: episodes trained per seed
    ax = axes[0]
    if "episodes_trained" in g_sum.columns:
        seeds_g = g_sum["seed"].values
        trained = g_sum["episodes_trained"].values
        ax.bar(seeds_g, trained, color=C_GNSS, alpha=0.85, label="GNSS RL")
        ax.bar([-0.6], [0], color=C_ORACLE, alpha=0.85, label="Oracle (0)")
        for s, t in zip(seeds_g, trained, strict=False):
            ax.text(s, t + 30, str(t), ha="center", fontsize=9)
        ax.set_xlabel("Seed")
        ax.set_ylabel("Training episodes to converge")
        ax.set_title("Training episodes to converge (Oracle = 0)")
        ax.legend()
        ax.grid(axis="y", alpha=0.3)

    # line: roll100 coverage trajectory
    ax = axes[1]
    for seed, df in gnss.items():
        if "roll100_coverage_frac" in df.columns:
            ax.plot(
                df["episode"],
                df["roll100_coverage_frac"],
                linewidth=0.9,
                alpha=0.55,
                color=C_GNSS,
                label=f"GNSS seed {seed}",
            )

    if "roll100_coverage_frac" in o_sum.columns:
        ref = o_sum["roll100_coverage_frac"].mean()
        ax.axhline(
            ref, color=C_ORACLE, linewidth=2.5, linestyle="--", label=f"Oracle ref ({ref:.4f})"
        )
    ax.axhline(0.90, color="green", linewidth=1.5, linestyle=":", label="Target (0.90)")
    ax.set_xlabel("Training episode")
    ax.set_ylabel("Roll-100 coverage fraction")
    ax.set_title("GNSS RL coverage convergence vs Oracle plateau")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)

    plt.tight_layout()
    fig.savefig(OUT_DIR / "06_convergence.png")
    plt.close(fig)
    print("  saved 06_convergence.png")


# ════════════════════════════════════════════════════════════════════════════
# 7.  PER-SEED FINAL PERFORMANCE (grouped bars)
# ════════════════════════════════════════════════════════════════════════════


def plot_per_seed_bars():
    pairs = [
        ("mean_coverage_frac", "roll100_coverage_frac", "Coverage fraction"),
        ("success_rate", "roll100_success_rate", "Success rate"),
        ("crash_rate", "final_eval_crash_rate", "Crash rate"),
        ("mean_reward", "final_eval_mean_reward", "Mean reward"),
    ]
    valid = [(oc, gc, lbl) for oc, gc, lbl in pairs if oc in o_sum.columns and gc in g_sum.columns]

    fig, axes = plt.subplots(1, len(valid), figsize=(5 * len(valid), 5))
    if len(valid) == 1:
        axes = [axes]
    fig.suptitle("Per-Seed Final Performance: Oracle vs GNSS RL", fontweight="bold")

    x, w = np.arange(len(SEEDS)), 0.35
    for ax, (oc, gc, lbl) in zip(axes, valid, strict=False):
        ov = [
            o_sum.loc[o_sum["seed"] == s, oc].values[0] if s in o_sum["seed"].values else np.nan
            for s in SEEDS
        ]
        gv = [
            g_sum.loc[g_sum["seed"] == s, gc].values[0] if s in g_sum["seed"].values else np.nan
            for s in SEEDS
        ]
        ax.bar(x - w / 2, ov, w, color=C_ORACLE, alpha=0.85, label="Oracle")
        ax.bar(x + w / 2, gv, w, color=C_GNSS, alpha=0.85, label="GNSS RL")
        ax.set_xticks(x)
        ax.set_xticklabels([f"s{s}" for s in SEEDS])
        ax.set_title(lbl)
        ax.set_ylabel(lbl)
        ax.legend(fontsize=8)
        ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    fig.savefig(OUT_DIR / "07_per_seed_bars.png")
    plt.close(fig)
    print("  saved 07_per_seed_bars.png")


# ════════════════════════════════════════════════════════════════════════════
# 8.  OUTCOME RATES (success / crash / timeout stacked bar)
# ════════════════════════════════════════════════════════════════════════════


def plot_outcome_rates():
    def outcome_means(dfs, last_n=None):
        s, c, t = [], [], []
        for df in dfs.values():
            d = df if last_n is None else df.tail(last_n)
            s.append(d["success"].mean())
            c.append(d["crash"].mean())
            t.append(d["timeout"].mean())
        return np.mean(s), np.mean(c), np.mean(t)

    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    fig.suptitle("Episode Outcome Rates (mean across seeds)", fontweight="bold")

    configs = [
        ("Oracle (all 100 eps)", oracle, None),
        ("GNSS RL (last 200 training eps)", gnss, 200),
    ]
    outcome_colors = ["#4CAF50", "#f44336", "#FF9800"]

    for ax, (title, dfs, n) in zip(axes, configs, strict=False):
        sm, cm, tm = outcome_means(dfs, n)
        bars = ax.bar(
            ["Success", "Crash", "Timeout"], [sm, cm, tm], color=outcome_colors, alpha=0.85
        )
        ax.set_ylim(0, 1.15)
        ax.set_title(title)
        ax.set_ylabel("Rate")
        for bar, v in zip(bars, [sm, cm, tm], strict=False):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                v + 0.02,
                f"{v:.3f}",
                ha="center",
                fontsize=10,
                fontweight="bold",
            )
        ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    fig.savefig(OUT_DIR / "08_outcome_rates.png")
    plt.close(fig)
    print("  saved 08_outcome_rates.png")


# ════════════════════════════════════════════════════════════════════════════
# 9.  COVERAGE HISTOGRAM (all seeds pooled)
# ════════════════════════════════════════════════════════════════════════════


def plot_coverage_histogram():
    o_cov = all_values(oracle, "coverage_frac")
    g_cov = all_values(gnss, "coverage_frac")

    bins = np.linspace(0, 1.02, 45)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle("Coverage Fraction Distribution (all seeds pooled)", fontweight="bold")

    for ax, (vals, label, color) in zip(
        axes,
        [
            (o_cov, f"Oracle  n={len(o_cov)}  μ={o_cov.mean():.4f}", C_ORACLE),
            (g_cov, f"GNSS RL n={len(g_cov)}  μ={g_cov.mean():.4f}", C_GNSS),
        ],
        strict=False,
    ):
        ax.hist(vals, bins=bins, color=color, alpha=0.8, edgecolor="white")
        ax.set_title(label)
        ax.set_xlabel("Coverage fraction")
        ax.set_ylabel("Count")
        ax.grid(alpha=0.3)

    plt.tight_layout()
    fig.savefig(OUT_DIR / "09_coverage_histogram.png")
    plt.close(fig)
    print("  saved 09_coverage_histogram.png")


# ════════════════════════════════════════════════════════════════════════════
# 10.  REWARD VIOLIN
# ════════════════════════════════════════════════════════════════════════════


def plot_reward_violin():
    o_rew = all_values(oracle, "reward")
    g_rew = all_values(gnss, "reward")

    fig, ax = plt.subplots(figsize=(7, 5))
    fig.suptitle("Reward Distribution (all seeds pooled)", fontweight="bold")

    parts = ax.violinplot([o_rew, g_rew], positions=[1, 2], showmedians=True, showextrema=True)
    for pc, c in zip(parts["bodies"], [C_ORACLE, C_GNSS], strict=False):
        pc.set_facecolor(c)
        pc.set_alpha(0.7)

    ax.set_xticks([1, 2])
    ax.set_xticklabels(["Oracle", "GNSS RL"])
    ax.set_ylabel("Episode reward")
    ax.set_title(f"Oracle μ={o_rew.mean():.4f}  |  GNSS RL μ={g_rew.mean():.4f}")
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    fig.savefig(OUT_DIR / "10_reward_violin.png")
    plt.close(fig)
    print("  saved 10_reward_violin.png")


# ════════════════════════════════════════════════════════════════════════════
# 11.  EPISODE LENGTH COMPARISON
# ════════════════════════════════════════════════════════════════════════════


def plot_episode_length():
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("Episode Length Over Training", fontweight="bold")

    # oracle: steps column
    ax = axes[0]
    if "steps" in next(iter(oracle.values())).columns:
        eps, m, s = per_episode_stats(oracle, "steps", max_ep=100)
        ax.fill_between(eps, m - s, m + s, alpha=CI_ALPHA, color=C_ORACLE)
        ax.plot(eps, m, color=C_ORACLE, linewidth=2, label="Oracle")
        ax.set_title("Oracle — episode length")
        ax.set_xlabel("Episode")
        ax.set_ylabel("Steps")
        ax.grid(alpha=0.3)

    # gnss: ep_len column
    ax = axes[1]
    if "ep_len" in next(iter(gnss.values())).columns:
        g_max = max(len(df) for df in gnss.values())
        eps, m, s = per_episode_stats(gnss, "ep_len", max_ep=g_max)
        ax.fill_between(eps, m - s, m + s, alpha=CI_ALPHA, color=C_GNSS)
        ax.plot(eps, m, color=C_GNSS, linewidth=1.5, label="GNSS RL")
        ax.set_title("GNSS RL — episode length (training)")
        ax.set_xlabel("Training episode")
        ax.set_ylabel("Steps")
        ax.grid(alpha=0.3)

    plt.tight_layout()
    fig.savefig(OUT_DIR / "11_episode_length.png")
    plt.close(fig)
    print("  saved 11_episode_length.png")


# ════════════════════════════════════════════════════════════════════════════
# 12.  FINAL DISTANCE COVERED (final_s_m) per seed
# ════════════════════════════════════════════════════════════════════════════


def plot_final_distance():
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("Distance Covered at Episode End (final_s_m)", fontweight="bold")

    # per-episode curves
    ax = axes[0]
    o_eps, o_m, o_s = per_episode_stats(oracle, "final_s_m", max_ep=100)
    ax.fill_between(o_eps, o_m - o_s, o_m + o_s, alpha=CI_ALPHA, color=C_ORACLE)
    ax.plot(o_eps, o_m, color=C_ORACLE, linewidth=2, label="Oracle")

    g_max = max(len(df) for df in gnss.values())
    g_eps, g_m, g_s = per_episode_stats(gnss, "final_s_m", max_ep=g_max)
    ax.fill_between(g_eps, g_m - g_s, g_m + g_s, alpha=CI_ALPHA, color=C_GNSS)
    ax.plot(g_eps, g_m, color=C_GNSS, linewidth=1.5, label="GNSS RL")
    ax.set_xlabel("Episode")
    ax.set_ylabel("final_s_m (m)")
    ax.set_title("Distance covered (mean ± std across seeds)")
    ax.legend()
    ax.grid(alpha=0.3)

    # per-seed final value (box)
    ax = axes[1]
    o_per_seed = [oracle[s]["final_s_m"].values for s in SEEDS if s in oracle]
    g_per_seed = [gnss[s]["final_s_m"].iloc[-100:].values for s in SEEDS if s in gnss]
    bp_o = ax.boxplot(
        o_per_seed,
        positions=np.arange(len(o_per_seed)) * 2,
        patch_artist=True,
        widths=0.6,
        medianprops=dict(color="black", linewidth=1.5),
    )
    bp_g = ax.boxplot(
        g_per_seed,
        positions=np.arange(len(g_per_seed)) * 2 + 0.7,
        patch_artist=True,
        widths=0.6,
        medianprops=dict(color="black", linewidth=1.5),
    )
    for b in bp_o["boxes"]:
        b.set_facecolor(C_ORACLE)
        b.set_alpha(0.7)
    for b in bp_g["boxes"]:
        b.set_facecolor(C_GNSS)
        b.set_alpha(0.7)
    ax.set_xticks(np.arange(len(SEEDS)) * 2 + 0.35)
    ax.set_xticklabels([f"s{s}" for s in SEEDS])
    from matplotlib.patches import Patch

    ax.legend(
        handles=[
            Patch(facecolor=C_ORACLE, label="Oracle"),
            Patch(facecolor=C_GNSS, label="GNSS RL"),
        ],
        fontsize=8,
    )
    ax.set_ylabel("final_s_m (m)")
    ax.set_title("Per-seed distance covered (Oracle all / GNSS last-100 eps)")
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    fig.savefig(OUT_DIR / "12_final_distance.png")
    plt.close(fig)
    print("  saved 12_final_distance.png")


# ════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"\nOutput directory: {OUT_DIR}\n")

    plot_summary_bars()
    plot_per_episode_curves()
    plot_gnss_learning_curves()
    plot_distributions()
    plot_oracle_quality()
    plot_convergence()
    plot_per_seed_bars()
    plot_outcome_rates()
    plot_coverage_histogram()
    plot_reward_violin()
    plot_episode_length()
    plot_final_distance()

    print(f"\nDone. 12 plots saved to {OUT_DIR}")
