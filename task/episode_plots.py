"""
Per-episode multi-seed training-curve plots (shared by the oracle and the
GNSS-denied RL agent).

Reads the per-episode CSV logs (one row per episode) written by csv_logger and
produces, for each metric, a figure with:
  * one faint line per seed (raw for continuous metrics; rolling-window rate
    for binary outcome metrics like collision / success),
  * a bold cross-seed mean (n = #seeds),
  * a mean ± 1 std shaded band,
  * a dashed moving-average (ma`MA`) of the mean.

It also emits a 2x2 summary figure. Everything is plotted on a PER-EPISODE
x-axis (NOT held-out eval checkpoints).

CSV column flexibility: episode length is read from `ep_len` (RL) or `steps`
(oracle), whichever is present.
"""

from __future__ import annotations

import csv
import os
from collections.abc import Sequence

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# logical-metric -> candidate CSV column names
_COLS = {
    "episode": ["episode"],
    "reward": ["reward"],
    "coverage": ["coverage_frac"],
    "length": ["ep_len", "steps"],
    "crash": ["crash"],
    "success": ["success"],
}


def _load_seed_csv(path: str) -> dict | None:
    """Load one seed's per-episode CSV into arrays keyed by logical metric."""
    if not os.path.exists(path):
        return None
    rows = []
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            rows.append(row)
    if not rows:
        return None
    header = rows[0].keys()
    out = {}
    for logical, candidates in _COLS.items():
        col = next((c for c in candidates if c in header), None)
        if col is None:
            continue
        out[logical] = np.array([float(r[col]) for r in rows], dtype=float)
    return out if "reward" in out else None


def _running_mean(x: np.ndarray, w: int) -> np.ndarray:
    """Trailing mean with min_periods=1 (so the curve starts at episode 1)."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    if n == 0:
        return x
    csum = np.concatenate([[0.0], np.cumsum(x)])
    out = np.empty(n)
    for i in range(n):
        lo = max(0, i + 1 - w)
        out[i] = (csum[i + 1] - csum[lo]) / (i + 1 - lo)
    return out


def _aggregate(series_list: list[np.ndarray]):
    """Stack ragged per-seed series, return (x, mean, std, n_at_each_x)."""
    max_len = max(len(s) for s in series_list)
    M = np.full((len(series_list), max_len), np.nan)
    for k, s in enumerate(series_list):
        M[k, : len(s)] = s
    with np.errstate(invalid="ignore"):
        mean = np.nanmean(M, axis=0)
        std = np.nanstd(M, axis=0)
    x = np.arange(1, max_len + 1)
    return x, mean, std, M


# metric spec: (logical_key, title, ylabel, kind, hline)
_METRICS = [
    ("reward", "Training Reward", "Episode Reward", "raw", None),
    ("coverage", "Coverage Fraction", "Coverage Fraction", "raw", 0.90),
    ("crash", "Collision Rate", "Collision Rate", "rate", None),
    ("length", "Episode Length", "Steps", "raw", None),
    ("success", "Success Rate", "Success Rate", "rate", None),
]


def _series_for(data: dict, key: str, kind: str, rate_window: int) -> np.ndarray | None:
    if key not in data:
        return None
    raw = data[key]
    return _running_mean(raw, rate_window) if kind == "rate" else raw


def _plot_one(ax, seeds, per_seed, kind, ylabel, title, hline, ma, cmap):
    series = [(s, v) for s, v in per_seed if v is not None]
    if not series:
        ax.set_title(f"{title} (no data)")
        return
    for k, (seed, v) in enumerate(series):
        ax.plot(
            np.arange(1, len(v) + 1),
            v,
            "-",
            lw=0.7,
            alpha=0.35,
            color=cmap(k % 10),
            label=f"seed {seed}",
        )
    x, mean, std, _ = _aggregate([v for _, v in series])
    ax.fill_between(x, mean - std, mean + std, color="tab:blue", alpha=0.20, label="mean ± 1 std")
    ax.plot(x, mean, "-", color="tab:blue", lw=2.2, label=f"mean (n={len(series)})")
    ax.plot(x, _running_mean(mean, ma), "--", color="navy", lw=1.3, label=f"mean ma{ma}")
    if hline is not None:
        ax.axhline(
            hline,
            ls=":",
            color="tab:red",
            lw=1.2,
            label=f"target {hline * 100:.0f}%" if hline <= 1 else f"target {hline:g}",
        )
    if kind == "rate":
        ax.set_ylim(-0.03, 1.03)
    ax.set_xlabel("Episodes")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(alpha=0.3)


def make_episode_plots(
    csv_dir: str,
    seeds: Sequence[int],
    out_dir: str,
    agent_label: str = "",
    rate_window: int = 100,
    ma: int = 20,
) -> bool:
    """Generate per-metric + summary per-episode plots. Returns True if drawn."""
    loaded = []
    for s in seeds:
        d = _load_seed_csv(os.path.join(csv_dir, f"episodes_seed{s}.csv"))
        if d is not None:
            loaded.append((s, d))
    if not loaded:
        return False

    os.makedirs(out_dir, exist_ok=True)
    cmap = plt.get_cmap("tab10")
    sfx = f"  —  {agent_label}" if agent_label else ""

    # ---- individual metric figures ----
    for key, title, ylabel, kind, hline in _METRICS:
        per_seed = [(s, _series_for(d, key, kind, rate_window)) for s, d in loaded]
        if all(v is None for _, v in per_seed):
            continue
        fig, ax = plt.subplots(figsize=(11, 5))
        _plot_one(
            ax,
            seeds,
            per_seed,
            kind,
            ylabel,
            f"{title} — {len(loaded)} seeds (mean ± std){sfx}",
            hline,
            ma,
            cmap,
        )
        ax.legend(fontsize=8, ncol=2)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, f"episode_{key}.png"), dpi=130)
        plt.close(fig)

    # ---- 2x2 summary ----
    summary = [m for m in _METRICS if m[0] in ("reward", "coverage", "crash", "length")]
    fig, axs = plt.subplots(2, 2, figsize=(14, 9))
    for ax, (key, title, ylabel, kind, hline) in zip(axs.ravel(), summary, strict=False):
        per_seed = [(s, _series_for(d, key, kind, rate_window)) for s, d in loaded]
        _plot_one(ax, seeds, per_seed, kind, ylabel, title, hline, ma, cmap)
        ax.legend(fontsize=7)
    fig.suptitle(f"{agent_label} — {len(loaded)} seeds summary".strip(" —"), fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(os.path.join(out_dir, "episode_summary.png"), dpi=130)
    plt.close(fig)
    return True
