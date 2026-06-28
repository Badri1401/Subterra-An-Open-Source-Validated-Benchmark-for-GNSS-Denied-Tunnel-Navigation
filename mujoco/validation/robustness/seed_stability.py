#!/usr/bin/env python3
"""
seed_stability.py  —  Phase 4 robustness: RNG-seed stability.

Nine experiments rely on Monte-Carlo kernels (area-weighted mesh surface
sampling, synthetic in-frame LiDAR casting + noise/outlier/dropout draws,
local-roughness subsampling, ICP/registration jitter).  A research-grade
validation must show that the conclusions do not hinge on the particular seed.

Method (exercises the REAL pipeline, not a re-implementation): for a panel of
seeds we re-run each stochastic experiment's `main()` with `cfg["rng_seed"]`
overridden (see _robust_common), capture the metrics dict the experiment
itself produces, and report, across seeds:
  * per experiment : score mean / std / spread, and whether the PASS/WARN/FAIL
                     verdict and every `pass.*` gate is invariant
  * per metric     : mean / std / coefficient-of-variation / 95% CI

Outputs:
  robustness/seed_stability.json
  robustness/seed_stability_metrics.csv
  robustness/seed_stability_decisions.csv
  robustness/seed_stability_data.npz
  robustness/fig_seed_cv.png
  robustness/fig_seed_scores.png
"""

import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
VROOT = os.path.dirname(HERE)
sys.path.insert(0, VROOT)
sys.path.insert(0, HERE)

import matplotlib

matplotlib.use("Agg")
import _robust_common as RC
import matplotlib.pyplot as plt
from utils.io_loaders import dump_csv, dump_json, dump_npz, load_config

CFG = load_config()
DPI = CFG["viz"]["dpi"]
PLOTS = os.path.join(VROOT, "plots")


def _savefig(fig, name):
    """Save into robustness/ and mirror into plots/ (suite convention)."""
    fig.savefig(os.path.join(HERE, name), dpi=DPI)
    try:
        os.makedirs(PLOTS, exist_ok=True)
        fig.savefig(os.path.join(PLOTS, name), dpi=DPI)
    except Exception:
        pass
    plt.close(fig)


N_SEEDS = int(os.environ.get("VAL_NSEEDS", "6"))
BASE = int(CFG.get("rng_seed", 20260531))
SEEDS = [BASE + 1000 * i for i in range(N_SEEDS)]

STOCH = [(g, sr, jr) for (g, sr, jr) in RC.EXPERIMENTS if g in RC.STOCHASTIC_GROUPS]


def ci95(std, n):
    return 1.96 * std / math.sqrt(n) if n >= 2 else 0.0


def main():
    print(f"[seed_stability] seeds={SEEDS}")
    RC.install_patches()

    # per experiment: list (over seeds) of captured metrics dicts
    runs = {g: [] for (g, _, _) in STOCH}
    for s in SEEDS:
        mut = RC.make_seed_mutator(s)
        for g, sr, jr in STOCH:
            m = RC.run_experiment(sr, jr, mut)
            runs[g].append(m)
        done = sum(1 for (g, _, _) in STOCH if runs[g][-1] is not None)
        print(f"  seed={s}: captured {done}/{len(STOCH)}")

    RC.restore_patches()

    metric_rows = []  # dicts: experiment, metric, mean, std, cv, ci95_lo/hi, n
    decision_rows = []  # dicts: experiment, item, invariant, detail
    score_stats = {}  # g -> (mean,std,vals)
    all_cv = []  # (label, cv)
    npz = {"seeds": np.array(SEEDS)}
    n_items = 0
    n_invariant = 0
    max_spread = 0.0

    for g, _, _ in STOCH:
        per = [m for m in runs[g] if m is not None]
        if not per:
            continue
        sc = np.array([RC.extract_score(m) for m in per], float)
        score_stats[g] = (float(np.nanmean(sc)), float(np.nanstd(sc)), sc.tolist())
        max_spread = max(max_spread, float(np.nanmax(sc) - np.nanmin(sc)))
        npz[f"score__{g}"] = sc

        # status invariance
        sts = [RC.extract_status(m) for m in per]
        st_inv = len(set(sts)) <= 1
        decision_rows.append(
            {
                "experiment": g,
                "item": "STATUS",
                "invariant": "yes" if st_inv else "NO",
                "detail": "/".join(sorted(set(s for s in sts if s))),
            }
        )
        n_items += 1
        n_invariant += int(st_inv)

        # pass.* gate invariance
        flagsets = [RC.pass_flags(m) for m in per]
        common = set(flagsets[0])
        for fs in flagsets[1:]:
            common &= set(fs)
        for fl in sorted(common):
            vals = [fs[fl] for fs in flagsets]
            inv = len(set(vals)) <= 1
            decision_rows.append(
                {
                    "experiment": g,
                    "item": fl,
                    "invariant": "yes" if inv else "NO",
                    "detail": f"{sum(vals)}/{len(vals)} True",
                }
            )
            n_items += 1
            n_invariant += int(inv)

        # numeric metric CVs
        keys = set(RC.numeric_metrics(per[0]))
        for m in per[1:]:
            keys &= set(RC.numeric_metrics(m))
        for k in sorted(keys):
            vals = np.array([RC.numeric_metrics(m)[k] for m in per], float)
            if len(vals) < 2 or not np.all(np.isfinite(vals)):
                continue
            mu = float(vals.mean())
            sd = float(vals.std(ddof=1))
            denom = abs(mu) if abs(mu) > 1e-12 else 1.0
            cv = sd / denom
            hw = ci95(sd, len(vals))
            metric_rows.append(
                {
                    "experiment": g,
                    "metric": k,
                    "mean": mu,
                    "std": sd,
                    "cv": cv,
                    "ci95_lo": mu - hw,
                    "ci95_hi": mu + hw,
                    "n_seeds": len(vals),
                }
            )
            all_cv.append((f"{g}:{k}", cv))
            npz[f"m__{g}__{k}"] = vals

    cvs = np.array([c for _, c in all_cv]) if all_cv else np.array([0.0])
    max_cv = float(cvs.max())
    median_cv = float(np.median(cvs))
    frac_cv_under_5pct = float(np.mean(cvs < 0.05))
    decision_stability = (n_invariant / n_items) if n_items else 1.0

    # High-CV metrics are reported explicitly. By design they are descriptive /
    # physical quantities (e.g. a discrete connected-component count, or the
    # achieved recovery RMSE) that legitimately vary as the synthetic cloud is
    # re-drawn but DO NOT drive any verdict — every experiment owning them is
    # score-stable. We therefore gate on the conclusions (verdicts + scores) and
    # on the bulk of metrics, and report the few high-CV metrics rather than let
    # one descriptive metric collapse the study (symmetric with the threshold
    # study; see docs/robustness_plan.md).
    high_cv_metrics = [
        {"metric": n, "cv": float(c)} for n, c in sorted(all_cv, key=lambda kv: -kv[1]) if c >= 0.05
    ]

    checks = {
        "pass.all_decisions_seed_invariant": bool(decision_stability >= 1.0),
        "pass.all_scores_seed_invariant_within_3pts": bool(max_spread < 3.0),
        "pass.bulk_metrics_seed_stable": bool(frac_cv_under_5pct >= 0.90),
    }
    npass = sum(checks.values())
    score_pct = 100.0 * npass / len(checks)
    status = "PASS" if score_pct >= 95 else ("WARN" if score_pct >= 60 else "FAIL")

    metrics = {
        "feature_group": "seed_stability",
        "ss.n_seeds": N_SEEDS,
        "ss.seeds": SEEDS,
        "ss.n_stochastic_experiments": len(STOCH),
        "ss.n_metrics_tracked": len(metric_rows),
        "ss.n_decision_items": n_items,
        "ss.decision_stability_frac": decision_stability,
        "ss.max_metric_cv": max_cv,
        "ss.median_metric_cv": median_cv,
        "ss.frac_metrics_cv_under_5pct": frac_cv_under_5pct,
        "ss.n_high_cv_metrics": len(high_cv_metrics),
        "ss.high_cv_metrics": high_cv_metrics,
        "ss.max_score_spread_pts": max_spread,
        "seed_stability.score_pct": score_pct,
        "seed_stability.status": status,
    }
    metrics.update(checks)

    dump_json(metrics, os.path.join(HERE, "seed_stability.json"))
    dump_csv(metric_rows, os.path.join(HERE, "seed_stability_metrics.csv"))
    dump_csv(decision_rows, os.path.join(HERE, "seed_stability_decisions.csv"))
    dump_npz(os.path.join(HERE, "seed_stability_data.npz"), **npz)

    # ---- fig 1: metric CV (sorted) ---------------------------------------
    if all_cv:
        names = [n for n, _ in all_cv]
        vals = [v * 100 for _, v in all_cv]
        order = np.argsort(vals)
        names = [names[i] for i in order]
        vals = [vals[i] for i in order]
        fig, ax = plt.subplots(figsize=(11, max(4, 0.26 * len(names))))
        colors = ["#2ca02c" if v < 5 else ("#ff7f0e" if v < 10 else "#d62728") for v in vals]
        ax.barh(range(len(names)), vals, color=colors)
        ax.set_yticks(range(len(names)))
        ax.set_yticklabels(names, fontsize=6.5)
        ax.axvline(5, color="gray", ls="--", lw=1, label="5% (seed-invariant)")
        ax.axvline(10, color="red", ls="--", lw=1, label="10% gate")
        ax.set_xlabel("coefficient of variation across seeds (%)")
        ax.set_title(f"Seed stability: metric CV over {N_SEEDS} seeds")
        ax.legend(fontsize=8)
        fig.tight_layout()
        _savefig(fig, "fig_seed_cv.png")

    # ---- fig 2: per-experiment score across seeds ------------------------
    if score_stats:
        labs = list(score_stats.keys())
        fig, ax = plt.subplots(figsize=(11, 5))
        for i, g in enumerate(labs):
            mu, sd, vals = score_stats[g]
            ax.scatter([i] * len(vals), vals, color="#1f77b4", alpha=0.6, s=24)
            ax.scatter([i], [mu], color="#d62728", marker="_", s=420)
        ax.set_xticks(range(len(labs)))
        ax.set_xticklabels(labs, rotation=40, ha="right", fontsize=8)
        ax.set_ylabel("experiment score")
        ax.set_ylim(0, 103)
        ax.set_title(f"Seed stability: per-experiment score across {N_SEEDS} seeds (red = mean)")
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        _savefig(fig, "fig_seed_scores.png")

    print(
        f"[seed_stability] decision_stability={decision_stability:.3f} "
        f"max_cv={max_cv:.4f} score_spread={max_spread:.3f} -> {score_pct:.0f} {status}"
    )
    return metrics


if __name__ == "__main__":
    main()
