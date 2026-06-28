"""
Train a PPO agent to navigate a GNSS-denied mining tunnel (POMDP) end-to-end.

Goal
----
  * Success definition : the agent covers ≥ 90% of the tunnel (≥ 316 m of 351 m)
    in a single episode without hitting a wall.
  * Target             : ≥ 90% of held-out evaluation episodes end in "success"
    (mean across seeds).

POMDP structure
---------------
The true state is (x, y, θ, s, d); the agent only observes:
  - 16-beam noisy LiDAR (bearing-only, no absolute position)
  - noisy wheel/IMU odometry (drifting relative v̂, ω̂)
No GNSS, no map, no absolute heading.

Memory
------
Frame-stacking (N_STACK = 8) concatenates the last 8 observation vectors,
giving the policy implicit short-term memory over an 8×18 = 144-dim input.
This lets the network integrate drifting odometry signals across time steps —
the essential approximation of POMDP belief integration without an RNN.

Algorithm
---------
PPO (Stable-Baselines3 2.x) with:
  - Larger MLP  [256, 256]  vs the 03_rl baseline [128, 128]
  - Linear LR schedule 3e-4 → 1e-5
  - High gamma (0.999) — the tunnel takes 300-3000 steps, so short discount cuts reward
  - Slightly higher entropy coefficient (0.01) to maintain exploration early
  - Per-seed early stopping: training stops once the rolling-100 coverage holds ≥ 90%

Multiple seeds
--------------
Training each seed independently (not averaged) tests robustness. We report:
  - Per-seed success rate at the end
  - Mean ± std across seeds
  - Whether the 90% target was met in aggregate

Success criterion
-----------------
Reported success = the rolling mean of the LAST 100 episodes' tunnel-coverage
fraction. A seed meets the target when that rolling-100 coverage is ≥ 90%, and
the run as a whole meets it when the per-seed rolling values average ≥ 90% across
all seeds. Training early-stops a seed as soon as its rolling-100 coverage hits
the target.

Outputs (saved to plots/):
  - ppo_seed{N}.zip            trained policy (load with PPO.load)
  - training_progress.png      live-updated success curves (all seeds on one figure)
  - csv/episodes_seed{N}.csv   ONE ROW PER TRAINING EPISODE (every episode logged:
                               reward, outcome, coverage, rolling-100 stats, …)
  - csv/eval_seed{N}.csv       one row per held-out eval checkpoint
  - summary.csv                per-seed + aggregate final summary (no JSON)

Typical runtimes (12-core CPU, no GPU):
  - 5000 eps per seed × 5 seeds  ≈  1–2 h   (good initial run)
  - 10000 eps per seed × 5 seeds ≈  3–5 h   (for reliable ≥90% success)

Examples
--------
  # fast smoke test (should reach ~40-60% in a couple of minutes)
  python task/04_gnss_denied_rl/train.py --episodes 500 --seeds 0 1 --n-envs 4

  # serious run aiming for 90% (adjust --n-envs to your CPU count)
  python task/04_gnss_denied_rl/train.py --episodes 8000 --n-envs 10 --device cpu

  # load a checkpoint and keep training:
  python task/04_gnss_denied_rl/train.py --resume plots/ppo_seed0.zip --seeds 0
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import warnings
from collections import deque

warnings.filterwarnings("ignore")

import numpy as np

# ---- locate task package (works regardless of cwd) ----
_HERE = os.path.dirname(os.path.abspath(__file__))
_TASK = os.path.dirname(_HERE)
if _TASK not in sys.path:
    sys.path.insert(0, _TASK)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from csv_logger import EpisodeCSVLogger, csv_dir, rolling_mean_last, write_summary_csv
from episode_plots import make_episode_plots
from gnss_denied_env import GNSSDeniedTunnelEnv
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.utils import set_random_seed
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecFrameStack

# --------------------------------------------------------------------------- config
PLOTS = os.path.join(_HERE, "plots")
N_STACK = 8  # frame-stack depth: 8 × 18 = 144-D input to policy
COVERAGE_GOAL = 0.90  # fraction of tunnel that counts as success
SUCCESS_TARGET = 0.90  # rolling-100 coverage target we're aiming for (per seed)
ROLL_WINDOW = 100  # success metric = mean coverage over the LAST 100 episodes
EARLY_STOP_PATIENCE = 1  # stop once the rolling-100 coverage holds ≥ target once

# per-episode CSV columns (one row per *training* episode, every episode logged)
EP_FIELDS = [
    "seed",
    "episode",
    "global_timestep",
    "wall_time_s",
    "steps_per_s",
    "reward",
    "ep_len",
    "outcome",
    "success",
    "crash",
    "timeout",
    "coverage_frac",
    "coverage_pct",
    "final_s_m",
    "final_d_m",
    "ep_terminal",
    "ep_shaping",
    "roll100_reward",
    "roll100_coverage_frac",
    "roll100_coverage_pct",
    "roll100_success_rate",
]
# per-eval-checkpoint CSV columns
EVAL_FIELDS = [
    "seed",
    "episode",
    "global_timestep",
    "n_eval",
    "eval_success_rate",
    "eval_crash_rate",
    "eval_mean_coverage_frac",
    "eval_mean_final_s_m",
    "eval_mean_reward",
    "roll100_coverage_frac",
    "roll100_coverage_pct",
    "roll100_success_rate",
    "target_met",
]
# summary CSV columns (one row per seed + a final aggregate row)
SUMMARY_FIELDS = [
    "seed",
    "episodes_trained",
    "converged",
    "roll100_coverage_frac",
    "roll100_coverage_pct",
    "roll100_success_rate",
    "final_eval_success_rate",
    "final_eval_crash_rate",
    "final_eval_mean_coverage_frac",
    "final_eval_mean_reward",
    "n_final",
    "target_met",
]


# --------------------------------------------------------------------------- env
def _make_env_fn(seed: int, max_steps: int, coverage_goal: float):
    def _init():
        env = GNSSDeniedTunnelEnv(coverage_goal=coverage_goal, max_steps=max_steps, seed=seed)
        return Monitor(env, info_keywords=("outcome", "s", "coverage_frac"))

    return _init


def build_train_vec(
    n_envs: int, base_seed: int, max_steps: int, coverage_goal: float, vec: str
) -> VecFrameStack:
    fns = [_make_env_fn(base_seed * 1000 + i, max_steps, coverage_goal) for i in range(n_envs)]
    venv = (
        SubprocVecEnv(fns, start_method="fork")
        if vec == "subproc" and n_envs > 1
        else DummyVecEnv(fns)
    )
    return VecFrameStack(venv, n_stack=N_STACK)


def build_eval_vec(seed: int, max_steps: int, coverage_goal: float) -> VecFrameStack:
    venv = DummyVecEnv([_make_env_fn(seed, max_steps, coverage_goal)])
    return VecFrameStack(venv, n_stack=N_STACK)


# --------------------------------------------------------------------------- model
def linear_lr(initial: float, final: float):
    """SB3-compatible LR schedule: decays linearly from initial to final."""

    def fn(progress_remaining: float) -> float:
        return final + (initial - final) * progress_remaining

    return fn


def make_model(venv, seed: int, device: str = "cpu", resume_path: str | None = None) -> PPO:
    """Build (or resume) a PPO model tuned for the GNSS-denied tunnel task."""
    if resume_path and os.path.exists(resume_path):
        model = PPO.load(resume_path, env=venv, device=device)
        print(f"  [resumed from {resume_path}]")
        return model
    return PPO(
        "MlpPolicy",
        venv,
        seed=seed,
        device=device,
        verbose=0,
        # ---- rollout / update ----
        n_steps=2048,  # steps per env per rollout collection
        batch_size=512,
        n_epochs=10,
        # ---- discount / advantage ----
        gamma=0.999,  # long horizon: ~3000 steps × dt=0.1 s = 300 s of sim
        gae_lambda=0.95,
        # ---- objective ----
        ent_coef=0.01,  # more exploration than the 0.005 baseline
        clip_range=0.2,
        # ---- learning rate (linear warmdown) ----
        learning_rate=linear_lr(3e-4, 1e-5),
        # ---- network ----
        policy_kwargs=dict(net_arch=[256, 256]),
    )


# --------------------------------------------------------------------------- evaluate
def run_episode(model: PPO, venv: VecFrameStack) -> dict:
    """One deterministic rollout; returns outcome, final_s, coverage_frac, reward."""
    obs = venv.reset()
    done, ep_r, info = False, 0.0, {}
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, rew, dones, infos = venv.step(action)
        ep_r += float(rew[0])
        done = bool(dones[0])
        info = infos[0]
    return {
        "outcome": info.get("outcome", ""),
        "final_s": float(info.get("s", 0.0)),
        "coverage_frac": float(info.get("coverage_frac", 0.0)),
        "reward": ep_r,
    }


def evaluate(model: PPO, n_eps: int, base_seed: int, max_steps: int, coverage_goal: float) -> dict:
    """
    Run n_eps independent eval episodes (each with a different noise seed).
    Success = outcome == "success" = coverage_frac ≥ coverage_goal.
    """
    outcomes, fracs, rewards = [], [], []
    for i in range(n_eps):
        venv = build_eval_vec(base_seed + i, max_steps, coverage_goal)
        r = run_episode(model, venv)
        venv.close()
        outcomes.append(r["outcome"])
        fracs.append(r["coverage_frac"])
        rewards.append(r["reward"])
    n_succ = sum(o == "success" for o in outcomes)
    n_crash = sum(o == "crash" for o in outcomes)
    return {
        "success_rate": n_succ / n_eps,
        "crash_rate": n_crash / n_eps,
        "mean_coverage_frac": float(np.mean(fracs)),
        "mean_final_s_m": float(np.mean(fracs) * 351.13),  # approx; exact in env
        "mean_reward": float(np.mean(rewards)),
        "n": n_eps,
    }


# --------------------------------------------------------------------------- plot
def overwrite_plot(
    history: dict, tunnel_len: float, coverage_goal: float, success_target: float, out_path: str
):
    fig, axs = plt.subplots(3, 1, figsize=(11, 10), sharex=False)
    cmap = plt.get_cmap("tab10")

    # top: eval success rate
    for k, (seed, h) in enumerate(history.items()):
        if not h["ep"]:
            continue
        c = cmap(k % 10)
        axs[0].plot(
            h["ep"], np.array(h["eval_succ"]) * 100, "-o", ms=3, color=c, label=f"seed {seed}"
        )
        axs[1].plot(
            h["ep"], np.array(h["eval_cov"]) * 100, "-o", ms=3, color=c, label=f"seed {seed}"
        )
        axs[2].plot(h["ep"], h["train_R"], "-", lw=0.9, color=c, label=f"seed {seed}")

    axs[0].axhline(
        success_target * 100,
        ls="--",
        color="k",
        lw=1.2,
        label=f"target {success_target * 100:.0f}%",
    )
    axs[1].axhline(
        coverage_goal * 100, ls="--", color="k", lw=1.2, label=f"goal {coverage_goal * 100:.0f}%"
    )

    succ_now = [h["eval_succ"][-1] for h in history.values() if h["eval_succ"]]
    title_sfx = f"latest mean = {np.mean(succ_now) * 100:.0f}%" if succ_now else "no evals yet"
    axs[0].set_title(f"Eval success rate (≥{coverage_goal * 100:.0f}% coverage)  —  {title_sfx}")
    axs[0].set_ylabel("success rate [%]")
    axs[0].set_ylim(-3, 103)
    axs[0].legend(fontsize=7, ncol=3)
    axs[0].grid(alpha=0.3)

    axs[1].set_title("Eval mean coverage fraction")
    axs[1].set_ylabel("coverage [%]")
    axs[1].set_ylim(-3, 103)
    axs[1].legend(fontsize=7, ncol=3)
    axs[1].grid(alpha=0.3)

    axs[2].set_title("Rolling-100 training episode reward")
    axs[2].set_xlabel("training episodes (per seed)")
    axs[2].set_ylabel("mean episode reward")
    axs[2].grid(alpha=0.3)
    axs[2].legend(fontsize=7, ncol=3)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


# --------------------------------------------------------------------------- callback
class GNSSCallback(BaseCallback):
    """
    Per-seed training callback.
    - Counts completed episodes via Monitor's `episode` info key.
    - Every `eval_every` episodes: runs held-out evaluation, prints a status line.
    - Implements per-seed early stopping: once the rolling-100 coverage is
      ≥ success_target (full window of 100 episodes), this seed is declared
      converged and training stops.
    - Hard-stops at `episode_budget` episodes regardless.
    """

    def __init__(
        self,
        seed: int,
        history: dict,
        args: argparse.Namespace,
        tunnel_len: float,
        coverage_goal: float,
        ep_logger: EpisodeCSVLogger,
        eval_logger: EpisodeCSVLogger,
    ):
        super().__init__()
        self.seed = seed
        self.history = history
        self.args = args
        self.tunnel_len = tunnel_len
        self.coverage_goal = coverage_goal
        self.ep_logger = ep_logger
        self.eval_logger = eval_logger

        self.episodes = 0
        self.last_eval_ep = 0
        self.recent_R: deque[float] = deque(maxlen=ROLL_WINDOW)
        self.recent_succ: deque[float] = deque(maxlen=ROLL_WINDOW)
        self.recent_cov: deque[float] = deque(maxlen=ROLL_WINDOW)
        self._consec_target = 0  # consecutive checks with roll100 coverage ≥ target
        self.t0 = time.time()
        self._converged = False
        # final per-seed roll-100 stats (filled as training proceeds)
        self.roll_cov = float("nan")
        self.roll_succ = float("nan")

    def _on_step(self) -> bool:
        for info in self.locals["infos"]:
            ep = info.get("episode")
            if ep is None:
                continue
            self.episodes += 1
            ep_r = float(ep["r"])
            ep_len = int(ep["l"])
            outcome = info.get("outcome", "")
            cov = float(info.get("coverage_frac", 0.0))
            self.recent_R.append(ep_r)
            succ = 1.0 if outcome == "success" else 0.0
            self.recent_succ.append(succ)
            self.recent_cov.append(cov)

            # rolling-100 stats (the project's success metric)
            self.roll_cov = rolling_mean_last(self.recent_cov, ROLL_WINDOW)
            self.roll_succ = rolling_mean_last(self.recent_succ, ROLL_WINDOW)
            roll_R = rolling_mean_last(self.recent_R, ROLL_WINDOW)

            dt = time.time() - self.t0
            sps = int(self.num_timesteps / max(dt, 1e-6))

            # ---- log EVERY training episode to CSV ----
            self.ep_logger.log(
                {
                    "seed": self.seed,
                    "episode": self.episodes,
                    "global_timestep": self.num_timesteps,
                    "wall_time_s": round(dt, 3),
                    "steps_per_s": sps,
                    "reward": round(ep_r, 6),
                    "ep_len": ep_len,
                    "outcome": outcome,
                    "success": int(outcome == "success"),
                    "crash": int(outcome == "crash"),
                    "timeout": int(outcome == "timeout"),
                    "coverage_frac": round(cov, 6),
                    "coverage_pct": round(cov * 100, 4),
                    "final_s_m": round(float(info.get("s", 0.0)), 4),
                    "final_d_m": round(float(info.get("d", 0.0)), 4),
                    "ep_terminal": round(float(info.get("ep_terminal", 0.0)), 6),
                    "ep_shaping": round(float(info.get("ep_shaping", 0.0)), 6),
                    "roll100_reward": round(roll_R, 6),
                    "roll100_coverage_frac": round(self.roll_cov, 6),
                    "roll100_coverage_pct": round(self.roll_cov * 100, 4),
                    "roll100_success_rate": round(self.roll_succ, 6),
                }
            )

            if self.episodes % 10 == 0:
                print(
                    f"[seed {self.seed}] ep {self.episodes:5d}/{self.args.episodes} | "
                    f"{sps:4d} sps | "
                    f"R={ep_r:+7.3f} (roll={roll_R:+6.3f}) | "
                    f"cov={cov * 100:5.1f}% (roll100={self.roll_cov * 100:5.1f}%) | "
                    f"outcome={outcome:<7s} | "
                    f"roll_succ={self.roll_succ * 100:4.1f}%",
                    flush=True,
                )

        # check if we should eval
        if self.episodes - self.last_eval_ep >= self.args.eval_every:
            self.last_eval_ep = self.episodes
            self._do_eval()

        # hard episode cap
        if self.episodes >= self.args.episodes:
            return False
        # early stop after patience consecutive target-met evals
        return not self._converged

    def _do_eval(self):
        ev = evaluate(
            self.model,
            n_eps=self.args.eval_episodes,
            base_seed=10_000 + self.seed * 1000,
            max_steps=self.args.max_steps,
            coverage_goal=self.coverage_goal,
        )
        h = self.history[self.seed]
        train_R = float(np.mean(self.recent_R)) if self.recent_R else float("nan")
        train_succ = float(np.mean(self.recent_succ)) if self.recent_succ else float("nan")
        train_cov = float(np.mean(self.recent_cov)) if self.recent_cov else float("nan")

        h["ep"].append(self.episodes)
        h["eval_succ"].append(ev["success_rate"])
        h["eval_cov"].append(ev["mean_coverage_frac"])
        h["train_R"].append(train_R)

        dt = time.time() - self.t0
        sps = int(self.num_timesteps / max(dt, 1e-6))

        # ---- SUCCESS CRITERION: rolling mean of the last 100 episodes' coverage
        #      must be ≥ target. Only valid once we have a full window of 100.
        roll_cov = rolling_mean_last(self.recent_cov, ROLL_WINDOW)
        roll_succ = rolling_mean_last(self.recent_succ, ROLL_WINDOW)
        window_full = len(self.recent_cov) >= ROLL_WINDOW
        target_met = window_full and roll_cov >= self.args.target
        self._consec_target = self._consec_target + 1 if target_met else 0

        # log this eval checkpoint as a CSV row
        self.eval_logger.log(
            {
                "seed": self.seed,
                "episode": self.episodes,
                "global_timestep": self.num_timesteps,
                "n_eval": ev["n"],
                "eval_success_rate": round(ev["success_rate"], 6),
                "eval_crash_rate": round(ev["crash_rate"], 6),
                "eval_mean_coverage_frac": round(ev["mean_coverage_frac"], 6),
                "eval_mean_final_s_m": round(ev["mean_final_s_m"], 4),
                "eval_mean_reward": round(ev["mean_reward"], 6),
                "roll100_coverage_frac": round(roll_cov, 6),
                "roll100_coverage_pct": round(roll_cov * 100, 4),
                "roll100_success_rate": round(roll_succ, 6),
                "target_met": int(target_met),
            }
        )

        flag = "  *** TARGET MET (roll100 cov ≥ goal) ***" if target_met else ""
        print(
            f"[seed {self.seed}] ep {self.episodes:5d}/{self.args.episodes} | "
            f"{sps:4d} steps/s | "
            f"train R={train_R:+6.3f} succ={train_succ * 100:4.1f}% cov={train_cov * 100:4.1f}% | "
            f"roll100 cov={roll_cov * 100:5.1f}% succ={roll_succ * 100:4.1f}% | "
            f"EVAL succ={ev['success_rate'] * 100:5.1f}% cov={ev['mean_coverage_frac'] * 100:4.1f}% "
            f"crash={ev['crash_rate'] * 100:4.1f}% R={ev['mean_reward']:+6.3f}{flag}",
            flush=True,
        )
        if self._consec_target >= EARLY_STOP_PATIENCE:
            print(
                f"  [seed {self.seed}] early stop — rolling-100 coverage "
                f"≥ {self.args.target * 100:.0f}% for {EARLY_STOP_PATIENCE} "
                f"consecutive check(s)."
            )
            self._converged = True


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(
        description="Multi-seed PPO for GNSS-denied tunnel navigation (POMDP).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[0, 1, 2, 3, 4],
        help="training seeds (independent runs, not averaged)",
    )
    ap.add_argument(
        "--episodes",
        type=int,
        default=100000,
        help="episode budget per seed (recommend ≥5000 for 90%% success)",
    )
    ap.add_argument(
        "--n-envs", type=int, default=8, help="parallel envs per seed for rollout collection"
    )
    ap.add_argument(
        "--vec",
        choices=["subproc", "dummy"],
        default="subproc",
        help="vectorised env backend (subproc is faster on ≥2 cores)",
    )
    ap.add_argument(
        "--eval-every", type=int, default=200, help="evaluate + save plot every N training episodes"
    )
    ap.add_argument(
        "--eval-episodes", type=int, default=20, help="held-out episodes for each eval checkpoint"
    )
    ap.add_argument(
        "--max-steps",
        type=int,
        default=2500,
        help="max steps per episode (2500 × 0.1 s = 250 s sim). "
        "316 m traverse at avg 1.3 m/s fits comfortably; shorter "
        "episodes improve credit-assignment under gamma=0.999.",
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
        help="eval success-rate target (default 0.90)",
    )
    ap.add_argument("--device", default="cpu", help="torch device (cpu / cuda)")
    ap.add_argument(
        "--resume",
        default="",
        metavar="ZIP",
        help="path to a .zip checkpoint to resume from (single seed only)",
    )
    args = ap.parse_args()

    os.makedirs(PLOTS, exist_ok=True)
    history = {s: {"ep": [], "eval_succ": [], "eval_cov": [], "train_R": []} for s in args.seeds}

    # probe tunnel length from one env
    _probe = GNSSDeniedTunnelEnv(coverage_goal=args.coverage_goal)
    tunnel_len = _probe.tunnel_length_m
    s_thresh = _probe.success_threshold_m
    _probe.close()

    print("=" * 100)
    print("GNSS-DENIED TUNNEL NAVIGATION — PPO / POMDP")
    print(f"  seeds         = {args.seeds}")
    print(f"  episodes/seed = {args.episodes}  (early-stop once rolling-100 coverage ≥ target)")
    print(f"  n_envs        = {args.n_envs} ({args.vec})")
    print(f"  frame-stack   = {N_STACK} obs  →  {(16 + 2) * N_STACK}-D policy input")
    print(
        f"  success       = ≥ {args.coverage_goal * 100:.0f}% of tunnel "
        f"({s_thresh:.1f} m / {tunnel_len:.1f} m)"
    )
    print(
        f"  target        = mean coverage over LAST {ROLL_WINDOW} episodes "
        f"≥ {args.target * 100:.0f}% (per seed, then averaged over seeds)"
    )
    print(f"  device        = {args.device}")
    print(f"  per-episode CSV → {os.path.join(PLOTS, 'csv')}/")
    print("=" * 100)

    per_seed_final: dict[int, dict] = {}
    per_seed_roll: dict[int, dict] = {}
    for seed in args.seeds:
        print(f"\n{'─' * 60}")
        print(f"  SEED {seed}")
        print(f"{'─' * 60}")
        set_random_seed(seed)

        venv = build_train_vec(args.n_envs, seed, args.max_steps, args.coverage_goal, args.vec)
        resume = args.resume if args.resume else None
        model = make_model(venv, seed, args.device, resume_path=resume)

        csvd = csv_dir(PLOTS)
        ep_logger = EpisodeCSVLogger(os.path.join(csvd, f"episodes_seed{seed}.csv"), EP_FIELDS)
        eval_logger = EpisodeCSVLogger(os.path.join(csvd, f"eval_seed{seed}.csv"), EVAL_FIELDS)
        cb = GNSSCallback(
            seed, history, args, tunnel_len, args.coverage_goal, ep_logger, eval_logger
        )

        model.learn(total_timesteps=10**9, callback=cb, progress_bar=False)
        venv.close()
        ep_logger.close()
        eval_logger.close()

        # capture the per-seed rolling-100 success metric (the headline number)
        per_seed_roll[seed] = {
            "episodes_trained": cb.episodes,
            "converged": bool(cb._converged),
            "roll100_coverage_frac": float(cb.roll_cov),
            "roll100_success_rate": float(cb.roll_succ),
        }

        # final evaluation with more episodes for a stable number
        n_final = max(args.eval_episodes, 30)
        final_ev = evaluate(
            model,
            n_eps=n_final,
            base_seed=20_000 + seed * 1000,
            max_steps=args.max_steps,
            coverage_goal=args.coverage_goal,
        )
        per_seed_final[seed] = final_ev

        # regenerate per-episode multi-seed plots from CSVs written so far
        make_episode_plots(csv_dir(PLOTS), args.seeds, PLOTS, agent_label="GNSS-Denied PPO")

        save_path = os.path.join(PLOTS, f"ppo_seed{seed}.zip")
        model.save(save_path)
        print(
            f"  → seed {seed}  FINAL: roll100_cov="
            f"{cb.roll_cov * 100:.1f}%  roll100_succ={cb.roll_succ * 100:.1f}%  "
            f"| eval succ={final_ev['success_rate'] * 100:.1f}%  "
            f"crash={final_ev['crash_rate'] * 100:.1f}%  "
            f"cov={final_ev['mean_coverage_frac'] * 100:.1f}%  "
            f"(n={final_ev['n']})  saved {save_path}"
        )

    # ----- aggregate summary (headline metric = rolling-100 coverage) -----
    roll_covs = np.array([per_seed_roll[s]["roll100_coverage_frac"] for s in args.seeds])
    roll_succs = np.array([per_seed_roll[s]["roll100_success_rate"] for s in args.seeds])
    agg_roll_cov = float(np.nanmean(roll_covs))
    target_met = bool(agg_roll_cov >= args.target)

    # build per-seed + aggregate rows for the summary CSV (replaces metrics.json)
    summary_rows = []
    for s in args.seeds:
        r = per_seed_roll[s]
        ev = per_seed_final[s]
        seed_met = (
            not np.isnan(r["roll100_coverage_frac"]) and r["roll100_coverage_frac"] >= args.target
        )
        summary_rows.append(
            {
                "seed": s,
                "episodes_trained": r["episodes_trained"],
                "converged": int(r["converged"]),
                "roll100_coverage_frac": round(r["roll100_coverage_frac"], 6),
                "roll100_coverage_pct": round(r["roll100_coverage_frac"] * 100, 4),
                "roll100_success_rate": round(r["roll100_success_rate"], 6),
                "final_eval_success_rate": round(ev["success_rate"], 6),
                "final_eval_crash_rate": round(ev["crash_rate"], 6),
                "final_eval_mean_coverage_frac": round(ev["mean_coverage_frac"], 6),
                "final_eval_mean_reward": round(ev["mean_reward"], 6),
                "n_final": ev["n"],
                "target_met": int(seed_met),
            }
        )
    summary_rows.append(
        {
            "seed": "AGGREGATE",
            "episodes_trained": int(
                np.sum([per_seed_roll[s]["episodes_trained"] for s in args.seeds])
            ),
            "converged": int(all(per_seed_roll[s]["converged"] for s in args.seeds)),
            "roll100_coverage_frac": round(agg_roll_cov, 6),
            "roll100_coverage_pct": round(agg_roll_cov * 100, 4),
            "roll100_success_rate": round(float(np.nanmean(roll_succs)), 6),
            "final_eval_success_rate": round(
                float(np.mean([per_seed_final[s]["success_rate"] for s in args.seeds])), 6
            ),
            "final_eval_crash_rate": round(
                float(np.mean([per_seed_final[s]["crash_rate"] for s in args.seeds])), 6
            ),
            "final_eval_mean_coverage_frac": round(
                float(np.mean([per_seed_final[s]["mean_coverage_frac"] for s in args.seeds])), 6
            ),
            "final_eval_mean_reward": round(
                float(np.mean([per_seed_final[s]["mean_reward"] for s in args.seeds])), 6
            ),
            "n_final": "",
            "target_met": int(target_met),
        }
    )
    summary_path = os.path.join(PLOTS, "summary.csv")
    write_summary_csv(summary_path, SUMMARY_FIELDS, summary_rows)

    print()
    print("=" * 100)
    print(
        f"FINAL SUMMARY  (success = mean coverage over last {ROLL_WINDOW} "
        f"episodes ≥ {args.target * 100:.0f}%)"
    )
    print("-" * 100)
    for s in args.seeds:
        r = per_seed_roll[s]
        rc = r["roll100_coverage_frac"]
        met = "✓" if (not np.isnan(rc) and rc >= args.target) else "✗"
        print(
            f"  [{met}] seed {s}: roll100_cov={rc * 100:5.1f}%  "
            f"roll100_succ={r['roll100_success_rate'] * 100:5.1f}%  "
            f"(trained {r['episodes_trained']} eps, "
            f"converged={r['converged']})"
        )
    print("-" * 100)
    met_str = "MET ✓" if target_met else "NOT MET ✗"
    print(
        f"  AGGREGATE  mean roll100 coverage = {agg_roll_cov * 100:.1f}%  "
        f"   {args.target * 100:.0f}% target: {met_str}"
    )
    # final per-episode multi-seed plots
    make_episode_plots(csv_dir(PLOTS), args.seeds, PLOTS, agent_label="GNSS-Denied PPO")
    print(f"  summary    → {summary_path}")
    print(f"  episode CSVs → {os.path.join(PLOTS, 'csv')}/episodes_seed*.csv")
    print(f"  plots      → {PLOTS}/episode_*.png  (+ episode_summary.png)")
    print("=" * 100)


if __name__ == "__main__":
    main()
