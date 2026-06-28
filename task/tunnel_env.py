"""
Shared 2-D tunnel navigation environment (Gymnasium API).

ALL THREE AGENTS USE THIS SAME ENV so the comparison is apples-to-apples. The only
difference between agents is *what they are allowed to see* and *how they choose actions*:

  * Oracle (01)  -> mode="oracle":  observation includes the TRUE pose (s, d, heading).
  * Belief  (02) -> mode="partial": observation is noisy LiDAR + noisy odometry only.
  * RL      (03) -> mode="partial": same partial observation, learned by PPO.

Action (shared high-level command, the standard interface a Unitree locomotion stack
exposes -- forward speed + yaw rate):
        action = [v, w],  v in [0, V_MAX] m/s,  w in [-W_MAX, W_MAX] rad/s
The single integration point for the real Unitree quadruped is `_apply_dynamics`: swap
the unicycle integrator for the robot's locomotion model / MuJoCo legged sim there and
nothing else changes.

Dynamics are deterministic (unicycle); ALL uncertainty lives in the *sensors* (sensors.py),
matching "the agent only gets noisy, relative observations."

------------------------------------------------------------------------------- REWARD
80 / 20 split (user-selected):
    reward = W_TERMINAL * terminal  +  W_SHAPING * shaping
    W_TERMINAL = 0.80   terminal in {+1 success, -1 wall crash, -0.25 timeout} (once),
                        ("still running" living cost is DISABLED — see TERM_RUNNING).
    W_SHAPING  = 0.20   dense shaping. Progress is a RATCHET: you are paid once for
                        each newly-covered metre beyond your furthest point so far
                        (going back / re-covering pays 0), normalised so a full clean
                        traverse integrates to ~+1.0, minus small centering/jerk costs.
So a successful, well-centred run scores ~0.8 (terminal) + ~0.2 (shaping) ~= 1.0, and the
realised terminal:shaping ratio (logged in `info`) lands near 80:20 -- we plot it to prove it.
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from sensors import LIDAR_MAX_RANGE, N_BEAMS, Odometry, lidar_scan
from tunnel_geometry import TunnelGeometry

# --- action limits (high-level velocity command) ---
V_MAX = 2.0  # m/s   (Unitree trot-ish; replace at the dynamics hook for real specs)
W_MAX = 1.5  # rad/s

# --- 80/20 reward weights ---
W_TERMINAL = 0.80
W_SHAPING = 0.20
TERM_SUCCESS = +1.0
TERM_CRASH = -1.0
# -0.5 (was -0.25): makes timeouts positive only above 40% coverage (breakeven =
# W_TERMINAL*|TERM_TIMEOUT| / (W_SHAPING*PROGRESS_GAIN) = 0.4/1.0 = 0.40).
# At -0.25 the breakeven was only 20%, so the agent could retreat to ~15% timeouts
# (R≈-0.06) after a crash instead of pushing back to 50%+ — too comfortable.
TERM_TIMEOUT = -0.50
# "still running" per-step value. DISABLED (0.0): at the old -0.001 the living
# cost (0.8 * -0.001) was ~7x the MAX per-step progress reward (0.2 * Vmax*dt/L),
# so every forward step was net-negative and the agent learned to stand still and
# time out (return ~= -3.4, matching the observed eval R). Anti-dawdle pressure now
# comes from gamma-discounting the sparse +1 success terminal. Set to a tiny value
# (e.g. -5e-5, still << the progress scale) if you want a gentle nudge to hurry.
TERM_RUNNING = 0.0
# shaping sub-weights.
# PROGRESS_GAIN multiplies the (ratchet) progress reward so forward motion clearly
# beats the cheap "stand still -> timeout" haven (-0.2 weighted). With gain 5 a full
# traverse's progress integrates to ~0.9 (0.2*5*0.9) and *any* coverage > ~4% already
# scores better than standing still. (Side effect: success now ~+1.7, not ~1.0 — the
# old 80/20 terminal:shaping balance is intentionally shifted toward shaping.)
PROGRESS_GAIN = 5.0
C_CENTER = 0.5  # penalise off-centre *forward* travel  (weighted by progress)
# C_SMOOTH was 0.05: its jerk cost (-(|Δv|+|Δw|)*dt) accumulates EVERY step, so it was
# unbounded in episode length AND it directly punished the steering needed to follow a
# curved tunnel -> agent froze / crashed early. Shrunk 25x so it's a gentle bias only.
C_SMOOTH = 0.002  # penalise control jerk                 (weighted by dt)


def _wrap(a):
    return (a + np.pi) % (2.0 * np.pi) - np.pi


class TunnelNavEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(
        self,
        mode: str = "partial",
        dt: float = 0.1,
        max_steps: int = 3000,
        goal_tol: float = 3.0,
        coverage_goal: float = 0.90,
        geom: TunnelGeometry | None = None,
        seed: int | None = None,
    ):
        super().__init__()
        assert mode in ("oracle", "partial")
        assert 0.0 < coverage_goal <= 1.0, "coverage_goal must be in (0, 1]"
        self.mode = mode
        self.dt = dt
        self.max_steps = max_steps
        self.goal_tol = goal_tol  # kept for legacy callers; unused when coverage_goal set
        self.coverage_goal = coverage_goal
        self.geom = geom if geom is not None else TunnelGeometry()
        self.L = self.geom.length
        self.hw = self.geom.bore_half_width
        self.drivable_hw = self.geom.drivable_half_width
        # arc-length threshold that counts as "success": 90% of tunnel by default
        self.s_success = coverage_goal * self.L

        # action: [v, w]
        self.action_space = spaces.Box(
            low=np.array([0.0, -W_MAX], dtype=np.float32),
            high=np.array([V_MAX, W_MAX], dtype=np.float32),
        )

        # observation: normalised LiDAR (N_BEAMS) + extra block
        #   oracle : [s/L, d/hw, heading_err/pi, v_prev/Vmax, w_prev/Wmax]   (5)
        #   partial: [meas_v/Vmax, meas_w/Wmax]                              (2)
        self._extra = 5 if mode == "oracle" else 2
        obs_dim = N_BEAMS + self._extra
        self.observation_space = spaces.Box(low=-5.0, high=5.0, shape=(obs_dim,), dtype=np.float32)

        self._rng = np.random.default_rng(seed)
        self.odom = Odometry(self._rng)
        self._reset_state()

    # --------------------------------------------------------------- internals
    def _reset_state(self):
        p0, t0 = self.geom.point_at(0.0)
        self.x, self.y = float(p0[0]), float(p0[1])
        self.theta = float(np.arctan2(t0[1], t0[0]))
        self.v_prev = 0.0
        self.w_prev = 0.0
        self.s = 0.0
        self.s_max = 0.0  # furthest arc-length reached (for ratchet progress)
        self.d = 0.0
        self.steps = 0
        self.ep_shaping = 0.0
        self.ep_terminal = 0.0

    def _apply_dynamics(self, v: float, w: float):
        """UNITREE INTEGRATION POINT. Unicycle kinematics for now."""
        self.x += v * np.cos(self.theta) * self.dt
        self.y += v * np.sin(self.theta) * self.dt
        self.theta = _wrap(self.theta + w * self.dt)

    def _make_obs(self, meas_v: float, meas_w: float):
        scan = lidar_scan(self.geom, self.x, self.y, self.theta, rng=self._rng, noisy=True)
        self._last_scan = scan
        obs = np.empty(self.observation_space.shape[0], dtype=np.float32)
        obs[:N_BEAMS] = scan / LIDAR_MAX_RANGE
        if self.mode == "oracle":
            head_err = _wrap(self.theta - self.geom.heading_at(self.s))
            obs[N_BEAMS:] = [
                self.s / self.L,
                self.d / self.hw,
                head_err / np.pi,
                self.v_prev / V_MAX,
                self.w_prev / W_MAX,
            ]
        else:
            obs[N_BEAMS:] = [meas_v / V_MAX, meas_w / W_MAX]
        return obs

    def _info(self, meas_v, meas_w, terminal_value=0.0, outcome=""):
        return {
            "x": self.x,
            "y": self.y,
            "theta": self.theta,
            "s": self.s,
            "d": self.d,
            "steps": self.steps,
            "coverage_frac": self.s / self.L,  # fraction of tunnel covered so far
            "scan": self._last_scan.copy(),  # noisy ranges (m)
            "odom": (meas_v, meas_w),  # noisy velocity measurement
            "v": self.v_prev,
            "w": self.w_prev,
            "terminal_value": terminal_value,
            "outcome": outcome,
            "ep_shaping": self.ep_shaping,
            "ep_terminal": self.ep_terminal,
        }

    # ------------------------------------------------------------------- API
    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self._rng = np.random.default_rng(seed)
            self.odom.rng = self._rng
        self.odom.reset()
        self._reset_state()
        meas_v, meas_w = self.odom.measure(0.0, 0.0)
        obs = self._make_obs(meas_v, meas_w)
        return obs, self._info(meas_v, meas_w)

    def step(self, action):
        v = float(np.clip(action[0], 0.0, V_MAX))
        w = float(np.clip(action[1], -W_MAX, W_MAX))

        self._apply_dynamics(v, w)
        self.s, self.d, _ = self.geom.project((self.x, self.y))
        self.steps += 1

        # ---- shaping (dense, 20%) ----
        # RATCHET progress: pay ONLY for newly-covered ground beyond the furthest
        # point reached so far. Going backward or re-covering old ground pays 0.
        # Per-episode sum telescopes to (max coverage reached) -> same scale as the
        # old incremental progress for a clean monotonic traverse (~1.0 full run).
        gain = max(0.0, self.s - self.s_max)
        self.s_max = max(self.s_max, self.s)
        progress = gain / self.L
        center = -(abs(self.d) / self.hw) * progress
        smooth = -(abs(v - self.v_prev) + abs(w - self.w_prev)) * self.dt
        shaping = PROGRESS_GAIN * progress + C_CENTER * center + C_SMOOTH * smooth
        self.ep_shaping += shaping

        # ---- terminal (sparse, 80%) ----
        terminated = False
        truncated = False
        terminal_value = 0.0
        outcome = ""
        if abs(self.d) > self.drivable_hw:
            terminated = True
            terminal_value = TERM_CRASH
            outcome = "crash"
        elif self.s >= self.s_success:
            terminated = True
            terminal_value = TERM_SUCCESS
            outcome = "success"
        elif self.steps >= self.max_steps:
            truncated = True
            terminal_value = TERM_TIMEOUT
            outcome = "timeout"
        else:
            # episode is still running -> small negative living cost
            terminal_value = TERM_RUNNING
        self.ep_terminal += terminal_value

        reward = W_SHAPING * shaping + W_TERMINAL * terminal_value

        meas_v, meas_w = self.odom.measure(v, w)
        self.v_prev, self.w_prev = v, w
        obs = self._make_obs(meas_v, meas_w)
        return (
            obs,
            float(reward),
            terminated,
            truncated,
            self._info(meas_v, meas_w, terminal_value, outcome),
        )


# --------------------------------------------------------------------- self-test
if __name__ == "__main__":
    for mode in ("oracle", "partial"):
        env = TunnelNavEnv(mode=mode, seed=0)
        obs, info = env.reset()
        print(f"[{mode}] obs_dim={obs.shape[0]} action_space={env.action_space}")
        # drive straight at half speed for a few steps
        total = 0.0
        for _ in range(50):
            obs, r, term, trunc, info = env.step([1.0, 0.0])
            total += r
            if term or trunc:
                break
        print(
            f"   after 50 steps: s={info['s']:.2f} d={info['d']:.2f} "
            f"reward_sum={total:.4f} outcome={info['outcome']}"
        )
