"""
GNSSDeniedTunnelEnv — explicit GNSS-denied, POMDP wrapper around TunnelNavEnv.

What the agent CAN observe
--------------------------
  * 16-beam noisy 2-D LiDAR      — local range measurements (bearing-only, no id)
  * Noisy wheel/IMU odometry      — drifting relative velocity (v̂, ω̂)
These are the ONLY channels in the observation vector. No map, no GPS, no absolute
position, no heading from a GNSS compass, no time-of-flight range-to-portal.

What is BLOCKED (GNSS-denied assumptions)
------------------------------------------
  * Absolute X/Y position (would require GNSS, RTK-GPS, or pre-built map with ICP)
  * Arc-length s along the tunnel (same — requires extrinsic localisation)
  * Absolute heading θ            (requires magnetometer or GNSS heading baseline)
  * Signed lateral offset d       (requires any of the above)

Why this matters (POMDP structure)
------------------------------------
The true state is (x, y, θ, s, d). The agent receives a noisy *partial*
observation (LiDAR scan + odometry) and must infer action from that alone.
Because odometry drifts and LiDAR is noisy, the agent's internal belief over
the true state is a distribution — this is exactly the POMDP setting.

API
----
GNSSDeniedTunnelEnv(**kwargs) — all kwargs forwarded to TunnelNavEnv; `mode`
is locked to "partial" regardless of what is passed.

The info dict has two extra keys:
  gnss_denied  : True (marker for logging pipelines)
  coverage_frac: s / L  (computed *inside* the env, so the training script can
                          track raw coverage even though the policy never sees it)
"""

from __future__ import annotations

import os
import sys

# locate the task root so imports work regardless of cwd
_HERE = os.path.dirname(os.path.abspath(__file__))
_TASK = os.path.dirname(_HERE)
if _TASK not in sys.path:
    sys.path.insert(0, _TASK)

from tunnel_env import V_MAX, W_MAX, TunnelNavEnv  # re-export for convenience

__all__ = ["GNSSDeniedTunnelEnv", "V_MAX", "W_MAX"]


class GNSSDeniedTunnelEnv(TunnelNavEnv):
    """
    POMDP tunnel navigation in a GNSS-denied environment.

    Observation (18-D):
        [noisy_lidar_0 .. noisy_lidar_15,  meas_v/V_MAX,  meas_w/W_MAX]
    Action (2-D continuous):
        [v ∈ [0, V_MAX],  w ∈ [-W_MAX, W_MAX]]
    Success:
        Arc-length s ≥ coverage_goal × L  (default: 90% of 351 m ≈ 316 m)
    """

    def __init__(
        self, coverage_goal: float = 0.90, max_steps: int = 4000, seed: int | None = None, **kwargs
    ):
        # force partial mode — GNSS-denied means no absolute position
        kwargs.pop("mode", None)
        super().__init__(
            mode="partial", coverage_goal=coverage_goal, max_steps=max_steps, seed=seed, **kwargs
        )

    def reset(self, *, seed=None, options=None):
        obs, info = super().reset(seed=seed, options=options)
        info["gnss_denied"] = True
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(action)
        info["gnss_denied"] = True
        return obs, reward, terminated, truncated, info

    # convenience -----------------------------------------------------------------
    @property
    def success_threshold_m(self) -> float:
        return self.s_success

    @property
    def tunnel_length_m(self) -> float:
        return self.L
