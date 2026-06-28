"""
Sensor models shared by all three agents.

Two sensors, matching the agreed "range beams + noisy odometry" design:

  1. LiDAR  - a 2-D ring of `N_BEAMS` range finders raycast against the real walls,
              corrupted by moderate Gaussian range noise (~5 cm). This is the ONLY
              exteroceptive signal; it pins down lateral offset + heading well but is
              ambiguous along the tunnel axis (featureless-corridor problem).

  2. Odometry - proprioceptive velocity estimate (forward speed + yaw rate). It carries
              per-step Gaussian noise AND a small per-episode systematic bias, so that
              dead-reckoning *drifts* over time. This is the only longitudinal signal the
              non-oracle agents get, which is why their belief drifts.

"Moderate" noise levels (the user-selected difficulty) are the module constants below.
Lower them toward zero and all three agents converge to the oracle; raise them and even
the belief filter gets lost. These values keep Oracle > Belief > RL meaningfully separated.
"""

from __future__ import annotations

import numpy as np

# --------------------------------------------------------------- LiDAR config
N_BEAMS = 16
LIDAR_MAX_RANGE = 30.0
BEAM_OFFSETS = np.linspace(-np.pi, np.pi, N_BEAMS, endpoint=False)  # body-frame angles
RANGE_NOISE_STD = 0.05  # metres (the "+/- 5 cm rangefinder" example)

# ------------------------------------------------------------ odometry config
ODOM_VREL_STD = 0.05  # 5% multiplicative speed noise per step
ODOM_VABS_STD = 0.02  # m/s additive speed noise per step
ODOM_WSTD = np.deg2rad(2.0)  # yaw-rate noise per step (rad/s)
ODOM_VBIAS_STD = 0.02  # per-episode constant speed bias (m/s) -> drift
ODOM_WBIAS_STD = np.deg2rad(1.0)  # per-episode constant yaw-rate bias (rad/s) -> drift


def lidar_scan(
    geom,
    x: float,
    y: float,
    theta: float,
    rng: np.random.Generator | None = None,
    noisy: bool = True,
    window_nodes: int = 45,
) -> np.ndarray:
    """Return an (N_BEAMS,) range vector from pose (x, y, theta)."""
    r = geom.raycast(
        (x, y), theta, BEAM_OFFSETS, max_range=LIDAR_MAX_RANGE, window_nodes=window_nodes
    )
    if noisy and rng is not None:
        r = r + rng.normal(0.0, RANGE_NOISE_STD, size=r.shape)
        np.clip(r, 0.0, LIDAR_MAX_RANGE, out=r)
    return r


class Odometry:
    """Drifting proprioceptive velocity sensor.

    Each episode draws a constant bias (vbias, wbias); each step the measured
    (v, w) = true (v, w) + bias + per-step Gaussian noise. Integrating these
    measurements (as the belief filter / a dead-reckoner does) therefore drifts.
    """

    def __init__(self, rng: np.random.Generator):
        self.rng = rng
        self.reset()

    def reset(self):
        self.vbias = self.rng.normal(0.0, ODOM_VBIAS_STD)
        self.wbias = self.rng.normal(0.0, ODOM_WBIAS_STD)

    def measure(self, v_true: float, w_true: float):
        v_meas = (
            v_true * (1.0 + self.rng.normal(0.0, ODOM_VREL_STD))
            + self.rng.normal(0.0, ODOM_VABS_STD)
            + self.vbias
        )
        w_meas = w_true + self.rng.normal(0.0, ODOM_WSTD) + self.wbias
        return float(v_meas), float(w_meas)
