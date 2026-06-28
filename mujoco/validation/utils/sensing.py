"""MuJoCo ray-casting helpers for visibility / observability / synthetic LiDAR.

Uses `mujoco.mj_ray` (fast C-level ray-geom intersection against the loaded
scene) so visibility validation reflects the actual geometry a robot sensor
would see in this environment.
"""

from __future__ import annotations

import numpy as np


def load_model(xml_path: str):
    import mujoco

    m = mujoco.MjModel.from_xml_path(str(xml_path))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    return m, d


def fibonacci_sphere(n: int) -> np.ndarray:
    """`n` ~uniformly distributed unit directions on the sphere."""
    i = np.arange(n) + 0.5
    phi = np.arccos(1.0 - 2.0 * i / n)
    gold = np.pi * (1.0 + 5.0**0.5)
    theta = gold * i
    return np.stack([np.sin(phi) * np.cos(theta), np.sin(phi) * np.sin(theta), np.cos(phi)], axis=1)


def cast_rays(
    model, data, origin: np.ndarray, dirs: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cast a batch of rays from one origin. dirs (R,3) need not be unit.
    Returns (dist (R,), hitpoints (R,3), geomid (R,)). dist<0 => miss (NaN pt)."""
    import mujoco

    dirs = np.ascontiguousarray(dirs, dtype=np.float64)
    nrm = np.linalg.norm(dirs, axis=1, keepdims=True)
    nrm[nrm == 0] = 1.0
    dirs = dirs / nrm
    R = len(dirs)
    dist = np.full(R, -1.0)
    gid = np.full(R, -1, dtype=np.int32)
    buf = np.zeros(1, dtype=np.int32)
    o = np.ascontiguousarray(origin, dtype=np.float64)
    for i in range(R):
        t = mujoco.mj_ray(model, data, o, np.ascontiguousarray(dirs[i]), None, 1, -1, buf)
        dist[i] = t
        gid[i] = buf[0]
    hit = dist >= 0
    pts = np.full((R, 3), np.nan)
    pts[hit] = o[None, :] + dist[hit, None] * dirs[hit]
    return dist, pts, gid


def geom_id_to_name(model, gid: int) -> str:
    import mujoco

    if gid < 0:
        return ""
    return mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, int(gid)) or ""
