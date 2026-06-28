"""In-frame synthetic LiDAR cloud for point-cloud-to-geometry validation.

WHY THIS EXISTS
---------------
The provided `extracted/pointcloud_sensor.npz` is a near-field-slab accumulation
in a drifted odometry frame: its bounding extent (~110 x 132 x 65 m) is grossly
inconsistent with the tunnel mesh (~26 x 351 x 13 m), so it cannot be rigidly
registered to the mesh (no rigid transform maps a 65 m vertical spread onto a
13 m one). It is therefore validated for *intrinsic* quality only.

To still validate point-cloud-to-geometry agreement (coverage, surface error,
occupancy, per-point validity) we generate a controlled synthetic LiDAR cloud by
ray-casting (`mujoco.mj_ray`) from sensor poses along the centerline. This cloud
lives in the world/mesh frame by construction, so agreement metrics are exact
and meaningful. A configurable sensor noise model (range jitter + outliers) makes
the validation non-trivial.

Cached to `pointcloud/synthetic_cloud.npz`.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .io_loaders import load_centerline_csv, load_config
from .sensing import cast_rays, fibonacci_sphere, load_model

# sensor model defaults (declared here for reproducibility)
N_POSES = 220
RAYS_PER_POSE = 4500
MAX_RANGE_M = 28.0
MIN_RANGE_M = 0.3
RANGE_NOISE_SIGMA_M = 0.01
RANGE_NOISE_REL = 0.002
OUTLIER_PROB = 0.004
OUTLIER_JITTER_M = 0.4
DROPOUT_PROB = 0.02


def generate_synthetic_cloud(
    cfg: dict | None = None, cache: bool = True, recompute: bool = False
) -> dict:
    if cfg is None:
        cfg = load_config()
    P = cfg["paths_resolved"]
    cache_path = Path(P["val_root"]) / "pointcloud" / "synthetic_cloud.npz"
    if cache and cache_path.exists() and not recompute:
        z = np.load(cache_path, allow_pickle=True)
        return {k: z[k] for k in z.files}

    m, d = load_model(P["xml"])
    cl = load_centerline_csv(P["centerline_csv"])
    idx = np.linspace(2, len(cl) - 3, N_POSES).astype(int)
    poses = cl[idx]
    dirs = fibonacci_sphere(RAYS_PER_POSE)
    rng = np.random.default_rng(cfg["rng_seed"])

    clean_pts, sensor_pts, pose_id, geomids = [], [], [], []
    for pi, o in enumerate(poses):
        dist, pts, gid = cast_rays(m, d, o, dirs)
        keep = (dist >= MIN_RANGE_M) & (dist <= MAX_RANGE_M)
        dv = dist[keep]
        pv = pts[keep]
        gv = gid[keep]
        clean_pts.append(pv)
        # sensor model
        unit = dirs[keep]
        sigma = RANGE_NOISE_SIGMA_M + RANGE_NOISE_REL * dv
        noisy = dv + rng.normal(size=dv.shape) * sigma
        spts = o[None, :] + noisy[:, None] * unit
        is_out = rng.random(len(spts)) < OUTLIER_PROB
        if is_out.any():
            jump = rng.normal(0.0, OUTLIER_JITTER_M, size=is_out.sum())
            spts[is_out] = spts[is_out] + jump[:, None] * unit[is_out]
        keep2 = rng.random(len(spts)) >= DROPOUT_PROB
        sensor_pts.append(spts[keep2])
        pose_id.append(np.full(keep2.sum(), pi))
        geomids.append(gv[keep2])

    res = dict(
        xyz=np.vstack(sensor_pts).astype(np.float64),
        clean=np.vstack(clean_pts).astype(np.float64),
        pose_id=np.concatenate(pose_id),
        geomid=np.concatenate(geomids),
        poses=poses,
    )
    if cache:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache_path, **res)
    return res
