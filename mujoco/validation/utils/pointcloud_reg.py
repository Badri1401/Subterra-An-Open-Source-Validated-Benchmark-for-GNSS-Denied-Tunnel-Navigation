"""Point-cloud <-> mesh registration utilities.

The extracted LiDAR cloud (`extracted/pointcloud_sensor.npz`) is stored in a
sensor/accumulation frame that differs from the world frame of the meshes.
Before any point-cloud-to-geometry agreement metric is meaningful the cloud must
be brought into the mesh frame. We do this in a robust, reproducible way:

  1. derive the cloud's own spine by PCA-major-axis binning;
  2. rigid-register that spine to the mesh centerline (Kabsch, both
     orientations tried) -- the curve is asymmetric so this is well posed;
  3. refine with a few ICP iterations against a dense mesh-surface sample;
  4. report the registration residual so downstream agreement metrics can be
     read with the registration quality in view.

The registered cloud + diagnostics are cached to
`pointcloud/registered_cloud.npz` so every point-cloud script and the occupancy
script reuse exactly the same registration (and so figures can be regenerated).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .geometry import icp_refine, nearest_distance, register_curves, sample_mesh_surface
from .io_loaders import load_centerline_csv, load_config, load_obj, load_pointcloud


def derive_cloud_centerline(
    xyz: np.ndarray, nbins: int = 140, min_pts: int = 25, seed: int = 0
) -> np.ndarray:
    """Bin points along their PCA-major axis and return per-bin centroids."""
    rng = np.random.default_rng(seed)
    sub = xyz[rng.choice(len(xyz), min(len(xyz), 40000), replace=False)]
    c = sub.mean(0)
    _, _, Vt = np.linalg.svd(sub - c, full_matrices=False)
    axis = Vt[0]
    proj = (xyz - c) @ axis
    edges = np.linspace(proj.min(), proj.max(), nbins + 1)
    centers = []
    for i in range(nbins):
        m = (proj >= edges[i]) & (proj < edges[i + 1])
        if m.sum() >= min_pts:
            centers.append(xyz[m].mean(0))
    return np.asarray(centers)


def register_cloud_to_mesh(
    xyz: np.ndarray,
    mesh,
    mesh_centerline: np.ndarray,
    seed: int = 0,
    icp_iters: int = 12,
    surf_n: int = 60000,
) -> dict:
    """Register cloud `xyz` to `mesh` frame. Returns dict with R,t,xyz_reg and
    residual diagnostics."""
    cloud_cl = derive_cloud_centerline(xyz, seed=seed)
    R0, t0, curve_rmse, reversed_flag = register_curves(cloud_cl, mesh_centerline)
    xyz0 = xyz @ R0.T + t0
    surf, _ = sample_mesh_surface(mesh, surf_n, seed=seed)
    R1, t1, icp_rmse = icp_refine(
        xyz0, surf, np.eye(3), np.zeros(3), iters=icp_iters, sample=25000, seed=seed
    )
    xyz_reg = xyz0 @ R1.T + t1
    # compose total transform (xyz_reg = xyz @ R.T + t)
    R = R1 @ R0
    t = R1 @ t0 + t1
    d = nearest_distance(xyz_reg[::3], surf)
    return dict(
        R=R,
        t=t,
        xyz_reg=xyz_reg,
        cloud_centerline=cloud_cl,
        curve_rmse=float(curve_rmse),
        icp_rmse=float(icp_rmse),
        reversed=bool(reversed_flag),
        nn_median=float(np.median(d)),
        nn_p95=float(np.percentile(d, 95)),
        nn_mean=float(np.mean(d)),
    )


def get_registered(cfg: dict | None = None, recompute: bool = False) -> dict:
    """Load (or compute & cache) the registered cloud and diagnostics."""
    if cfg is None:
        cfg = load_config()
    P = cfg["paths_resolved"]
    cache = (
        Path(P["val_root"]) / "pointcloud" / "registered_cloud.npz"
        if "val_root" in P
        else Path(__file__).resolve().parent.parent / "pointcloud" / "registered_cloud.npz"
    )
    if cache.exists() and not recompute:
        z = np.load(cache, allow_pickle=True)
        out = {k: z[k] for k in z.files}
        for k in ["curve_rmse", "icp_rmse", "nn_median", "nn_p95", "nn_mean"]:
            if k in out:
                out[k] = float(out[k])
        return out
    pc = load_pointcloud(P["pointcloud_npz"])
    mesh = load_obj(P["wall_inner_obj"], name="wall_inner")
    cl = load_centerline_csv(P["centerline_csv"])
    res = register_cloud_to_mesh(pc.xyz, mesh, cl, seed=cfg["rng_seed"])
    res["intensity"] = pc.intensity if pc.intensity is not None else np.zeros(len(pc.xyz))
    res["xyz_raw"] = pc.xyz
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache,
        R=res["R"],
        t=res["t"],
        xyz_reg=res["xyz_reg"],
        cloud_centerline=res["cloud_centerline"],
        intensity=res["intensity"],
        xyz_raw=res["xyz_raw"],
        curve_rmse=res["curve_rmse"],
        icp_rmse=res["icp_rmse"],
        nn_median=res["nn_median"],
        nn_p95=res["nn_p95"],
        nn_mean=res["nn_mean"],
        reversed=res["reversed"],
    )
    return res
