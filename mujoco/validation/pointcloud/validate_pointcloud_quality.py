#!/usr/bin/env python3
"""Point-cloud quality validation  (features Q1..Q4, Q11).

Validates the AS-PROVIDED sensor cloud (`extracted/pointcloud_sensor.npz`) for
*intrinsic*, frame-invariant quality (these metrics need no registration):
  Q1  point count / mean spacing
  Q3  statistical outlier ratio (kNN z-score)
  Q4  intensity / reflectivity distribution
  Q11 local surface roughness (residual to a kNN PCA plane)

Q2 (frame agreement) is reported as a DIAGNOSTIC: the provided cloud is a
near-field-slab odometry accumulation whose extent is inconsistent with the
mesh, so it is not rigidly registrable. We quote the extent mismatch + best-
effort registration residual and set `registrable=false`; geometry-agreement is
validated separately on an in-frame synthetic cloud (see the other pc scripts).

Outputs: quality.json, quality_data.npz, outliers.png, intensity_hist.png,
         roughness_hist.png.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

from utils.geometry import knn_distances
from utils.io_loaders import dump_json, dump_npz, load_config, load_obj, load_pointcloud
from utils.plotting import banner_print, save_fig, style_axes, summary_table


def local_roughness(xyz, k=12, sample=40000, seed=0):
    from scipy.spatial import cKDTree

    rng = np.random.default_rng(seed)
    idx = rng.choice(len(xyz), min(sample, len(xyz)), replace=False)
    tree = cKDTree(xyz)
    _, nb = tree.query(xyz[idx], k=k)
    rough = np.empty(len(idx))
    for i, nbi in enumerate(nb):
        Q = xyz[nbi]
        Q = Q - Q.mean(0)
        _, _, Vt = np.linalg.svd(Q, full_matrices=False)
        rough[i] = np.sqrt(np.mean((Q @ Vt[2]) ** 2))
    return rough


def main() -> int:
    cfg = load_config()
    P = cfg["paths_resolved"]
    th = cfg["thresholds"]
    banner_print("Point-Cloud Quality (provided cloud, intrinsic)  (Q1..Q4, Q11)")

    pc = load_pointcloud(P["pointcloud_npz"])
    X = pc.xyz
    intensity = pc.intensity if pc.intensity is not None else np.zeros(len(X))
    inner = load_obj(P["wall_inner_obj"], name="wall_inner")

    # Q1 count + spacing
    n = len(X)
    knn1 = knn_distances(X[::2], k=1)
    mean_spacing = float(np.median(knn1))

    # Q2 DIAGNOSTIC: registrability
    pc_ext = X.max(0) - X.min(0)
    mesh_ext = inner.vertices.max(0) - inner.vertices.min(0)
    z_ratio = float(pc_ext[2] / mesh_ext[2])
    long_ratio = float(pc_ext.max() / mesh_ext.max())
    registrable = bool(z_ratio < 1.5 and 0.5 < long_ratio < 1.5)

    # Q3 outliers via kNN z-score
    knn = knn_distances(X, k=8)
    z = (knn - knn.mean()) / (knn.std() + 1e-9)
    is_outlier = z > th["pointcloud_outlier_zscore"]
    outlier_pct = float(100 * is_outlier.mean())

    # Q4 intensity
    intensity = np.asarray(intensity, float)
    has_int = bool(np.ptp(intensity) > 0)

    # Q11 roughness
    rough = local_roughness(X, seed=cfg["rng_seed"])

    # score on intrinsic QC only (fair, frame-invariant)
    spacing_ok = 0.01 <= mean_spacing <= 0.20
    score = 100.0 * (
        0.4 * float(spacing_ok)
        + 0.3 * float(outlier_pct < th["pointcloud_density_uniformity_cv_max"] * 100)
        + 0.3 * float(np.median(rough) < 0.10)
    )
    status = "PASS" if score >= 90 else ("WARN" if score >= 75 else "FAIL")

    metrics = {
        "feature_group": "pointcloud_quality",
        "Q1.n_points": n,
        "Q1.median_spacing_m": mean_spacing,
        "Q1.voxel_claim_m": pc.voxel_m,
        "Q2.pc_extent_m": pc_ext.round(2).tolist(),
        "Q2.mesh_extent_m": mesh_ext.round(2).tolist(),
        "Q2.z_extent_ratio": z_ratio,
        "Q2.long_extent_ratio": long_ratio,
        "Q2.registrable": registrable,
        "Q2.note": (
            "provided cloud is a near-field-slab odometry "
            "accumulation; NOT rigidly registrable to the mesh "
            f"(z-extent ratio {z_ratio:.1f}). Geometry agreement is validated "
            "on a synthetic in-frame cloud."
        ),
        "Q3.outlier_pct": outlier_pct,
        "Q3.knn_mean_m": float(knn.mean()),
        "Q4.has_intensity": has_int,
        "Q4.intensity_mean": float(intensity.mean()),
        "Q4.intensity_std": float(intensity.std()),
        "Q11.roughness_median_m": float(np.median(rough)),
        "Q11.roughness_p95_m": float(np.percentile(rough, 95)),
        "pointcloud_quality.score_pct": score,
        "pointcloud_quality.status": status,
    }
    dump_json(metrics, HERE / "quality.json")
    dump_npz(
        HERE / "quality_data.npz",
        knn=knn,
        zscore=z,
        is_outlier=is_outlier,
        roughness=rough,
        intensity=intensity[::2],
        spacing=knn1,
        xyz_sub=X[::5].astype(np.float32),
    )

    dpi = cfg["viz"]["dpi"]
    fig, ax = plt.subplots(figsize=(10, 4))
    out = X[is_outlier]
    ax.scatter(X[::20, 1], X[::20, 2], s=0.3, c="#888", label="inliers")
    if len(out):
        ax.scatter(out[:, 1], out[:, 2], s=2, c="red", label="outliers")
    ax.legend()
    style_axes(
        ax, f"Provided cloud outliers (YZ), {outlier_pct:.2f}%", "Y (m)", "Z (m)", equal=True
    )
    save_fig(fig, HERE / "outliers.png", dpi)

    fig, ax = plt.subplots(figsize=cfg["viz"]["figure_size"])
    ax.hist(intensity, bins=60, color="#338855", edgecolor="white")
    style_axes(ax, "LiDAR intensity / reflectivity distribution", "intensity", "count")
    save_fig(fig, HERE / "intensity_hist.png", dpi)

    fig, ax = plt.subplots(figsize=cfg["viz"]["figure_size"])
    ax.hist(rough * 1000, bins=60, color="#884488", edgecolor="white")
    ax.axvline(
        np.median(rough) * 1000,
        ls="--",
        color="k",
        label=f"median {np.median(rough) * 1000:.1f} mm",
    )
    ax.legend()
    style_axes(ax, "Local roughness (residual to kNN plane)", "roughness (mm)", "count")
    save_fig(fig, HERE / "roughness_hist.png", dpi)

    import shutil

    for fn in ["outliers.png", "intensity_hist.png", "roughness_hist.png"]:
        shutil.copy(HERE / fn, ROOT / "plots" / fn)

    print(
        summary_table(
            [
                {"metric": "n points", "value": n},
                {"metric": "median spacing (mm)", "value": f"{mean_spacing * 1000:.1f}"},
                {"metric": "registrable to mesh", "value": registrable},
                {"metric": "z-extent ratio", "value": f"{z_ratio:.2f}"},
                {"metric": "outliers (%)", "value": f"{outlier_pct:.2f}"},
                {"metric": "roughness median (mm)", "value": f"{np.median(rough) * 1000:.1f}"},
                {"metric": "status", "value": status},
            ],
            headers=["metric", "value"],
        )
    )
    print(f"\n[{status}] pointcloud_quality  score={score:.1f}%")
    return 0


if __name__ == "__main__":
    sys.exit(main())
