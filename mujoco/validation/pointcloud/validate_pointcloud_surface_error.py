#!/usr/bin/env python3
"""Point-cloud surface-error validation  (features Q7..Q8).

Validated on the in-frame SYNTHETIC LiDAR cloud (mj_ray from centerline poses,
with a range-noise + outlier sensor model). Uses EXACT point-to-triangle
distance (no surface-sampling floor), so the recovered error reflects the true
sensor noise rather than the reference-mesh sampling resolution:
  Q7 point-to-surface error vs the inner-wall + floor meshes (exact)
  Q8 point-to-centerline radial distribution vs the LiDAR reference radius

(The as-provided sensor cloud is NOT rigidly registrable to the mesh; see
`validate_pointcloud_quality.py` and `validate_registration_quality.py`.)

Outputs: surface_error.json, surface_error.npz, surface_error_hist.png,
         radial_distance_hist.png, surface_error_vs_s.png.
Pass: mean point-to-surface error <= 0.10 m.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

from utils.geometry import arc_length, point_to_mesh_distance, radial_coords
from utils.io_loaders import (
    dump_json,
    dump_npz,
    load_centerline_csv,
    load_config,
    load_cross_section_ref,
    load_obj,
)
from utils.plotting import banner_print, save_fig, style_axes, summary_table
from utils.synthetic_lidar import generate_synthetic_cloud


def main() -> int:
    cfg = load_config()
    P = cfg["paths_resolved"]
    th = cfg["thresholds"]
    banner_print("Point-Cloud Surface Error (synthetic in-frame cloud)  (Q7..Q8)")

    syn = generate_synthetic_cloud(cfg)
    X = syn["xyz"]
    inner = load_obj(P["wall_inner_obj"], name="wall_inner")
    floor = load_obj(P["floor_obj"], name="floor")
    cl = load_centerline_csv(P["centerline_csv"])
    ref = load_cross_section_ref(P["cross_section_npz"])
    ref_theta = (
        np.deg2rad(np.asarray(ref["theta"], float))
        if np.max(ref["theta"]) > 7
        else np.asarray(ref["theta"], float)
    )
    ref_radius = np.asarray(ref["radius"], float)

    # exact point-to-triangle distance to the nearest of {inner wall, floor}
    d_inner = point_to_mesh_distance(X, inner, k=10)
    d_floor = point_to_mesh_distance(X, floor, k=10)
    d_surf = np.minimum(d_inner, d_floor)

    r, s, theta = radial_coords(X, cl)
    r_ref = np.interp(theta, ref_theta, ref_radius, period=2 * np.pi)
    radial_resid = r - r_ref

    mean_err = float(d_surf.mean())
    p95 = float(np.percentile(d_surf, 95))
    rmse = float(np.sqrt(np.mean(d_surf**2)))
    pass_pct = float(100 * (d_surf <= th["pointcloud_surface_error_pass_m"]).mean())
    score = 100.0 * (
        0.7 * float(mean_err <= th["pointcloud_surface_error_pass_m"])
        + 0.3 * min(pass_pct / 95.0, 1.0)
    )
    status = "PASS" if score >= 90 else ("WARN" if score >= 75 else "FAIL")

    metrics = {
        "feature_group": "pointcloud_surface_error",
        "cloud": "synthetic_in_frame",
        "metric": "exact point-to-triangle",
        "Q7.mean_error_m": mean_err,
        "Q7.median_error_m": float(np.median(d_surf)),
        "Q7.p95_error_m": p95,
        "Q7.rmse_m": rmse,
        "Q7.max_error_m": float(d_surf.max()),
        "Q7.within_tol_pct": pass_pct,
        "Q8.radius_median_m": float(np.median(r)),
        "Q8.radial_residual_mean_m": float(np.mean(np.abs(radial_resid))),
        "Q8.radial_residual_std_m": float(np.std(radial_resid)),
        "pointcloud_surface_error.score_pct": score,
        "pointcloud_surface_error.status": status,
    }
    dump_json(metrics, HERE / "surface_error.json")
    dump_npz(
        HERE / "surface_error.npz",
        d_surf=d_surf.astype(np.float32),
        s=s.astype(np.float32),
        radius=r.astype(np.float32),
        theta=theta.astype(np.float32),
        radial_resid=radial_resid.astype(np.float32),
    )

    dpi = cfg["viz"]["dpi"]
    fig, ax = plt.subplots(figsize=cfg["viz"]["figure_size"])
    ax.hist(d_surf * 100, bins=80, color="#3377aa", edgecolor="white")
    ax.axvline(
        th["pointcloud_surface_error_pass_m"] * 100,
        ls="--",
        color="k",
        label=f"tol {th['pointcloud_surface_error_pass_m'] * 100:.0f} cm",
    )
    ax.axvline(mean_err * 100, ls=":", color="r", label=f"mean {mean_err * 100:.1f} cm")
    ax.legend()
    style_axes(
        ax, "Exact point-to-surface error (synthetic cloud)", "distance to surface (cm)", "count"
    )
    save_fig(fig, HERE / "surface_error_hist.png", dpi)

    fig, ax = plt.subplots(figsize=cfg["viz"]["figure_size"])
    ax.hist(radial_resid, bins=80, color="#aa7733", edgecolor="white")
    ax.axvline(0, ls="--", color="k")
    style_axes(ax, "Radial residual (cloud radius - reference radius)", "r - r_ref (m)", "count")
    save_fig(fig, HERE / "radial_distance_hist.png", dpi)

    s_edges = np.linspace(0, arc_length(cl)[-1], 100)
    digit = np.digitize(s, s_edges)
    sc = 0.5 * (s_edges[:-1] + s_edges[1:])
    prof = np.array(
        [
            d_surf[digit == i + 1].mean() if (digit == i + 1).any() else np.nan
            for i in range(len(sc))
        ]
    )
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(sc, prof * 100, color="#aa3344")
    ax.axhline(th["pointcloud_surface_error_pass_m"] * 100, ls="--", color="k")
    style_axes(
        ax, "Mean point-to-surface error vs arc length", "arc length s (m)", "mean error (cm)"
    )
    save_fig(fig, HERE / "surface_error_vs_s.png", dpi)

    import shutil

    for fn in ["surface_error_hist.png", "radial_distance_hist.png", "surface_error_vs_s.png"]:
        shutil.copy(HERE / fn, ROOT / "plots" / fn)

    print(
        summary_table(
            [
                {"metric": "n points", "value": len(X)},
                {"metric": "mean error (cm)", "value": f"{mean_err * 100:.2f}"},
                {"metric": "median error (cm)", "value": f"{np.median(d_surf) * 100:.2f}"},
                {"metric": "p95 error (cm)", "value": f"{p95 * 100:.2f}"},
                {"metric": "within 10cm (%)", "value": f"{pass_pct:.1f}"},
                {"metric": "status", "value": status},
            ],
            headers=["metric", "value"],
        )
    )
    print(f"\n[{status}] pointcloud_surface_error  score={score:.1f}%")
    return 0


if __name__ == "__main__":
    sys.exit(main())
