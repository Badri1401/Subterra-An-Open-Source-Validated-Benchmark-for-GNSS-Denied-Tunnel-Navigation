"""Validate the global geometry of the tunnel.

Features covered: G1..G8 (axis bounds, OBB, total length, tangent field,
curvature, torsion, step distribution, slope).

Inputs   : centerline CSV, inner-wall OBJ
Outputs  : geometry/{global_geometry.json, *.png}
Pass crit: declared in validation_config.json::thresholds
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

from utils.geometry import (
    arc_length,
    axis_aligned_bounds,
    coefficient_of_variation,
    curvature_from_polyline,
    oriented_bounding_box,
    percentile_band,
    resample_polyline,
    tangents_from_polyline,
    torsion_from_polyline,
)
from utils.io_loaders import dump_json, load_centerline_csv, load_config, load_obj
from utils.plotting import banner_print, save_fig, style_axes, summary_table


def main() -> int:
    cfg = load_config()
    paths = cfg["paths_resolved"]
    th = cfg["thresholds"]

    banner_print("Global Geometry Audit  (G1..G8)")

    centerline = load_centerline_csv(paths["centerline_csv"])
    wall = load_obj(paths["wall_inner_obj"], name="wall_inner")

    # ---- arc length and resample
    s_raw = arc_length(centerline)
    total_len = float(s_raw[-1])
    cl_re = resample_polyline(centerline, cfg["sampling"]["centerline_resample_step_m"])
    s_re = arc_length(cl_re)

    # ---- tangent / curvature / torsion
    T = tangents_from_polyline(cl_re)
    kappa = curvature_from_polyline(cl_re)
    tau = torsion_from_polyline(cl_re)
    step_lengths = np.diff(s_raw)

    # ---- slope
    dzds = np.gradient(cl_re[:, 2], s_re)

    # ---- bounds
    aabb_lo, aabb_hi = axis_aligned_bounds(wall.vertices)
    centroid, axes, half_extents = oriented_bounding_box(wall.vertices)
    cl_centroid = centerline.mean(axis=0)

    metrics = {
        "feature_group": "global_geometry",
        "n_centerline_points": int(centerline.shape[0]),
        "n_centerline_resampled": int(cl_re.shape[0]),
        "geom.total_length_m": total_len,
        "geom.bbox_min": aabb_lo.tolist(),
        "geom.bbox_max": aabb_hi.tolist(),
        "geom.bbox_extent_m": (aabb_hi - aabb_lo).tolist(),
        "geom.obb_axes": axes.tolist(),
        "geom.obb_half_extents_m": half_extents.tolist(),
        "geom.obb_center": centroid.tolist(),
        "geom.centerline_centroid": cl_centroid.tolist(),
        "geom.kappa_mean_1pm": float(np.mean(kappa)),
        "geom.kappa_median_1pm": float(np.median(kappa)),
        "geom.kappa_p95_1pm": float(np.percentile(kappa, 95)),
        "geom.kappa_max_1pm": float(np.max(kappa)),
        "geom.tau_p95_1pm": float(np.percentile(np.abs(tau), 95)),
        "geom.step_max_m": float(step_lengths.max()),
        "geom.step_mean_m": float(step_lengths.mean()),
        "geom.step_cv": coefficient_of_variation(step_lengths),
        "geom.slope_band_rad": list(percentile_band(dzds, 5, 95)),
        "geom.slope_max_abs_rad": float(np.max(np.abs(dzds))),
    }

    # ---- pass/fail
    pass_kappa = metrics["geom.kappa_median_1pm"] <= th["centerline_smoothness_max_curvature_1pm"]
    pass_step = metrics["geom.step_max_m"] <= th["centerline_consecutive_jump_max_m"]
    violations = int(not pass_kappa) + int(not pass_step)
    score_pct = 100.0 * (1.0 - violations / 2.0)
    status = "PASS" if score_pct >= 95 else ("WARN" if score_pct >= 80 else "FAIL")
    metrics["global_geometry.score_pct"] = score_pct
    metrics["global_geometry.status"] = status
    metrics["pass.median_kappa"] = bool(pass_kappa)
    metrics["pass.max_step"] = bool(pass_step)

    # ---- write metrics
    out_dir = HERE
    dump_json(metrics, out_dir / "global_geometry.json")

    # ---- figures
    plots_dir = ROOT / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    # axis range
    fig, ax = plt.subplots(figsize=cfg["viz"]["figure_size"])
    rng = aabb_hi - aabb_lo
    ax.bar(["X", "Y", "Z"], rng, color=["#d96363", "#63bb63", "#6377d9"])
    style_axes(ax, "Axis-aligned extents (inner wall mesh)", "axis", "extent (m)")
    save_fig(fig, out_dir / "axis_range.png", dpi=cfg["viz"]["dpi"])

    # length overlay
    fig = plt.figure(figsize=(11, 5))
    ax1 = fig.add_subplot(1, 2, 1)
    ax1.plot(centerline[:, 0], centerline[:, 1], "-o", ms=2, color="#3066be")
    style_axes(
        ax1, f"Centerline plan view (length {total_len:.1f} m)", "X (m)", "Y (m)", equal=True
    )
    ax2 = fig.add_subplot(1, 2, 2)
    ax2.plot(s_re, cl_re[:, 2], "-", color="#a06633")
    style_axes(ax2, "Elevation profile (Z vs arc length)", "s (m)", "Z (m)")
    save_fig(fig, out_dir / "length_overlay.png", dpi=cfg["viz"]["dpi"])

    # tangent field
    fig, ax = plt.subplots(figsize=cfg["viz"]["figure_size"])
    stride = max(cl_re.shape[0] // 80, 1)
    ax.quiver(
        cl_re[::stride, 0],
        cl_re[::stride, 1],
        T[::stride, 0],
        T[::stride, 1],
        angles="xy",
        scale_units="xy",
        scale=0.3,
        color="#205020",
    )
    ax.plot(cl_re[:, 0], cl_re[:, 1], "-", color="#cccccc", alpha=0.6)
    style_axes(ax, "Centerline tangent field (X-Y projection)", "X (m)", "Y (m)", equal=True)
    save_fig(fig, out_dir / "tangent_field.png", dpi=cfg["viz"]["dpi"])

    # curvature profile
    fig, ax = plt.subplots(figsize=cfg["viz"]["figure_size"])
    ax.plot(s_re, kappa, color="#902020", lw=1.2)
    ax.axhline(
        th["centerline_smoothness_max_curvature_1pm"],
        ls="--",
        color="black",
        label=f"threshold {th['centerline_smoothness_max_curvature_1pm']:.2f}",
    )
    ax.legend()
    style_axes(
        ax,
        f"Curvature κ(s)  median={metrics['geom.kappa_median_1pm']:.4f} / m",
        "arc length s (m)",
        "κ (1/m)",
    )
    save_fig(fig, out_dir / "curvature_profile.png", dpi=cfg["viz"]["dpi"])

    # torsion profile
    fig, ax = plt.subplots(figsize=cfg["viz"]["figure_size"])
    ax.plot(s_re, tau, color="#205090", lw=1.0)
    style_axes(ax, "Torsion τ(s)", "arc length s (m)", "τ (1/m)")
    save_fig(fig, out_dir / "torsion_profile.png", dpi=cfg["viz"]["dpi"])

    # step histogram
    fig, ax = plt.subplots(figsize=cfg["viz"]["figure_size"])
    ax.hist(step_lengths, bins=40, color="#5577aa", edgecolor="white")
    ax.axvline(
        th["centerline_consecutive_jump_max_m"],
        ls="--",
        color="black",
        label=f"threshold {th['centerline_consecutive_jump_max_m']:.1f} m",
    )
    ax.legend()
    style_axes(ax, "Centerline step length distribution", "step (m)", "count")
    save_fig(fig, out_dir / "step_histogram.png", dpi=cfg["viz"]["dpi"])

    # slope profile
    fig, ax = plt.subplots(figsize=cfg["viz"]["figure_size"])
    ax.plot(s_re, dzds, color="#306650", lw=1.0)
    style_axes(ax, "Centerline slope dz/ds", "arc length s (m)", "dz/ds")
    save_fig(fig, out_dir / "slope_profile.png", dpi=cfg["viz"]["dpi"])

    # OBB overlay (XY)
    fig, ax = plt.subplots(figsize=cfg["viz"]["figure_size"])
    ax.scatter(wall.vertices[::200, 0], wall.vertices[::200, 1], s=0.5, color="#888")
    ax.plot(centerline[:, 0], centerline[:, 1], "-", color="#cc4444")
    # AABB rectangle
    rect_x = [aabb_lo[0], aabb_hi[0], aabb_hi[0], aabb_lo[0], aabb_lo[0]]
    rect_y = [aabb_lo[1], aabb_lo[1], aabb_hi[1], aabb_hi[1], aabb_lo[1]]
    ax.plot(rect_x, rect_y, ls="--", color="#222", label="AABB")
    style_axes(ax, "AABB + centerline (X-Y)", "X (m)", "Y (m)", equal=True)
    ax.legend()
    save_fig(fig, out_dir / "obb_overlay.png", dpi=cfg["viz"]["dpi"])

    # ---- console summary
    rows = [
        {"metric": "total length (m)", "value": f"{metrics['geom.total_length_m']:.3f}"},
        {"metric": "median κ (1/m)", "value": f"{metrics['geom.kappa_median_1pm']:.4f}"},
        {"metric": "max κ (1/m)", "value": f"{metrics['geom.kappa_max_1pm']:.4f}"},
        {"metric": "max step (m)", "value": f"{metrics['geom.step_max_m']:.3f}"},
        {
            "metric": "slope band (rad)",
            "value": str([round(x, 4) for x in metrics["geom.slope_band_rad"]]),
        },
        {
            "metric": "bbox extent (m)",
            "value": str([round(x, 2) for x in metrics["geom.bbox_extent_m"]]),
        },
        {
            "metric": "OBB half-extents (m)",
            "value": str([round(x, 2) for x in metrics["geom.obb_half_extents_m"]]),
        },
        {"metric": "score (%)", "value": f"{score_pct:.1f}"},
        {"metric": "status", "value": status},
    ]
    print(summary_table(rows, headers=["metric", "value"]))
    print(f"\n[{status}] global_geometry  score={score_pct:.1f}%")
    return 0 if status != "FAIL" else 1


if __name__ == "__main__":
    sys.exit(main())
