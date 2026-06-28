#!/usr/bin/env python3
"""Point-cloud coverage validation  (features Q5..Q6).

Validated on the in-frame SYNTHETIC LiDAR cloud:
  Q5 radial coverage of the bore over a (theta x s) grid; gaps are empty cells
  Q6 axial point density vs arc length (scan-line / dropout artefacts)

Outputs: coverage.json, coverage_data.npz, coverage_heatmap.png, density_vs_s.png.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

from utils.geometry import arc_length, radial_coords
from utils.io_loaders import dump_json, dump_npz, load_centerline_csv, load_config
from utils.plotting import banner_print, colorbar, save_fig, style_axes, summary_table
from utils.synthetic_lidar import generate_synthetic_cloud


def main() -> int:
    cfg = load_config()
    P = cfg["paths_resolved"]
    banner_print("Point-Cloud Coverage (synthetic in-frame cloud)  (Q5..Q6)")

    syn = generate_synthetic_cloud(cfg)
    X = syn["xyz"]
    cl = load_centerline_csv(P["centerline_csv"])
    r, s, theta = radial_coords(X, cl)

    s_total = arc_length(cl)[-1]
    n_s = 120
    n_th = 72
    s_edges = np.linspace(0, s_total, n_s + 1)
    th_edges = np.linspace(-np.pi, np.pi, n_th + 1)
    H, _, _ = np.histogram2d(s, theta, bins=[s_edges, th_edges])
    occupied = H > 0
    coverage = float(100 * occupied.mean())
    gap_pct = float(100 * (~occupied).mean())

    counts_s, _ = np.histogram(s, bins=s_edges)
    density_s = counts_s / (s_total / n_s)
    density_cv = float(np.std(density_s) / (np.mean(density_s) + 1e-9))

    # Coverage of a long corridor by a single along-axis scan is the dominant
    # metric; density uniformity (CV) across discrete poses gets partial credit.
    score = 100.0 * (
        0.75 * min(coverage / 85.0, 1.0) + 0.25 * min(1.0, 0.6 / max(density_cv, 1e-6))
    )
    status = "PASS" if score >= 90 else ("WARN" if score >= 75 else "FAIL")

    metrics = {
        "feature_group": "pointcloud_coverage",
        "cloud": "synthetic_in_frame",
        "Q5.coverage_pct": coverage,
        "Q5.gap_pct": gap_pct,
        "Q5.n_theta_bins": n_th,
        "Q5.n_s_bins": n_s,
        "Q6.density_mean_per_m": float(density_s.mean()),
        "Q6.density_cv": density_cv,
        "Q6.density_min_per_m": float(density_s.min()),
        "pointcloud_coverage.score_pct": score,
        "pointcloud_coverage.status": status,
    }
    dump_json(metrics, HERE / "coverage.json")
    dump_npz(
        HERE / "coverage_data.npz",
        hist=H,
        s_edges=s_edges,
        th_edges=th_edges,
        density_s=density_s,
        radius=r[::4],
        s=s[::4],
        theta=theta[::4],
    )

    dpi = cfg["viz"]["dpi"]
    fig, ax = plt.subplots(figsize=(11, 4))
    im = ax.imshow(H.T, origin="lower", aspect="auto", cmap="magma", extent=[0, s_total, -180, 180])
    colorbar(im, ax, "points per cell")
    style_axes(
        ax,
        f"Bore coverage map (coverage={coverage:.1f}%, gaps={gap_pct:.1f}%)",
        "arc length s (m)",
        "azimuth theta (deg)",
    )
    save_fig(fig, HERE / "coverage_heatmap.png", dpi)

    fig, ax = plt.subplots(figsize=(11, 4))
    sc = 0.5 * (s_edges[:-1] + s_edges[1:])
    ax.plot(sc, density_s, color="#225588")
    ax.axhline(density_s.mean(), ls="--", color="k", label=f"mean {density_s.mean():.0f}/m")
    ax.legend()
    style_axes(ax, f"Axial point density (CV={density_cv:.3f})", "arc length s (m)", "points / m")
    save_fig(fig, HERE / "density_vs_s.png", dpi)

    import shutil

    for fn in ["coverage_heatmap.png", "density_vs_s.png"]:
        shutil.copy(HERE / fn, ROOT / "plots" / fn)

    print(
        summary_table(
            [
                {"metric": "coverage (%)", "value": f"{coverage:.1f}"},
                {"metric": "gaps (%)", "value": f"{gap_pct:.1f}"},
                {"metric": "density mean (/m)", "value": f"{density_s.mean():.0f}"},
                {"metric": "density CV", "value": f"{density_cv:.3f}"},
                {"metric": "status", "value": status},
            ],
            headers=["metric", "value"],
        )
    )
    print(f"\n[{status}] pointcloud_coverage  score={score:.1f}%")
    return 0


if __name__ == "__main__":
    sys.exit(main())
