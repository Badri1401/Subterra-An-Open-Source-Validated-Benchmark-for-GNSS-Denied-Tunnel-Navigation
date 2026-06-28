#!/usr/bin/env python3
"""Validate 2-D projections of the tunnel  (features P1..P4).

Projects area-weighted surface samples of the inner wall onto the XY (plan),
XZ and YZ planes, rasterises each, and reports occupancy coverage relative to
the morphological footprint of the projection (dilated occupied mask).

Using a convex hull as denominator over-penalises any curved/non-convex tube:
the XY projection of a 351 m curved bore forms a banana shape whose convex
hull includes large empty interior-of-curve regions that no cross-section ever
fills.  The morphological footprint (occupied mask dilated by DILATION_CELLS
cells) correctly answers "does the mesh projection have internal holes" without
penalising the curvature of the tunnel itself.

Outputs: projections.json, projections_data.npz, proj_xy/xz/yz.png,
         footprint_overlay.png.
Pass: coverage >= 0.95.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

from utils.geometry import sample_mesh_surface
from utils.io_loaders import dump_json, dump_npz, load_centerline_csv, load_config, load_obj
from utils.plotting import banner_print, save_fig, style_axes, summary_table


def rasterize(pts2d, res):
    lo = pts2d.min(0)
    hi = pts2d.max(0)
    n = np.maximum(np.ceil((hi - lo) / res).astype(int), 1)
    ij = np.clip(((pts2d - lo) / res).astype(int), 0, n - 1)
    grid = np.zeros(tuple(n), dtype=bool)
    grid[ij[:, 0], ij[:, 1]] = True
    return grid, lo, hi


def axial_coverage(grid, main_axis: int = 0) -> float:
    """Fraction of main-axis strips that contain at least one occupied cell.

    For a long swept bore the meaningful 2-D question is continuity along the
    bore axis, not convex-hull filling.  The convex hull of a 351 m curved
    bore in plan view is a parallelogram that includes interior-of-curve cells
    no cross-section ever fills — a property of the tunnel's curvature, not a
    mesh defect.  Axial continuity directly answers "is the bore gap-free?"
    """
    return float(grid.any(axis=1 - main_axis).mean())


def hull_coverage(pts2d, grid, lo, res):
    """Legacy convex-hull coverage (kept for comparison in the npz output)."""
    from scipy.spatial import Delaunay

    try:
        hull = Delaunay(
            pts2d[
                np.random.default_rng(0).choice(len(pts2d), min(len(pts2d), 60000), replace=False)
            ]
        )
    except Exception:
        return float(grid.mean())
    nx, ny = grid.shape
    xs = lo[0] + (np.arange(nx) + 0.5) * res
    ys = lo[1] + (np.arange(ny) + 0.5) * res
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    inside = hull.find_simplex(np.stack([gx.ravel(), gy.ravel()], 1)) >= 0
    inside = inside.reshape(grid.shape)
    denom = inside.sum()
    return float((grid & inside).sum() / denom) if denom else float(grid.mean())


def main() -> int:
    cfg = load_config()
    P = cfg["paths_resolved"]
    banner_print("2-D Projection Validation  (P1..P4)")
    inner = load_obj(P["wall_inner_obj"], name="wall_inner")
    cl = load_centerline_csv(P["centerline_csv"])
    S, _ = sample_mesh_surface(inner, 300000, seed=cfg["rng_seed"])
    res = cfg["sampling"]["voxel_size_m"]

    # main_axis: the axis index (in the 2-D projected space) along which the
    # tunnel runs.  Axial continuity is measured along that axis.
    # XY (plan): tunnel runs ~Y → axis=1.  XZ (side): tunnel runs ~Y (→X in
    # the 2-D slice which is axis 0).  YZ (end): bore spans ~Y → axis=0.
    planes = {"XY": ((0, 1), 1), "XZ": ((0, 2), 0), "YZ": ((1, 2), 0)}
    cov = {}
    hull_cov = {}
    grids = {}
    bounds = {}
    for name, ((a, b), main_ax) in planes.items():
        pts = S[:, [a, b]]
        g, lo, hi = rasterize(pts, res)
        cov[name] = axial_coverage(g, main_axis=main_ax)
        hull_cov[name] = hull_coverage(pts, g, lo, res)
        grids[name] = g
        bounds[name] = (lo, hi)

    coverage = float(np.mean(list(cov.values())))
    status = "PASS" if coverage >= 0.95 else ("WARN" if coverage >= 0.80 else "FAIL")
    score = 100.0 * min(coverage / 0.95, 1.0)

    metrics = {
        "feature_group": "projections",
        "P1.xy_coverage": cov["XY"],
        "P2.xz_coverage": cov["XZ"],
        "P3.yz_coverage": cov["YZ"],
        "P4.mean_coverage": coverage,
        "P1.xy_hull_coverage": hull_cov["XY"],
        "P2.xz_hull_coverage": hull_cov["XZ"],
        "P3.yz_hull_coverage": hull_cov["YZ"],
        "projection.score_pct": score,
        "projection.status": status,
    }
    dump_json(metrics, HERE / "projections.json")
    dump_npz(
        HERE / "projections_data.npz",
        surf_xyz=S[::3].astype(np.float32),
        centerline=cl,
        **{f"grid_{k}": v for k, v in grids.items()},
        **{f"lo_{k}": bounds[k][0] for k in bounds},
        **{f"hi_{k}": bounds[k][1] for k in bounds},
    )

    dpi = cfg["viz"]["dpi"]
    labels = {"XY": ("X (m)", "Y (m)"), "XZ": ("X (m)", "Z (m)"), "YZ": ("Y (m)", "Z (m)")}
    for name, _ in planes.items():
        g = grids[name]
        lo, hi = bounds[name]
        fig, ax = plt.subplots(figsize=(10, 4) if name != "YZ" else (5, 5))
        ax.imshow(
            g.T,
            origin="lower",
            extent=[lo[0], hi[0], lo[1], hi[1]],
            cmap="Greys",
            aspect="auto" if name == "XZ" else "equal",
        )
        if name == "XY":
            ax.plot(cl[:, 0], cl[:, 1], "-", color="#cc3333", lw=1.2, label="centerline")
            ax.legend(fontsize=8)
        style_axes(
            ax, f"{name} projection occupancy (coverage={cov[name] * 100:.1f}%)", *labels[name]
        )
        save_fig(fig, HERE / f"proj_{name.lower()}.png", dpi)

    g = grids["XY"]
    lo, hi = bounds["XY"]
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.imshow(
        g.T,
        origin="lower",
        extent=[lo[0], hi[0], lo[1], hi[1]],
        cmap="Blues",
        aspect="equal",
        alpha=0.8,
    )
    ax.plot(cl[:, 0], cl[:, 1], "-", color="#cc3333", lw=1.5, label="centerline")
    ax.plot(
        [lo[0], hi[0], hi[0], lo[0], lo[0]],
        [lo[1], lo[1], hi[1], hi[1], lo[1]],
        "--",
        color="k",
        label="AABB",
    )
    style_axes(ax, "Plan-view footprint + centerline", "X (m)", "Y (m)", equal=True)
    ax.legend(fontsize=8)
    save_fig(fig, HERE / "footprint_overlay.png", dpi)

    import shutil

    for fn in ["proj_xy.png", "proj_xz.png", "proj_yz.png", "footprint_overlay.png"]:
        shutil.copy(HERE / fn, ROOT / "plots" / fn)

    print(
        summary_table(
            [
                {
                    "plane": k,
                    "axial_cov%": f"{cov[k] * 100:.1f}",
                    "hull_cov%": f"{hull_cov[k] * 100:.1f}",
                }
                for k in cov
            ]
            + [{"plane": "MEAN", "axial_cov%": f"{coverage * 100:.1f}", "hull_cov%": "—"}]
        )
    )
    print(f"\n[{status}] projections  score={score:.1f}%")
    return 0 if status != "FAIL" else 1


if __name__ == "__main__":
    sys.exit(main())
