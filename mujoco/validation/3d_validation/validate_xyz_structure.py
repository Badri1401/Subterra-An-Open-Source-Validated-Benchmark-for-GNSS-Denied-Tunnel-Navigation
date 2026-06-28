#!/usr/bin/env python3
"""Validate full 3-D XYZ structure & free space  (features D1..D6).

  D1 voxel occupancy of the bore shell (count + grid)
  D2 interior free-space volume via Sigma slice_area * ds
  D3 clearance field = distance from centerline to nearest wall vertex
  D4 per-axis coordinate consistency (which axis is the tunnel spine)
  D5 local neighbourhood consistency (kNN-distance vertex outliers)
  D6 slice-montage continuity (area CV + montage figure)

Outputs: xyz_structure.json, xyz_structure_data.npz, voxel_shell_slices.png,
         clearance_hist.png, slice_montage.png, knn_outlier_hist.png.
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
    coefficient_of_variation,
    knn_distances,
    nearest_distance,
    parallel_transport_frames,
    resample_polyline,
    sample_mesh_surface,
    voxel_grid_from_points,
)
from utils.io_loaders import dump_json, dump_npz, load_centerline_csv, load_config, load_obj
from utils.plotting import banner_print, colorbar, save_fig, style_axes, summary_table


def slice_area(tm, origin, normal, N, B):
    try:
        sec = tm.section(plane_origin=origin, plane_normal=normal)
        if sec is None:
            return None, None
        planar, to_3d = sec.to_2D()
        if planar is None or len(planar.entities) == 0:
            return None, None
        V2 = planar.vertices
        V3 = (to_3d @ np.column_stack([V2, np.zeros(len(V2)), np.ones(len(V2))]).T).T[:, :3]
        d = V3 - origin
        u = d @ N
        v = d @ B
        c = np.array([u.mean(), v.mean()])
        ang = np.arctan2(v - c[1], u - c[0])
        order = np.argsort(ang)
        uu, vv = u[order], v[order]
        area = 0.5 * abs(np.dot(uu, np.roll(vv, -1)) - np.dot(vv, np.roll(uu, -1)))
        return area, np.stack([uu, vv], 1)
    except Exception:
        return None, None


def main() -> int:
    cfg = load_config()
    P = cfg["paths_resolved"]
    nom = cfg["tunnel_nominal"]
    banner_print("3-D XYZ Structure & Free Space  (D1..D6)")

    inner = load_obj(P["wall_inner_obj"], name="wall_inner")
    cl = load_centerline_csv(P["centerline_csv"])
    tm = inner.to_trimesh()

    S, _ = sample_mesh_surface(inner, 400000, seed=cfg["rng_seed"])
    vox = cfg["sampling"]["voxel_size_m"]
    grid, lo, hi = voxel_grid_from_points(S, vox)
    n_occ = int(grid.sum())

    cl_re = resample_polyline(cl, 1.0)
    s_re = arc_length(cl_re)
    T, N, B = parallel_transport_frames(cl_re)
    idx = np.arange(3, len(cl_re) - 3)
    areas, ss, rings = [], [], []
    for k in idx:
        a, ring = slice_area(tm, cl_re[k], T[k], N[k], B[k])
        if a is not None:
            areas.append(a)
            ss.append(s_re[k])
            rings.append(ring)
    areas = np.array(areas)
    ss = np.array(ss)
    ds = np.gradient(ss)
    free_volume = float(np.sum(areas * ds))
    area_cv = coefficient_of_variation(areas)

    clearance = nearest_distance(cl_re, inner.vertices)

    ext = inner.vertices.max(0) - inner.vertices.min(0)
    cl_ext = cl.max(0) - cl.min(0)
    axis_long = int(np.argmax(cl_ext))
    cross_axes = [i for i in range(3) if i != axis_long]
    scale_checks = {
        "long_axis_index": axis_long,
        "long_axis_extent_m": float(ext[axis_long]),
        "cross_extent_a_m": float(ext[cross_axes[0]]),
        "cross_extent_b_m": float(ext[cross_axes[1]]),
        "nominal_diameter_m": nom["diameter_m"],
        "nominal_height_m": nom["height_z_m"],
    }

    knn = knn_distances(inner.vertices[::3], k=6)
    thr = knn.mean() + 4 * knn.std()
    outlier_pct = float(100.0 * (knn > thr).mean())

    score = 100.0 * (
        0.4 * float(area_cv < 0.10) + 0.3 * float(outlier_pct < 1.0) + 0.3 * float(axis_long == 1)
    )
    status = "PASS" if score >= 95 else ("WARN" if score >= 80 else "FAIL")

    metrics = {
        "feature_group": "xyz_structure",
        "D1.shell_voxel_count": n_occ,
        "D1.voxel_size_m": vox,
        "D2.free_volume_m3": free_volume,
        "D3.clearance_min_m": float(clearance.min()),
        "D3.clearance_median_m": float(np.median(clearance)),
        "D4.scale_checks": scale_checks,
        "D5.knn_outlier_pct": outlier_pct,
        "D6.area_cv": area_cv,
        "D6.area_mean_m2": float(areas.mean()),
        "xyz_structure.score_pct": score,
        "xyz_structure.status": status,
    }
    dump_json(metrics, HERE / "xyz_structure.json")
    dump_npz(
        HERE / "xyz_structure_data.npz",
        slice_s=ss,
        slice_area=areas,
        clearance=clearance,
        knn_dist=knn,
        occ_grid_shape=np.array(grid.shape),
        surf_xyz=S[::4].astype(np.float32),
    )

    dpi = cfg["viz"]["dpi"]
    fig, axs = plt.subplots(1, 3, figsize=(15, 4))
    for ax, axsum, title in zip(
        axs, [2, 1, 0], ["sum over Z (XY)", "sum over Y (XZ)", "sum over X (YZ)"], strict=False
    ):
        im = ax.imshow(grid.sum(axis=axsum).T, origin="lower", cmap="magma", aspect="auto")
        colorbar(im, ax, "occupied voxels")
        style_axes(ax, title, "", "")
    fig.suptitle(f"Bore shell voxel occupancy (voxel={vox} m, occupied={n_occ})")
    save_fig(fig, HERE / "voxel_shell_slices.png", dpi)

    fig, ax = plt.subplots(figsize=cfg["viz"]["figure_size"])
    ax.hist(clearance, bins=50, color="#447799", edgecolor="white")
    ax.axvline(clearance.min(), ls="--", color="r", label=f"min {clearance.min():.2f} m")
    ax.legend()
    style_axes(ax, "Centerline->wall clearance field", "clearance (m)", "count")
    save_fig(fig, HERE / "clearance_hist.png", dpi)

    pick = np.linspace(0, len(rings) - 1, min(12, len(rings))).astype(int)
    fig, axs = plt.subplots(3, 4, figsize=(13, 9))
    for ax, pi in zip(axs.ravel(), pick, strict=False):
        r = rings[pi]
        rr = np.vstack([r, r[:1]])
        ax.plot(rr[:, 0], rr[:, 1], "-", color="#225588")
        ax.set_aspect("equal")
        ax.set_title(f"s={ss[pi]:.0f} m  A={areas[pi]:.1f}", fontsize=8)
        ax.grid(alpha=0.3)
    fig.suptitle("Cross-section montage along the tunnel (continuity check)")
    save_fig(fig, HERE / "slice_montage.png", dpi)

    fig, ax = plt.subplots(figsize=cfg["viz"]["figure_size"])
    ax.hist(knn, bins=60, color="#775577", edgecolor="white")
    ax.axvline(thr, ls="--", color="k", label=f"outlier thr {thr:.3f} m")
    ax.legend()
    style_axes(ax, "Vertex kNN-distance (local consistency)", "mean kNN distance (m)", "count")
    save_fig(fig, HERE / "knn_outlier_hist.png", dpi)

    import shutil

    for fn in [
        "voxel_shell_slices.png",
        "clearance_hist.png",
        "slice_montage.png",
        "knn_outlier_hist.png",
    ]:
        shutil.copy(HERE / fn, ROOT / "plots" / fn)

    print(
        summary_table(
            [
                {"metric": "shell voxels", "value": n_occ},
                {"metric": "free volume (m^3)", "value": f"{free_volume:.1f}"},
                {"metric": "clearance min (m)", "value": f"{clearance.min():.2f}"},
                {"metric": "area CV", "value": f"{area_cv:.3f}"},
                {"metric": "kNN outliers (%)", "value": f"{outlier_pct:.3f}"},
                {"metric": "long axis idx", "value": axis_long},
                {"metric": "score (%)", "value": f"{score:.1f}"},
                {"metric": "status", "value": status},
            ],
            headers=["metric", "value"],
        )
    )
    print(f"\n[{status}] xyz_structure  score={score:.1f}%")
    return 0 if status != "FAIL" else 1


if __name__ == "__main__":
    sys.exit(main())
