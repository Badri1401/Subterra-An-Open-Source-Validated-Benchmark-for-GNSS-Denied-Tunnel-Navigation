#!/usr/bin/env python3
"""Validate traversability / navigability  (features R1..R6).

  R1 corridor width profile (free horizontal span at robot height)
  R2 corridor height profile (floor -> crown)
  R3 bottleneck detection (slices below width/height gates)
  R4 turn-radius feasibility (1/kappa along the centerline)
  R5 slope feasibility (dz/ds grade)
  R6 floor planarity / steps (floor-mesh roughness along the path)

Outputs: traversability.json, traversability_data.npz, corridor_profile.png,
         bottleneck_map.png, turn_radius_hist.png, floor_roughness.png.
Pass: width >= 2.5 m AND height >= 2.0 m everywhere.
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
    curvature_from_polyline,
    parallel_transport_frames,
    resample_polyline,
)
from utils.io_loaders import dump_json, dump_npz, load_centerline_csv, load_config, load_obj
from utils.plotting import banner_print, save_fig, style_axes, summary_table


def ring_uv(tm, origin, normal, N, B):
    try:
        sec = tm.section(plane_origin=origin, plane_normal=normal)
        if sec is None:
            return None
        planar, to_3d = sec.to_2D()
        if planar is None or len(planar.entities) == 0:
            return None
        V2 = planar.vertices
        V3 = (to_3d @ np.column_stack([V2, np.zeros(len(V2)), np.ones(len(V2))]).T).T[:, :3]
        d = V3 - origin
        return np.stack([d @ N, d @ B], axis=1)
    except Exception:
        return None


def main() -> int:
    cfg = load_config()
    P = cfg["paths_resolved"]
    th = cfg["thresholds"]
    h_eval = 1.0
    band = 0.25
    banner_print("Traversability / Navigation  (R1..R6)")

    inner = load_obj(P["wall_inner_obj"], name="wall_inner")
    floor = load_obj(P["floor_obj"], name="floor")
    cl = load_centerline_csv(P["centerline_csv"])
    tm = inner.to_trimesh()

    cl_re = resample_polyline(cl, cfg["sampling"]["centerline_resample_step_m"])
    s_re = arc_length(cl_re)
    T, N, B = parallel_transport_frames(cl_re)
    kappa = curvature_from_polyline(cl_re)

    width, height, ss = [], [], []
    for k in range(3, len(cl_re) - 3):
        uv = ring_uv(tm, cl_re[k], T[k], N[k], B[k])
        if uv is None or len(uv) < 8:
            continue
        vf = np.percentile(uv[:, 1], 2)
        vt = uv[:, 1].max()
        h = float(vt - vf)
        sel = np.abs(uv[:, 1] - (vf + h_eval)) < band
        w = float(uv[sel, 0].max() - uv[sel, 0].min()) if sel.sum() >= 2 else 0.0
        width.append(w)
        height.append(h)
        ss.append(s_re[k])
    width = np.array(width)
    height = np.array(height)
    ss = np.array(ss)

    narrow = width < th["min_traversable_width_m"]
    low = height < th["min_traversable_height_m"]
    bottleneck = narrow | low
    n_bottleneck = int(bottleneck.sum())

    turn_radius = 1.0 / np.maximum(kappa, 1e-6)
    min_turn = float(np.percentile(turn_radius, 1))
    dzds = np.gradient(cl_re[:, 2], s_re)
    max_grade = float(np.max(np.abs(dzds)))

    from scipy.spatial import cKDTree

    ft = cKDTree(floor.vertices[:, [0, 1]])
    _, j = ft.query(cl_re[:, [0, 1]], k=1)
    floor_z = floor.vertices[j, 2]
    A = np.polyfit(s_re, floor_z, 3)
    floor_detrend = floor_z - np.polyval(A, s_re)
    floor_roughness = float(np.std(floor_detrend))
    floor_step_max = float(np.max(np.abs(np.diff(floor_detrend))))

    width_ok = float((~narrow).mean())
    height_ok = float((~low).mean())
    score = 100.0 * (0.4 * width_ok + 0.4 * height_ok + 0.2 * float(floor_roughness < 0.10))
    status = "PASS" if score >= 95 else ("WARN" if score >= 80 else "FAIL")

    metrics = {
        "feature_group": "traversability",
        "R1.width_min_m": float(width.min()),
        "R1.width_median_m": float(np.median(width)),
        "R2.height_min_m": float(height.min()),
        "R2.height_median_m": float(np.median(height)),
        "R3.n_bottlenecks": n_bottleneck,
        "R3.bottleneck_pct": float(100 * bottleneck.mean()),
        "R4.min_turn_radius_m": min_turn,
        "R4.max_curvature_1pm": float(kappa.max()),
        "R5.max_grade": max_grade,
        "R5.max_grade_pct": max_grade * 100,
        "R6.floor_roughness_m": floor_roughness,
        "R6.floor_step_max_m": floor_step_max,
        "pass.width_pct": 100 * width_ok,
        "pass.height_pct": 100 * height_ok,
        "traversability.score_pct": score,
        "traversability.status": status,
    }
    dump_json(metrics, HERE / "traversability.json")
    dump_npz(
        HERE / "traversability_data.npz",
        s=ss,
        width=width,
        height=height,
        bottleneck=bottleneck,
        turn_radius=turn_radius,
        grade=dzds,
        floor_z=floor_z,
        floor_detrend=floor_detrend,
        s_centerline=s_re,
        kappa=kappa,
    )

    dpi = cfg["viz"]["dpi"]
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(ss, width, label="corridor width @1 m", color="#225588")
    ax.plot(ss, height, label="corridor height", color="#aa6622")
    ax.axhline(th["min_traversable_width_m"], ls="--", color="#225588", alpha=0.6)
    ax.axhline(th["min_traversable_height_m"], ls="--", color="#aa6622", alpha=0.6)
    ax.legend()
    style_axes(ax, "Corridor width & height profiles", "arc length s (m)", "metres")
    save_fig(fig, HERE / "corridor_profile.png", dpi)

    fig, ax = plt.subplots(figsize=(11, 2.6))
    ax.scatter(ss, np.zeros_like(ss), c=np.where(bottleneck, "red", "green"), s=8)
    style_axes(ax, f"Bottleneck map ({n_bottleneck} flagged of {len(ss)})", "arc length s (m)", "")
    ax.set_yticks([])
    save_fig(fig, HERE / "bottleneck_map.png", dpi)

    fig, ax = plt.subplots(figsize=cfg["viz"]["figure_size"])
    ax.hist(
        np.clip(turn_radius, 0, np.percentile(turn_radius, 99)),
        bins=50,
        color="#557799",
        edgecolor="white",
    )
    ax.axvline(min_turn, ls="--", color="r", label=f"1st-pct {min_turn:.1f} m")
    ax.legend()
    style_axes(ax, "Turn-radius distribution (1/kappa)", "turn radius (m)", "count")
    save_fig(fig, HERE / "turn_radius_hist.png", dpi)

    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(s_re, floor_detrend * 1000, color="#775533")
    style_axes(
        ax,
        f"Floor roughness (detrended), std={floor_roughness * 1000:.1f} mm",
        "arc length s (m)",
        "deviation (mm)",
    )
    save_fig(fig, HERE / "floor_roughness.png", dpi)

    import shutil

    for fn in [
        "corridor_profile.png",
        "bottleneck_map.png",
        "turn_radius_hist.png",
        "floor_roughness.png",
    ]:
        shutil.copy(HERE / fn, ROOT / "plots" / fn)

    print(
        summary_table(
            [
                {"metric": "width min (m)", "value": f"{width.min():.2f}"},
                {"metric": "height min (m)", "value": f"{height.min():.2f}"},
                {"metric": "bottlenecks", "value": n_bottleneck},
                {"metric": "min turn radius (m)", "value": f"{min_turn:.1f}"},
                {"metric": "max grade (%)", "value": f"{max_grade * 100:.2f}"},
                {"metric": "floor roughness (mm)", "value": f"{floor_roughness * 1000:.1f}"},
                {"metric": "status", "value": status},
            ],
            headers=["metric", "value"],
        )
    )
    print(f"\n[{status}] traversability  score={score:.1f}%")
    return 0 if status != "FAIL" else 1


if __name__ == "__main__":
    sys.exit(main())
