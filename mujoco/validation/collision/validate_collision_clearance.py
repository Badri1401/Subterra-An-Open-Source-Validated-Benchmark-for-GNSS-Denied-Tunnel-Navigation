#!/usr/bin/env python3
"""Validate track furniture geometry & collision consistency  (features X1..X5).

Parses the MuJoCo scene and checks the railway furniture sharing the bore:
  X1 rail gauge (L<->R rail-head lateral distance, minus head radius)
  X2 sleeper spacing (consecutive sleeper-centre distance)
  X3 fastener pairing/count per sleeper
  X4 rail-head height above the floor mesh
  X5 track lateral offset vs the centerline
Plus a collision-fit check that furniture fits inside the bore.

Outputs: collision_clearance.json, collision_clearance_data.npz, gauge_profile.png,
         sleeper_spacing_hist.png, rail_height_hist.png, track_offset_profile.png.
Pass: gauge 1.435 +/- 0.01 m.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

from utils.geometry import nearest_distance
from utils.io_loaders import (
    dump_json,
    dump_npz,
    load_centerline_csv,
    load_config,
    load_obj,
    parse_tunnel_xml,
)
from utils.plotting import banner_print, save_fig, style_axes, summary_table


def main() -> int:
    cfg = load_config()
    P = cfg["paths_resolved"]
    th = cfg["thresholds"]
    nom = cfg["tunnel_nominal"]
    banner_print("Track Furniture & Collision Consistency  (X1..X5)")

    scene = parse_tunnel_xml(P["xml"])
    floor = load_obj(P["floor_obj"], name="floor")
    cl = load_centerline_csv(P["centerline_csv"])

    Lh = scene.rail_L_head_fromto
    Rh = scene.rail_R_head_fromto
    Lmid = 0.5 * (Lh[:, :3] + Lh[:, 3:])
    Rmid = 0.5 * (Rh[:, :3] + Rh[:, 3:])
    m = min(len(Lmid), len(Rmid))
    head_sep = np.linalg.norm(Lmid[:m] - Rmid[:m], axis=1)
    gauge = head_sep - 2 * nom["rail_radius_m"]
    gauge_err = np.abs(gauge - nom["rail_gauge_m"])
    gauge_ok = gauge_err <= th["rail_gauge_tolerance_m"]

    sl = scene.sleepers
    spacing = np.linalg.norm(np.diff(sl, axis=0), axis=1) if len(sl) > 1 else np.array([])
    spacing = spacing[(spacing > 0.1) & (spacing < 5.0)]
    spacing_cv = float(np.std(spacing) / (np.mean(spacing) + 1e-9)) if len(spacing) else 0.0

    fcounts = {k: int(len(v)) for k, v in scene.fastener_pos.items()}
    n_sleepers = int(len(sl))
    n_base = sum(v for k, v in fcounts.items() if k.endswith("base"))
    n_clip = sum(v for k, v in fcounts.items() if k.endswith("clip"))
    base_per_sleeper = n_base / max(n_sleepers, 1)
    clip_per_sleeper = n_clip / max(n_sleepers, 1)

    rail_heads = np.vstack([Lmid[:m], Rmid[:m]])
    from scipy.spatial import cKDTree

    ftree = cKDTree(floor.vertices[:, [0, 1]])
    _, j = ftree.query(rail_heads[:, [0, 1]], k=1)
    rail_height = rail_heads[:, 2] - floor.vertices[j, 2]

    track_mid = 0.5 * (Lmid[:m] + Rmid[:m])
    track_off = nearest_distance(track_mid, cl)

    sleeper_mesh = load_obj(P["sleeper_obj"], name="sleeper")
    sleeper_half_len = float(sleeper_mesh.vertices[:, 1].max())
    bore_half_width = nom["diameter_m"] / 2.0
    fit_margin = bore_half_width - sleeper_half_len

    score = 100.0 * (
        0.4 * float(gauge_ok.mean())
        + 0.2 * float(spacing_cv <= th["sleeper_spacing_cv_max"])
        + 0.2 * float(abs(base_per_sleeper - 4) < 0.1 and abs(clip_per_sleeper - 4) < 0.1)
        + 0.2 * float(fit_margin > 0.1)
    )
    status = "PASS" if score >= 95 else ("WARN" if score >= 80 else "FAIL")

    metrics = {
        "feature_group": "track_furniture",
        "X1.gauge_mean_m": float(gauge.mean()),
        "X1.gauge_std_m": float(gauge.std()),
        "X1.gauge_pass_pct": float(100 * gauge_ok.mean()),
        "X1.head_separation_mean_m": float(head_sep.mean()),
        "X2.sleeper_count": n_sleepers,
        "X2.sleeper_spacing_mean_m": float(spacing.mean()) if len(spacing) else None,
        "X2.sleeper_spacing_cv": spacing_cv,
        "X3.fastener_counts": fcounts,
        "X3.base_per_sleeper": base_per_sleeper,
        "X3.clip_per_sleeper": clip_per_sleeper,
        "X4.rail_height_mean_m": float(rail_height.mean()),
        "X4.rail_height_std_m": float(rail_height.std()),
        "X5.track_offset_mean_m": float(track_off.mean()),
        "X5.track_offset_max_m": float(track_off.max()),
        "collision.sleeper_half_len_m": sleeper_half_len,
        "collision.bore_half_width_m": bore_half_width,
        "collision.fit_margin_m": fit_margin,
        "collision.score_pct": score,
        "collision.status": status,
    }
    dump_json(metrics, HERE / "collision_clearance.json")
    dump_npz(
        HERE / "collision_clearance_data.npz",
        gauge=gauge,
        head_sep=head_sep,
        spacing=spacing,
        rail_height=rail_height,
        track_offset=track_off,
        sleeper_xyz=sl,
        rail_L_mid=Lmid,
        rail_R_mid=Rmid,
    )

    dpi = cfg["viz"]["dpi"]
    fig, ax = plt.subplots(figsize=cfg["viz"]["figure_size"])
    ax.plot(gauge, color="#225588", lw=0.8)
    ax.axhline(nom["rail_gauge_m"], ls="--", color="g", label=f"nominal {nom['rail_gauge_m']} m")
    ax.fill_between(
        np.arange(len(gauge)),
        nom["rail_gauge_m"] - th["rail_gauge_tolerance_m"],
        nom["rail_gauge_m"] + th["rail_gauge_tolerance_m"],
        color="g",
        alpha=0.15,
    )
    ax.legend()
    style_axes(ax, f"Rail gauge profile (mean {gauge.mean():.4f} m)", "segment index", "gauge (m)")
    save_fig(fig, HERE / "gauge_profile.png", dpi)

    fig, ax = plt.subplots(figsize=cfg["viz"]["figure_size"])
    ax.hist(spacing, bins=40, color="#557755", edgecolor="white")
    style_axes(
        ax,
        f"Sleeper spacing (mean {spacing.mean():.3f} m, CV {spacing_cv:.3f})",
        "spacing (m)",
        "count",
    )
    save_fig(fig, HERE / "sleeper_spacing_hist.png", dpi)

    fig, ax = plt.subplots(figsize=cfg["viz"]["figure_size"])
    ax.hist(rail_height, bins=40, color="#885533", edgecolor="white")
    style_axes(ax, "Rail-head height above floor", "height (m)", "count")
    save_fig(fig, HERE / "rail_height_hist.png", dpi)

    fig, ax = plt.subplots(figsize=cfg["viz"]["figure_size"])
    ax.plot(track_off, color="#aa4444", lw=0.8)
    style_axes(
        ax,
        f"Track lateral offset vs centerline (mean {track_off.mean():.3f} m)",
        "segment index",
        "offset (m)",
    )
    save_fig(fig, HERE / "track_offset_profile.png", dpi)

    import shutil

    for fn in [
        "gauge_profile.png",
        "sleeper_spacing_hist.png",
        "rail_height_hist.png",
        "track_offset_profile.png",
    ]:
        shutil.copy(HERE / fn, ROOT / "plots" / fn)

    print(
        summary_table(
            [
                {"metric": "gauge mean (m)", "value": f"{gauge.mean():.4f}"},
                {"metric": "gauge pass (%)", "value": f"{100 * gauge_ok.mean():.1f}"},
                {"metric": "sleepers", "value": n_sleepers},
                {"metric": "sleeper spacing (m)", "value": f"{spacing.mean():.3f}"},
                {
                    "metric": "base/clip per sleeper",
                    "value": f"{base_per_sleeper:.1f}/{clip_per_sleeper:.1f}",
                },
                {"metric": "rail height (m)", "value": f"{rail_height.mean():.3f}"},
                {"metric": "fit margin (m)", "value": f"{fit_margin:.3f}"},
                {"metric": "status", "value": status},
            ],
            headers=["metric", "value"],
        )
    )
    print(f"\n[{status}] collision/track  score={score:.1f}%")
    return 0 if status != "FAIL" else 1


if __name__ == "__main__":
    sys.exit(main())
