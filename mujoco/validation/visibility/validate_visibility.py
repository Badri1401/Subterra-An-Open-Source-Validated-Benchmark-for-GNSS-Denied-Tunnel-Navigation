#!/usr/bin/env python3
"""Visibility / observability validation  (features V1..V4).

Casts rays with MuJoCo `mj_ray` (against the actual scene geometry) from sensor
poses spaced along the centerline and measures:
  V1 per-pose visible-hit ratio (rays that strike a surface within range)
  V2 global bore observability heatmap over a (s x theta) grid
  V3 FOV / angular coverage per pose
  V4 line-of-sight to LED sites (if present) -> lighting realism

Outputs: visibility.json, visibility_data.npz, visibility_per_pose.csv,
         visibility_heatmap.png, fov_coverage.png.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

from utils.geometry import arc_length, radial_coords, resample_polyline
from utils.io_loaders import (
    dump_csv,
    dump_json,
    dump_npz,
    load_centerline_csv,
    load_config,
    parse_tunnel_xml,
)
from utils.plotting import banner_print, colorbar, save_fig, style_axes, summary_table
from utils.sensing import cast_rays, fibonacci_sphere, load_model


def main() -> int:
    cfg = load_config()
    P = cfg["paths_resolved"]
    cfg["thresholds"]
    n_pose = cfg["sampling"]["visibility_pose_count"]
    max_range = 20.0
    n_rays = 4000
    banner_print("Visibility / Observability  (V1..V4)")

    m, d = load_model(P["xml"])
    cl = load_centerline_csv(P["centerline_csv"])
    cl_re = resample_polyline(cl, cfg["sampling"]["centerline_resample_step_m"])
    s_full = arc_length(cl_re)

    pose_idx = np.linspace(2, len(cl_re) - 3, n_pose).astype(int)
    poses = cl_re[pose_idx]
    dirs = fibonacci_sphere(n_rays)

    per_pose = []
    all_hits = []
    for pi, o in enumerate(poses):
        dist, pts, gid = cast_rays(m, d, o, dirs)
        hit = (dist >= 0) & (dist <= max_range)
        ratio = float(hit.mean())
        per_pose.append(
            dict(
                pose=pi,
                s=round(float(s_full[pose_idx[pi]]), 2),
                visible_ratio=round(ratio, 4),
                mean_range=round(float(dist[hit].mean()) if hit.any() else 0, 3),
            )
        )
        all_hits.append(pts[hit])
    all_hits = np.vstack(all_hits)

    # V2 global observability heatmap over (s, theta)
    r, s, theta = radial_coords(all_hits, cl)
    s_total = s_full[-1]
    n_s, n_th = 120, 72
    H, se, te = np.histogram2d(
        s, theta, bins=[np.linspace(0, s_total, n_s + 1), np.linspace(-np.pi, np.pi, n_th + 1)]
    )
    observed = H > 0
    global_obs_pct = float(100 * observed.mean())
    occluded_pct = float(100 * (~observed).mean())

    vr = np.array([p["visible_ratio"] for p in per_pose])
    mean_vr = float(vr.mean())

    # V4 LED line-of-sight
    scene = parse_tunnel_xml(P["xml"])
    led = scene.led_pos
    led_vis_pct = None
    if len(led):
        seen = 0
        for o in poses[:: max(1, len(poses) // 8)]:
            for L in led[:: max(1, len(led) // 200)]:
                vdir = L - o
                dd = np.linalg.norm(vdir)
                dist, _, _ = cast_rays(m, d, o, vdir[None, :])
                if dist[0] < 0 or dist[0] >= dd - 0.2:
                    seen += 1
        # rough fraction
        tot = len(poses[:: max(1, len(poses) // 8)]) * len(led[:: max(1, len(led) // 200)])
        led_vis_pct = float(100 * seen / max(tot, 1))

    score = 100.0 * (0.6 * min(global_obs_pct / 85.0, 1.0) + 0.4 * min(mean_vr / 0.8, 1.0))
    status = "PASS" if score >= 90 else ("WARN" if score >= 75 else "FAIL")

    metrics = {
        "feature_group": "visibility",
        "V1.mean_visible_ratio": mean_vr,
        "V1.min_visible_ratio": float(vr.min()),
        "V2.global_observability_pct": global_obs_pct,
        "V2.occluded_pct": occluded_pct,
        "V3.n_poses": int(n_pose),
        "V3.rays_per_pose": n_rays,
        "V4.led_line_of_sight_pct": led_vis_pct,
        "visibility.score_pct": score,
        "visibility.status": status,
    }
    dump_json(metrics, HERE / "visibility.json")
    dump_csv(per_pose, HERE / "visibility_per_pose.csv")
    dump_npz(
        HERE / "visibility_data.npz",
        hist=H,
        s_edges=se,
        th_edges=te,
        visible_ratio=vr,
        pose_s=s_full[pose_idx],
        hit_sample=all_hits[::5].astype(np.float32),
    )

    dpi = cfg["viz"]["dpi"]
    fig, ax = plt.subplots(figsize=(11, 4))
    im = ax.imshow(
        observed.T, origin="lower", aspect="auto", cmap="Greens", extent=[0, s_total, -180, 180]
    )
    colorbar(im, ax, "observed")
    style_axes(
        ax,
        f"Bore observability ({global_obs_pct:.1f}% seen, {occluded_pct:.1f}% occluded)",
        "arc length s (m)",
        "azimuth (deg)",
    )
    save_fig(fig, HERE / "visibility_heatmap.png", dpi)

    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot([p["s"] for p in per_pose], vr, "-o", ms=3, color="#226633")
    ax.axhline(0.8, ls="--", color="k", label="target 0.8")
    ax.legend()
    style_axes(ax, "Per-pose visible-hit ratio (FOV coverage)", "arc length s (m)", "visible ratio")
    save_fig(fig, HERE / "fov_coverage.png", dpi)

    import shutil

    for fn in ["visibility_heatmap.png", "fov_coverage.png"]:
        shutil.copy(HERE / fn, ROOT / "plots" / fn)

    print(
        summary_table(
            [
                {"metric": "mean visible ratio", "value": f"{mean_vr:.3f}"},
                {"metric": "global observability (%)", "value": f"{global_obs_pct:.1f}"},
                {"metric": "occluded (%)", "value": f"{occluded_pct:.1f}"},
                {"metric": "LED LoS (%)", "value": f"{led_vis_pct}"},
                {"metric": "status", "value": status},
            ],
            headers=["metric", "value"],
        )
    )
    print(f"\n[{status}] visibility  score={score:.1f}%")
    return 0 if status != "FAIL" else 1


if __name__ == "__main__":
    sys.exit(main())
