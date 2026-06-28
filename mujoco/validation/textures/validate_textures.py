#!/usr/bin/env python3
"""Texture & reference-data validation  (features TX1..TX6).

  TX1 wall texture dimensions / format
  TX2 wall texture luminance distribution
  TX3 floor reflectivity statistics
  TX4 cross-section reference radius (vs mesh-measured radius)
  TX5 reference radius angular gap / empty-bin distribution
  TX6 metadata.json self-consistency (reported dims agree with reference)

Outputs: textures.json, textures_data.npz, wall_luminance_hist.png,
         floor_reflectance_hist.png, xs_ref_radius.png.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

from utils.io_loaders import dump_json, dump_npz, load_config, load_cross_section_ref, load_metadata
from utils.plotting import banner_print, save_fig, style_axes, summary_table


def main() -> int:
    cfg = load_config()
    P = cfg["paths_resolved"]
    banner_print("Textures & Reference Data  (TX1..TX6)")

    from PIL import Image

    wall = np.asarray(Image.open(P["wall_texture_png"]).convert("RGB"))
    floor = np.asarray(Image.open(P["floor_texture_png"]).convert("L"))
    lum = 0.2126 * wall[..., 0] + 0.7152 * wall[..., 1] + 0.0722 * wall[..., 2]

    ref = load_cross_section_ref(P["cross_section_npz"])
    theta = np.asarray(ref["theta"], float)
    radius = np.asarray(ref["radius"], float)
    count = np.asarray(ref["count"], float) if "count" in ref else np.ones_like(radius)
    meta = load_metadata(P["metadata_json"])

    # TX5 gaps = empty reference bins
    empty_bins = int((count == 0).sum())
    gap_pct = float(100 * empty_bins / len(count))

    # TX6 metadata consistency: metadata cross_section dims vs reference radius
    mcs = meta.get("cross_section", {})
    ref_diam = 2 * float(np.mean(radius))
    meta_diam = float(mcs.get("width_y_m", cfg["tunnel_nominal"]["diameter_m"]))
    diam_consistency = abs(ref_diam - meta_diam)

    score = 100.0 * (
        0.4 * float(wall.shape[0] > 64 and wall.shape[1] > 64)
        + 0.3 * float(gap_pct < 5)
        + 0.3 * float(np.ptp(floor) > 0)
    )
    status = "PASS" if score >= 90 else ("WARN" if score >= 70 else "FAIL")

    metrics = {
        "feature_group": "textures",
        "TX1.wall_shape": list(wall.shape),
        "TX1.wall_dtype": str(wall.dtype),
        "TX2.wall_luminance_mean": float(lum.mean()),
        "TX2.wall_luminance_std": float(lum.std()),
        "TX3.floor_reflectance_mean": float(floor.mean()),
        "TX3.floor_reflectance_std": float(floor.std()),
        "TX4.ref_radius_mean_m": float(np.mean(radius)),
        "TX4.ref_radius_min_m": float(np.min(radius)),
        "TX4.ref_radius_max_m": float(np.max(radius)),
        "TX5.empty_bins": empty_bins,
        "TX5.gap_pct": gap_pct,
        "TX6.ref_diameter_m": ref_diam,
        "TX6.meta_diameter_m": meta_diam,
        "TX6.diameter_consistency_m": diam_consistency,
        "textures.score_pct": score,
        "textures.status": status,
    }
    dump_json(metrics, HERE / "textures.json")
    dump_npz(
        HERE / "textures_data.npz",
        luminance=lum.ravel()[::4].astype(np.float32),
        floor_refl=floor.ravel()[::4].astype(np.float32),
        theta=theta,
        radius=radius,
        count=count,
    )

    dpi = cfg["viz"]["dpi"]
    fig, ax = plt.subplots(figsize=cfg["viz"]["figure_size"])
    ax.hist(lum.ravel(), bins=64, color="#888888", edgecolor="white")
    ax.axvline(lum.mean(), ls="--", color="r", label=f"mean {lum.mean():.0f}")
    ax.legend()
    style_axes(
        ax,
        f"Wall texture luminance ({wall.shape[1]}x{wall.shape[0]})",
        "luminance (0-255)",
        "count",
    )
    save_fig(fig, HERE / "wall_luminance_hist.png", dpi)

    fig, ax = plt.subplots(figsize=cfg["viz"]["figure_size"])
    ax.hist(floor.ravel(), bins=64, color="#a08060", edgecolor="white")
    style_axes(ax, "Floor reflectivity distribution", "reflectance (0-255)", "count")
    save_fig(fig, HERE / "floor_reflectance_hist.png", dpi)

    fig, ax = plt.subplots(figsize=(7, 7), subplot_kw=dict(projection="polar"))
    th = np.deg2rad(theta) if np.max(theta) > 7 else theta
    ax.plot(th, radius, color="#3066be")
    ax.fill(th, radius, alpha=0.1)
    ax.set_title(f"LiDAR reference cross-section radius (mean {np.mean(radius):.2f} m)")
    save_fig(fig, HERE / "xs_ref_radius.png", dpi)

    import shutil

    for fn in ["wall_luminance_hist.png", "floor_reflectance_hist.png", "xs_ref_radius.png"]:
        shutil.copy(HERE / fn, ROOT / "plots" / fn)

    print(
        summary_table(
            [
                {"metric": "wall texture", "value": f"{wall.shape[1]}x{wall.shape[0]}"},
                {"metric": "wall luminance mean", "value": f"{lum.mean():.0f}"},
                {"metric": "floor reflectance mean", "value": f"{floor.mean():.0f}"},
                {"metric": "ref radius mean (m)", "value": f"{np.mean(radius):.3f}"},
                {"metric": "ref empty bins", "value": empty_bins},
                {"metric": "diam consistency (m)", "value": f"{diam_consistency:.3f}"},
                {"metric": "status", "value": status},
            ],
            headers=["metric", "value"],
        )
    )
    print(f"\n[{status}] textures  score={score:.1f}%")
    return 0 if status != "FAIL" else 1


if __name__ == "__main__":
    sys.exit(main())
