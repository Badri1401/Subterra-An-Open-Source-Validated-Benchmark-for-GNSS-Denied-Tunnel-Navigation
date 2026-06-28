#!/usr/bin/env python3
"""XML scene & coordinate-frame validation  (features S1..S8, F1..F4).

  S1 geom/site counts            S2 sleeper density vs length
  S3 fasteners per sleeper (=8)  S4 rail segments vs sleepers
  S5 LED site spacing            S6 asset (mesh/texture) refs resolve
  S7 name uniqueness             S8 MuJoCo compiles
  F1 statistic.center vs mesh centroid   F2 statistic.extent vs mesh extent
  F3 tunnel_start at centerline[0]        F4 axis markers at start

Outputs: xml_scene.json, asset_refs.json, frame_check.json, name_uniqueness.json,
         counts.json, compile.log, led_spacing.png.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

from utils.io_loaders import dump_json, load_centerline_csv, load_config, load_obj, parse_tunnel_xml
from utils.plotting import banner_print, save_fig, style_axes, summary_table


def main() -> int:
    cfg = load_config()
    P = cfg["paths_resolved"]
    banner_print("XML Scene & Coordinate Frame  (S1..S8, F1..F4)")

    scene = parse_tunnel_xml(P["xml"])
    cl = load_centerline_csv(P["centerline_csv"])
    inner = load_obj(P["wall_inner_obj"], name="wall_inner")
    mj_root = P["mujoco_root"]

    # S1 counts
    counts = dict(scene.geom_counts)
    n_sleeper = len(scene.sleepers)
    n_rail_L = len(scene.rail_L_head_fromto)
    n_rail_R = len(scene.rail_R_head_fromto)
    n_base = sum(len(v) for k, v in scene.fastener_pos.items() if k.endswith("base"))
    n_clip = sum(len(v) for k, v in scene.fastener_pos.items() if k.endswith("clip"))

    # S2 sleeper density
    length = float(np.linalg.norm(np.diff(cl, axis=0), axis=1).sum())
    sleeper_spacing = length / max(n_sleeper, 1)

    # S3 fasteners per sleeper
    fasteners_per_sleeper = (n_base + n_clip) / max(n_sleeper, 1)

    # S4 rail vs sleeper
    rail_per_sleeper = (n_rail_L + n_rail_R) / max(n_sleeper, 1)

    # S5 LED spacing
    led = scene.led_pos
    if len(led) > 1:
        led_sp = np.linalg.norm(np.diff(led, axis=0), axis=1)
        led_sp = led_sp[(led_sp > 0.01) & (led_sp < 10)]
    else:
        led_sp = np.array([])

    # S6 asset refs resolve
    root = scene.raw_root
    asset_refs = {}
    for mesh in root.iter("mesh"):
        f = mesh.get("file")
        asset_refs[f] = os.path.exists(os.path.join(mj_root, f)) if f else False
    for tex in root.iter("texture"):
        f = tex.get("file")
        if f:
            asset_refs[f] = os.path.exists(os.path.join(mj_root, f))
    all_assets_ok = all(asset_refs.values())

    # S7 name uniqueness
    gnames = [g.get("name") for g in root.iter("geom") if g.get("name")]
    snames = [s.get("name") for s in root.iter("site") if s.get("name")]
    dup_geom = len(gnames) - len(set(gnames))
    dup_site = len(snames) - len(set(snames))

    # S8 compile
    compile_ok = True
    compile_msg = "ok"
    try:
        import mujoco

        m = mujoco.MjModel.from_xml_path(P["xml"])
        compile_msg = f"ngeom={m.ngeom} nmesh={m.nmesh} nmat={m.nmat} nlight={m.nlight}"
    except Exception as e:
        compile_ok = False
        compile_msg = str(e)
    (HERE / "compile.log").write_text(compile_msg)

    # F1/F2 statistic vs mesh
    centroid = inner.vertices.mean(0)
    extent = float(np.linalg.norm(inner.vertices.max(0) - inner.vertices.min(0)))
    center_err = float(np.linalg.norm(scene.statistic_center - centroid))
    extent_err = abs(scene.statistic_extent - extent)

    # F3 tunnel_start vs centerline[0]
    start_site = None
    for s in root.iter("site"):
        if s.get("name") == "tunnel_start":
            start_site = np.array([float(x) for x in s.get("pos").split()])
    start_err = float(np.linalg.norm(start_site - cl[0])) if start_site is not None else None

    # F4 axis markers present
    axis_markers = [
        g.get("name") for g in root.iter("geom") if g.get("name", "").startswith("axis_")
    ]

    checks = {
        "S3_fasteners_per_sleeper_ok": abs(fasteners_per_sleeper - 8) < 0.1,
        "S6_assets_ok": all_assets_ok,
        "S7_names_unique": dup_geom == 0 and dup_site == 0,
        "S8_compiles": compile_ok,
        "F1_center_ok": center_err < 5.0,
        "F3_start_ok": (start_err is not None and start_err < 0.5),
        "F4_axes_ok": len(axis_markers) >= 3,
    }
    score = 100.0 * np.mean([float(v) for v in checks.values()])
    status = "PASS" if score >= 95 else ("WARN" if score >= 80 else "FAIL")

    metrics = {
        "feature_group": "xml_scene",
        "S1.geom_count_by_class": counts,
        "S2.sleeper_count": n_sleeper,
        "S2.sleeper_spacing_m": sleeper_spacing,
        "S3.fasteners_per_sleeper": fasteners_per_sleeper,
        "S4.rail_segments_per_sleeper": rail_per_sleeper,
        "S5.led_count": int(len(led)),
        "S5.led_spacing_mean_m": float(led_sp.mean()) if len(led_sp) else None,
        "S6.assets_resolve": all_assets_ok,
        "S7.duplicate_geom_names": dup_geom,
        "S7.duplicate_site_names": dup_site,
        "S8.compiles": compile_ok,
        "S8.compile_msg": compile_msg,
        "F1.center_err_m": center_err,
        "F2.extent_err_m": extent_err,
        "F3.start_err_m": start_err,
        "F4.n_axis_markers": len(axis_markers),
        "checks": checks,
        "xml_scene.score_pct": score,
        "xml_scene.status": status,
    }
    dump_json(metrics, HERE / "xml_scene.json")
    dump_json(asset_refs, HERE / "asset_refs.json")
    dump_json(
        {
            "center_err_m": center_err,
            "extent_err_m": extent_err,
            "start_err_m": start_err,
            "statistic_center": scene.statistic_center.tolist(),
            "mesh_centroid": centroid.tolist(),
        },
        HERE / "frame_check.json",
    )
    dump_json(
        {
            "duplicate_geom_names": dup_geom,
            "duplicate_site_names": dup_site,
            "n_geom_named": len(gnames),
            "n_site_named": len(snames),
        },
        HERE / "name_uniqueness.json",
    )
    dump_json(
        {
            "counts_by_class": counts,
            "n_sleeper": n_sleeper,
            "n_rail_L": n_rail_L,
            "n_rail_R": n_rail_R,
            "n_fastener_base": n_base,
            "n_fastener_clip": n_clip,
        },
        HERE / "counts.json",
    )

    dpi = cfg["viz"]["dpi"]
    fig, ax = plt.subplots(figsize=cfg["viz"]["figure_size"])
    if len(led_sp):
        ax.hist(led_sp, bins=40, color="#bbaa33", edgecolor="white")
    else:
        ax.text(0.5, 0.5, "no LED sites parsed", ha="center")
    style_axes(ax, "LED site spacing", "spacing (m)", "count")
    save_fig(fig, HERE / "led_spacing.png", dpi)
    import shutil

    shutil.copy(HERE / "led_spacing.png", ROOT / "plots" / "led_spacing.png")

    print(
        summary_table(
            [{"check": k, "pass": str(v)} for k, v in checks.items()]
            + [{"check": "score", "pass": f"{score:.1f}%"}],
            headers=["check", "pass"],
        )
    )
    print(f"\n[{status}] xml_scene  score={score:.1f}%   ({compile_msg})")
    return 0 if status != "FAIL" else 1


if __name__ == "__main__":
    sys.exit(main())
