#!/usr/bin/env python3
"""Mesh integrity & quality validation  (features M1..M9).

Per OBJ (inner/outer wall, floor, sleeper): vertex/triangle counts, degenerate
& duplicate ratios, surface area, AABB, triangle aspect-ratio and edge-length
distributions, plus inner/outer wall-thickness fidelity.

Outputs: mesh_stats.csv, mesh_integrity.json, mesh_integrity_data.npz,
         aspect_ratio_hist.png, edge_length_hist.png, wall_thickness_hist.png.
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
from utils.io_loaders import dump_csv, dump_json, dump_npz, load_config, load_obj
from utils.plotting import banner_print, save_fig, style_axes, summary_table


def tri_quality(mesh):
    tri = mesh.vertices[mesh.faces]
    e = np.stack(
        [
            np.linalg.norm(tri[:, 1] - tri[:, 0], axis=1),
            np.linalg.norm(tri[:, 2] - tri[:, 1], axis=1),
            np.linalg.norm(tri[:, 0] - tri[:, 2], axis=1),
        ],
        axis=1,
    )
    longest = e.max(1)
    shortest = e.min(1)
    aspect = longest / np.maximum(shortest, 1e-12)
    return aspect, e.ravel()


def main() -> int:
    cfg = load_config()
    P = cfg["paths_resolved"]
    th = cfg["thresholds"]
    nom = cfg["tunnel_nominal"]
    banner_print("Mesh Integrity & Quality  (M1..M9)")

    meshes = {
        "wall_inner": P["wall_inner_obj"],
        "wall_outer": P["wall_outer_obj"],
        "floor": P["floor_obj"],
        "sleeper": P["sleeper_obj"],
    }
    rows = []
    data = {}
    inner = None
    outer = None
    for name, path in meshes.items():
        m = load_obj(path, name=name)
        if name == "wall_inner":
            inner = m
        if name == "wall_outer":
            outer = m
        areas = m.face_areas()
        n_degen = int((areas < th["degenerate_triangle_area_min_m2"]).sum())
        keys = np.round(m.vertices, 6)
        n_uniq = len(np.unique(keys, axis=0))
        n_dup = int(len(m.vertices) - n_uniq)
        aspect, edges = tri_quality(m)
        lo, hi = m.bounds()
        rows.append(
            dict(
                mesh=name,
                n_vertices=m.n_vertices,
                n_faces=m.n_faces,
                surface_area_m2=round(m.surface_area(), 3),
                degenerate=n_degen,
                duplicate_verts=n_dup,
                aspect_p95=round(float(np.percentile(aspect, 95)), 2),
                edge_mean_m=round(float(edges.mean()), 4),
                bbox_x=round(float(hi[0] - lo[0]), 2),
                bbox_y=round(float(hi[1] - lo[1]), 2),
                bbox_z=round(float(hi[2] - lo[2]), 2),
            )
        )
        data[f"{name}_aspect"] = aspect.astype(np.float32)
        data[f"{name}_edges"] = edges.astype(np.float32)

    # M9 wall thickness inner->outer
    thick = nearest_distance(inner.vertices[::3], outer.vertices)
    thick_err = float(np.mean(np.abs(thick - nom["wall_thickness_m"])))
    data["wall_thickness"] = thick.astype(np.float32)

    total_degen = sum(r["degenerate"] for r in rows)
    total_dup = sum(r["duplicate_verts"] for r in rows)
    thick_ok = thick_err <= th["wall_thickness_tolerance_m"]
    score = 100.0 * (
        0.4 * float(total_degen == 0)
        + 0.3 * float(thick_ok)
        + 0.3 * float(np.percentile(data["wall_inner_aspect"], 95) < 20)
    )
    status = "PASS" if score >= 95 else ("WARN" if score >= 80 else "FAIL")

    metrics = {
        "feature_group": "mesh_integrity",
        "per_mesh": rows,
        "M2.total_degenerate": total_degen,
        "M3.total_duplicate_verts": total_dup,
        "M9.wall_thickness_mean_m": float(thick.mean()),
        "M9.wall_thickness_std_m": float(thick.std()),
        "M9.wall_thickness_err_m": thick_err,
        "mesh_integrity.score_pct": score,
        "mesh_integrity.status": status,
    }
    dump_json(metrics, HERE / "mesh_integrity.json")
    dump_csv(rows, HERE / "mesh_stats.csv")
    dump_npz(HERE / "mesh_integrity_data.npz", **data)

    dpi = cfg["viz"]["dpi"]
    fig, ax = plt.subplots(figsize=cfg["viz"]["figure_size"])
    for name in meshes:
        ax.hist(
            np.clip(data[f"{name}_aspect"], 1, 30),
            bins=50,
            histtype="step",
            label=name,
            density=True,
        )
    ax.legend()
    style_axes(
        ax, "Triangle aspect-ratio distribution (clipped@30)", "longest/shortest edge", "density"
    )
    save_fig(fig, HERE / "aspect_ratio_hist.png", dpi)

    fig, ax = plt.subplots(figsize=cfg["viz"]["figure_size"])
    for name in meshes:
        ax.hist(data[f"{name}_edges"], bins=60, histtype="step", label=name, density=True)
    ax.legend()
    style_axes(ax, "Edge-length distribution", "edge length (m)", "density")
    save_fig(fig, HERE / "edge_length_hist.png", dpi)

    fig, ax = plt.subplots(figsize=cfg["viz"]["figure_size"])
    ax.hist(thick, bins=60, color="#557755", edgecolor="white")
    ax.axvline(
        nom["wall_thickness_m"], ls="--", color="k", label=f"nominal {nom['wall_thickness_m']} m"
    )
    ax.legend()
    style_axes(ax, "Inner->outer wall thickness", "thickness (m)", "count")
    save_fig(fig, HERE / "wall_thickness_hist.png", dpi)

    import shutil

    for fn in ["aspect_ratio_hist.png", "edge_length_hist.png", "wall_thickness_hist.png"]:
        shutil.copy(HERE / fn, ROOT / "plots" / fn)

    print(summary_table(rows))
    print(f"\nwall thickness mean={thick.mean():.4f} m (nominal {nom['wall_thickness_m']})")
    print(f"[{status}] mesh_integrity  score={score:.1f}%")
    return 0 if status != "FAIL" else 1


if __name__ == "__main__":
    sys.exit(main())
