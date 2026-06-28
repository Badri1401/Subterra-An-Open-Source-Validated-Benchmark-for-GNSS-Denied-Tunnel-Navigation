#!/usr/bin/env python3
"""Validate mesh topology & integrity  (features T1..T6).

Per shell (inner wall, outer wall, floor, sleeper) compute: connected
components, boundary/open edges and boundary loops, edge-degree manifoldness,
duplicate & degenerate faces, watertightness and the Euler characteristic.

A straight open-ended tube should be one component with exactly two boundary
loops (the two ends) and >=99% manifold edges.

Outputs: topology.json, topology_data.npz, edge_incidence.png, components_ends.png.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

from utils.io_loaders import dump_json, dump_npz, load_config, load_obj
from utils.plotting import banner_print, save_fig, style_axes, summary_table


def edge_incidence(F):
    e = np.sort(np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    uniq, counts = np.unique(e, axis=0, return_counts=True)
    return uniq, counts


def connected_components(F, nverts):
    parent = np.arange(nverts)

    def find(a):
        r = a
        while parent[r] != r:
            r = parent[r]
        while parent[a] != r:
            parent[a], a = r, parent[a]
        return r

    for tri in F:
        for a, b in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[ra] = rb
    used = np.unique(F)
    return len({find(i) for i in used})


def boundary_loops(boundary_edges):
    if len(boundary_edges) == 0:
        return 0
    verts = np.unique(boundary_edges)
    remap = {v: i for i, v in enumerate(verts)}
    parent = list(range(len(verts)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for a, b in boundary_edges:
        ra, rb = find(remap[a]), find(remap[b])
        if ra != rb:
            parent[ra] = rb
    return len({find(i) for i in range(len(verts))})


def analyze(mesh):
    V, F = mesh.vertices, mesh.faces
    uniq, counts = edge_incidence(F)
    n_edges = len(uniq)
    n_boundary = int((counts == 1).sum())
    n_manifold = int((counts == 2).sum())
    n_nonmanifold = int((counts > 2).sum())
    boundary = uniq[counts == 1]
    n_loops = boundary_loops(boundary)
    areas = mesh.face_areas()
    n_degenerate = int((areas < 1e-9).sum())
    fsort = np.sort(F, axis=1)
    _, fc = np.unique(fsort, axis=0, return_counts=True)
    n_dupfaces = int((fc > 1).sum())
    n_comp = connected_components(F, len(V))
    euler = len(V) - n_edges + len(F)
    manifold_pct = 100.0 * n_manifold / max(n_edges, 1)
    return (
        dict(
            n_vertices=int(len(V)),
            n_edges=n_edges,
            n_faces=int(len(F)),
            n_components=n_comp,
            n_boundary_edges=n_boundary,
            n_boundary_loops=n_loops,
            n_manifold_edges=n_manifold,
            n_nonmanifold_edges=n_nonmanifold,
            manifold_pct=manifold_pct,
            n_degenerate=n_degenerate,
            n_duplicate_faces=n_dupfaces,
            euler_characteristic=int(euler),
            watertight=bool(n_boundary == 0),
        ),
        counts,
        boundary,
    )


def main() -> int:
    cfg = load_config()
    P = cfg["paths_resolved"]
    banner_print("Topology & Mesh Integrity  (T1..T6)")

    shells = {
        "wall_inner": P["wall_inner_obj"],
        "wall_outer": P["wall_outer_obj"],
        "floor": P["floor_obj"],
        "sleeper": P["sleeper_obj"],
    }
    results = {}
    counts_store = {}
    boundary_store = {}
    for name, path in shells.items():
        m = load_obj(path, name=name)
        res, counts, boundary = analyze(m)
        results[name] = res
        counts_store[name] = counts
        boundary_store[name] = (
            m.vertices,
            np.unique(boundary) if len(boundary) else np.array([], int),
        )

    inner = results["wall_inner"]
    manifold_ok = inner["manifold_pct"] >= 99.0
    comp_ok = inner["n_components"] == 1
    score = 100.0 * (
        0.5 * float(manifold_ok) + 0.3 * float(comp_ok) + 0.2 * float(inner["n_degenerate"] == 0)
    )
    status = "PASS" if score >= 95 else ("WARN" if score >= 80 else "FAIL")

    metrics = {
        "feature_group": "topology",
        "per_shell": results,
        "T3.inner_manifold_pct": inner["manifold_pct"],
        "T1.inner_components": inner["n_components"],
        "T2.inner_boundary_loops": inner["n_boundary_loops"],
        "T4.inner_degenerate": inner["n_degenerate"],
        "T4.inner_duplicate_faces": inner["n_duplicate_faces"],
        "T6.inner_euler": inner["euler_characteristic"],
        "topology.score_pct": score,
        "topology.status": status,
    }
    dump_json(metrics, HERE / "topology.json")
    dump_npz(HERE / "topology_data.npz", **{f"{k}_edge_counts": v for k, v in counts_store.items()})

    dpi = cfg["viz"]["dpi"]
    fig, axs = plt.subplots(1, len(shells), figsize=(4 * len(shells), 4))
    for ax, (name, counts) in zip(np.atleast_1d(axs), counts_store.items(), strict=False):
        vals, cnts = np.unique(counts, return_counts=True)
        ax.bar(vals, cnts, color="#4477aa")
        ax.set_yscale("log")
        for v, c in zip(vals, cnts, strict=False):
            ax.text(v, c, str(int(c)), ha="center", va="bottom", fontsize=7)
        style_axes(ax, name, "edge degree", "edges (log)")
    fig.suptitle("Edge incidence (1=boundary, 2=manifold, >2=non-manifold)")
    save_fig(fig, HERE / "edge_incidence.png", dpi)

    V, bidx = boundary_store["wall_inner"]
    fig = plt.figure(figsize=(10, 4))
    ax = fig.add_subplot(111, projection="3d")
    ax.scatter(V[::100, 0], V[::100, 1], V[::100, 2], s=0.5, c="#cccccc", alpha=0.4)
    if len(bidx):
        mid = V[:, 1].mean()
        Pb = V[bidx]
        c = np.where(Pb[:, 1] < mid, "#cc3333", "#3333cc")
        ax.scatter(Pb[:, 0], Pb[:, 1], Pb[:, 2], s=6, c=c)
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    ax.set_title(f"Inner-wall boundary vertices (open ends), loops={inner['n_boundary_loops']}")
    save_fig(fig, HERE / "components_ends.png", dpi)

    import shutil

    for fn in ["edge_incidence.png", "components_ends.png"]:
        shutil.copy(HERE / fn, ROOT / "plots" / fn)

    rows = [
        {
            "shell": k,
            "comp": v["n_components"],
            "loops": v["n_boundary_loops"],
            "manifold%": f"{v['manifold_pct']:.2f}",
            "nonmanif": v["n_nonmanifold_edges"],
            "degen": v["n_degenerate"],
            "euler": v["euler_characteristic"],
            "watertight": v["watertight"],
        }
        for k, v in results.items()
    ]
    print(summary_table(rows))
    print(f"\n[{status}] topology  score={score:.1f}%")
    return 0 if status != "FAIL" else 1


if __name__ == "__main__":
    sys.exit(main())
