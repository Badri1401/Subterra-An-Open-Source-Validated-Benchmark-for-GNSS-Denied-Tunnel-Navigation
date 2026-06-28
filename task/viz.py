"""Shared plotting helpers (top-down tunnel + common panels).

All agents save their figures into their *own* subfolder's plots/ directory.
"""

from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")  # headless: no display on this laptop
import matplotlib.pyplot as plt


def draw_tunnel(ax, geom, lw=1.2):
    """Draw left/right walls + centerline on a top-down axis."""
    ax.plot(geom.left_wall[:, 0], geom.left_wall[:, 1], "k-", lw=lw)
    ax.plot(geom.right_wall[:, 0], geom.right_wall[:, 1], "k-", lw=lw)
    ax.plot(geom.center[:, 0], geom.center[:, 1], "--", color="0.6", lw=0.8, label="centerline")
    ax.plot(*geom.center[0], "s", color="tab:green", ms=9, label="portal (start)")
    ax.plot(*geom.center[-1], "*", color="tab:red", ms=14, label="far end (goal)")
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")


def save(fig, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def plot_eighty_twenty(ax, ep_terminal_weighted, ep_shaping_weighted):
    """Bar showing the realised terminal vs shaping reward contribution."""
    tot = abs(ep_terminal_weighted) + abs(ep_shaping_weighted)
    if tot == 0:
        tot = 1.0
    pt = 100.0 * abs(ep_terminal_weighted) / tot
    ps = 100.0 * abs(ep_shaping_weighted) / tot
    ax.bar(
        ["terminal\n(target 80%)", "shaping\n(target 20%)"], [pt, ps], color=["tab:red", "tab:blue"]
    )
    ax.axhline(80, ls=":", color="tab:red", lw=1)
    ax.axhline(20, ls=":", color="tab:blue", lw=1)
    ax.set_ylabel("% of |reward|")
    ax.set_title(f"realised split: {pt:.0f}/{ps:.0f}")
    ax.set_ylim(0, 100)
