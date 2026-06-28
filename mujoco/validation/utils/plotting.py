"""Matplotlib helpers — non-interactive, file-only."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless
import matplotlib.pyplot as plt


def save_fig(fig, path: str | Path, dpi: int = 140) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(p, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def colorbar(im, ax, label: str = ""):
    cb = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    if label:
        cb.set_label(label)
    return cb


def style_axes(
    ax, title: str = "", xlabel: str = "", ylabel: str = "", equal: bool = False, grid: bool = True
):
    if title:
        ax.set_title(title)
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    if equal:
        ax.set_aspect("equal", adjustable="box")
    if grid:
        ax.grid(True, alpha=0.3, linewidth=0.6)


def banner_print(title: str, char: str = "=", width: int = 78) -> None:
    print(char * width)
    print(title)
    print(char * width)


def summary_table(rows, headers=None) -> str:
    """Render a list-of-dicts (or list-of-lists) as a fixed-width ASCII table."""
    if not rows:
        return "(empty)"
    if isinstance(rows[0], dict):
        headers = list(rows[0].keys()) if headers is None else headers
        data = [[str(r.get(h, "")) for h in headers] for r in rows]
    else:
        data = [[str(x) for x in r] for r in rows]
    widths = [max(len(h), *(len(d[i]) for d in data)) for i, h in enumerate(headers)]
    line = "  ".join(h.ljust(widths[i]) for i, h in enumerate(headers))
    sep = "  ".join("-" * w for w in widths)
    out = [line, sep]
    for d in data:
        out.append("  ".join(d[i].ljust(widths[i]) for i in range(len(headers))))
    return "\n".join(out)
