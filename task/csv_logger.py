"""
Shared per-episode CSV logging utilities for the tunnel-navigation agents.

Every agent (oracle, GNSS-denied RL, …) writes ONE ROW PER EPISODE to a CSV file
so nothing is hidden inside an opaque metrics.json. Each file is created with an
explicit header, flushed after every row (so a `tail -f` works live and a crash
mid-run still leaves a readable file), and lives next to the agent's other
artefacts in its `plots/csv/` sub-folder.

Two helpers:
  * EpisodeCSVLogger — append-as-you-go logger, one row per episode.
  * write_summary_csv — dump a per-seed + aggregate summary table at the end.

Coverage / "last-100" success convention (shared by all agents)
---------------------------------------------------------------
The success metric the project reports is the ROLLING MEAN of the last 100
episodes' tunnel-coverage fraction. A seed "meets the target" when that rolling
mean is ≥ coverage_goal (default 0.90), and the run as a whole meets it when the
mean of the per-seed rolling values across all seeds is ≥ coverage_goal.
`rolling_mean_last` implements the windowed mean used everywhere.
"""

from __future__ import annotations

import csv
import os
from collections import deque
from collections.abc import Iterable, Mapping, Sequence


class EpisodeCSVLogger:
    """One row per episode, flushed immediately. Missing fields are blank."""

    def __init__(self, path: str, fieldnames: Sequence[str]):
        self.path = path
        self.fieldnames = list(fieldnames)
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self._fh = open(path, "w", newline="")
        self._writer = csv.DictWriter(self._fh, fieldnames=self.fieldnames, extrasaction="ignore")
        self._writer.writeheader()
        self._fh.flush()
        self.n_rows = 0

    def log(self, row: Mapping) -> None:
        self._writer.writerow({k: row.get(k, "") for k in self.fieldnames})
        self._fh.flush()
        self.n_rows += 1

    def close(self) -> None:
        if not self._fh.closed:
            self._fh.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def rolling_mean_last(values: Sequence[float], window: int = 100) -> float:
    """Mean of the last `window` values (or all of them if fewer exist)."""
    if not len(values):
        return float("nan")
    tail = list(values)[-window:]
    return float(sum(tail) / len(tail))


def write_summary_csv(path: str, fieldnames: Sequence[str], rows: Iterable[Mapping]) -> None:
    """Write a small per-seed + aggregate summary table (replaces metrics.json)."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(fieldnames), extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fieldnames})


def csv_dir(plots_dir: str) -> str:
    """Canonical location for an agent's per-episode CSV files."""
    d = os.path.join(plots_dir, "csv")
    os.makedirs(d, exist_ok=True)
    return d


# small re-export so callers don't all import collections themselves
def make_window(maxlen: int = 100) -> deque[float]:
    return deque(maxlen=maxlen)
