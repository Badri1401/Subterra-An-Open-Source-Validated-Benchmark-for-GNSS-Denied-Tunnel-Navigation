"""
Top-down 2-D tunnel geometry built from the *real* validated data.

Sources (no invented numbers):
    mujoco/tunnel_centerline.csv              -> 353 (x,y,z) centerline nodes
    mujoco/extracted/cross_section_profile.npz -> bore polar profile (radius vs theta)
    mujoco/extracted/metadata.json            -> bore width / height from the .bag

We collapse to a top-down (x, y) corridor:
    * the centerline is the real LiDAR-extracted curve (it genuinely bends),
    * the corridor half-width is the real bore width / 2 (aggregate cross-section),
    * the left / right walls are the centerline offset by +/- half_width along its normal.

The corridor is *constant width* on purpose: the aggregate bore profile is a single
cross-section, not a per-arc-length sweep, so inventing per-position widths would be
hallucination. The features that make localization possible therefore come from the
real centerline curvature (range/angle to the walls changes as the tunnel bends),
which is exactly why a belief cloud spreads on straight runs and tightens on curves.

Everything is recentred so the portal (first node) sits at the origin, purely for
numerical niceness; the offset is stored if you ever need world coordinates back.
"""

from __future__ import annotations

import json
import os

import numpy as np

# ---------------------------------------------------------------------------
# Data locations (resolved relative to the repo, independent of cwd).
# ---------------------------------------------------------------------------
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(_THIS_DIR)  # .../rss
CENTERLINE_CSV = os.path.join(REPO_ROOT, "mujoco", "tunnel_centerline.csv")
BORE_NPZ = os.path.join(REPO_ROOT, "mujoco", "extracted", "cross_section_profile.npz")
METADATA_JSON = os.path.join(REPO_ROOT, "mujoco", "extracted", "metadata.json")

# Agent footprint clearance (Unitree-quadruped-ish): half the body width we keep
# off the wall. Collision is declared when |lateral offset| exceeds the drivable
# half-width = bore_half_width - SAFETY_MARGIN_M.
SAFETY_MARGIN_M = 0.25


def _wrap_to_pi(a):
    """Wrap angle(s) to (-pi, pi]."""
    return (a + np.pi) % (2.0 * np.pi) - np.pi


class TunnelGeometry:
    """Immutable corridor geometry + queries used by every agent."""

    def __init__(
        self,
        centerline_csv: str = CENTERLINE_CSV,
        bore_npz: str = BORE_NPZ,
        metadata_json: str = METADATA_JSON,
        half_width: float | None = None,
        recenter: bool = True,
    ):
        # --- centerline (x, y); z is ~constant tunnel grade, ignored top-down ---
        raw = np.loadtxt(centerline_csv, delimiter=",", skiprows=1)
        xy = raw[:, :2].astype(np.float64)
        self.world_offset = xy[0].copy() if recenter else np.zeros(2)
        xy = xy - self.world_offset
        self.center = xy  # (N, 2)
        self.n_nodes = xy.shape[0]

        # --- arc length s along the polyline ---
        seg = np.diff(xy, axis=0)  # (N-1, 2)
        self.seg_len = np.linalg.norm(seg, axis=1)  # (N-1,)
        self.s = np.concatenate([[0.0], np.cumsum(self.seg_len)])  # (N,)
        self.length = float(self.s[-1])

        # --- per-node unit tangents & left-normals ---
        tang = np.zeros_like(xy)
        tang[:-1] = seg
        tang[-1] = seg[-1]
        tang[1:-1] = xy[2:] - xy[:-2]  # central difference
        norm = np.linalg.norm(tang, axis=1, keepdims=True)
        norm[norm == 0] = 1.0
        self.tangent = tang / norm  # (N, 2)
        # left normal = rotate tangent +90 deg
        self.normal = np.stack([-self.tangent[:, 1], self.tangent[:, 0]], axis=1)

        # --- bore half-width from real metadata (width_y_m / 2) unless overridden ---
        if half_width is None:
            half_width = self._load_bore_half_width(bore_npz, metadata_json)
        self.bore_half_width = float(half_width)
        self.drivable_half_width = self.bore_half_width - SAFETY_MARGIN_M

        # --- left / right walls (centerline offset by +/- bore half-width) ---
        self.left_wall = self.center + self.normal * self.bore_half_width
        self.right_wall = self.center - self.normal * self.bore_half_width

        # --- wall segments for raycasting: stack left, right, + 2 end caps ---
        # Each entry is a segment (a -> b). We also keep the originating node index
        # so we can window segments near the agent for speed.
        a_list, b_list, node_idx = [], [], []
        for wall in (self.left_wall, self.right_wall):
            a_list.append(wall[:-1])
            b_list.append(wall[1:])
            node_idx.append(np.arange(self.n_nodes - 1))
        # caps (portal + far end) so backward/forward rays hit a wall and the far
        # end is a real "you have arrived" surface.
        a_list.append(self.left_wall[[0]])
        b_list.append(self.right_wall[[0]])
        node_idx.append(np.array([0]))
        a_list.append(self.left_wall[[-1]])
        b_list.append(self.right_wall[[-1]])
        node_idx.append(np.array([self.n_nodes - 2]))

        self.seg_a = np.concatenate(a_list, axis=0)  # (M, 2)
        self.seg_b = np.concatenate(b_list, axis=0)  # (M, 2)
        self.seg_node = np.concatenate(node_idx, axis=0)  # (M,)

        # start / goal arc lengths
        self.s_start = 0.0
        self.s_goal = self.length

    # ------------------------------------------------------------------ loaders
    @staticmethod
    def _load_bore_half_width(bore_npz: str, metadata_json: str) -> float:
        # Prefer metadata width_y_m (full corridor width); fall back to bore radius.
        try:
            with open(metadata_json) as fh:
                meta = json.load(fh)
            w = float(meta["cross_section"]["width_y_m"])
            return w / 2.0
        except Exception:
            pass
        try:
            d = np.load(bore_npz)
            return float(np.median(d["radius"]))
        except Exception:
            return 2.826  # documented fallback (5.653 m / 2 from the .bag)

    # ----------------------------------------------------------------- queries
    def point_at(self, s: float):
        """Centerline (x, y) and unit tangent at arc length s (clamped)."""
        s = float(np.clip(s, 0.0, self.length))
        x = np.interp(s, self.s, self.center[:, 0])
        y = np.interp(s, self.s, self.center[:, 1])
        tx = np.interp(s, self.s, self.tangent[:, 0])
        ty = np.interp(s, self.s, self.tangent[:, 1])
        t = np.array([tx, ty])
        n = np.linalg.norm(t)
        if n > 0:
            t /= n
        return np.array([x, y]), t

    def heading_at(self, s: float) -> float:
        _, t = self.point_at(s)
        return float(np.arctan2(t[1], t[0]))

    def project(self, p):
        """Project point p=(x,y) onto the centerline polyline.

        Returns (s, d, node_idx) where s is arc length of the foot point and d is
        the *signed* lateral offset (left positive, matching self.normal).
        """
        p = np.asarray(p, dtype=np.float64)
        a = self.center[:-1]
        b = self.center[1:]
        ab = b - a
        ab2 = np.einsum("ij,ij->i", ab, ab)
        ab2 = np.where(ab2 == 0, 1.0, ab2)
        t = np.einsum("ij,ij->i", p - a, ab) / ab2
        t = np.clip(t, 0.0, 1.0)
        foot = a + t[:, None] * ab
        dist2 = np.einsum("ij,ij->i", p - foot, p - foot)
        i = int(np.argmin(dist2))
        s = self.s[i] + t[i] * self.seg_len[i]
        # signed lateral via 2-D cross product of unit tangent and (p - foot)
        seg_t = ab[i] / np.sqrt(ab2[i])
        rel = p - foot[i]
        d = seg_t[0] * rel[1] - seg_t[1] * rel[0]
        return float(s), float(d), i

    def lateral_at(self, p):
        """Signed lateral offset only (convenience)."""
        return self.project(p)[1]

    def is_inside(self, p) -> bool:
        return abs(self.lateral_at(p)) <= self.drivable_half_width

    def raycast(
        self, origin, heading: float, beam_offsets, max_range: float = 30.0, window_nodes: int = 45
    ):
        """Cast rays from `origin` at angles heading+beam_offsets against the walls.

        Returns an array of ranges (one per beam), clipped to max_range. Only wall
        segments whose originating node is within +/-window_nodes of the nearest
        centerline node are tested (plus the two end caps), which keeps this O(beams
        * window) instead of O(beams * all_segments).
        """
        origin = np.asarray(origin, dtype=np.float64)
        beam_offsets = np.atleast_1d(np.asarray(beam_offsets, dtype=np.float64))

        # nearest centerline node (cheap: 353 nodes)
        i0 = int(np.argmin(np.einsum("ij,ij->i", self.center - origin, self.center - origin)))
        lo, hi = i0 - window_nodes, i0 + window_nodes
        mask = (self.seg_node >= lo) & (self.seg_node <= hi)
        a = self.seg_a[mask]
        b = self.seg_b[mask]
        if a.shape[0] == 0:  # degenerate guard
            return np.full(beam_offsets.shape, max_range)

        ab = b - a  # (S, 2)
        ranges = np.empty(beam_offsets.shape[0])
        for k, off in enumerate(beam_offsets):
            ang = heading + off
            u = np.array([np.cos(ang), np.sin(ang)])  # ray direction
            # solve origin + t*u = a + s*ab  -> use perpendicular of u
            up = np.array([-u[1], u[0]])
            denom = ab @ up  # (S,)
            safe = np.abs(denom) > 1e-12
            v1 = origin - a  # (S, 2)
            # s along segment
            s_par = (v1 @ up) / np.where(safe, denom, 1.0)
            # t along ray = cross(ab, v1)/denom
            cross = ab[:, 0] * v1[:, 1] - ab[:, 1] * v1[:, 0]
            t_ray = cross / np.where(safe, denom, 1.0)
            # t_ray > eps (not >= 0): a "hit" at distance ~0 is the origin itself,
            # which happens when the agent sits exactly on a wall/cap segment.
            hit = safe & (s_par >= 0.0) & (s_par <= 1.0) & (t_ray > 1e-6)
            if np.any(hit):
                ranges[k] = min(float(np.min(t_ray[hit])), max_range)
            else:
                ranges[k] = max_range
        return ranges


# --------------------------------------------------------------------------- self-test
if __name__ == "__main__":
    g = TunnelGeometry()
    print(
        f"nodes={g.n_nodes}  length={g.length:.2f} m  "
        f"bore_half={g.bore_half_width:.3f} m  drivable_half={g.drivable_half_width:.3f} m"
    )
    # project the portal and a mid point
    s0, d0, _ = g.project(g.center[0])
    print(f"portal project -> s={s0:.3f} d={d0:.3f} (expect ~0,0)")
    mid = g.center[g.n_nodes // 2]
    sm, dm, _ = g.project(mid + g.normal[g.n_nodes // 2] * 1.0)
    print(f"mid + 1 m left -> s={sm:.2f} d={dm:.3f} (expect d~+1.0)")
    # raycast from portal, 16 beams full circle
    offs = np.linspace(-np.pi, np.pi, 16, endpoint=False)
    h = g.heading_at(0.0)
    r = g.raycast(g.center[0], h, offs)
    print("raycast @ portal (m):", np.round(r, 2))
