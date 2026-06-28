"""Geometric helpers: centerline ops, frames, slicing, voxelization,
surface sampling, kNN, rigid registration and bore cylindrical coordinates.

NOTE: this module is written as a single self-contained file (full overwrite)
because the working environment was observed to silently drop in-place edits;
keeping every helper here guarantees the validation scripts find them.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# ------------------------------------------------------------------- centerline


def arc_length(points: np.ndarray) -> np.ndarray:
    """Cumulative arc length along a polyline; s[0] = 0."""
    d = np.linalg.norm(np.diff(points, axis=0), axis=1)
    return np.concatenate([[0.0], np.cumsum(d)])


def resample_polyline(points: np.ndarray, step_m: float) -> np.ndarray:
    """Resample a 3D polyline at uniform arc length 'step_m'."""
    s = arc_length(points)
    total = float(s[-1])
    if total <= 0:
        return points.copy()
    s_new = np.arange(0.0, total + 0.5 * step_m, step_m)
    out = np.empty((s_new.size, 3))
    for k in range(3):
        out[:, k] = np.interp(s_new, s, points[:, k])
    return out


def tangents_from_polyline(points: np.ndarray) -> np.ndarray:
    """Central-difference unit tangents along a polyline."""
    points.shape[0]
    t = np.zeros_like(points)
    t[1:-1] = points[2:] - points[:-2]
    t[0] = points[1] - points[0]
    t[-1] = points[-1] - points[-2]
    norms = np.linalg.norm(t, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return t / norms


def curvature_from_polyline(points: np.ndarray) -> np.ndarray:
    """Discrete curvature kappa = |T'(s)|, from arc-length tangent derivative."""
    s = arc_length(points)
    T = tangents_from_polyline(points)
    n = points.shape[0]
    kappa = np.zeros(n)
    for i in range(1, n - 1):
        ds = max(s[i + 1] - s[i - 1], 1e-9)
        dT = (T[i + 1] - T[i - 1]) / ds
        kappa[i] = np.linalg.norm(dT)
    if n > 2:
        kappa[0] = kappa[1]
        kappa[-1] = kappa[-2]
    return kappa


def torsion_from_polyline(points: np.ndarray) -> np.ndarray:
    """Approximate torsion via finite differences of the Frenet frame."""
    s = arc_length(points)
    T = tangents_from_polyline(points)
    n = points.shape[0]
    tau = np.zeros(n)
    for i in range(1, n - 1):
        ds = max(s[i + 1] - s[i - 1], 1e-9)
        Tp = (T[i + 1] - T[i - 1]) / ds
        n_norm = np.linalg.norm(Tp)
        if n_norm < 1e-9:
            continue
        N = Tp / n_norm
        B = np.cross(T[i], N)
        N_next = Tp / max(np.linalg.norm(Tp), 1e-9)
        dNds = (N_next - N) / ds
        tau[i] = float(B @ dNds)
    return tau


def parallel_transport_frames(points: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Stable per-vertex orthonormal frames (T, N, B) using parallel transport.
    Avoids the Frenet singularity at zero curvature. Returns three (N,3) arrays.
    """
    T = tangents_from_polyline(points)
    N = np.zeros_like(T)
    B = np.zeros_like(T)
    seed = np.array([0.0, 0.0, 1.0])
    if abs(seed @ T[0]) > 0.95:
        seed = np.array([1.0, 0.0, 0.0])
    N[0] = seed - (seed @ T[0]) * T[0]
    N[0] /= max(np.linalg.norm(N[0]), 1e-9)
    B[0] = np.cross(T[0], N[0])
    for i in range(1, T.shape[0]):
        v = np.cross(T[i - 1], T[i])
        s = np.linalg.norm(v)
        c = float(T[i - 1] @ T[i])
        if s < 1e-9:
            R = np.eye(3)
        else:
            vx = np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])
            R = np.eye(3) + vx + vx @ vx * ((1.0 - c) / (s * s))
        N[i] = R @ N[i - 1]
        N[i] /= max(np.linalg.norm(N[i]), 1e-9)
        B[i] = np.cross(T[i], N[i])
    return T, N, B


# --------------------------------------------------------------- cross sections


@dataclass
class CrossSection:
    s: float
    origin: np.ndarray
    T: np.ndarray
    N: np.ndarray
    B: np.ndarray
    polyline_uv: np.ndarray


def slice_mesh_with_plane(mesh, origin: np.ndarray, normal: np.ndarray) -> np.ndarray | None:
    """Slice a mesh with a plane; returns an (M,2) polyline in plane coords or
    None when empty. Uses trimesh internally."""
    try:
        import trimesh  # noqa
    except ImportError:
        return None
    tm = mesh.to_trimesh() if hasattr(mesh, "to_trimesh") else mesh
    section = tm.section(plane_origin=origin, plane_normal=normal)
    if section is None:
        return None
    planar, _ = section.to_2D()
    if planar is None or len(planar.entities) == 0:
        return None
    pts = []
    for ent in planar.entities:
        idx = ent.points
        pts.append(planar.vertices[idx])
    return np.vstack(pts) if pts else None


# ---------------------------------------------------------------- voxelization


def voxel_grid_from_points(
    points: np.ndarray, voxel: float, bounds: tuple[np.ndarray, np.ndarray] | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns (grid, lo, hi): grid is a bool ndarray of occupied voxels."""
    if bounds is None:
        lo = points.min(axis=0)
        hi = points.max(axis=0)
    else:
        lo, hi = bounds
    lo = np.asarray(lo)
    hi = np.asarray(hi)
    dims = np.maximum(np.ceil((hi - lo) / voxel).astype(int), 1)
    idx = np.floor((points - lo) / voxel).astype(np.int64)
    keep = np.all((idx >= 0) & (idx < dims), axis=1)
    idx = idx[keep]
    grid = np.zeros(tuple(dims), dtype=bool)
    grid[idx[:, 0], idx[:, 1], idx[:, 2]] = True
    return grid, lo, hi


def points_to_voxel_index(points: np.ndarray, lo: np.ndarray, voxel: float) -> np.ndarray:
    return np.floor((points - lo) / voxel).astype(np.int64)


# ---------------------------------------------------------------- PCA / bounds


def principal_axes(points: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns (centroid, axes 3x3 (rows = principal axes), singular values)."""
    c = points.mean(axis=0)
    Xc = points - c
    U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    return c, Vt, S


def axis_aligned_bounds(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return points.min(axis=0), points.max(axis=0)


def oriented_bounding_box(points: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns (center, axes_3x3, half_extents)."""
    c, Vt, _ = principal_axes(points)
    rot = (points - c) @ Vt.T
    lo = rot.min(axis=0)
    hi = rot.max(axis=0)
    center = c + (Vt.T @ ((lo + hi) / 2.0))
    half = (hi - lo) / 2.0
    return center, Vt, half


# ----------------------------------------------------------------- quaternions


def quat_to_rotmat(q: np.ndarray) -> np.ndarray:
    """MuJoCo convention: q = (w, x, y, z), returns 3x3 rotation."""
    w, x, y, z = q
    n = w * w + x * x + y * y + z * z
    if n < 1e-12:
        return np.eye(3)
    s = 2.0 / n
    return np.array(
        [
            [1 - s * (y * y + z * z), s * (x * y - z * w), s * (x * z + y * w)],
            [s * (x * y + z * w), 1 - s * (x * x + z * z), s * (y * z - x * w)],
            [s * (x * z - y * w), s * (y * z + x * w), 1 - s * (x * x + y * y)],
        ]
    )


# ----------------------------------------------------------------- statistics


def coefficient_of_variation(x: np.ndarray) -> float:
    mu = float(np.mean(x))
    if abs(mu) < 1e-12:
        return float("inf")
    return float(np.std(x) / abs(mu))


def percentile_band(x: np.ndarray, lo: float = 5.0, hi: float = 95.0) -> tuple[float, float]:
    return float(np.percentile(x, lo)), float(np.percentile(x, hi))


# ----------------------------------------------------------- surface sampling


def sample_mesh_surface(mesh, n: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Area-weighted uniform random barycentric sampling of a triangle mesh.
    Returns (points (n,3), face_idx (n,))."""
    rng = np.random.default_rng(seed)
    tri = mesh.vertices[mesh.faces]
    e1 = tri[:, 1] - tri[:, 0]
    e2 = tri[:, 2] - tri[:, 0]
    areas = 0.5 * np.linalg.norm(np.cross(e1, e2), axis=1)
    tot = areas.sum()
    if tot <= 0:
        return np.zeros((0, 3)), np.zeros((0,), dtype=int)
    fidx = rng.choice(len(mesh.faces), size=n, p=areas / tot)
    u = rng.random(n)
    v = rng.random(n)
    over = u + v > 1.0
    u[over] = 1.0 - u[over]
    v[over] = 1.0 - v[over]
    w = 1.0 - u - v
    t = tri[fidx]
    pts = w[:, None] * t[:, 0] + u[:, None] * t[:, 1] + v[:, None] * t[:, 2]
    return pts, fidx


# ------------------------------------------------------------ kNN / KD-tree


def knn_distances(points: np.ndarray, k: int = 6, query: np.ndarray | None = None) -> np.ndarray:
    """Mean distance to the k nearest neighbours (self-kNN if query is None)."""
    from scipy.spatial import cKDTree

    tree = cKDTree(points)
    if query is None:
        d, _ = tree.query(points, k=k + 1)
        return d[:, 1:].mean(axis=1)
    d, _ = tree.query(query, k=min(k, len(points)))
    if d.ndim == 1:
        return d
    return d.mean(axis=1)


def nearest_distance(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Nearest-neighbour distance from each point in `src` to set `dst`."""
    from scipy.spatial import cKDTree

    tree = cKDTree(dst)
    d, _ = tree.query(src, k=1)
    return d


# ----------------------------------------------------- rigid registration


def kabsch(A: np.ndarray, B: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Least-squares rigid transform mapping A -> B (no scale).
    Returns (R (3,3), t (3,), rmse). Applies as B ~= A @ R.T + t."""
    ca = A.mean(axis=0)
    cb = B.mean(axis=0)
    Ac = A - ca
    Bc = B - cb
    H = Ac.T @ Bc
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    D = np.diag([1.0, 1.0, d])
    R = Vt.T @ D @ U.T
    t = cb - R @ ca
    err = (A @ R.T + t) - B
    rmse = float(np.sqrt((err**2).sum(axis=1).mean()))
    return R, t, rmse


def register_curves(
    src_curve: np.ndarray, dst_curve: np.ndarray, n: int = 250
) -> tuple[np.ndarray, np.ndarray, float, bool]:
    """Rigid registration of two open curves describing the same spine.
    Both orientations of `src` are tried. Returns (R, t, rmse, reversed_flag)."""
    s = resample_polyline(src_curve, max(arc_length(src_curve)[-1] / (n - 1), 1e-6))
    d = resample_polyline(dst_curve, max(arc_length(dst_curve)[-1] / (n - 1), 1e-6))
    m = min(len(s), len(d))
    s = s[:m]
    d = d[:m]
    R1, t1, e1 = kabsch(s, d)
    R2, t2, e2 = kabsch(s[::-1], d)
    if e1 <= e2:
        return R1, t1, e1, False
    return R2, t2, e2, True


def icp_refine(
    src: np.ndarray,
    dst: np.ndarray,
    R0: np.ndarray,
    t0: np.ndarray,
    iters: int = 10,
    sample: int = 20000,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Point-to-point ICP refinement (rigid) of src onto dst from (R0,t0)."""
    from scipy.spatial import cKDTree

    rng = np.random.default_rng(seed)
    tree = cKDTree(dst)
    R, t = R0.copy(), t0.copy()
    if len(src) > sample:
        idx = rng.choice(len(src), sample, replace=False)
        S0 = src[idx]
    else:
        S0 = src
    rmse = np.inf
    for _ in range(iters):
        S = S0 @ R.T + t
        _, j = tree.query(S, k=1)
        R, t, rmse = kabsch(S0, dst[j])
    return R, t, float(rmse)


# ------------------------------------------------ radial / cylindrical coords


def radial_coords(
    points: np.ndarray, centerline: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Express points in tunnel-bore cylindrical coordinates about the
    centerline using parallel-transport frames. Returns (radius, s_axis, theta)."""
    from scipy.spatial import cKDTree

    T, N, B = parallel_transport_frames(centerline)
    s = arc_length(centerline)
    tree = cKDTree(centerline)
    _, j = tree.query(points, k=1)
    d = points - centerline[j]
    along = np.einsum("ij,ij->i", d, T[j])
    d_perp = d - along[:, None] * T[j]
    ncomp = np.einsum("ij,ij->i", d_perp, N[j])
    bcomp = np.einsum("ij,ij->i", d_perp, B[j])
    radius = np.hypot(ncomp, bcomp)
    theta = np.arctan2(bcomp, ncomp)
    return radius, s[j], theta


def _closest_point_on_triangle(P, A, B, C):
    """Vectorised closest point on triangle (Ericson). P,A,B,C are (M,3)."""
    AB = B - A
    AC = C - A
    AP = P - A
    d1 = np.einsum("ij,ij->i", AB, AP)
    d2 = np.einsum("ij,ij->i", AC, AP)
    BP = P - B
    d3 = np.einsum("ij,ij->i", AB, BP)
    d4 = np.einsum("ij,ij->i", AC, BP)
    CP = P - C
    d5 = np.einsum("ij,ij->i", AB, CP)
    d6 = np.einsum("ij,ij->i", AC, CP)
    va = d3 * d6 - d5 * d4
    vb = d5 * d2 - d1 * d6
    vc = d1 * d4 - d3 * d2
    denom = 1.0 / np.where((va + vb + vc) == 0, 1.0, (va + vb + vc))
    v = vb * denom
    w = vc * denom
    Q = A + v[:, None] * AB + w[:, None] * AC  # face region
    # vertex/edge regions override
    mA = (d1 <= 0) & (d2 <= 0)
    mB = (d3 >= 0) & (d4 <= d3)
    mC = (d6 >= 0) & (d5 <= d6)
    e_ab = (vc <= 0) & (d1 >= 0) & (d3 <= 0)
    e_ac = (vb <= 0) & (d2 >= 0) & (d6 <= 0)
    e_bc = (va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0)
    Q[e_ab] = (A + (np.clip(d1 / np.where((d1 - d3) == 0, 1.0, d1 - d3), 0, 1)[:, None]) * AB)[e_ab]
    Q[e_ac] = (A + (np.clip(d2 / np.where((d2 - d6) == 0, 1.0, d2 - d6), 0, 1)[:, None]) * AC)[e_ac]
    t_bc = np.clip(
        (d4 - d3) / np.where(((d4 - d3) - (d5 - d6)) == 0, 1.0, (d4 - d3) - (d5 - d6)), 0, 1
    )
    Q[e_bc] = (B + t_bc[:, None] * (C - B))[e_bc]
    Q[mA] = A[mA]
    Q[mB] = B[mB]
    Q[mC] = C[mC]
    return Q


# --- corrected exact point-to-triangle distance ---
def _seg_dist(P, A, B):
    AB = B - A
    t = np.einsum("ij,ij->i", P - A, AB) / np.maximum(np.einsum("ij,ij->i", AB, AB), 1e-20)
    t = np.clip(t, 0.0, 1.0)
    Q = A + t[:, None] * AB
    return np.linalg.norm(P - Q, axis=1)


def _pt_tri_dist(P, A, B, C):
    """Exact distance from points P to triangles (A,B,C); all (M,3)."""
    AB = B - A
    AC = C - A
    AP = P - A
    n = np.cross(AB, AC)
    nn = np.linalg.norm(n, axis=1)
    n_hat = n / np.where(nn[:, None] == 0, 1.0, nn[:, None])
    d00 = np.einsum("ij,ij->i", AB, AB)
    d01 = np.einsum("ij,ij->i", AB, AC)
    d11 = np.einsum("ij,ij->i", AC, AC)
    d20 = np.einsum("ij,ij->i", AP, AB)
    d21 = np.einsum("ij,ij->i", AP, AC)
    denom = d00 * d11 - d01 * d01
    denom = np.where(denom == 0, 1.0, denom)
    v = (d11 * d20 - d01 * d21) / denom
    w = (d00 * d21 - d01 * d20) / denom
    u = 1.0 - v - w
    inside = (u >= 0) & (v >= 0) & (w >= 0)
    plane_d = np.abs(np.einsum("ij,ij->i", AP, n_hat))
    d_face = np.where(inside, plane_d, np.inf)
    return np.minimum.reduce([d_face, _seg_dist(P, A, B), _seg_dist(P, B, C), _seg_dist(P, C, A)])


def point_to_mesh_distance(points, mesh, k=10, chunk=200000):
    """Exact point-to-mesh distance via KD-tree of triangle centroids + exact
    point-to-triangle over the k nearest candidate triangles. Returns (M,)."""
    from scipy.spatial import cKDTree

    tri = mesh.vertices[mesh.faces]
    cen = tri.mean(axis=1)
    tree = cKDTree(cen)
    A = tri[:, 0]
    B = tri[:, 1]
    C = tri[:, 2]
    out = np.empty(len(points))
    for lo in range(0, len(points), chunk):
        Pc = points[lo : lo + chunk]
        _, idx = tree.query(Pc, k=min(k, len(cen)))
        if idx.ndim == 1:
            idx = idx[:, None]
        best = np.full(len(Pc), np.inf)
        for j in range(idx.shape[1]):
            f = idx[:, j]
            best = np.minimum(best, _pt_tri_dist(Pc, A[f], B[f], C[f]))
        out[lo : lo + chunk] = best
    return out
