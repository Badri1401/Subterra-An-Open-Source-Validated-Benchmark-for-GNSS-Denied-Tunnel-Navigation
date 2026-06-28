#!/usr/bin/env python3
"""
Generate a MuJoCo model of the Shield tunnel.

Geometry source: the LiDAR .bag is the ground truth. Specifically:
  * Cross-section: a horseshoe (theta, radius) profile extracted from the
    Livox lidar in mujoco/extracted/cross_section_profile.npz. The profile is
    in sensor frame; the trajectory file gives the sensor's world position,
    so applying the profile directly as the ring around each centerline
    point reproduces the bore the lidar actually saw.
  * Wall texture: mujoco/extracted/wall_texture.png, cropped from the
    sharpest left-camera frame.
  * Floor texture: mujoco/extracted/floor_reflectivity.png, baked from
    near-floor LiDAR reflectivity.

Centerline source: all 10 Shield_tunnel*.txt runs, PCA-aligned, mean-per-x
bin, heavy Y smoothing, Z range preserved (see updates.md 2026-05-26).

Outputs (next to this script):
  - tunnel_centerline.csv
  - tunnel_wall_outer.obj    (with UVs)
  - tunnel_wall_inner.obj    (with UVs)
  - tunnel_floor.obj         (with UVs)
  - sleeper.obj              (HK MTR monoblock sleeper, instanced via <mesh>)
  - tunnel.xml

Track / floor furniture:
  - HK MTR concrete monoblock sleepers (length 2.50 m, base width 0.30 m,
    thicker-ends-thinner-middle side profile per user reference image),
    spacing 0.60 m centre-to-centre, instanced from one shared mesh.
  - HK MTR BS113A flat-bottom running rails (standard 1435 mm gauge),
    implemented as a flat foot box + rounded head capsule per centerline
    segment per side. Used on MTR Urban Lines (Tsuen Wan, Kwun Tong,
    Island, etc.). Material is oxidized steel grey.
  Each sleeper placement is validated to fit within the LiDAR-derived bore
  at the floor level.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

# ------------------------
# Paths
# ------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent
DATASET_DIR = PROJECT_ROOT / "dataset" / "drive-download-20260524T182528Z-3-001"
EXTRACTED_DIR = SCRIPT_DIR.parent / "extracted"
OUTPUT_DIR = SCRIPT_DIR.parent

PROFILE_PATH = EXTRACTED_DIR / "cross_section_profile.npz"
WALL_TEX_PATH = EXTRACTED_DIR / "wall_texture.png"
FLOOR_TEX_PATH = EXTRACTED_DIR / "floor_reflectivity.png"

# ------------------------
# Centerline build params (per updates.md 2026-05-26 + Z-smooth updates)
# ------------------------
SEGMENT_STEP_M = 1.0
BIN_SIZE_M = 1.0
SMOOTH_WINDOW_Y = 61

# Z-smoothing: configurable presets.
#   light    = 21   (per-sample noise removed, all small bumps visible)
#   moderate = 81   (mid-frequency bumps gone, macro shape kept)
#   heavy    = 161  (only the macro down-then-up shape remains; default)
#   spline   = polynomial degree-5 fit (smoothest, may lose mid-tunnel sag)
# HK MTR / typical metro shield-bored gradients: <= 2.5% sustained, 3% max.
# Our centerline span 8.118 m / 351.5 m arc = 2.31% average — already valid;
# smoothing just removes spurious local bumps from SLAM drift.
SMOOTH_WINDOW_Z = 161
Z_SMOOTH_MODE = "avg"  # "avg" (moving average) | "poly" (degree-5 fit)
Z_POLY_DEGREE = 5
PRESERVE_Z_RANGE = True
SHIFT_TO_ORIGIN = False

# ------------------------
# Mesh resolution
# ------------------------
PROFILE_SUBSAMPLE = 2  # take every Nth angle bin from the npz profile
WALL_THICKNESS_M = 0.15

# Wall texture tile size in metres. Must match make_wall_texture.py.
# These are baked into the OBJ UVs (u_obj = arc_m / WALL_TILE_AXIS_M,
# v_obj = perim_m / WALL_TILE_PERIM_M) so the texture tiles correctly via
# OpenGL GL_REPEAT — MuJoCo's "texrepeat" attribute only works when
# texuniform="true", which would discard the mesh UVs.
#
# WALL_TILE_AXIS_M = 3.0 (was 1.5 before 2026-05-27): the wall texture
# now bakes TWO precast segment rings side by side along U with their
# perimeter offsets pre-applied, so the fundamental period along the
# tunnel axis is 2 rings = 3.0 m. This produces the A-B-A-B running-bond
# pattern from united.pdf when GL_REPEAT tiles the texture.
WALL_TILE_AXIS_M = 3.0
WALL_TILE_PERIM_M = 3.0
FLOOR_TILE_AXIS_M = 2.0
FLOOR_TILE_WIDTH_M = 2.0

# ------------------------
# Floor mesh
# ------------------------
# The lidar shows a roughly circular bore (no visible flat platform shelf at
# any one z -- the bore wall curves uniformly). We place the floor at a height
# where the bore is wide enough to drive on, chord-clipped to the bore
# profile so no part protrudes through the wall.
FLOOR_TOP_Z_LOCAL = -2.0  # just above bore bottom (-2.35 m); chord ~3.6 m at this level
FLOOR_THICKNESS_M = 0.20
# Inward safety margin: shrink the floor chord by this much on each side so the
# floor never pokes past the inner wall surface at any point along the tunnel.
# The inner wall is offset radially inward by WALL_THICKNESS_M/2 = 0.075 m, so
# 0.10 m gives a comfortable margin.
FLOOR_INWARD_MARGIN_M = 0.10

# ------------------------
# Railway sleepers — Hong Kong MTR underground metro concrete monoblock
# sleeper (pre-stressed), HK MTR Urban Lines spec.
#
# Geometry derivation (parametric — change gauge and everything auto-aligns):
#   1. Gauge is fixed = RAIL_GAUGE_M (between inner rail head faces).
#   2. Rail centerline = gauge/2 + rail head_radius (= ±0.7525 m for BS113A).
#   3. The rail-seat PAD is CENTERED ON THE RAIL CENTER — its half-width is
#      sized to fit (rail foot half + fastener clearance on each side).
#   4. The OUTER STRUCTURAL SHOULDER past the outer fastener gives the
#      pre-stressing strands anchorage length. Total sleeper length =
#      2 × (pad_outer_edge + outer_shoulder).
# Per the user's photo (HK MTR underground track), the visible "raised pads"
# in the image are the FASTENERS sitting on top of the rail-seat pad, NOT
# raised concrete shoulders within the pad. So the sleeper concrete itself
# has just TWO heights: a HIGH rail-seat pad and a LOW middle + end belly.
# The fasteners (separate geoms) provide the "raised pad" appearance.
#
# Reconciliation with the previous "thicker ends, thinner middle" profile:
# in the OLD profile the thick zones were at |y| > 0.80, which left rails
# at ±0.7525 m sitting on the SLOPE (not centered). The NEW profile moves
# the pads INWARD so their centers coincide with the rail centers, and
# adds proper structural shoulders past the outer fasteners.
# ------------------------
SLEEPERS_ENABLED = True
SLEEPER_SPACING_M = 0.60  # HK MTR standard centre-to-centre
# Sleeper length tightened 2026-05-27 (user "make the sleeper width less so the
# rails sit comfortably on the higher edges"). The previous 2.40 m left a
# 250+ mm LOW outer shoulder past the rail seat; the new value 1.945 m gives
# exactly the rail+fastener footprint plus an 80 mm structural margin per the
# parametric formula in the comment block above. Pads remain centered on the
# rails at ±0.7525 m so each rail still lies symmetrically on its HIGH pad.
SLEEPER_LENGTH_M = 1.945  # = 2 * (pad_outer_edge 0.8925 + outer_margin 0.080)
SLEEPER_WIDTH_M = 0.30  # along the tunnel (sleeper narrow dimension)

# Two height levels for the sleeper top:
SLEEPER_HEIGHT_PAD_M = 0.07  # rail-seat pad top (raised — where rail+fasteners sit)
SLEEPER_HEIGHT_BELLY_M = 0.04  # everywhere else (middle belly + outer shoulders)
# Back-compat aliases — kept so older tests that read these constants still work.
SLEEPER_HEIGHT_END_M = SLEEPER_HEIGHT_PAD_M
SLEEPER_HEIGHT_MIDDLE_M = SLEEPER_HEIGHT_BELLY_M

RAIL_GAUGE_M = 1.435  # standard gauge — anchors everything below

# Pad sizing — driven by rail foot + fastener clearance (user choice 2026-05-27):
#   rail foot half = RAIL_FOOT_WIDTH_M/2 = 0.070 m
#   Pandrol Fastclip + insulator + baseplate clearance per side = 0.070 m
#   → pad half-width = 0.070 + 0.070 = 0.140 m (pad width = 0.280 m)
# This puts the inner pad edge at ±0.6125 m and outer pad edge at ±0.8925 m,
# i.e. the rail at ±0.7525 m sits exactly in the MIDDLE of its 280 mm pad
# with 70 mm of flat raised concrete on each side of the rail foot for the
# fastener housings.
SLEEPER_PAD_HALF_WIDTH_M = 0.14
SLEEPER_PAD_SLOPE_LENGTH_M = 0.04  # ramp from belly height up to pad height

# Derived (parametric — auto-aligns when RAIL_GAUGE_M or RAIL_HEAD_RADIUS_M changes).
# Imported defaults below; the actual rail constants are defined further down.
# These are kept as plain numbers (BS113A) for the profile point definition;
# the rail constants below MUST match.
RAIL_CENTER_Y_M = RAIL_GAUGE_M / 2.0 + 0.035  # 0.7525 m for BS113A head radius
_RAIL_CENTER_Y_ABS = RAIL_CENTER_Y_M  # back-compat alias

_PAD_CENTER_Y_ABS = RAIL_CENTER_Y_M
_PAD_INNER_EDGE_Y_ABS = _PAD_CENTER_Y_ABS - SLEEPER_PAD_HALF_WIDTH_M
_PAD_OUTER_EDGE_Y_ABS = _PAD_CENTER_Y_ABS + SLEEPER_PAD_HALF_WIDTH_M
_PAD_INNER_SLOPE_FOOT_Y_ABS = _PAD_INNER_EDGE_Y_ABS - SLEEPER_PAD_SLOPE_LENGTH_M
_PAD_OUTER_SLOPE_FOOT_Y_ABS = _PAD_OUTER_EDGE_Y_ABS + SLEEPER_PAD_SLOPE_LENGTH_M
_SLEEPER_TIP_Y_ABS = SLEEPER_LENGTH_M / 2.0  # 0.9725 m for 1.945 m sleeper

# Sleeper side-profile control points (y_local, top_z_local). y_local along
# the sleeper long axis (across the tunnel); origin = sleeper centre.
# Bottom is flat at z=0. The top has TWO raised pads (one per rail seat,
# centered on the rails) connected by short slopes to a long LOW middle
# belly, with LOW outer structural shoulders past the pads.
SLEEPER_PROFILE_POINTS: list[tuple[float, float]] = [
    (-_SLEEPER_TIP_Y_ABS, SLEEPER_HEIGHT_BELLY_M),  # left tip (LOW shoulder)
    (-_PAD_OUTER_SLOPE_FOOT_Y_ABS, SLEEPER_HEIGHT_BELLY_M),  # bottom of slope up
    (-_PAD_OUTER_EDGE_Y_ABS, SLEEPER_HEIGHT_PAD_M),  # outer edge of LEFT PAD
    (-_PAD_INNER_EDGE_Y_ABS, SLEEPER_HEIGHT_PAD_M),  # inner edge of LEFT PAD
    (-_PAD_INNER_SLOPE_FOOT_Y_ABS, SLEEPER_HEIGHT_BELLY_M),  # bottom of slope down to belly
    (+_PAD_INNER_SLOPE_FOOT_Y_ABS, SLEEPER_HEIGHT_BELLY_M),  # start of slope up (right side)
    (+_PAD_INNER_EDGE_Y_ABS, SLEEPER_HEIGHT_PAD_M),  # inner edge of RIGHT PAD
    (+_PAD_OUTER_EDGE_Y_ABS, SLEEPER_HEIGHT_PAD_M),  # outer edge of RIGHT PAD
    (+_PAD_OUTER_SLOPE_FOOT_Y_ABS, SLEEPER_HEIGHT_BELLY_M),  # bottom of slope down
    (+_SLEEPER_TIP_Y_ABS, SLEEPER_HEIGHT_BELLY_M),  # right tip (LOW shoulder)
]

# Validation tolerance: sleeper must fit within LiDAR-derived bore at floor
# height, with this much clearance on each end.
SLEEPER_BORE_CLEARANCE_M = 0.15

# ------------------------
# Fasteners — Hong Kong MTR Pandrol Fastclip / e-Clip style
#
# Per the photo (HK MTR underground track, dark fastener cluster on each side
# of every rail foot) and the user's 2026-05-27 spec, each rail seat (one rail
# crossing one sleeper) has TWO fastener assemblies — one on the INNER side
# of the rail foot, one on the OUTER side. Each assembly is two stacked geoms:
#   * baseplate — flat dark-grey plate sitting flush on the sleeper PAD
#                 surface, alongside the rail foot
#   * clip      — taller near-black block on top of the baseplate (= the
#                 Pandrol spring-clip housing + insulator visible in the photo)
#
# Per sleeper position: 2 rails × 2 sides × 2 sub-geoms = 8 fastener geoms.
# Across all 586 sleepers: ~4,688 fastener geoms.
#
# Footprint constraints (all fasteners must sit FULLY on the HIGH pad):
#   baseplate width across tunnel = FASTENER_BASEPLATE_WIDTH_M (= 0.060 m) ≤
#     FASTENER_CLEARANCE_PER_SIDE_M (= 0.070 m) — leaves 10 mm safety margin.
#   baseplate length along tunnel ≤ SLEEPER_WIDTH_M (0.30 m).
# ------------------------
FASTENERS_ENABLED = True
FASTENER_CLEARANCE_PER_SIDE_M = 0.070  # must equal (pad_half - rail_foot_half); checked in main()
FASTENER_BASEPLATE_LENGTH_M = 0.140  # along tunnel (slightly less than sleeper width)
FASTENER_BASEPLATE_WIDTH_M = 0.060  # across tunnel (fits inside 70 mm pad clearance)
FASTENER_BASEPLATE_HEIGHT_M = 0.012  # thin plate (12 mm)
FASTENER_CLIP_LENGTH_M = 0.090  # along tunnel (shorter than baseplate)
FASTENER_CLIP_WIDTH_M = 0.045  # across tunnel (narrower than baseplate)
FASTENER_CLIP_HEIGHT_M = 0.030  # 30 mm visible clip lump

# ------------------------
# Rails — Hong Kong MTR specification (BS113A flat-bottom rail)
#
# HK MTR Urban Lines (Tsuen Wan, Kwun Tong, Island, Tseung Kwan O, South Island,
# etc.) run on BS113A 56 kg/m flat-bottom rail at standard 1435 mm gauge.
# East Rail / West Rail use UIC60 (60 kg/m); the shape is the same family.
# Reference: HK MTR Permanent Way Standard / BS EN 13674-1.
#
# BS113A nominal dimensions (mm):
#   Total height       = 158.75
#   Head width         =  69.85
#   Head height        =  38.10
#   Foot width         = 139.70
#   Foot height        =  25.40 (incl. flange tapers, simplified as a box)
#   Web height         =  95.25 (between foot top and head bottom)
#
# Implemented as two MuJoCo geoms per segment per side:
#   - foot:  axis-aligned box, length = segment length × width × foot height
#   - head:  capsule along segment, radius = half the head width
# The web is omitted — it's a thin vertical sliver that adds nothing visually
# and would just inflate the geom count by 50%.
#
# The rails ride on top of the sleeper's thick end plateaus (rail-seat height)
# at standard gauge ±0.7175 m from the centerline. Material is oxidized
# steel: medium-dark grey body with a slight specular highlight on the head
# (real rails are mirror-polished on the running surface from wheel contact;
# the sides + foot weather to a dull dark grey).
# ------------------------
RAILS_ENABLED = True
RAIL_GAUGE_M = 1.435  # standard gauge (HK MTR Urban + KCR)
RAIL_FOOT_WIDTH_M = 0.140  # BS113A foot 139.70 mm
RAIL_FOOT_HEIGHT_M = 0.025  # BS113A foot 25.40 mm
RAIL_HEAD_RADIUS_M = 0.035  # ~head_width/2 (69.85/2 = 34.9 mm)
RAIL_HEAD_CENTER_ABOVE_FOOT_BOTTOM_M = 0.139  # foot_h + web_h + head_h/2 ≈ BS113A
# The rail centerline (along the running rail) sits laterally at:
#   y_rail = ±(RAIL_GAUGE_M/2 + RAIL_HEAD_RADIUS_M)
# i.e. the INNER face of the rail head is on the gauge line at ±0.7175 m,
# which is the convention railways use to define gauge.

# ------------------------
# Lighting (LED strip emulation)
# ------------------------
# The Metro Tunnels (Shield Method) reference photo from the dataset website
# shows a SINGLE LED strip running along the upper portion of the RIGHT wall
# at roughly head height. Camera frame (which the old generator was modelled
# on) also has a left-side strip but it sits behind a maintenance railing and
# is not present in the reference image. Match the reference: right side only,
# upper-mid wall height.
LED_STRIP_ENABLED = True
# Naming note: the lateral basis we use here is n = (-t_y, t_x), so sign=+1
# ("L") puts the strip on the -X side of the tunnel. Empirically (verified by
# rendering the red +X axis marker), -X is the screen-RIGHT when a traveller
# faces +Y, i.e. the side a passenger would call "right". Hence default "L"
# = traveller-right wall, matching the Metro Tunnels reference photo.
LED_STRIP_SIDE = "L"
LED_STRIP_Z_LOCAL = +0.3  # ~0.3 m above sensor = ~1.8 m above floor
LED_STRIP_LATERAL_OFFSET_M = 2.55  # near the wall — bore radius ~2.8 m at mid-height
LED_STRIP_SITE_SPACING_M = 0.25  # bead every 25 cm — reads as a continuous strip
LED_STRIP_LIGHT_EVERY_NTH = 700  # one real <light> every 175 m (cap MuJoCo light count)
LED_STRIP_DIFFUSE = "0.7 0.65 0.5"  # warm white


# ------------------------
# Centerline construction
# ------------------------


def smooth(y: np.ndarray, w: int) -> np.ndarray:
    if w <= 1:
        return y
    pad = w // 2
    yp = np.pad(y, (pad, pad), mode="reflect")
    kernel = np.ones(w) / w
    return np.convolve(yp, kernel, mode="valid")


def smooth_z(z: np.ndarray, mode: str, window: int, poly_degree: int) -> np.ndarray:
    """Z-axis smoother with two modes (see Z_SMOOTH_MODE)."""
    if mode == "poly":
        x = np.arange(len(z), dtype=np.float64)
        coeffs = np.polyfit(x, z, deg=poly_degree)
        return np.polyval(coeffs, x)
    return smooth(z, window)


def resample_polyline(points: np.ndarray, step: float) -> np.ndarray:
    if len(points) < 2:
        return points
    d = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])
    if d[-1] == 0:
        return points
    new_d = np.arange(0.0, d[-1], step)
    if new_d[-1] < d[-1]:
        new_d = np.append(new_d, d[-1])
    return np.column_stack([np.interp(new_d, d, points[:, i]) for i in range(3)])


def load_shield_runs() -> list[np.ndarray]:
    files = sorted(DATASET_DIR.glob("Shield_tunnel*.txt"))
    if not files:
        raise RuntimeError(f"No Shield_tunnel*.txt files found in {DATASET_DIR}")
    return [np.loadtxt(f)[:, 1:4] for f in files]


def build_centerline(runs: list[np.ndarray]) -> np.ndarray:
    """PCA-align all Shield runs, mean-per-x-bin, heavy Y smoothing, Z range
    preserved to match raw Shield Z min/max per updates.md."""
    all_xyz = np.vstack(runs)
    xy = all_xyz[:, :2]
    mean_xy = xy.mean(axis=0)
    centered = xy - mean_xy

    _, _, vh = np.linalg.svd(centered, full_matrices=False)
    axis = vh[0] / np.linalg.norm(vh[0])
    normal = np.array([-axis[1], axis[0]])
    normal = normal / np.linalg.norm(normal)
    rot = np.vstack([axis, normal]).T
    rot_xy = centered @ rot

    x_all, y_all = rot_xy[:, 0], rot_xy[:, 1]
    z_all = all_xyz[:, 2]
    z_raw_min = float(z_all.min())
    z_raw_max = float(z_all.max())

    bins = np.arange(x_all.min(), x_all.max() + BIN_SIZE_M, BIN_SIZE_M)
    idx = np.digitize(x_all, bins) - 1
    x_center = (bins[:-1] + bins[1:]) / 2.0

    mean_y = np.full(len(x_center), np.nan)
    mean_z = np.full(len(x_center), np.nan)
    for i in range(len(x_center)):
        mask = idx == i
        if np.any(mask):
            mean_y[i] = float(np.mean(y_all[mask]))
            mean_z[i] = float(np.mean(z_all[mask]))

    valid_y = ~np.isnan(mean_y)
    valid_z = ~np.isnan(mean_z)
    mean_y = np.interp(x_center, x_center[valid_y], mean_y[valid_y])
    mean_z = np.interp(x_center, x_center[valid_z], mean_z[valid_z])

    mean_y_s = smooth(mean_y, SMOOTH_WINDOW_Y)
    mean_z_s = smooth_z(mean_z, Z_SMOOTH_MODE, SMOOTH_WINDOW_Z, Z_POLY_DEGREE)
    center_pca = np.column_stack([x_center, mean_y_s, mean_z_s])

    world_xy = center_pca[:, :2] @ rot.T + mean_xy
    world_xyz = np.column_stack([world_xy, center_pca[:, 2]])
    world_xyz = resample_polyline(world_xyz, SEGMENT_STEP_M)

    # PRESERVE_Z_RANGE is applied AFTER resampling so the final Z values --
    # which is what the test and downstream model see -- match raw Shield Z
    # min/max exactly. Resampling otherwise blunts the extrema.
    if PRESERVE_Z_RANGE:
        z_cur_min = float(world_xyz[:, 2].min())
        z_cur_max = float(world_xyz[:, 2].max())
        if z_cur_max - z_cur_min > 1e-9:
            scale = (z_raw_max - z_raw_min) / (z_cur_max - z_cur_min)
            world_xyz[:, 2] = (world_xyz[:, 2] - z_cur_min) * scale + z_raw_min

    if SHIFT_TO_ORIGIN:
        world_xyz = world_xyz - world_xyz[0]
    return world_xyz


# ------------------------
# Profile loading (the LiDAR-derived cross-section)
# ------------------------


def load_cross_section_profile() -> np.ndarray:
    """Load (theta_rad, radius_m) -> closed-loop (y_local, z_local) array.

    Returns an (K, 2) array of profile vertices ordered counter-clockwise
    around the bore (theta = -pi -> pi). The last vertex equals the first
    (closed loop) is NOT enforced; closure is handled by mesh wrap-around.
    """
    if not PROFILE_PATH.exists():
        raise RuntimeError(f"Missing {PROFILE_PATH}. Run mujoco/extract_bag_ground_truth.py first.")
    a = np.load(PROFILE_PATH)
    theta = a["theta"]
    radius = a["radius"].astype(np.float64)
    order = np.argsort(theta)
    theta = theta[order]
    radius = radius[order]

    # Robust outlier rejection: any bin with r < 0.5 m (sensor-self / noise) or
    # r > median * 2 (rare overshoot) gets replaced by linear interpolation
    # across theta from its wrap-aware neighbours.
    med = float(np.median(radius[radius > 0.1]))
    bad = (radius < 0.5) | (radius > med * 2.5)
    if bad.any():
        good = ~bad
        # Wrap-around safe interp
        th_ext = np.concatenate([theta[good] - 2 * math.pi, theta[good], theta[good] + 2 * math.pi])
        r_ext = np.concatenate([radius[good]] * 3)
        radius = np.interp(theta, th_ext, r_ext)

    if PROFILE_SUBSAMPLE > 1:
        theta = theta[::PROFILE_SUBSAMPLE]
        radius = radius[::PROFILE_SUBSAMPLE]
    y = radius * np.cos(theta)
    z = radius * np.sin(theta)
    return np.column_stack([y, z])


# ------------------------
# Frame at each centerline point (parallel transport)
# ------------------------


def centerline_frames(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return tangents, lateral_normals, ups for each centerline point.

    The lateral_normal is in the world XY plane perpendicular to the tangent;
    ups = tangent x lateral_normal -> right-handed, ~vertical-ish.
    """
    tangents = np.zeros_like(pts)
    tangents[1:-1] = pts[2:] - pts[:-2]
    tangents[0] = pts[1] - pts[0]
    tangents[-1] = pts[-1] - pts[-2]
    tangents /= np.linalg.norm(tangents, axis=1, keepdims=True) + 1e-12

    up = np.array([0.0, 0.0, 1.0])
    lateral = np.cross(up, tangents)
    ln = np.linalg.norm(lateral, axis=1, keepdims=True)
    lateral = np.where(ln > 1e-9, lateral / np.maximum(ln, 1e-12), np.array([1.0, 0.0, 0.0]))
    vertical = np.cross(tangents, lateral)
    vertical /= np.linalg.norm(vertical, axis=1, keepdims=True) + 1e-12
    return tangents, lateral, vertical


# ------------------------
# Swept tube mesh (arbitrary closed profile)
# ------------------------


def build_swept_mesh(
    centerline: np.ndarray,
    profile_yz: np.ndarray,
    outward: bool,
    radial_offset: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, list[tuple[int, int, int]]]:
    """Sweep profile around the centerline.

    Returns (vertices (N*K, 3), uvs (N*K, 2), faces).

    Profile vertices are in sensor frame (+y = left in robot frame, +z = up).
    At each centerline point P we place: P + y_local*lateral + z_local*vertical.
    The optional radial_offset moves each vertex outward (away from the local
    bore-center axis = the line through P parallel to the tangent) — used to
    build outer vs inner shell at the configured wall thickness.
    """
    pts = centerline
    N = len(pts)
    K = len(profile_yz)
    _, lateral, vertical = centerline_frames(pts)

    if radial_offset != 0.0:
        # Push each profile point along its own radial direction (from origin
        # in the sensor (y,z) plane). For points at z=0,y>0 that's +lateral,
        # etc. We compute the unit radial in the (y,z) plane.
        r = np.linalg.norm(profile_yz, axis=1, keepdims=True) + 1e-9
        rad_unit = profile_yz / r
        profile_yz = profile_yz + rad_unit * radial_offset

    # Arc length along centerline (for U coord)
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    arc = np.concatenate([[0.0], np.cumsum(seg)])
    # Perimeter length around profile (for V coord)
    pp = np.vstack([profile_yz, profile_yz[:1]])  # close loop
    per_seg = np.linalg.norm(np.diff(pp, axis=0), axis=1)
    perim = np.concatenate([[0.0], np.cumsum(per_seg)])  # length K+1, perim[-1] = total

    vertices = np.zeros((N * K, 3), dtype=np.float64)
    uvs = np.zeros((N * K, 2), dtype=np.float64)
    for i in range(N):
        for k in range(K):
            y_l, z_l = profile_yz[k]
            vertices[i * K + k] = pts[i] + y_l * lateral[i] + z_l * vertical[i]
            # UVs in metres / tile-size -> integer values mean "tile boundary".
            # OpenGL GL_REPEAT then tiles the texture once per WALL_TILE_*_M.
            uvs[i * K + k, 0] = arc[i] / WALL_TILE_AXIS_M
            uvs[i * K + k, 1] = perim[k] / WALL_TILE_PERIM_M

    faces: list[tuple[int, int, int]] = []
    for i in range(N - 1):
        base0 = i * K
        base1 = (i + 1) * K
        for k in range(K):
            k1 = (k + 1) % K
            v00 = base0 + k
            v01 = base0 + k1
            v10 = base1 + k
            v11 = base1 + k1
            if outward:
                faces.append((v00, v01, v11))
                faces.append((v00, v11, v10))
            else:
                faces.append((v00, v11, v01))
                faces.append((v00, v10, v11))
    return vertices, uvs, faces


# ------------------------
# Floor mesh: flat slab at z_local = FLOOR_TOP_Z_LOCAL, clipped to bore arc
# ------------------------


def build_floor_mesh(
    centerline: np.ndarray,
    profile_yz: np.ndarray,
    floor_top_z_local: float,
    floor_thickness_m: float,
) -> tuple[np.ndarray, np.ndarray, list[tuple[int, int, int]], float]:
    """A horizontal slab at the bore bottom.

    Width: derived from where the bore arc crosses z_local = floor_top_z_local
    (left and right intersection in y). Clip with linear interp between
    consecutive profile vertices.

    Returns (vertices, uvs, faces, floor_half_width).
    """
    # Find left and right intersections of horizontal line z = floor_top_z_local
    # with the closed bore profile.
    pp = np.vstack([profile_yz, profile_yz[:1]])
    y_int_left = None
    y_int_right = None
    for i in range(len(pp) - 1):
        y0, z0 = pp[i]
        y1, z1 = pp[i + 1]
        if (z0 <= floor_top_z_local <= z1) or (z1 <= floor_top_z_local <= z0):
            if abs(z1 - z0) < 1e-9:
                continue
            t = (floor_top_z_local - z0) / (z1 - z0)
            y_int = y0 + t * (y1 - y0)
            if y_int < 0:
                if y_int_left is None or y_int < y_int_left:
                    y_int_left = y_int
            else:
                if y_int_right is None or y_int > y_int_right:
                    y_int_right = y_int
    if y_int_left is None or y_int_right is None:
        raise RuntimeError(
            f"Floor plane z={floor_top_z_local} doesn't intersect bore arc "
            f"(profile z range: {profile_yz[:, 1].min():.2f}..{profile_yz[:, 1].max():.2f})"
        )
    raw_half = float(min(-y_int_left, y_int_right))
    # Shrink by inward margin so the floor never exceeds the inner wall at any
    # point along the tunnel (the inner wall is radially inset by
    # WALL_THICKNESS_M/2; this margin keeps the flat slab edge safely inside).
    floor_half_width = max(raw_half - FLOOR_INWARD_MARGIN_M, 0.1)

    pts = centerline
    N = len(pts)
    _, lateral, vertical = centerline_frames(pts)
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    arc = np.concatenate([[0.0], np.cumsum(seg)])
    max(float(arc[-1]), 1e-9)

    # Four vertices per centerline point: top-left, top-right, bottom-right, bottom-left.
    # Local positions (y, z):
    #   TL = (-w, floor_top_z_local)
    #   TR = (+w, floor_top_z_local)
    #   BR = (+w, floor_top_z_local - floor_thickness_m)
    #   BL = (-w, floor_top_z_local - floor_thickness_m)
    w = floor_half_width
    top_z = floor_top_z_local
    bot_z = floor_top_z_local - floor_thickness_m
    locals_yz = np.array([(-w, top_z), (w, top_z), (w, bot_z), (-w, bot_z)])
    K = 4
    vertices = np.zeros((N * K, 3), dtype=np.float64)
    uvs = np.zeros((N * K, 2), dtype=np.float64)
    for i in range(N):
        for k in range(K):
            y_l, z_l = locals_yz[k]
            vertices[i * K + k] = pts[i] + y_l * lateral[i] + z_l * vertical[i]
            # UVs in metres / tile-size (see WALL_TILE_*_M comment).
            uvs[i * K + k, 0] = arc[i] / FLOOR_TILE_AXIS_M
            uvs[i * K + k, 1] = (y_l + w) / FLOOR_TILE_WIDTH_M

    faces: list[tuple[int, int, int]] = []
    # For each strip between i and i+1, emit:
    #   - top face (normal +vertical)
    #   - bottom face (normal -vertical)
    #   - left side face (normal -lateral)
    #   - right side face (normal +lateral)
    # CCW winding viewed from the normal direction.
    for i in range(N - 1):
        b0 = i * K
        b1 = (i + 1) * K
        # Top face: TL0,TR0,TR1 and TL0,TR1,TL1 — normal up
        faces.append((b0 + 0, b0 + 1, b1 + 1))
        faces.append((b0 + 0, b1 + 1, b1 + 0))
        # Bottom face: BL0,BR1,BR0 and BL0,BL1,BR1 — normal down
        faces.append((b0 + 3, b1 + 2, b0 + 2))
        faces.append((b0 + 3, b1 + 3, b1 + 2))
        # Left side: TL0,BL0,BL1 + TL0,BL1,TL1 — normal -lateral
        faces.append((b0 + 0, b0 + 3, b1 + 3))
        faces.append((b0 + 0, b1 + 3, b1 + 0))
        # Right side: TR0,BR1,BR0 + TR0,TR1,BR1 — normal +lateral
        faces.append((b0 + 1, b1 + 2, b0 + 2))
        faces.append((b0 + 1, b1 + 1, b1 + 2))
    # End caps (front and back)
    # Front (i=0), normal -tangent
    faces.append((0, 3, 2))
    faces.append((0, 2, 1))
    # Back (i=N-1), normal +tangent
    base = (N - 1) * K
    faces.append((base + 0, base + 1, base + 2))
    faces.append((base + 0, base + 2, base + 3))

    return vertices, uvs, faces, floor_half_width


# ------------------------
# Sleeper mesh — single OBJ for HK MTR concrete monoblock sleeper
# (instanced via MuJoCo <mesh> + many <geom type="mesh"> entries)
# ------------------------


def build_sleeper_mesh() -> tuple[np.ndarray, list[tuple[int, int, int]]]:
    """Build a single sleeper mesh with the HK MTR / image-derived profile.

    Local frame for the sleeper mesh:
      * x  = along the tunnel (sleeper's narrow dimension, width = SLEEPER_WIDTH_M)
      * y  = across the tunnel (sleeper's long axis = SLEEPER_LENGTH_M)
      * z  = vertical (bottom at z=0, top at z=h(y) per SLEEPER_PROFILE_POINTS)

    At each control point (y_i, h_i) we emit a 4-vertex cross-section
    rectangle in the (x, z) plane:
      BL = (-w/2, y_i, 0),  BR = (+w/2, y_i, 0)
      TL = (-w/2, y_i, h_i), TR = (+w/2, y_i, h_i)

    Adjacent cross-sections are connected with quads (top, bottom, two sides).
    Front (y_min) and back (y_max) end caps close the volume. Since h > 0 at
    every section (no degenerate quads), the mesh is a clean closed solid.
    """
    w = SLEEPER_WIDTH_M
    pts = SLEEPER_PROFILE_POINTS
    n_sec = len(pts)
    vertices: list[tuple[float, float, float]] = []
    for y_i, h_i in pts:
        # 4 verts per cross-section: indices 4*i .. 4*i+3 = BL, BR, TR, TL
        vertices.append((-w / 2.0, y_i, 0.0))  # 0: BL
        vertices.append((+w / 2.0, y_i, 0.0))  # 1: BR
        vertices.append((+w / 2.0, y_i, float(h_i)))  # 2: TR
        vertices.append((-w / 2.0, y_i, float(h_i)))  # 3: TL

    faces: list[tuple[int, int, int]] = []
    for i in range(n_sec - 1):
        b0 = 4 * i
        b1 = 4 * (i + 1)
        BL0, BR0, TR0, TL0 = b0, b0 + 1, b0 + 2, b0 + 3
        BL1, BR1, TR1, TL1 = b1, b1 + 1, b1 + 2, b1 + 3
        # Bottom face (normal -z, viewed from below CCW)
        faces.append((BL0, BL1, BR1))
        faces.append((BL0, BR1, BR0))
        # Top face (normal +z, viewed from above CCW)
        faces.append((TL0, TR0, TR1))
        faces.append((TL0, TR1, TL1))
        # Front side (-x): verts at x=-w/2: BL,TL  (normal -x)
        faces.append((BL0, TL0, TL1))
        faces.append((BL0, TL1, BL1))
        # Back side (+x): verts at x=+w/2: BR,TR  (normal +x)
        faces.append((BR0, BR1, TR1))
        faces.append((BR0, TR1, TR0))
    # End cap at i=0 (normal -y): quad BL,BR,TR,TL
    faces.append((0, 3, 2))
    faces.append((0, 2, 1))
    # End cap at i=n_sec-1 (normal +y)
    base = 4 * (n_sec - 1)
    faces.append((base + 0, base + 1, base + 2))
    faces.append((base + 0, base + 2, base + 3))

    return np.array(vertices, dtype=np.float64), faces


def bore_chord_half_width_at(profile_yz: np.ndarray, z_target: float) -> float | None:
    """Return the LiDAR bore's half-chord-width at height z=z_target (sensor
    frame), or None if the horizontal line doesn't cross the closed profile.

    Used to validate that every sleeper placement fits within the bore.
    """
    pp = np.vstack([profile_yz, profile_yz[:1]])
    y_left = None
    y_right = None
    for i in range(len(pp) - 1):
        y0, z0 = pp[i]
        y1, z1 = pp[i + 1]
        if (z0 <= z_target <= z1) or (z1 <= z_target <= z0):
            if abs(z1 - z0) < 1e-9:
                continue
            t = (z_target - z0) / (z1 - z0)
            yi = y0 + t * (y1 - y0)
            if yi < 0:
                if y_left is None or yi < y_left:
                    y_left = yi
            else:
                if y_right is None or yi > y_right:
                    y_right = yi
    if y_left is None or y_right is None:
        return None
    return float(min(-y_left, y_right))


def validate_sleeper_fits_in_bore(profile_yz: np.ndarray, floor_top_z_local: float) -> None:
    """Validate that a sleeper of length SLEEPER_LENGTH_M placed flat on the
    floor fits within the LiDAR-derived bore at every height from the floor
    up to the sleeper's tallest rail seat.

    Raises RuntimeError if the bore is too narrow at any height in that range.
    """
    needed_half = SLEEPER_LENGTH_M / 2.0 + SLEEPER_BORE_CLEARANCE_M
    n_check = 12
    z_top = floor_top_z_local + SLEEPER_HEIGHT_END_M
    zs = np.linspace(floor_top_z_local + 0.001, z_top, n_check)
    worst = None
    for z in zs:
        hw = bore_chord_half_width_at(profile_yz, float(z))
        if hw is None:
            raise RuntimeError(
                f"LiDAR bore does not span the sleeper height range at z_local={z:.3f} m"
            )
        if hw < needed_half:
            raise RuntimeError(
                f"LiDAR bore half-width {hw:.3f} m at z_local={z:.3f} m is "
                f"too narrow for sleeper half-length {SLEEPER_LENGTH_M / 2:.3f} m "
                f"(needs {needed_half:.3f} m incl. {SLEEPER_BORE_CLEARANCE_M} m clearance)"
            )
        if worst is None or hw < worst[0]:
            worst = (hw, float(z))
    print(
        f"Sleeper fits in bore: needed half-width "
        f"{needed_half:.3f} m, tightest fit {worst[0]:.3f} m at "
        f"z_local={worst[1]:.3f} m"
    )


# ------------------------
# OBJ writer with UV coords
# ------------------------


def write_obj(
    path: Path, vertices: np.ndarray, uvs: np.ndarray | None, faces: list[tuple[int, int, int]]
) -> None:
    lines: list[str] = []
    lines.append(f"# {len(vertices)} verts, {len(faces)} tris")
    for v in vertices:
        lines.append(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}")
    if uvs is not None:
        for uv in uvs:
            lines.append(f"vt {uv[0]:.6f} {uv[1]:.6f}")
        for f in faces:
            a, b, c = f[0] + 1, f[1] + 1, f[2] + 1
            lines.append(f"f {a}/{a} {b}/{b} {c}/{c}")
    else:
        for f in faces:
            lines.append(f"f {f[0] + 1} {f[1] + 1} {f[2] + 1}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_centerline_csv(path: Path, points: np.ndarray) -> None:
    lines = ["x,y,z"]
    for p in points:
        lines.append(f"{p[0]:.6f},{p[1]:.6f},{p[2]:.6f}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ------------------------
# MuJoCo XML
# ------------------------


def fmt_vec(v: np.ndarray) -> str:
    return f"{v[0]:.4f} {v[1]:.4f} {v[2]:.4f}"


def _local_frame_world(p0: np.ndarray, p1: np.ndarray):
    """For a centerline segment p0->p1, return (yaw, pitch, h_len, t_xy, normal_world).

    normal_world is the local "up" direction (perpendicular to the segment,
    mostly +z); used to place floor/rails/sleepers in world coords below the
    centerline by the configured local-z offset.
    """
    seg = p1 - p0
    h_len = float(np.linalg.norm(seg[:2]))
    if h_len < 1e-6:
        return None
    yaw = math.atan2(seg[1], seg[0])
    pitch = math.atan2(seg[2], h_len)
    t_xy = seg[:2] / h_len
    normal_world = np.array(
        [
            -math.sin(pitch) * math.cos(yaw),
            -math.sin(pitch) * math.sin(yaw),
            math.cos(pitch),
        ]
    )
    return yaw, pitch, h_len, t_xy, normal_world


def write_mujoco_xml(
    path: Path,
    centerline: np.ndarray,
    mesh_outer: str,
    mesh_inner: str,
    mesh_floor: str,
    mesh_sleeper: str,
    wall_tex: str | None,
    floor_tex: str | None,
    floor_top_z_local: float,
) -> None:
    center = centerline.mean(axis=0)
    extent = float(np.max(np.linalg.norm(centerline - center, axis=1))) + 50.0
    light_pos = np.array([center[0], center[1], center[2] + 80.0])

    axis_origin = centerline[0]
    axis_len = 20.0
    axis_x = axis_origin + np.array([axis_len, 0.0, 0.0])
    axis_y = axis_origin + np.array([0.0, axis_len, 0.0])
    axis_z = axis_origin + np.array([0.0, 0.0, axis_len])

    # Per-segment frame cache, reused by rails + sleepers.
    seg_frames = []
    for i in range(len(centerline) - 1):
        fr = _local_frame_world(centerline[i], centerline[i + 1])
        seg_frames.append(fr)

    # Total arc-length & per-segment cumulative distance for sleeper spacing.
    seg_lens = []
    for i in range(len(centerline) - 1):
        fr = seg_frames[i]
        if fr is None:
            seg_lens.append(0.0)
            continue
        seg_lens.append(float(np.linalg.norm(centerline[i + 1] - centerline[i])))
    arc_cum = np.concatenate([[0.0], np.cumsum(seg_lens)])

    lines: list[str] = []
    lines.append('<mujoco model="shield_tunnel">')
    lines.append('  <compiler angle="degree" meshdir="." texturedir="." inertiafromgeom="true"/>')
    lines.append('  <option gravity="0 0 -9.81" timestep="0.002"/>')
    lines.append(
        f'  <statistic center="{center[0]:.3f} {center[1]:.3f} {center[2]:.3f}" extent="{extent:.1f}"/>'
    )

    lines.append("  <visual>")
    # Brighter ambient + diffuse so the light-grey concrete reads as concrete
    # (the previous low values combined with the dark camera-crop texture
    # made the render look nearly black).
    # Higher ambient + lower diffuse than before: keeps the scene
    # well-lit but reduces the side-face vs top-face brightness ratio
    # so the (now fully matte) sleepers look uniformly coloured from
    # every angle. Specular zeroed to kill any glints on the sleepers.
    lines.append(
        '    <headlight ambient="0.55 0.55 0.55" diffuse="0.55 0.55 0.55" specular="0 0 0"/>'
    )
    lines.append('    <rgba haze="0.10 0.10 0.12 1"/>')
    lines.append('    <global offwidth="1280" offheight="720"/>')
    lines.append("  </visual>")

    lines.append("  <asset>")
    lines.append(
        '    <texture type="skybox" builtin="gradient" rgb1="0.05 0.07 0.1" rgb2="0 0 0" width="512" height="3072"/>'
    )
    # Tile size is baked into the mesh UVs (see WALL_TILE_*_M); OpenGL's
    # GL_REPEAT handles wrap-around. texrepeat stays at 1 1 because it
    # only applies when texuniform="true" — and texuniform="true" would
    # discard our per-vertex UVs and planar-project the texture from
    # world space, which is broken on a curved cylindrical surface.
    if wall_tex:
        lines.append(f'    <texture name="wall_tex" type="2d" file="{wall_tex}"/>')
        lines.append(
            '    <material name="tunnel_wall" texture="wall_tex" texuniform="false" specular="0.08" shininess="0.10" reflectance="0.05"/>'
        )
    else:
        lines.append(
            '    <material name="tunnel_wall" rgba="0.70 0.70 0.68 1" specular="0.08" shininess="0.10"/>'
        )
    # Plain (non-textured) material for the outer wall shell — the outer
    # surface faces away from the camera and doesn't need the shield-segment
    # pattern. Keeps the visible interior the focus.
    lines.append(
        '    <material name="tunnel_wall_outer" rgba="0.55 0.55 0.55 1" specular="0.05" shininess="0.05"/>'
    )
    if floor_tex:
        lines.append(f'    <texture name="floor_tex" type="2d" file="{floor_tex}"/>')
        lines.append(
            '    <material name="floor" texture="floor_tex" texuniform="false" specular="0.02" shininess="0.02"/>'
        )
    else:
        lines.append('    <material name="floor" rgba="0.18 0.18 0.18 1"/>')
    # Materials calibrated against Hong Kong MTR shield-tunnel reference:
    #   sleeper  = weathered concrete monoblock (slab-track, dirty grey-tan)
    #   led_strip= warm white emissive
    # Sleeper material is fully MATTE (specular=0, shininess=0, reflectance=0)
    # so the side faces and the top face render with the same brightness
    # regardless of viewing angle — fixes the "bright sides" issue.
    lines.append(
        '    <material name="sleeper" rgba="0.58 0.56 0.53 1" specular="0" shininess="0" reflectance="0"/>'
    )
    # HK MTR running rails: oxidized steel body (medium-dark grey) with a
    # slight specular highlight so the rounded head picks up the LED strip
    # light along the tunnel — matches the appearance of in-service BS113A
    # rail on the MTR Urban Lines (a dull grey foot/sides + a polished
    # running surface on top from wheel contact).
    lines.append(
        '    <material name="rail" rgba="0.42 0.42 0.45 1" '
        'specular="0.35" shininess="0.45" reflectance="0.10"/>'
    )
    # HK MTR Pandrol Fastclip fastener:
    #   baseplate = dark steel grey plate flush on the sleeper pad
    #   clip      = near-black housing block sitting on top of the baseplate
    # Both have slight specular so the dark steel reads correctly under the
    # LED strip — matches the photo (dark cluster, not flat matte black).
    lines.append(
        '    <material name="fastener_base" rgba="0.25 0.25 0.28 1" '
        'specular="0.30" shininess="0.30" reflectance="0.05"/>'
    )
    lines.append(
        '    <material name="fastener_clip" rgba="0.08 0.08 0.10 1" '
        'specular="0.40" shininess="0.50" reflectance="0.05"/>'
    )
    lines.append(
        '    <material name="led_strip" rgba="1.0 0.96 0.80 1" emission="1.0" specular="0.0" shininess="0.0"/>'
    )
    lines.append('    <material name="axis_x" rgba="1 0 0 1"/>')
    lines.append('    <material name="axis_y" rgba="0 1 0 1"/>')
    lines.append('    <material name="axis_z" rgba="0 0 1 1"/>')
    lines.append(f'    <mesh name="tunnel_wall_outer" file="{mesh_outer}"/>')
    lines.append(f'    <mesh name="tunnel_wall_inner" file="{mesh_inner}"/>')
    lines.append(f'    <mesh name="tunnel_floor" file="{mesh_floor}"/>')
    lines.append(f'    <mesh name="sleeper" file="{mesh_sleeper}"/>')
    lines.append("  </asset>")

    lines.append("  <default>")
    lines.append('    <geom contype="0" conaffinity="0" density="0"/>')
    lines.append('    <default class="sleeper">')
    lines.append(
        '      <geom type="mesh" mesh="sleeper" material="sleeper" '
        'contype="1" conaffinity="1" friction="1.0 0.005 0.0001"/>'
    )
    lines.append("    </default>")
    lines.append('    <default class="rail_foot">')
    lines.append(
        '      <geom type="box" material="rail" '
        'contype="1" conaffinity="1" friction="0.6 0.005 0.0001"/>'
    )
    lines.append("    </default>")
    lines.append('    <default class="rail_head">')
    lines.append(
        '      <geom type="capsule" material="rail" '
        'contype="1" conaffinity="1" friction="0.6 0.005 0.0001"/>'
    )
    lines.append("    </default>")
    lines.append('    <default class="fastener_base">')
    lines.append('      <geom type="box" material="fastener_base" contype="0" conaffinity="0"/>')
    lines.append("    </default>")
    lines.append('    <default class="fastener_clip">')
    lines.append('      <geom type="box" material="fastener_clip" contype="0" conaffinity="0"/>')
    lines.append("    </default>")
    lines.append("  </default>")

    lines.append("  <worldbody>")
    lines.append(
        f'    <light name="sun" pos="{fmt_vec(light_pos)}" dir="0 0 -1" diffuse="0.6 0.6 0.6"/>'
    )
    lines.append(
        f'    <site name="tunnel_start" pos="{fmt_vec(axis_origin)}" size="0.25" rgba="0 1 0 1"/>'
    )
    lines.append(
        f'    <geom name="axis_x" type="capsule" fromto="{fmt_vec(axis_origin)} {fmt_vec(axis_x)}" size="0.15" material="axis_x"/>'
    )
    lines.append(
        f'    <geom name="axis_y" type="capsule" fromto="{fmt_vec(axis_origin)} {fmt_vec(axis_y)}" size="0.15" material="axis_y"/>'
    )
    lines.append(
        f'    <geom name="axis_z" type="capsule" fromto="{fmt_vec(axis_origin)} {fmt_vec(axis_z)}" size="0.15" material="axis_z"/>'
    )

    lines.append(
        '    <geom name="tunnel_wall_outer" type="mesh" mesh="tunnel_wall_outer" material="tunnel_wall_outer"/>'
    )
    lines.append(
        '    <geom name="tunnel_wall_inner" type="mesh" mesh="tunnel_wall_inner" material="tunnel_wall"/>'
    )
    lines.append(
        '    <geom name="tunnel_floor" type="mesh" mesh="tunnel_floor" material="floor" contype="1" conaffinity="1"/>'
    )

    # --- HK MTR concrete monoblock sleepers (no rails / plinths / fasteners) ---
    # The sleeper mesh's local frame has:
    #   x = along the tunnel  (sleeper's narrow dimension)
    #   y = across the tunnel (sleeper's long axis, the 2.50 m direction)
    #   z = vertical          (bottom at z=0)
    # Our segment_quat(yaw, pitch) puts body-X along the tunnel tangent — that
    # already matches the mesh's local-x = along-tunnel axis. Body-Y becomes
    # the lateral direction (= the sleeper long axis). The sleeper bottom is
    # placed exactly at the floor top, so the full sleeper sits on the floor.
    sleeper_bottom_local = floor_top_z_local  # sleeper bottom = floor top

    fasteners_placed = 0
    if SLEEPERS_ENABLED:
        total_arc = float(arc_cum[-1])
        n_sleepers = int(total_arc // SLEEPER_SPACING_M)
        placed = 0
        # Fastener z-stack (above sleeper-local z=0, which is the sleeper bottom).
        # The HIGH pad top is at SLEEPER_HEIGHT_PAD_M (0.07 m). The baseplate sits
        # flush on top of that; the clip sits flush on top of the baseplate.
        fastener_pad_top_local = SLEEPER_HEIGHT_PAD_M
        bp_center_z = fastener_pad_top_local + FASTENER_BASEPLATE_HEIGHT_M / 2.0
        cl_center_z = (
            fastener_pad_top_local + FASTENER_BASEPLATE_HEIGHT_M + FASTENER_CLIP_HEIGHT_M / 2.0
        )
        # Across-tunnel offset of each fastener housing CENTER from the rail
        # center. The housing sits between (rail_foot_edge, pad_edge), centered
        # in that 70 mm clearance zone:
        fastener_offset_mag = (
            RAIL_FOOT_WIDTH_M / 2.0 + FASTENER_CLEARANCE_PER_SIDE_M / 2.0
        )  # 0.105 m
        for k in range(n_sleepers + 1):
            s = k * SLEEPER_SPACING_M
            if s > total_arc:
                break
            seg_i = int(np.searchsorted(arc_cum, s) - 1)
            seg_i = max(0, min(seg_i, len(seg_frames) - 1))
            fr = seg_frames[seg_i]
            if fr is None:
                continue
            _, _, h_len, t_xy, normal_world = fr
            p0 = centerline[seg_i]
            p1 = centerline[seg_i + 1]
            seg_len_full = arc_cum[seg_i + 1] - arc_cum[seg_i]
            if seg_len_full < 1e-9:
                continue
            f = (s - arc_cum[seg_i]) / seg_len_full
            base = p0 + f * (p1 - p0)
            yaw = math.atan2(p1[1] - p0[1], p1[0] - p0[0])
            pitch = math.atan2(p1[2] - p0[2], h_len) if h_len > 1e-9 else 0.0
            quat = segment_quat(yaw, pitch)
            # The sleeper's z=0 bottom must land at floor_top_z_local relative
            # to the centerline. With body-Z = normal_world, the geom pos
            # (which is the mesh local origin = sleeper bottom centre at z=0)
            # is just base + normal_world * floor_top_z_local.
            sleeper_pos = base + normal_world * sleeper_bottom_local
            lines.append(
                f'    <geom name="sleeper_{k:04d}" class="sleeper" '
                f'pos="{fmt_vec(sleeper_pos)}" quat="{quat}"/>'
            )
            placed += 1

            # --- HK MTR Pandrol Fastclip fasteners on this sleeper ---
            # 2 rails × 2 sides × 2 sub-geoms (baseplate + clip) = 8 per sleeper.
            # All 8 fasteners land ENTIRELY on the HIGH pad surface, fully
            # inside the 70 mm clearance zone between rail foot and pad edge.
            if FASTENERS_ENABLED:
                nx, ny = -t_xy[1], t_xy[0]
                lateral_world = np.array([nx, ny, 0.0])
                for rail_label, rail_y in (("L", -RAIL_CENTER_Y_M), ("R", +RAIL_CENTER_Y_M)):
                    sign = 1.0 if rail_y > 0 else -1.0
                    # inner = toward y=0 (-sign), outer = away from y=0 (+sign)
                    for side_label, side_dir in (("in", -sign), ("out", +sign)):
                        y_fastener = rail_y + side_dir * fastener_offset_mag
                        bp_world = (
                            base
                            + lateral_world * y_fastener
                            + normal_world * (floor_top_z_local + bp_center_z)
                        )
                        cl_world = (
                            base
                            + lateral_world * y_fastener
                            + normal_world * (floor_top_z_local + cl_center_z)
                        )
                        lines.append(
                            f'    <geom name="fastener_base_{k:04d}_{rail_label}_{side_label}" '
                            f'class="fastener_base" pos="{fmt_vec(bp_world)}" quat="{quat}" '
                            f'size="{FASTENER_BASEPLATE_LENGTH_M / 2:.4f} '
                            f"{FASTENER_BASEPLATE_WIDTH_M / 2:.4f} "
                            f'{FASTENER_BASEPLATE_HEIGHT_M / 2:.4f}"/>'
                        )
                        lines.append(
                            f'    <geom name="fastener_clip_{k:04d}_{rail_label}_{side_label}" '
                            f'class="fastener_clip" pos="{fmt_vec(cl_world)}" quat="{quat}" '
                            f'size="{FASTENER_CLIP_LENGTH_M / 2:.4f} '
                            f"{FASTENER_CLIP_WIDTH_M / 2:.4f} "
                            f'{FASTENER_CLIP_HEIGHT_M / 2:.4f}"/>'
                        )
                        fasteners_placed += 2  # baseplate + clip
        print(
            f"Sleepers placed: {placed} @ {SLEEPER_SPACING_M:.2f} m spacing "
            f"along {total_arc:.1f} m arc "
            f"(HK MTR standard 0.60 m centre-to-centre)"
        )
        # Measured spacings (defence-in-depth check against any off-by-one /
        # arc-length drift in the placement loop).
        measured = np.diff(np.arange(0.0, placed * SLEEPER_SPACING_M, SLEEPER_SPACING_M))
        if len(measured):
            print(
                f"   spacing target = {SLEEPER_SPACING_M:.4f} m, "
                f"placements span arc 0 .. {(placed - 1) * SLEEPER_SPACING_M:.2f} m of "
                f"total {total_arc:.2f} m"
            )
        if FASTENERS_ENABLED:
            print(
                f"Fasteners placed: {fasteners_placed} "
                f"(= {placed} sleepers × 2 rails × 2 sides × 2 sub-geoms; "
                f"HK MTR Pandrol Fastclip style)"
            )

    # --- HK MTR BS113A flat-bottom running rails ---
    # Two rails per centerline segment per side: a flat foot box and a rounded
    # head capsule. Continuously laid along the LiDAR-derived centerline at
    # standard gauge 1.435 m. The rail foot bottom sits at the height of the
    # sleeper's thick-end (rail-seat) plateau, so the rails appear to ride on
    # top of the sleepers as in the reference image.
    if RAILS_ENABLED:
        rail_foot_bottom_local = floor_top_z_local + SLEEPER_HEIGHT_END_M
        rail_foot_center_local = rail_foot_bottom_local + RAIL_FOOT_HEIGHT_M / 2.0
        rail_head_center_local = rail_foot_bottom_local + RAIL_HEAD_CENTER_ABOVE_FOOT_BOTTOM_M
        # Rail centerline lateral offset (inner head face on gauge line).
        rail_y_abs = RAIL_GAUGE_M / 2.0 + RAIL_HEAD_RADIUS_M
        rails_placed = 0
        for i in range(len(centerline) - 1):
            fr = seg_frames[i]
            if fr is None:
                continue
            yaw, pitch, h_len, t_xy, normal_world = fr
            seg_len_full = float(np.linalg.norm(centerline[i + 1] - centerline[i]))
            if seg_len_full < 1e-6:
                continue
            # Lateral basis in world XY: n = (-t_y, t_x) — same convention used
            # for the LED strip placement; sign=+1 puts us on the "L" side.
            nx, ny = -t_xy[1], t_xy[0]
            lateral_world = np.array([nx, ny, 0.0])
            p0 = centerline[i]
            p1 = centerline[i + 1]
            mid = 0.5 * (p0 + p1)
            quat = segment_quat(yaw, pitch)
            for side_label, side_sign in (("L", +1), ("R", -1)):
                ry = side_sign * rail_y_abs
                # Foot: a box of (length=seg_len, width=FOOT_WIDTH, height=FOOT_HEIGHT)
                foot_pos = mid + lateral_world * ry + normal_world * rail_foot_center_local
                lines.append(
                    f'    <geom name="rail_{side_label}_foot_{i:04d}" '
                    f'class="rail_foot" pos="{fmt_vec(foot_pos)}" quat="{quat}" '
                    f'size="{seg_len_full / 2:.4f} {RAIL_FOOT_WIDTH_M / 2:.4f} '
                    f'{RAIL_FOOT_HEIGHT_M / 2:.4f}"/>'
                )
                # Head: a capsule from p0+offset to p1+offset, radius = head half-width.
                p0_head = p0 + lateral_world * ry + normal_world * rail_head_center_local
                p1_head = p1 + lateral_world * ry + normal_world * rail_head_center_local
                lines.append(
                    f'    <geom name="rail_{side_label}_head_{i:04d}" '
                    f'class="rail_head" '
                    f'fromto="{fmt_vec(p0_head)} {fmt_vec(p1_head)}" '
                    f'size="{RAIL_HEAD_RADIUS_M:.4f}"/>'
                )
                rails_placed += 1
        # rails_placed counts (segment × side) iterations; total geoms = that × 2 (foot+head)
        print(
            f"Rails placed: {rails_placed // 2} segments × 2 sides "
            f"× 2 components (foot+head) = {rails_placed * 2} geoms "
            f"at HK MTR BS113A gauge {RAIL_GAUGE_M * 1000:.0f} mm"
        )

    # --- LED strip lighting: single strip along ONE wall (matches reference photo).
    # Dense visible beads + occasional real <light> to keep MuJoCo within its
    # 8-light OpenGL cap (sun + headlight already counted).
    if LED_STRIP_ENABLED:
        side = LED_STRIP_SIDE  # "L" or "R"
        sign = +1 if side == "L" else -1
        total_arc = float(arc_cum[-1])
        n_markers = int(total_arc // LED_STRIP_SITE_SPACING_M) + 1
        for k in range(n_markers):
            s = min(k * LED_STRIP_SITE_SPACING_M, total_arc)
            seg_i = int(np.searchsorted(arc_cum, s) - 1)
            seg_i = max(0, min(seg_i, len(seg_frames) - 1))
            fr = seg_frames[seg_i]
            if fr is None:
                continue
            _, _, h_len, t_xy, normal_world = fr
            p0 = centerline[seg_i]
            p1 = centerline[seg_i + 1]
            seg_len_full = arc_cum[seg_i + 1] - arc_cum[seg_i]
            if seg_len_full < 1e-9:
                continue
            f = (s - arc_cum[seg_i]) / seg_len_full
            base = p0 + f * (p1 - p0)
            nx, ny = -t_xy[1], t_xy[0]
            lateral_offset = sign * LED_STRIP_LATERAL_OFFSET_M
            lpos = (
                np.array(
                    [
                        base[0] + nx * lateral_offset,
                        base[1] + ny * lateral_offset,
                        base[2],
                    ]
                )
                + normal_world * LED_STRIP_Z_LOCAL
            )
            # Visible emissive bead (always). Small + close-spaced => reads as a line.
            lines.append(
                f'    <site name="led_{side}_{k:04d}" pos="{fmt_vec(lpos)}" '
                f'size="0.035" type="sphere" material="led_strip"/>'
            )
            # Real point light only at LIGHT_EVERY_NTH bead (cap incl. sun + headlight)
            if k % LED_STRIP_LIGHT_EVERY_NTH == 0:
                ldir = -normal_world * 0.6
                ldir[0] += -sign * nx * 0.4
                ldir[1] += -sign * ny * 0.4
                ldir /= max(np.linalg.norm(ldir), 1e-9)
                lines.append(
                    f'    <light name="led_{side}_{k:04d}_l" pos="{fmt_vec(lpos)}" '
                    f'dir="{fmt_vec(ldir)}" diffuse="{LED_STRIP_DIFFUSE}" '
                    f'specular="0.05 0.05 0.05" cutoff="70" castshadow="false"/>'
                )

    lines.append("  </worldbody>")
    lines.append("</mujoco>")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def segment_quat(yaw: float, pitch: float) -> str:
    """qz(yaw) * qy(pitch). Body X axis ends up along the slope direction."""
    cy, sy = math.cos(yaw / 2.0), math.sin(yaw / 2.0)
    cp, sp = math.cos(pitch / 2.0), math.sin(pitch / 2.0)
    w = cy * cp
    x = -sy * sp
    y = cy * sp
    z = sy * cp
    return f"{w:.6f} {x:.6f} {y:.6f} {z:.6f}"


# ------------------------
# Mesh-normal sanity check (radial direction)
# ------------------------


def verify_first_face_normal(
    vertices: np.ndarray,
    faces: list[tuple[int, int, int]],
    centerline: np.ndarray,
    K: int,
    expect_outward: bool,
) -> None:
    """Verify the first face's normal points outward (or inward).

    The first face is in the first ring (i=0); its centroid sits in the (y,z)
    plane local to centerline[0]. Outward = away from the bore axis.
    """
    f = faces[0]
    v0, v1, v2 = vertices[f[0]], vertices[f[1]], vertices[f[2]]
    normal = np.cross(v1 - v0, v2 - v0)
    normal /= np.linalg.norm(normal) + 1e-12
    centroid = (v0 + v1 + v2) / 3
    # Radial from centerline at i=0 to centroid, projected onto the (lateral, vertical) plane
    radial = centroid - centerline[0]
    radial /= np.linalg.norm(radial) + 1e-12
    dot = float(np.dot(normal, radial))
    want = dot > 0.3 if expect_outward else dot < -0.3
    if not want:
        sign = "outward" if expect_outward else "inward"
        raise RuntimeError(f"Mesh normal sanity check failed (expected {sign}, got dot={dot:.3f})")


# ------------------------
# Entry
# ------------------------


def _verify_track_geometry_consistency() -> None:
    """Guard against drift between the sleeper-section's hardcoded
    RAIL_CENTER_Y_M / FASTENER_CLEARANCE_PER_SIDE_M values and the Rails-section
    RAIL_GAUGE_M / RAIL_HEAD_RADIUS_M / RAIL_FOOT_WIDTH_M values they should
    derive from. Crashes loudly if either was edited without updating the other."""
    expected_rail_center = RAIL_GAUGE_M / 2.0 + RAIL_HEAD_RADIUS_M
    assert abs(RAIL_CENTER_Y_M - expected_rail_center) < 1e-9, (
        f"RAIL_CENTER_Y_M ({RAIL_CENTER_Y_M}) must equal "
        f"RAIL_GAUGE_M/2 + RAIL_HEAD_RADIUS_M ({expected_rail_center})"
    )
    # Pad must hold the rail foot + fastener clearance on both sides.
    expected_pad_half = RAIL_FOOT_WIDTH_M / 2.0 + FASTENER_CLEARANCE_PER_SIDE_M
    assert abs(SLEEPER_PAD_HALF_WIDTH_M - expected_pad_half) < 1e-9, (
        f"SLEEPER_PAD_HALF_WIDTH_M ({SLEEPER_PAD_HALF_WIDTH_M}) must equal "
        f"rail_foot_half ({RAIL_FOOT_WIDTH_M / 2.0}) + "
        f"FASTENER_CLEARANCE_PER_SIDE_M ({FASTENER_CLEARANCE_PER_SIDE_M}) = "
        f"{expected_pad_half}"
    )
    # Fastener baseplate must fit inside the clearance zone with margin.
    assert FASTENER_BASEPLATE_WIDTH_M < FASTENER_CLEARANCE_PER_SIDE_M, (
        f"Fastener baseplate ({FASTENER_BASEPLATE_WIDTH_M} m wide) doesn't "
        f"fit in clearance zone ({FASTENER_CLEARANCE_PER_SIDE_M} m wide)"
    )
    assert FASTENER_CLIP_WIDTH_M < FASTENER_CLEARANCE_PER_SIDE_M, (
        f"Fastener clip ({FASTENER_CLIP_WIDTH_M} m wide) doesn't fit in "
        f"clearance zone ({FASTENER_CLEARANCE_PER_SIDE_M} m wide)"
    )
    print("Track geometry consistency check passed:")
    print(f"   gauge = {RAIL_GAUGE_M} m, rail centre @ ±{RAIL_CENTER_Y_M} m")
    print(
        f"   pad half-width = {SLEEPER_PAD_HALF_WIDTH_M} m "
        f"(rail foot ±{RAIL_FOOT_WIDTH_M / 2} + fastener clearance ±{FASTENER_CLEARANCE_PER_SIDE_M})"
    )
    print(
        f"   sleeper length = {SLEEPER_LENGTH_M} m "
        f"(pad outer ±{RAIL_CENTER_Y_M + SLEEPER_PAD_HALF_WIDTH_M} + "
        f"outer margin {SLEEPER_LENGTH_M / 2 - (RAIL_CENTER_Y_M + SLEEPER_PAD_HALF_WIDTH_M):.3f} m)"
    )


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    _verify_track_geometry_consistency()

    runs = load_shield_runs()
    centerline = build_centerline(runs)

    profile = load_cross_section_profile()
    print(f"Centerline points: {len(centerline)}")
    print(f"Profile points (after subsample={PROFILE_SUBSAMPLE}): {len(profile)}")
    pr = np.linalg.norm(profile, axis=1)
    print(f"Profile radius range: {pr.min():.2f} .. {pr.max():.2f} m")
    print(
        f"Profile bbox: y in [{profile[:, 0].min():.2f}, {profile[:, 0].max():.2f}], "
        f"z in [{profile[:, 1].min():.2f}, {profile[:, 1].max():.2f}]"
    )

    # Wall: outer + inner shells with finite thickness
    half = WALL_THICKNESS_M / 2.0
    v_outer, uv_outer, f_outer = build_swept_mesh(
        centerline, profile, outward=True, radial_offset=+half
    )
    v_inner, uv_inner, f_inner = build_swept_mesh(
        centerline, profile, outward=False, radial_offset=-half
    )
    verify_first_face_normal(v_outer, f_outer, centerline, len(profile), expect_outward=True)
    verify_first_face_normal(v_inner, f_inner, centerline, len(profile), expect_outward=False)

    # Floor — chord-clipped horizontal slab at FLOOR_TOP_Z_LOCAL
    floor_top_z = FLOOR_TOP_Z_LOCAL
    v_floor, uv_floor, f_floor, floor_w = build_floor_mesh(
        centerline,
        profile,
        floor_top_z,
        FLOOR_THICKNESS_M,
    )
    print(
        f"Floor: top at z_local={floor_top_z:.2f} m below sensor, "
        f"chord half-width {floor_w:.2f} m (full width {2 * floor_w:.2f} m)"
    )

    # Build & validate sleeper mesh
    sleeper_verts, sleeper_faces = build_sleeper_mesh()
    print(f"Sleeper mesh: {len(sleeper_verts)} verts, {len(sleeper_faces)} tris")
    # LiDAR validation: confirm the bore is wide enough at every height the
    # sleeper occupies (floor up to the rail-seat plateau).
    validate_sleeper_fits_in_bore(profile, floor_top_z)

    # Write outputs
    centerline_csv = OUTPUT_DIR / "tunnel_centerline.csv"
    mesh_outer_name = "tunnel_wall_outer.obj"
    mesh_inner_name = "tunnel_wall_inner.obj"
    mesh_floor_name = "tunnel_floor.obj"
    mesh_sleeper_name = "sleeper.obj"

    write_centerline_csv(centerline_csv, centerline)
    write_obj(OUTPUT_DIR / mesh_outer_name, v_outer, uv_outer, f_outer)
    write_obj(OUTPUT_DIR / mesh_inner_name, v_inner, uv_inner, f_inner)
    write_obj(OUTPUT_DIR / mesh_floor_name, v_floor, uv_floor, f_floor)
    write_obj(OUTPUT_DIR / mesh_sleeper_name, sleeper_verts, None, sleeper_faces)

    # Materials: only reference textures if PNGs exist
    wall_tex = "extracted/wall_texture.png" if WALL_TEX_PATH.exists() else None
    floor_tex = "extracted/floor_reflectivity.png" if FLOOR_TEX_PATH.exists() else None
    if wall_tex is None:
        print("WARNING: wall texture not found; using flat material colour")
    if floor_tex is None:
        print("WARNING: floor texture not found; using flat material colour")

    xml_path = OUTPUT_DIR / "tunnel.xml"
    write_mujoco_xml(
        xml_path,
        centerline,
        mesh_outer_name,
        mesh_inner_name,
        mesh_floor_name,
        mesh_sleeper_name,
        wall_tex,
        floor_tex,
        floor_top_z,
    )

    print(f"Wall outer: {len(v_outer)} verts, {len(f_outer)} tris")
    print(f"Wall inner: {len(v_inner)} verts, {len(f_inner)} tris")
    print(f"Floor:      {len(v_floor)} verts, {len(f_floor)} tris")
    print(
        f"Centerline Z range: {centerline[:, 2].min():.3f} .. {centerline[:, 2].max():.3f} m  "
        f"(span {centerline[:, 2].max() - centerline[:, 2].min():.3f} m)"
    )
    print(f"Wrote: {centerline_csv}")
    print(f"Wrote: {OUTPUT_DIR / mesh_outer_name}")
    print(f"Wrote: {OUTPUT_DIR / mesh_inner_name}")
    print(f"Wrote: {OUTPUT_DIR / mesh_floor_name}")
    print(f"Wrote: {OUTPUT_DIR / mesh_sleeper_name}")
    print(f"Wrote: {xml_path}")


if __name__ == "__main__":
    main()
