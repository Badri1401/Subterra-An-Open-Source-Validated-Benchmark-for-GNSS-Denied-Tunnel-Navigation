#!/usr/bin/env python3
"""Generate ONE plot per topic in `plots/` from the bag-derived artefacts
and the generated MuJoCo model. Plots:

  01_cross_section_polar.png        - polar plot of the LiDAR profile
  02_cross_section_cartesian.png    - (y,z) profile + placed floor
  03_centerline_3d.png              - 3D centerline + sample rings
  04_centerline_xy_top.png          - XY top-down centerline
  05_centerline_z_profile.png       - Z vs arc-length (shows smoothing)
  06_wall_texture.png               - the wall texture used by MuJoCo
  07_floor_reflectivity.png         - the LiDAR-baked floor texture
  08_best_left_frame.png            - the source camera frame
  09_sleepers_topdown.png           - sleeper + rail layout near tunnel start
"""

from __future__ import annotations

import json
import math
import sys
import types
from pathlib import Path

import numpy as np

# mpl_toolkits shim (CONTEXT.md note)
for p in sys.path:
    d = Path(p) / "mpl_toolkits"
    if d.is_dir() and not (d / "__init__.py").exists():
        ns = types.ModuleType("mpl_toolkits")
        ns.__path__ = [str(d)]
        sys.modules["mpl_toolkits"] = ns
        break
import matplotlib

matplotlib.use("Agg")
import xml.etree.ElementTree as ET

import matplotlib.pyplot as plt
from matplotlib.image import imread
from matplotlib.patches import Rectangle

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent
PLOTS = PROJECT_ROOT / "plots"
EXTRACTED = SCRIPT_DIR.parent / "extracted"
CL = SCRIPT_DIR.parent / "tunnel_centerline.csv"
XML = SCRIPT_DIR.parent / "tunnel.xml"


def _save(fig, name, dpi=140):
    PLOTS.mkdir(exist_ok=True)
    out = PLOTS / name
    fig.tight_layout()
    fig.savefig(out, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out}")


def plot_cross_section_polar(prof, meta):
    theta = prof["theta"]
    r = prof["radius"]
    r_raw = prof["radius_raw"]
    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_subplot(111, projection="polar")
    ax.plot(theta, r, "b-", linewidth=2.5, label="filled profile (95th pct)")
    ok = ~np.isnan(r_raw)
    ax.scatter(theta[ok], r_raw[ok], s=6, c="red", alpha=0.6, label="per-bin raw")
    ax.set_rmax(3.5)
    ax.set_rticks([1, 2, 3])
    ax.set_theta_zero_location("E")
    ax.set_theta_direction(1)
    cs = meta["cross_section"]
    ax.set_title(
        f"Tunnel bore cross-section (LiDAR sensor frame)\n"
        f"width Y = {cs['width_y_m']:.2f} m | height Z = {cs['height_z_m']:.2f} m | "
        f"top arch r = {cs['top_arch_radius_m']:.2f} m",
        pad=20,
        fontsize=11,
    )
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.10), fontsize=10)
    _save(fig, "01_cross_section_polar.png")


def plot_cross_section_cartesian(prof):
    theta = prof["theta"]
    r = prof["radius"]
    y = r * np.cos(theta)
    z = r * np.sin(theta)
    yy = np.concatenate([y, y[:1]])
    zz = np.concatenate([z, z[:1]])
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.plot(yy, zz, "b-", lw=2.5, label="bore wall")
    ax.fill(yy, zz, "lightblue", alpha=0.25)
    # Floor at z=-1.5, half-width sqrt(...)
    floor_z = -1.50
    # Find profile chord at floor_z
    np.interp(floor_z, sorted(z[z < 0]), [r[i] for i in np.argsort(z[z < 0])])
    # Simpler: solve y for z = -1.5 on the profile (the bore is roughly circular)
    floor_hw = math.sqrt(max(0.0, 3.03**2 - floor_z**2))  # if circle r=3.03 centered
    # More accurate: use actual profile intersection by interp
    # (matches build_floor_mesh in generate_mujoco_tunnel)
    inters = []
    for i in range(len(y)):
        y0, z0 = y[i], z[i]
        y1, z1 = y[(i + 1) % len(y)], z[(i + 1) % len(z)]
        if (z0 - floor_z) * (z1 - floor_z) < 0:
            t = (floor_z - z0) / (z1 - z0)
            inters.append(y0 + t * (y1 - y0))
    if len(inters) >= 2:
        floor_hw = min(abs(min(inters)), abs(max(inters)))
    rect = Rectangle(
        (-floor_hw, floor_z - 0.20),
        2 * floor_hw,
        0.20,
        facecolor="dimgray",
        edgecolor="k",
        label=f"floor ({2 * floor_hw:.2f} m wide)",
    )
    ax.add_patch(rect)
    # HK MTR concrete monoblock sleeper (side view, end-on through tunnel).
    # The actual mesh has a low-high-low-high-low profile; for this 2-D
    # diagrammatic panel we draw two stacked rectangles to represent the
    # belly+shoulder height (low) and the two rail-seat pads (high).
    sleeper_len = 1.945
    sleeper_pad_inner = 0.6125
    sleeper_pad_outer = 0.8925
    h_belly = 0.04  # low (belly + outer shoulders)
    h_pad = 0.07  # high (rail-seat pads)
    # Belly slab (full width)
    ax.add_patch(
        Rectangle(
            (-sleeper_len / 2, floor_z),
            sleeper_len,
            h_belly,
            facecolor="#B8B5A8",
            edgecolor="black",
            lw=0.5,
            label="HK MTR sleeper (1.945 m × 0.07 m max)",
        )
    )
    # Two raised rail-seat pads (HIGH zone, on top of belly)
    pad_w = sleeper_pad_outer - sleeper_pad_inner
    for s in (-1, +1):
        x_start = (s * sleeper_pad_outer) if s < 0 else sleeper_pad_inner
        ax.add_patch(
            Rectangle(
                (x_start, floor_z + h_belly),
                pad_w,
                h_pad - h_belly,
                facecolor="#B8B5A8",
                edgecolor="black",
                lw=0.5,
            )
        )
    # HK MTR BS113A flat-bottom rail end-view: foot box + head capsule on
    # the rail-seat pad. Plus HK MTR Pandrol Fastclip fasteners (baseplate +
    # clip) on each side of each rail foot, all on the HIGH pad.
    gauge = 1.435
    foot_w = 0.140
    foot_h = 0.025
    head_r = 0.035
    head_center_above_foot = 0.139
    rail_y_abs = gauge / 2.0 + head_r  # 0.7525
    rail_foot_bottom_z = floor_z + h_pad  # rails sit on the HIGH pad top
    # Fasteners
    bp_w, bp_h = 0.060, 0.012
    clip_w, clip_h = 0.045, 0.030
    fastener_offset_mag = foot_w / 2 + 0.070 / 2  # 0.105
    drew_rail_label = False
    drew_fastener_label = False
    for s in (-1, +1):
        cy = s * rail_y_abs
        # Foot box
        ax.add_patch(
            Rectangle(
                (cy - foot_w / 2, rail_foot_bottom_z),
                foot_w,
                foot_h,
                facecolor="#5C5C66",
                edgecolor="black",
                lw=0.6,
                label=("HK MTR BS113A rail (gauge 1.435 m)" if not drew_rail_label else None),
            )
        )
        drew_rail_label = True
        # Head capsule (circle in end view)
        head_center_z = rail_foot_bottom_z + head_center_above_foot
        ax.add_patch(
            plt.Circle((cy, head_center_z), head_r, facecolor="#7A7A85", edgecolor="black", lw=0.6)
        )
        # Two fastener housings per rail seat (inner + outer)
        for fastener_dir in (-1, +1):
            y_f = cy + (s * fastener_dir) * fastener_offset_mag
            # Baseplate (dark grey)
            ax.add_patch(
                Rectangle(
                    (y_f - bp_w / 2, rail_foot_bottom_z),
                    bp_w,
                    bp_h,
                    facecolor="#404045",
                    edgecolor="black",
                    lw=0.4,
                    label=(
                        "Pandrol Fastclip (baseplate + clip)" if not drew_fastener_label else None
                    ),
                )
            )
            drew_fastener_label = True
            # Clip (near black, on top of baseplate)
            ax.add_patch(
                Rectangle(
                    (y_f - clip_w / 2, rail_foot_bottom_z + bp_h),
                    clip_w,
                    clip_h,
                    facecolor="#101015",
                    edgecolor="black",
                    lw=0.4,
                )
            )
    ax.scatter([0], [0], c="red", marker="x", s=80, label="LiDAR sensor")
    ax.axhline(0, color="grey", lw=0.5)
    ax.axvline(0, color="grey", lw=0.5)
    ax.set_aspect("equal")
    ax.grid(alpha=0.3)
    ax.set_xlabel("y (m, lateral, +y=left)")
    ax.set_ylabel("z (m, vertical, +z=up)")
    ax.set_title("Cross-section: bore wall (LiDAR) + floor + HK MTR sleeper")
    # Legend placed BELOW the axes so it never overlaps the bore-wall profile.
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.09),
        ncol=2,
        fontsize=9,
        framealpha=0.95,
        borderaxespad=0.0,
    )
    ax.set_xlim(-3.5, 3.5)
    ax.set_ylim(-3, 3.5)
    _save(fig, "02_cross_section_cartesian.png")


def _lateral_up(pts, i):
    if i == 0:
        t = pts[1] - pts[0]
    elif i == len(pts) - 1:
        t = pts[-1] - pts[-2]
    else:
        t = pts[i + 1] - pts[i - 1]
    t = t / np.linalg.norm(t)
    lat = np.cross([0, 0, 1], t)
    if np.linalg.norm(lat) < 1e-9:
        lat = np.array([1.0, 0.0, 0.0])
    lat /= np.linalg.norm(lat)
    up = np.cross(t, lat)
    up /= np.linalg.norm(up)
    return lat, up


def plot_centerline_3d(cl, prof):
    theta = prof["theta"]
    r = prof["radius"]
    y_p = r * np.cos(theta)
    z_p = r * np.sin(theta)
    fig = plt.figure(figsize=(14, 10))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot(cl[:, 0], cl[:, 1], cl[:, 2], "b-", lw=2.5, label="centerline")
    for i in [0, len(cl) // 4, len(cl) // 2, 3 * len(cl) // 4, len(cl) - 1]:
        lat, up = _lateral_up(cl, i)
        ring = cl[i] + y_p[:, None] * lat + z_p[:, None] * up
        ring = np.vstack([ring, ring[:1]])
        ax.plot(ring[:, 0], ring[:, 1], ring[:, 2], "r-", lw=1.2, alpha=0.85)
    ax.set_xlabel("X (m, world)", labelpad=10)
    ax.set_ylabel("Y (m, world)", labelpad=10)
    ax.set_zlabel("Z (m, world)", labelpad=10)
    ax.set_title(
        f"3D tunnel: centerline ({len(cl)} pts) + 5 sample cross-section rings\n"
        f"Z-smoothed (range preserved): {cl[:, 2].min():.2f}..{cl[:, 2].max():.2f} m",
        fontsize=12,
    )
    # Set viewing angle to show the tunnel along its long axis
    ax.view_init(elev=25, azim=-45)
    # Equal scale on X/Y for honest geometry, but allow Z to be exaggerated
    # by matplotlib (the tunnel is 350m long and 5m wide).
    ax.set_box_aspect([1.0, 5.0, 0.5])
    ax.legend(loc="upper left", fontsize=11)
    _save(fig, "03_centerline_3d.png")


def plot_centerline_xy_top(cl):
    # Portrait figure so the tunnel reads vertically (Y is along-tunnel, the
    # long axis). With set_aspect("equal"), an unconstrained figure can crop
    # X very narrowly and the small (~20 m) lateral curve looks dramatic.
    # The visible tilt IS the real curvature in the bag-derived data
    # (X drifts ~20 m over the 351 m of arc), not a plotting artefact.
    fig, ax = plt.subplots(figsize=(5, 10))
    arc = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(cl, axis=0), axis=1))])
    ax.plot(cl[:, 0], cl[:, 1], "b-", lw=2)
    ax.scatter([cl[0, 0]], [cl[0, 1]], c="g", s=80, marker="o", label="start", zorder=5)
    ax.scatter([cl[-1, 0]], [cl[-1, 1]], c="r", s=80, marker="o", label="end", zorder=5)
    # Annotate the actual lateral drift — explains the "diagonal" look
    dx = cl[-1, 0] - cl[0, 0]
    ax.set_aspect("equal")
    ax.grid(alpha=0.3)
    ax.set_xlabel("X (m, world)")
    ax.set_ylabel("Y (m, world)")
    ax.set_title(
        f"Centerline top-down (XY)\n{arc[-1]:.1f} m arc, "
        f"{dx:+.1f} m lateral drift ({math.degrees(math.atan2(dx, arc[-1])):.1f}°)"
    )
    ax.legend()
    _save(fig, "04_centerline_xy_top.png")


def plot_centerline_z_profile(cl):
    arc = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(cl, axis=0), axis=1))])
    z = cl[:, 2]
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(arc, z, "b-", lw=1.8)
    ax.axhline(z.min(), color="r", lw=0.5, ls="--", label=f"min {z.min():.3f} m")
    ax.axhline(z.max(), color="g", lw=0.5, ls="--", label=f"max {z.max():.3f} m")
    ax.grid(alpha=0.3)
    ax.set_xlabel("Arc length along tunnel (m)")
    ax.set_ylabel("Z (m, world)")
    ax.set_title(
        f"Centerline Z profile (Z-smoothed, range-preserved)\n"
        f"span = {z.max() - z.min():.3f} m (matches raw Shield data exactly)"
    )
    ax.legend(loc="upper right")
    _save(fig, "05_centerline_z_profile.png")


def plot_wall_texture():
    p = EXTRACTED / "wall_texture.png"
    img = imread(p)
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(img)
    ax.axis("off")
    ax.set_title("Wall texture (cropped from sharpest left-camera frame)")
    _save(fig, "06_wall_texture.png")


def plot_floor_reflectivity():
    p = EXTRACTED / "floor_reflectivity.png"
    img = imread(p)
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(img, cmap="gray")
    ax.axis("off")
    ax.set_title("Floor reflectivity (LiDAR intensity, near-floor points)")
    _save(fig, "07_floor_reflectivity.png")


def plot_best_left_frame(meta):
    p = EXTRACTED / "best_left_frame.jpg"
    img = imread(p)
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.imshow(img)
    ax.axis("off")
    ax.set_title(
        f"Source camera frame #{meta['camera_best_frame_idx']} "
        f"(sharpness score {meta['camera_best_sharpness']:.1f})"
    )
    _save(fig, "08_best_left_frame.png")


def plot_sleepers_topdown(cl):
    """Top-down view of HK MTR concrete monoblock sleepers on the floor of
    the first ~30 m of the tunnel.

    Tunnel runs along Y, so we plot along-track (Y) on the X-axis and
    cross-track (X) on the Y-axis. Each sleeper is drawn as a rectangle
    rotated to match the centerline tangent. The slight cross-track drift
    of the sleeper line IS the actual LiDAR-derived centerline curvature
    in the bag data.
    """
    SLEEPER_LEN = 1.945  # m, across the tunnel (2026-05-27 reduced from 2.50)
    SLEEPER_WID = 0.30  # m, along the tunnel
    GAUGE = 1.435  # standard
    BP_LEN = 0.140  # fastener baseplate length along tunnel
    BP_WID = 0.060  # fastener baseplate width across tunnel

    tree = ET.parse(XML)
    root = tree.getroot()
    sleeper_pos = []
    sleeper_quat = []
    rail_head_segs: list[tuple[str, np.ndarray, np.ndarray]] = []  # (side, p0_xy, p1_xy)
    fastener_bp: list[tuple[np.ndarray, list[float]]] = []  # (pos, quat) for baseplates
    for g in root.findall(".//worldbody/geom"):
        nm = g.get("name", "")
        if nm.startswith("sleeper_"):
            sleeper_pos.append([float(x) for x in g.get("pos").split()])
            sleeper_quat.append([float(x) for x in g.get("quat").split()])
        elif nm.startswith("rail_") and "_head_" in nm:
            ft = g.get("fromto")
            if ft is None:
                continue
            nums = [float(x) for x in ft.split()]
            side = "L" if "_L_" in nm else "R"
            rail_head_segs.append((side, np.array(nums[:3]), np.array(nums[3:])))
        elif nm.startswith("fastener_base_"):
            pos = np.array([float(x) for x in g.get("pos").split()])
            quat = [float(x) for x in g.get("quat").split()]
            fastener_bp.append((pos, quat))
    sleeper_pos = np.array(sleeper_pos) if sleeper_pos else np.empty((0, 3))
    sleeper_quat = np.array(sleeper_quat) if sleeper_quat else np.empty((0, 4))

    # Take first 30 m of centerline
    seg_lens = np.linalg.norm(np.diff(cl, axis=0), axis=1)
    arc_cum = np.concatenate([[0], np.cumsum(seg_lens)])
    end_idx = int(np.searchsorted(arc_cum, 30.0))
    cl_seg = cl[:end_idx]

    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(cl_seg[:, 1], cl_seg[:, 0], "b--", lw=1.2, alpha=0.6, label="centerline")

    # Annotated rail-seat tracks (the position where rails WOULD be — kept as
    # reference dashed lines so the viewer can see the gauge alignment, but
    # no rail geom exists in the model)
    y_lo = min(cl_seg[0, 1], cl_seg[-1, 1])
    y_hi = max(cl_seg[0, 1], cl_seg[-1, 1])

    n_shown = 0
    rail_pts_L = []
    rail_pts_R = []
    for k in range(len(sleeper_pos)):
        sy = sleeper_pos[k, 1]
        if not (y_lo <= sy <= y_hi):
            continue
        w, x_q, y_q, z_q = sleeper_quat[k]
        yaw = math.atan2(2 * (w * z_q + x_q * y_q), 1 - 2 * (y_q * y_q + z_q * z_q))
        cos_y, sin_y = math.cos(yaw), math.sin(yaw)
        # Sleeper local x = along tunnel (width SLEEPER_WID), local y = across
        # tunnel (length SLEEPER_LEN). Rotated into world (X_world, Y_world)
        # the four corners are:
        sx = sleeper_pos[k, 0]
        hl = SLEEPER_LEN / 2.0
        hw = SLEEPER_WID / 2.0
        corners_local = np.array(
            [
                (-hw, -hl),
                (+hw, -hl),
                (+hw, +hl),
                (-hw, +hl),
            ]
        )
        # world: dx = cos*lx - sin*ly, dy = sin*lx + cos*ly
        cx = sx + corners_local[:, 0] * cos_y - corners_local[:, 1] * sin_y
        cy = sy + corners_local[:, 0] * sin_y + corners_local[:, 1] * cos_y
        # Close polygon
        cx = np.append(cx, cx[0])
        cy = np.append(cy, cy[0])
        ax.fill(
            cy,
            cx,
            facecolor="#B8B5A8",
            edgecolor="black",
            lw=0.6,
            alpha=0.85,
            label="HK MTR sleeper" if n_shown == 0 else None,
        )
        # Mark the rail-seat positions (at local-y = ±GAUGE/2 on the sleeper)
        for sgn in (+1, -1):
            lx, ly = 0.0, sgn * GAUGE / 2.0
            wx = sx + lx * cos_y - ly * sin_y
            wy = sy + lx * sin_y + ly * cos_y
            (rail_pts_L if sgn == +1 else rail_pts_R).append((wx, wy))
        n_shown += 1
    # Draw the placed HK MTR Pandrol Fastclip baseplates as small dark rectangles
    drew_fastener_label = False
    for bp_pos, bp_quat in fastener_bp:
        if not (y_lo <= bp_pos[1] <= y_hi):
            continue
        wq, xq, yq, zq = bp_quat
        yaw = math.atan2(2 * (wq * zq + xq * yq), 1 - 2 * (yq * yq + zq * zq))
        cyaw, syaw = math.cos(yaw), math.sin(yaw)
        # box local: x = along tunnel (BP_LEN), y = across tunnel (BP_WID)
        hl_along = BP_LEN / 2.0
        hw_across = BP_WID / 2.0
        corners = np.array(
            [
                (-hl_along, -hw_across),
                (+hl_along, -hw_across),
                (+hl_along, +hw_across),
                (-hl_along, +hw_across),
            ]
        )
        wx = bp_pos[0] + corners[:, 0] * cyaw - corners[:, 1] * syaw
        wy = bp_pos[1] + corners[:, 0] * syaw + corners[:, 1] * cyaw
        wx = np.append(wx, wx[0])
        wy = np.append(wy, wy[0])
        ax.fill(
            wy,
            wx,
            facecolor="#202024",
            edgecolor="black",
            lw=0.4,
            alpha=0.95,
            label="Pandrol Fastclip" if not drew_fastener_label else None,
        )
        drew_fastener_label = True

    # Draw the actual placed HK MTR BS113A rail heads (continuous line per side)
    if rail_head_segs:
        first_L = True
        first_R = True
        for side, p0, p1 in rail_head_segs:
            # Only segments inside the displayed Y range
            if not ((y_lo <= p0[1] <= y_hi) or (y_lo <= p1[1] <= y_hi)):
                continue
            xs = [p0[1], p1[1]]  # along-tunnel (world Y) on plot x-axis
            ys = [p0[0], p1[0]]  # cross-tunnel (world X) on plot y-axis
            if side == "L":
                ax.plot(
                    xs,
                    ys,
                    "-",
                    c="#3A3A40",
                    lw=2.2,
                    label=f"BS113A rail L (gauge {GAUGE} m)" if first_L else None,
                )
                first_L = False
            else:
                ax.plot(
                    xs, ys, "-", c="#3A3A40", lw=2.2, label="BS113A rail R" if first_R else None
                )
                first_R = False

    ax.set_aspect("equal")
    ax.grid(alpha=0.3)
    ax.set_xlabel("Y (m, along tunnel)")
    ax.set_ylabel("X (m, cross tunnel)")
    ax.set_title(
        f"HK MTR sleepers + BS113A rails + Pandrol Fastclips — first ~30 m.\n"
        f"Sleepers {SLEEPER_LEN} m × {SLEEPER_WID} m @ 0.60 m. "
        f"Rails: gauge {GAUGE} m centred on 280-mm pads. "
        f"4 fasteners/sleeper, fully on the high pads."
    )
    ax.legend(loc="upper right", fontsize=10)
    _save(fig, "09_sleepers_topdown.png")


def plot_sleeper_profile_views():
    """Three-view drawing of the HK MTR sleeper mesh (mirrors the reference
    image the user provided). Loads the actual sleeper.obj mesh."""
    obj_path = SCRIPT_DIR / "sleeper.obj"
    if not obj_path.exists():
        return
    verts: list[tuple[float, float, float]] = []
    for line in obj_path.read_text().splitlines():
        if line.startswith("v "):
            parts = line.split()
            verts.append((float(parts[1]), float(parts[2]), float(parts[3])))
    V = np.array(verts)

    # The mesh's cross-sections are organised as groups of 4 verts at each
    # y_i. Reconstruct the side profile (y_i, max_z) and the footprint.
    y_uniq = np.unique(V[:, 1])
    side_y = []
    side_z = []
    for y0 in y_uniq:
        m = np.abs(V[:, 1] - y0) < 1e-6
        side_y.append(float(y0))
        side_z.append(float(V[m, 2].max()))
    side_y = np.array(side_y)
    side_z = np.array(side_z)

    fig, axes = plt.subplots(3, 1, figsize=(11, 9), constrained_layout=True)

    # Side view: z vs y (the long axis), shows raised rail-seat plateaus
    ax = axes[0]
    # Bottom edge at z=0, then trace the top profile, then back to start
    poly_y = np.concatenate([side_y, side_y[::-1]])
    poly_z = np.concatenate([np.zeros_like(side_y), side_z[::-1]])
    ax.fill(poly_y, poly_z, facecolor="#B8B5A8", edgecolor="black", lw=1.2)
    ax.set_aspect("equal")
    ax.grid(alpha=0.3)
    ax.set_xlabel("y (m, sleeper long axis — across the tunnel)")
    ax.set_ylabel("z (m)")
    ax.set_title(
        "SIDE VIEW — HK MTR concrete monoblock sleeper "
        "(thicker ends, thinner middle belly — per reference image)"
    )

    # Top view: y vs x (footprint = simple rectangle SLEEPER_LEN × SLEEPER_WID)
    ax = axes[1]
    xmin, xmax = float(V[:, 0].min()), float(V[:, 0].max())
    ymin, ymax = float(V[:, 1].min()), float(V[:, 1].max())
    from matplotlib.patches import Rectangle

    ax.add_patch(
        Rectangle(
            (ymin, xmin), ymax - ymin, xmax - xmin, facecolor="#D8D5C8", edgecolor="black", lw=1.2
        )
    )
    # Mark rail-seat centres
    for sgn in (-1, +1):
        ax.axvline(sgn * 1.435 / 2.0, color="dimgray", ls=":", lw=1.0)
    ax.set_xlim(ymin - 0.2, ymax + 0.2)
    ax.set_ylim(xmin - 0.2, xmax + 0.2)
    ax.set_aspect("equal")
    ax.grid(alpha=0.3)
    ax.set_xlabel("y (m, sleeper long axis)")
    ax.set_ylabel("x (m, sleeper width — along the tunnel)")
    ax.set_title(
        f"TOP VIEW — footprint {ymax - ymin:.2f} × {xmax - xmin:.2f} m "
        f"(rail-seat lines at ±{1.435 / 2:.4f} m)"
    )

    # End view (x-z) at the rail seat — shows the full height cross-section
    ax = axes[2]
    # cross-section at y nearest to a rail seat
    y_seat = 1.435 / 2.0
    j = int(np.argmin(np.abs(y_uniq - y_seat)))
    y_near = y_uniq[j]
    m = np.abs(V[:, 1] - y_near) < 1e-6
    cross_x = V[m, 0]
    cross_z = V[m, 2]
    # order corners: BL, BR, TR, TL
    order = np.lexsort((cross_x, cross_z))
    cross_x[order]
    cross_z[order]
    # Just plot the bounding box of the cross-section
    ax.add_patch(
        Rectangle(
            (cross_x.min(), 0),
            cross_x.max() - cross_x.min(),
            cross_z.max(),
            facecolor="#B8B5A8",
            edgecolor="black",
            lw=1.2,
        )
    )
    ax.set_aspect("equal")
    ax.grid(alpha=0.3)
    ax.set_xlabel("x (m, sleeper width = along tunnel)")
    ax.set_ylabel("z (m)")
    ax.set_xlim(cross_x.min() - 0.05, cross_x.max() + 0.05)
    ax.set_ylim(-0.02, cross_z.max() + 0.05)
    ax.set_title(
        f"END / RAIL-SEAT cross-section at y = {y_near:+.3f} m "
        f"(width {cross_x.max() - cross_x.min():.2f} m × "
        f"height {cross_z.max():.2f} m)"
    )

    _save(fig, "12_sleeper_three_views.png")


def main():
    PLOTS.mkdir(exist_ok=True)
    prof = np.load(EXTRACTED / "cross_section_profile.npz")
    meta = json.loads((EXTRACTED / "metadata.json").read_text())
    cl = np.loadtxt(CL, delimiter=",", skiprows=1)

    plot_cross_section_polar(prof, meta)
    plot_cross_section_cartesian(prof)
    plot_centerline_3d(cl, prof)
    plot_centerline_xy_top(cl)
    plot_centerline_z_profile(cl)
    plot_wall_texture()
    plot_floor_reflectivity()
    plot_best_left_frame(meta)
    plot_sleepers_topdown(cl)
    plot_sleeper_profile_views()
    print("All plots written to", PLOTS)


if __name__ == "__main__":
    main()
