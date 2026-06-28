#!/usr/bin/env python3
"""
Extract tunnel ground truth from the LiDAR/camera/IMU .bag.

Single pass over Shield_tunnel1_gamma-001.bag produces, in mujoco/extracted/:
  - cross_section_profile.npz   horseshoe profile (theta, r) in sensor frame
  - pointcloud_sensor.npz       voxelised sensor-frame point cloud (sanity dump)
  - wall_texture.png            512x512 crop from the sharpest left-camera frame
  - floor_reflectivity.png      256x256 reflectivity heatmap from near-floor LiDAR pts
  - metadata.json               counts, ranges, dimensions, frame index used

Method:
  * Each LiDAR scan is in sensor frame ('livox_frame'): +x forward, +y left, +z up.
  * Only NEAR-field points (|x| < FORWARD_SLAB_M) are used for cross-section
    geometry -- they sit in the (y,z) plane perpendicular to motion, so
    accumulating them across all 5427 scans gives a robust cross-section profile.
  * Polar histogram in (y,z): 360 / ANGLE_BIN_DEG bins. Per bin we keep the 95th
    percentile range -- robust to glass/rail outliers, captures the wall.
  * Floor reflectivity: points with z < FLOOR_Z + tol; 2D histogram of mean
    reflectivity over a fixed grid.
  * Wall texture: pick the sharpest left-camera frame (Sobel-energy proxy) and
    crop a centred 512x512 patch from the lower-left quadrant, which the
    sample frame shows is clean concrete wall (no rails, no railings).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from rosbags.highlevel import AnyReader
from rosbags.typesys import Stores, get_types_from_msg, get_typestore

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent
BAG_PATH = PROJECT_ROOT / "dataset" / "Shield_tunnel1_gamma-001.bag"
OUT_DIR = SCRIPT_DIR.parent / "extracted"
OUT_DIR.mkdir(parents=True, exist_ok=True)

FORWARD_SLAB_M = 4.0  # near-field slab |x| < this used for cross-section
VOXEL_M = 0.05  # voxel downsample for sensor cloud dump
ANGLE_BIN_DEG = 2.0  # cross-section bin width
RADIUS_PERCENTILE = 95.0  # robust wall position per angle bin
MIN_PTS_PER_BIN = 50  # discard sparse bins
TEXTURE_PATCH = 512  # wall-texture crop size
FLOOR_GRID_M = 0.05  # floor-reflectivity grid resolution
FLOOR_HALF_EXTENT_M = 3.0  # ±this in y for floor texture
FLOOR_DEPTH_BELOW_SENSOR_M = 1.6  # lidar→floor distance (from quick probe)


# Livox custom-message schemas
LIVOX_MSG = """Header header
uint64 timebase
uint32 point_num
uint8 lidar_id
uint8[3] rsvd
CustomPoint[] points
"""
LIVOX_POINT = """uint32 offset_time
float32 x
float32 y
float32 z
uint8 reflectivity
uint8 tag
uint8 line
"""


def build_typestore():
    ts = get_typestore(Stores.ROS1_NOETIC)
    extras = {}
    extras.update(get_types_from_msg(LIVOX_POINT, "livox_ros_driver/msg/CustomPoint"))
    extras.update(get_types_from_msg(LIVOX_MSG, "livox_ros_driver/msg/CustomMsg"))
    ts.register(extras)
    return ts


def jpeg_sharpness(jpeg_bytes: bytes) -> float:
    """Sobel-magnitude variance as a cheap focus/sharpness proxy.

    Heavier libs (PIL/cv2) avoided; we use numpy on a downsampled gray array.
    """
    # Find SOS marker and skip header; minimal JPEG dimension parse.
    # Simpler: decode via Pillow if available; fall back to size as a proxy.
    try:
        import io

        from PIL import Image

        img = Image.open(io.BytesIO(jpeg_bytes)).convert("L")
        # Downsample for speed
        img = img.resize((img.width // 4, img.height // 4))
        a = np.asarray(img, dtype=np.float32)
        gx = a[:, 1:] - a[:, :-1]
        gy = a[1:, :] - a[:-1, :]
        return float(np.var(gx) + np.var(gy))
    except Exception:
        return float(len(jpeg_bytes))  # fallback: bigger compressed size ~ more detail


def main():
    print(f"Reading bag: {BAG_PATH}")
    if not BAG_PATH.exists():
        raise SystemExit(f"Bag not found: {BAG_PATH}")
    ts = build_typestore()

    # Accumulators
    slab_xs: list[np.ndarray] = []
    slab_ys: list[np.ndarray] = []
    slab_zs: list[np.ndarray] = []
    slab_rs: list[np.ndarray] = []  # reflectivity

    best_sharpness = -1.0
    best_frame_bytes: bytes | None = None
    best_frame_idx = -1
    cam_frames_seen = 0

    n_scans = 0
    total_pts = 0
    with AnyReader([BAG_PATH], default_typestore=ts) as r:
        lidar_conn = [c for c in r.connections if c.topic == "/livox/lidar"]
        cam_conn = [c for c in r.connections if c.topic == "/left_camera/image/compressed"]
        n_lidar = sum(c.msgcount for c in lidar_conn)
        n_cam = sum(c.msgcount for c in cam_conn)
        print(f"  lidar scans: {n_lidar}   cam frames: {n_cam}")

        for con, _, raw in r.messages(connections=lidar_conn + cam_conn):
            if con.topic == "/livox/lidar":
                msg = r.deserialize(raw, con.msgtype)
                # Vectorise: rosbags gives a list of CustomPoint structs;
                # we read fields once per scan, not per point.
                pts = msg.points
                xs = np.fromiter((p.x for p in pts), dtype=np.float32, count=len(pts))
                ys = np.fromiter((p.y for p in pts), dtype=np.float32, count=len(pts))
                zs = np.fromiter((p.z for p in pts), dtype=np.float32, count=len(pts))
                rs = np.fromiter((p.reflectivity for p in pts), dtype=np.uint8, count=len(pts))

                # discard exact-zero phantom returns
                nonzero = (xs != 0) | (ys != 0) | (zs != 0)
                xs = xs[nonzero]
                ys = ys[nonzero]
                zs = zs[nonzero]
                rs = rs[nonzero]
                total_pts += len(xs)

                # Slab around the sensor in x: cross-section + floor work
                near = np.abs(xs) < FORWARD_SLAB_M
                slab_xs.append(xs[near])
                slab_ys.append(ys[near])
                slab_zs.append(zs[near])
                slab_rs.append(rs[near])

                n_scans += 1
                if n_scans % 500 == 0:
                    print(
                        f"    {n_scans}/{n_lidar} scans  pts={total_pts:,}  "
                        f"slab pts={sum(len(a) for a in slab_xs):,}"
                    )
            else:  # camera
                msg = r.deserialize(raw, con.msgtype)
                cam_frames_seen += 1
                # Only score every 20th frame for speed
                if cam_frames_seen % 20 != 0:
                    continue
                sharp = jpeg_sharpness(bytes(msg.data))
                if sharp > best_sharpness:
                    best_sharpness = sharp
                    best_frame_bytes = bytes(msg.data)
                    best_frame_idx = cam_frames_seen

    print(
        f"Done reading. lidar scans={n_scans}  total pts={total_pts:,}  "
        f"slab pts={sum(len(a) for a in slab_xs):,}"
    )
    print(
        f"Camera frames seen={cam_frames_seen}; best sharpness frame #{best_frame_idx} "
        f"score={best_sharpness:.1f}"
    )

    # --- aggregate slab ---
    X = np.concatenate(slab_xs) if slab_xs else np.empty(0, np.float32)
    Y = np.concatenate(slab_ys) if slab_ys else np.empty(0, np.float32)
    Z = np.concatenate(slab_zs) if slab_zs else np.empty(0, np.float32)
    R = np.concatenate(slab_rs) if slab_rs else np.empty(0, np.uint8)
    print(f"Slab aggregated: {len(Y):,} points")

    # --- horseshoe cross-section ---
    theta = np.arctan2(Z, Y)  # 0 = +Y (right), pi/2 = +Z (up)
    radius = np.sqrt(Y * Y + Z * Z)
    bin_edges = np.arange(-180.0, 180.0 + ANGLE_BIN_DEG, ANGLE_BIN_DEG)
    n_bins = len(bin_edges) - 1
    theta_deg = np.degrees(theta)
    idx = np.digitize(theta_deg, bin_edges) - 1
    idx = np.clip(idx, 0, n_bins - 1)

    profile_theta = np.zeros(n_bins, dtype=np.float64)
    profile_r = np.zeros(n_bins, dtype=np.float64)
    profile_count = np.zeros(n_bins, dtype=np.int64)
    for b in range(n_bins):
        sel = idx == b
        c = int(sel.sum())
        profile_count[b] = c
        profile_theta[b] = math.radians(0.5 * (bin_edges[b] + bin_edges[b + 1]))
        if c >= MIN_PTS_PER_BIN:
            profile_r[b] = float(np.percentile(radius[sel], RADIUS_PERCENTILE))
        else:
            profile_r[b] = float("nan")

    # Fill sparse bins by linear interpolation in theta (the lidar-coverage gap
    # at the front; the wall is continuous so this is a safe interpolation).
    good = ~np.isnan(profile_r)
    if not good.any():
        raise SystemExit("No valid profile bins")
    # Wrap-aware interp: extend +/- one period
    th_ext = np.concatenate(
        [profile_theta[good] - 2 * math.pi, profile_theta[good], profile_theta[good] + 2 * math.pi]
    )
    r_ext = np.concatenate([profile_r[good]] * 3)
    profile_r_filled = np.interp(profile_theta, th_ext, r_ext)

    # Stats
    width_y = float(np.nanmax(Y) - np.nanmin(Y))
    height_z = float(np.nanmax(Z) - np.nanmin(Z))
    top_r = float(
        np.nanmax(
            profile_r_filled[
                (profile_theta > math.radians(60)) & (profile_theta < math.radians(120))
            ]
        )
    )
    floor_z = float(np.percentile(Z, 1.0))  # 1st pctl = floor depth below sensor

    print(
        f"Cross-section: width Y={width_y:.2f} m  height Z={height_z:.2f} m  "
        f"top-arch r={top_r:.2f} m  floor z={floor_z:.2f} m"
    )

    np.savez(
        OUT_DIR / "cross_section_profile.npz",
        theta=profile_theta,
        radius=profile_r_filled,
        radius_raw=profile_r,
        count=profile_count,
        angle_bin_deg=ANGLE_BIN_DEG,
        percentile=RADIUS_PERCENTILE,
        forward_slab_m=FORWARD_SLAB_M,
    )

    # --- slab cloud dump (voxel-downsampled) ---
    # The slab (|x|<FORWARD_SLAB_M near-field points) IS our useful sensor cloud:
    # it's what shaped the cross-section profile and floor texture. Voxel-dedup
    # for compact storage.
    if len(Y):
        slab_xyzr = np.column_stack([X, Y, Z, R.astype(np.float32)]).astype(np.float32)
        vx = np.floor(slab_xyzr[:, 0] / VOXEL_M).astype(np.int64)
        vy = np.floor(slab_xyzr[:, 1] / VOXEL_M).astype(np.int64)
        vz = np.floor(slab_xyzr[:, 2] / VOXEL_M).astype(np.int64)
        key = (vx + (1 << 20)) | ((vy + (1 << 20)) << 21) | ((vz + (1 << 20)) << 42)
        _, uniq = np.unique(key, return_index=True)
        voxel_arr = slab_xyzr[uniq]
        del slab_xyzr, vx, vy, vz, key, uniq
    else:
        voxel_arr = np.empty((0, 4), dtype=np.float32)
    print(f"Voxel-dedup slab cloud: {voxel_arr.shape[0]:,} pts")
    np.savez(
        OUT_DIR / "pointcloud_sensor.npz",
        xyzr=voxel_arr,
        voxel_m=VOXEL_M,
        note="slab |x|<FORWARD_SLAB_M voxel-downsampled in sensor frame",
    )

    # --- floor reflectivity texture ---
    floor_mask = Z < floor_z + 0.25
    fy = Y[floor_mask]
    Z[floor_mask]
    fr = R[floor_mask]
    fx = X[floor_mask]
    print(f"Floor pts: {floor_mask.sum():,}")
    # Project floor pts onto (x, y) — but we're in sensor frame and the lidar
    # is moving; near-slab x is bounded to [-FORWARD_SLAB_M,+FORWARD_SLAB_M],
    # so let's tile in (x mod period, y) for a repeatable patch.
    gy_n = int(2 * FLOOR_HALF_EXTENT_M / FLOOR_GRID_M)
    gx_n = int(2 * FORWARD_SLAB_M / FLOOR_GRID_M)
    floor_img = np.zeros((gy_n, gx_n), dtype=np.float64)
    floor_cnt = np.zeros((gy_n, gx_n), dtype=np.int64)
    iy = np.clip(((fy + FLOOR_HALF_EXTENT_M) / FLOOR_GRID_M).astype(np.int64), 0, gy_n - 1)
    ix = np.clip(((fx + FORWARD_SLAB_M) / FLOOR_GRID_M).astype(np.int64), 0, gx_n - 1)
    for k in range(len(fy)):
        floor_img[iy[k], ix[k]] += float(fr[k])
        floor_cnt[iy[k], ix[k]] += 1
    with np.errstate(invalid="ignore", divide="ignore"):
        floor_img = floor_img / np.maximum(floor_cnt, 1)
    # Fill empty cells with neighbourhood mean (one pass)
    empty = floor_cnt == 0
    if empty.any() and (~empty).any():
        floor_img[empty] = float(floor_img[~empty].mean())
    # Normalise to 0..255
    fi = floor_img - floor_img.min()
    fi = (fi / (fi.max() + 1e-9) * 255.0).astype(np.uint8)
    # Resize/pad to 256x256 (or save as-is, then PIL handles resize on use)
    try:
        from PIL import Image

        Image.fromarray(fi).resize((256, 256), Image.BILINEAR).save(
            OUT_DIR / "floor_reflectivity.png"
        )
        print(f"Wrote {OUT_DIR / 'floor_reflectivity.png'} (256x256, mean refl)")
    except Exception as e:
        print(f"PIL unavailable for floor PNG: {e}")
        np.save(OUT_DIR / "floor_reflectivity.npy", fi)

    # --- wall texture from best camera frame ---
    if best_frame_bytes is not None:
        (OUT_DIR / "best_left_frame.jpg").write_bytes(best_frame_bytes)
        try:
            import io

            from PIL import Image

            img = Image.open(io.BytesIO(best_frame_bytes)).convert("RGB")
            W, H = img.size
            # Inspected the actual extracted best frame (frame #5120 from this
            # specific bag) and chose the cleanest concrete wall patch:
            # middle-of-frame, slightly above centre. Avoids the yellow safety
            # railing (left), the workers + tripod (centre-bottom), and the
            # red paint marks on the ceiling (top-right).
            patch_src_w, patch_src_h = 200, 200
            cx = int(W * 0.46)
            cy = int(H * 0.32)
            box = (cx, cy, cx + patch_src_w, cy + patch_src_h)
            wall = img.crop(box).resize((TEXTURE_PATCH, TEXTURE_PATCH), Image.LANCZOS)
            wall.save(OUT_DIR / "wall_texture.png")
            print(
                f"Wrote {OUT_DIR / 'wall_texture.png'} ({TEXTURE_PATCH}x{TEXTURE_PATCH}, "
                f"crop {box} from frame#{best_frame_idx})"
            )
        except Exception as e:
            print(f"Wall texture extraction failed: {e}")

    # --- metadata ---
    meta = {
        "bag_path": str(BAG_PATH),
        "lidar_scans_read": int(n_scans),
        "lidar_pts_total": int(total_pts),
        "voxel_pts_kept": int(voxel_arr.shape[0]),
        "voxel_m": VOXEL_M,
        "slab_pts": int(len(Y)),
        "forward_slab_m": FORWARD_SLAB_M,
        "angle_bin_deg": ANGLE_BIN_DEG,
        "radius_percentile": RADIUS_PERCENTILE,
        "cross_section": {
            "width_y_m": width_y,
            "height_z_m": height_z,
            "top_arch_radius_m": top_r,
            "floor_z_below_sensor_m": floor_z,
        },
        "camera_frames_seen": int(cam_frames_seen),
        "camera_best_frame_idx": int(best_frame_idx),
        "camera_best_sharpness": float(best_sharpness),
    }
    (OUT_DIR / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Wrote {OUT_DIR / 'metadata.json'}")
    print("All extraction artefacts written to", OUT_DIR)


if __name__ == "__main__":
    main()
