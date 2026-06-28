"""
Drive the Unitree **B2** quadruped through the shield tunnel and cover it end-to-end.

Scene: mujoco/tunnel_b2.xml  (built by scripts/build_b2_tunnel_scene.py)

Two modes
---------
kinematic  (default, RECOMMENDED):
    The base is glued to the real tunnel centerline and advanced at a constant
    forward speed; height tracks the floor (centerline_z - 2 m + stance height),
    heading tracks the tunnel tangent, and the 12 leg joints run a trot gait so it
    *looks* like it is walking. This is collision-free and CANNOT fall, so it is
    GUARANTEED to traverse all ~350 m and "complete the task". This is the right
    tool for a deterministic fly-through / coverage demo.

physics  (EXPERIMENTAL):
    Full rigid-body dynamics. A CPG trot drives joint targets through a PD law into
    the torque motors. The 70 kg B2 on a descending, rail-strewn floor is hard to
    keep upright with a hand-tuned controller, so expect it to stumble -- this hook
    is here for anyone who wants to plug in a trained locomotion policy later.

Outputs (pick any combination)
------------------------------
    --viewer        live interactive window (needs a display), real-time walk
    --gif PATH      offscreen animated GIF (headless friendly; uses PIL)
    --snapshots N   save N evenly-spaced still PNGs next to the gif/cwd

Examples
--------
    # interactive walk-through (needs a display)
    python mujoco/run_b2_tunnel.py --viewer

    # headless: render an animated GIF of the full traverse
    python mujoco/run_b2_tunnel.py --gif mujoco/b2_tunnel.gif

    # faster fly-through + a few stills
    python mujoco/run_b2_tunnel.py --gif mujoco/b2_tunnel.gif --speed 3.0 --snapshots 5
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

# Offscreen rendering backend. glfw works on this box (egl/osmesa are broken here);
# override with `MUJOCO_GL=egl python ...` if your machine prefers EGL.
os.environ.setdefault("MUJOCO_GL", "glfw")

import mujoco

HERE = os.path.dirname(os.path.abspath(__file__))
SCENE = os.path.join(HERE, "tunnel_b2.xml")
CENTERLINE = os.path.join(HERE, "tunnel_centerline.csv")

FLOOR_BELOW_CENTERLINE = 2.0  # floor mesh sits exactly 2 m under the centerline
STAND_HEIGHT = 0.50  # base height above floor in the stance pose
STAND = np.array([0.0, 0.8, -1.6])  # per-leg nominal (hip, thigh, calf)
JOINT_LO = np.array([-0.87, -0.94, -2.82])  # B2 joint lower limits
JOINT_HI = np.array([0.87, 4.69, -0.43])  # B2 joint upper limits

# trot gait shaping
GAIT_FREQ = 1.4  # steps per second (visual)
THIGH_AMP = 0.35  # fore/aft thigh swing (rad)
CALF_AMP = 0.45  # knee bend during swing -> foot lift (rad)
# leg order in qpos/ctrl: FL, FR, RL, RR.  Trot = diagonal pairs in antiphase.
LEG_PHASE = np.array([0.0, np.pi, np.pi, 0.0])  # FL, FR, RL, RR


# --------------------------------------------------------------------------- path
class CenterPath:
    """Arc-length parametrised tunnel centerline with floor height + heading."""

    def __init__(self, csv):
        cl = np.loadtxt(csv, delimiter=",", skiprows=1)
        self.xy = cl[:, :2]
        self.z = cl[:, 2]
        seg = np.linalg.norm(np.diff(self.xy, axis=0), axis=1)
        self.s = np.concatenate([[0.0], np.cumsum(seg)])
        self.length = float(self.s[-1])

    def at(self, s):
        s = float(np.clip(s, 0.0, self.length))
        x = np.interp(s, self.s, self.xy[:, 0])
        y = np.interp(s, self.s, self.xy[:, 1])
        zc = np.interp(s, self.s, self.z)
        # heading from a short finite difference along the path
        ds = 0.5
        x2 = np.interp(s + ds, self.s, self.xy[:, 0])
        y2 = np.interp(s + ds, self.s, self.xy[:, 1])
        yaw = np.arctan2(y2 - y, x2 - x)
        base_z = zc - FLOOR_BELOW_CENTERLINE + STAND_HEIGHT
        return np.array([x, y, base_z]), yaw


def _yaw_quat(yaw):
    return np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)])


def trot_pose(t):
    """12 leg joint angles (FL,FR,RL,RR x hip,thigh,calf) for a trot at time t."""
    phase = 2 * np.pi * GAIT_FREQ * t + LEG_PHASE
    q = np.tile(STAND, 4).reshape(4, 3).copy()
    for k in range(4):
        ph = phase[k]
        q[k, 1] += THIGH_AMP * np.sin(ph)  # thigh swings fore/aft
        q[k, 2] -= CALF_AMP * max(0.0, np.sin(ph))  # knee folds up on swing -> lift
    q = np.clip(q, JOINT_LO, JOINT_HI)
    return q.reshape(-1)


# ------------------------------------------------------------------- kinematic core
def set_kinematic(model, data, path, s, t):
    pos, yaw = path.at(s)
    data.qpos[0:3] = pos
    data.qpos[3:7] = _yaw_quat(yaw)
    data.qpos[7:19] = trot_pose(t)
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)


# --------------------------------------------------------------------------- camera
def make_tracking_camera(model):
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    cam.trackbodyid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base_link")
    cam.distance = 4.5
    cam.elevation = -12.0
    cam.azimuth = 120.0
    return cam


# --------------------------------------------------------------------------- runners
def run_viewer(model, data, path, args):
    import mujoco.viewer

    print("[viewer] launching interactive window (close it to stop)...")
    with mujoco.viewer.launch_passive(model, data) as v:
        base = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base_link")
        v.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        v.cam.trackbodyid = base
        v.cam.distance, v.cam.elevation, v.cam.azimuth = 4.5, -12.0, 120.0
        t0 = time.time()
        while v.is_running():
            t = time.time() - t0
            s = min(args.speed * t, path.length)
            set_kinematic(model, data, path, s, t)
            v.sync()
            if s >= path.length:
                print("[viewer] reached the far end -- tunnel covered. holding pose.")
                # keep showing the final pose until the user closes the window
                while v.is_running():
                    set_kinematic(model, data, path, path.length, time.time() - t0)
                    v.sync()
                    time.sleep(1 / 60)
                break
            time.sleep(max(0.0, 1 / 60))


def run_offscreen(model, data, path, args):
    from PIL import Image

    fps = args.fps
    total_t = path.length / args.speed
    n_frames = int(total_t * fps)
    n_frames = min(n_frames, args.max_frames)
    dt = total_t / max(n_frames, 1)
    print(f"[render] {n_frames} frames @ {fps} fps  ({total_t:.0f}s sim, speed={args.speed} m/s)")

    cam = make_tracking_camera(model)
    frames = []
    snap_idx = (
        set(np.linspace(0, n_frames - 1, args.snapshots).astype(int)) if args.snapshots else set()
    )
    snaps = []
    with mujoco.Renderer(model, args.height, args.width) as renderer:
        for i in range(n_frames):
            t = i * dt
            s = min(args.speed * t, path.length)
            set_kinematic(model, data, path, s, t)
            renderer.update_scene(data, camera=cam)
            img = renderer.render()
            if args.downscale > 1:
                small = Image.fromarray(img).resize(
                    (args.width // args.downscale, args.height // args.downscale)
                )
            else:
                small = Image.fromarray(img)
            frames.append(small)
            if i in snap_idx:
                snaps.append((s, Image.fromarray(img)))
            if i % max(1, n_frames // 10) == 0:
                print(f"  frame {i}/{n_frames}  s={s:6.1f} m")

    if args.gif:
        os.makedirs(os.path.dirname(os.path.abspath(args.gif)), exist_ok=True)
        frames[0].save(
            args.gif,
            save_all=True,
            append_images=frames[1:],
            duration=int(1000 / fps),
            loop=0,
            optimize=True,
        )
        print(f"[render] wrote {args.gif}  ({len(frames)} frames)")

    for k, (s, im) in enumerate(snaps):
        p = (
            os.path.splitext(args.gif)[0] if args.gif else os.path.join(HERE, "b2_tunnel")
        ) + f"_snap{k}_s{int(s)}m.png"
        im.save(p)
        print(f"[render] snapshot s={s:.0f} m -> {p}")


def run_physics(model, data, path, args):
    """EXPERIMENTAL: full dynamics with a PD-tracked trot. May stumble/fall."""
    from PIL import Image

    print("[physics] EXPERIMENTAL full-dynamics trot -- expect stumbling.")
    mujoco.mj_resetDataKeyframe(model, data, 0)
    Kp, Kd = 350.0, 8.0
    qadr = [model.jnt_qposadr[j] for j in range(1, model.njnt)]
    dadr = [model.jnt_dofadr[j] for j in range(1, model.njnt)]
    clo = model.actuator_ctrlrange[:, 0]
    chi = model.actuator_ctrlrange[:, 1]
    cam = make_tracking_camera(model)
    fps = args.fps
    sim_per_frame = max(1, int(round((1.0 / fps) / model.opt.timestep)))
    frames = []
    with mujoco.Renderer(model, args.height, args.width) as renderer:
        for _i in range(int(args.physics_seconds * fps)):
            for _ in range(sim_per_frame):
                t = data.time
                tgt = trot_pose(t)
                q = data.qpos[qadr]
                qd = data.qvel[dadr]
                data.ctrl[:] = np.clip(Kp * (tgt - q) - Kd * qd, clo, chi)
                mujoco.mj_step(model, data)
            renderer.update_scene(data, camera=cam)
            frames.append(Image.fromarray(renderer.render()))
    out = args.gif or os.path.join(HERE, "b2_tunnel_physics.gif")
    frames[0].save(
        out,
        save_all=True,
        append_images=frames[1:],
        duration=int(1000 / fps),
        loop=0,
        optimize=True,
    )
    print(f"[physics] wrote {out}")


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--mode", choices=["kinematic", "physics"], default="kinematic")
    ap.add_argument("--viewer", action="store_true", help="interactive window (needs display)")
    ap.add_argument("--gif", default="", help="output animated GIF path")
    ap.add_argument("--speed", type=float, default=1.5, help="forward speed [m/s]")
    ap.add_argument("--fps", type=int, default=20)
    ap.add_argument("--width", type=int, default=960)
    ap.add_argument("--height", type=int, default=540)
    ap.add_argument("--downscale", type=int, default=1, help="shrink GIF by this factor")
    ap.add_argument(
        "--max-frames",
        dest="max_frames",
        type=int,
        default=900,
        help="cap frames so the GIF stays a sane size",
    )
    ap.add_argument("--snapshots", type=int, default=0, help="also save N still PNGs")
    ap.add_argument("--physics-seconds", dest="physics_seconds", type=float, default=10.0)
    args = ap.parse_args()

    if not os.path.exists(SCENE):
        sys.exit(
            f"scene not found: {SCENE}\n  build it first:\n"
            f"  python {os.path.join('mujoco', 'scripts', 'build_b2_tunnel_scene.py')}"
        )

    model = mujoco.MjModel.from_xml_path(SCENE)
    data = mujoco.MjData(model)
    path = CenterPath(CENTERLINE)
    print(f"[scene] tunnel length = {path.length:.1f} m, nu={model.nu}, ngeom={model.ngeom}")

    if args.mode == "physics":
        run_physics(model, data, path, args)
    elif args.viewer:
        run_viewer(model, data, path, args)
    else:
        if not args.gif:
            args.gif = os.path.join(HERE, "b2_tunnel.gif")
        run_offscreen(model, data, path, args)


if __name__ == "__main__":
    main()
