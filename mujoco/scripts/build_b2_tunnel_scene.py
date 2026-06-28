"""
Build a single self-contained MuJoCo scene that drops the Unitree **B2** quadruped
into the validated shield-tunnel world.

It merges:
    mujoco/tunnel.xml                 (the tunnel: walls, floor, sleepers, rails, LEDs)
    task/b2_model/b2.xml              (the B2 robot: bodies, actuators, sensors)
into:
    mujoco/tunnel_b2.xml              (the "standard" combined scene -> load this one)

Why a generated file (instead of hand-editing 8k lines or using <include>):
  * tunnel.xml and b2.xml each carry their OWN <compiler>/<option>, so a plain
    <include> would fight over those settings. Merging the parsed trees is robust.
  * The merge is reproducible: re-run this script if either source changes.

Key fixes applied during the merge (these are the easy-to-get-wrong bits):
  * compiler angle -> "radian"  (B2 joint ranges/keyframe are radians; the tunnel
    only uses quaternions + positions, which are unit-agnostic, so this is safe).
  * inertiafromgeom -> "auto"   (tunnel forced "true" which would OVERWRITE B2's
    explicit per-body inertials with zero-density-geom garbage; "auto" respects them).
  * B2 collision class gets contype/conaffinity = 1/1.  The tunnel's global <default>
    sets geom contype/conaffinity = 0/0; without this override the B2 feet would
    inherit 0/0 and fall straight through the floor.
  * B2 base is placed at the tunnel portal, on the floor, facing down-tunnel.

Run:  python mujoco/scripts/build_b2_tunnel_scene.py
"""

from __future__ import annotations

import os
import xml.etree.ElementTree as ET

import numpy as np

import mujoco

HERE = os.path.dirname(os.path.abspath(__file__))
MUJOCO_DIR = os.path.dirname(HERE)  # .../rss/mujoco
REPO = os.path.dirname(MUJOCO_DIR)  # .../rss

TUNNEL_XML = os.path.join(MUJOCO_DIR, "tunnel.xml")
B2_XML = os.path.join(REPO, "task", "b2_model", "b2.xml")
CENTERLINE = os.path.join(MUJOCO_DIR, "tunnel_centerline.csv")
OUT_XML = os.path.join(MUJOCO_DIR, "tunnel_b2.xml")

# B2 mesh files live here; meshdir stays "." (the mujoco/ dir), so reference them
# relative to that: mujoco/../task/b2_model/assets/<file>
B2_MESH_PREFIX = "../task/b2_model/assets/"

# nominal *standing* leg pose (radians): hip, thigh, calf  (per leg).
# NOTE: b2.xml's "home" keyframe (0,1.28,-2.84) is a folded/sitting pose, not a
# stance, so we define our own standing posture here. ~0.50 m hip height.
STAND = dict(hip=0.0, thigh=0.8, calf=-1.6)
FLOOR_BELOW_CENTERLINE = 2.0  # measured: floor mesh is exactly 2 m under centerline
STAND_HEIGHT = 0.50  # base height above the floor in the stance pose


def _yaw_quat(yaw: float):
    return (float(np.cos(yaw / 2)), 0.0, 0.0, float(np.sin(yaw / 2)))


def main():
    cl = np.loadtxt(CENTERLINE, delimiter=",", skiprows=1)
    x0, y0, z0_cl = cl[0]
    tangent = cl[1, :2] - cl[0, :2]
    yaw0 = float(np.arctan2(tangent[1], tangent[0]))
    base_z = float(z0_cl - FLOOR_BELOW_CENTERLINE + STAND_HEIGHT)
    qw, qx, qy, qz = _yaw_quat(yaw0)

    tunnel = ET.parse(TUNNEL_XML)
    troot = tunnel.getroot()
    b2 = ET.parse(B2_XML)
    broot = b2.getroot()

    troot.set("model", "shield_tunnel_b2")

    # ---- compiler ----
    comp = troot.find("compiler")
    comp.set("angle", "radian")
    comp.set("inertiafromgeom", "auto")
    comp.set("autolimits", "true")

    # ---- assets: append B2 meshes with path prefix ----
    asset = troot.find("asset")
    for mesh in broot.find("asset").findall("mesh"):
        mesh.set("file", B2_MESH_PREFIX + mesh.get("file"))
        asset.append(mesh)

    # ---- defaults: append the whole B2 class tree, fixing collision filtering ----
    b2_default = broot.find("default").find("default[@class='b2']")
    coll_geom = b2_default.find("default[@class='collision']").find("geom")
    coll_geom.set("contype", "1")
    coll_geom.set("conaffinity", "1")
    troot.find("default").append(b2_default)

    # ---- worldbody: drop the B2 base at the portal, on the floor, facing in ----
    base = broot.find("worldbody").find("body[@name='base_link']")
    base.set("pos", f"{x0:.6f} {y0:.6f} {base_z:.6f}")
    base.set("quat", f"{qw:.6f} {qx:.6f} {qy:.6f} {qz:.6f}")
    troot.find("worldbody").append(base)

    # ---- actuators / sensors: take B2's verbatim (tunnel has none) ----
    troot.append(broot.find("actuator"))
    troot.append(broot.find("sensor"))

    # ---- keyframe: rewrite to portal pose + standing leg posture ----
    key = broot.find("keyframe").find("key")
    qpos = [x0, y0, base_z, qw, qx, qy, qz] + [STAND["hip"], STAND["thigh"], STAND["calf"]] * 4
    ctrl = [STAND["hip"], STAND["thigh"], STAND["calf"]] * 4  # PD targets (see runner)
    key.set("qpos", " ".join(f"{v:.6f}" for v in qpos))
    key.set("ctrl", " ".join(f"{v:.6f}" for v in ctrl))
    troot.append(broot.find("keyframe"))

    ET.indent(tunnel, space="  ")
    tunnel.write(OUT_XML, encoding="unicode", xml_declaration=False)

    # ---- compile-check so we never ship a broken scene ----
    m = mujoco.MjModel.from_xml_path(OUT_XML)
    print(f"[ok] wrote {OUT_XML}")
    print(f"     nbody={m.nbody} njnt={m.njnt} nq={m.nq} nu={m.nu} ngeom={m.ngeom}")
    print(
        f"     B2 portal pose: pos=({x0:.2f},{y0:.2f},{base_z:.2f}) yaw={np.degrees(yaw0):.1f} deg"
    )


if __name__ == "__main__":
    main()
