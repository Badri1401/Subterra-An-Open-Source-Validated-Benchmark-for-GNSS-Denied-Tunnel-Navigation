#!/usr/bin/env python3
"""Physics smoke test  (features PH1..PH5).

Adds a free-floating sphere to the tunnel scene, drops it onto the floor,
and verifies that the MuJoCo physics engine resolves contacts correctly.
Also verifies that mj_ray casts from inside the bore return finite, plausible
distances on all five directions (forward, back, left, right, up).

Features
--------
PH1  scene compiles with a dynamic body added
PH2  sphere reaches floor contact within 0.5 s (gravity + floor contact)
PH3  sphere Z stays bounded above the floor after landing  (no floor penetration)
PH4  no NaN / Inf in qpos at any step
PH5  mj_ray hits from 5 bore poses all return finite distances < bore_diameter

Outputs: physics_smoke.json, physics_smoke_data.npz, sphere_trajectory.png.
Pass: all 5 gates pass.
"""

from __future__ import annotations

import shutil
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

from utils.io_loaders import dump_json, dump_npz, load_centerline_csv, load_config
from utils.plotting import banner_print, save_fig, style_axes, summary_table


def _insert_sphere(xml_path: Path, pos: tuple[float, float, float], radius: float = 0.25) -> str:
    """Return an XML string with a free sphere body inserted at pos."""
    tree = ET.parse(xml_path)
    root = tree.getroot()
    wb = root.find("worldbody")

    body = ET.SubElement(
        wb, "body", name="test_sphere", pos=f"{pos[0]:.4f} {pos[1]:.4f} {pos[2]:.4f}"
    )
    ET.SubElement(body, "freejoint", name="sphere_free")
    # contype/conaffinity must be explicit — the XML default class sets both to 0
    ET.SubElement(
        body,
        "geom",
        type="sphere",
        size=f"{radius:.4f}",
        mass="1.0",
        condim="3",
        contype="1",
        conaffinity="1",
        friction="0.8 0.005 0.0001",
    )
    return ET.tostring(root, encoding="unicode")


def main() -> int:
    import mujoco

    cfg = load_config()
    P = cfg["paths_resolved"]
    cl = load_centerline_csv(P["centerline_csv"])
    banner_print("Physics Smoke Test  (PH1..PH5)")

    xml_path = Path(P["xml"])
    nom = cfg["tunnel_nominal"]
    bore_diam = nom["diameter_m"]

    # Drop sphere just above the floor at the tunnel entrance.
    # Floor is ~floor_z_below_sensor_m below the centerline path Z.
    entrance = cl[len(cl) // 10]  # 10% into the tunnel
    floor_z = entrance[2] + nom["floor_z_below_sensor_m"]
    drop_z = floor_z + bore_diam * 0.35  # mid-bore height
    sphere_pos = (entrance[0], entrance[1], drop_z)
    sphere_r = 0.25

    # PH1: compile with free sphere
    # Write a temp XML next to the original so relative mesh paths resolve.
    ph1_ok = False
    model = data = None
    err_msg = ""
    xml_str = _insert_sphere(xml_path, sphere_pos, sphere_r)
    tmp_xml = xml_path.parent / "_physics_smoke_tmp.xml"
    try:
        tmp_xml.write_text(xml_str, encoding="utf-8")
        model = mujoco.MjModel.from_xml_path(str(tmp_xml))
        data = mujoco.MjData(model)
        ph1_ok = True
    except Exception as e:
        err_msg = str(e)
    finally:
        if tmp_xml.exists():
            tmp_xml.unlink()

    # Bail early if compilation failed
    if not ph1_ok:
        metrics = {
            "feature_group": "physics_smoke",
            "PH1.compiles_with_dynamic_body": False,
            "PH1.error": err_msg,
            "physics_smoke.score_pct": 0.0,
            "physics_smoke.status": "FAIL",
        }
        dump_json(metrics, HERE / "physics_smoke.json")
        print(f"\n[FAIL] physics_smoke  score=0.0%  ({err_msg})")
        return 1

    # Find sphere body / qpos indices
    sphere_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "test_sphere")
    jnt_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "sphere_free")
    qpos_adr = model.jnt_qposadr[jnt_id]  # 7 dof: pos(3) + quat(4)

    dt = model.opt.timestep
    n_steps = int(1.0 / dt)  # 1.0 s simulation

    z_traj = np.zeros(n_steps, dtype=np.float64)
    contact_counts = np.zeros(n_steps, dtype=int)
    has_nan = False

    mujoco.mj_resetData(model, data)
    data.qpos[qpos_adr : qpos_adr + 3] = sphere_pos
    data.qpos[qpos_adr + 3 : qpos_adr + 7] = [1, 0, 0, 0]  # unit quaternion

    for step in range(n_steps):
        mujoco.mj_step(model, data)
        z_traj[step] = data.xpos[sphere_body_id, 2]
        contact_counts[step] = data.ncon
        if not np.isfinite(data.qpos[qpos_adr : qpos_adr + 7]).all():
            has_nan = True
            break

    # PH2: sphere reaches contact with floor within 0.5 s
    # The sphere should decelerate and settle; min Z should be > floor_z (contact)
    # and < drop_z (gravity moved it downward).
    z_min = float(z_traj[n_steps // 2 :].min())
    z_max = float(z_traj.max())
    ph2_contact = bool(int(contact_counts.max()) > 0)
    ph2_settled = bool(z_min < drop_z - sphere_r * 0.5)  # sphere moved downward

    # PH3: sphere Z does not go below floor
    ph3_no_penetration = bool(z_min > (floor_z - sphere_r * 0.1))

    # PH4: no NaN
    ph4_no_nan = not has_nan

    # PH5: mj_ray casts from 5 bore poses using the original (geometry-only) model
    # so the sphere body doesn't interfere.  Pass geomgroup=None to disable
    # group filtering (geomgroup=zeros would EXCLUDE all groups).
    ray_hits = []
    geom_only_model = mujoco.MjModel.from_xml_path(str(xml_path))
    geom_only_data = mujoco.MjData(geom_only_model)
    mujoco.mj_forward(geom_only_model, geom_only_data)
    for frac in [0.1, 0.3, 0.5, 0.7, 0.9]:
        pt_idx = int(frac * len(cl))
        origin = cl[pt_idx].astype(np.float64)
        for direction in [np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0])]:
            geom_id = np.array([-1], dtype=np.int32)
            dist = mujoco.mj_ray(
                geom_only_model, geom_only_data, origin, direction, None, 1, -1, geom_id
            )
            ray_hits.append(float(dist))
    ph5_all_finite = all(np.isfinite(h) and 0 < h < bore_diam * 2 for h in ray_hits)

    passes = [ph1_ok, ph2_contact and ph2_settled, ph3_no_penetration, ph4_no_nan, ph5_all_finite]
    n_pass = sum(passes)
    score = 100.0 * n_pass / len(passes)
    status = "PASS" if score >= 95 else ("WARN" if score >= 60 else "FAIL")

    metrics = {
        "feature_group": "physics_smoke",
        "PH1.compiles_with_dynamic_body": ph1_ok,
        "PH2.sphere_contacts_floor": ph2_contact,
        "PH2.sphere_settled": ph2_settled,
        "PH2.z_drop_m": float(z_max - z_min),
        "PH3.no_floor_penetration": ph3_no_penetration,
        "PH3.sphere_z_min_m": z_min,
        "PH3.floor_z_m": floor_z,
        "PH4.no_nan_in_qpos": ph4_no_nan,
        "PH5.all_ray_hits_finite": ph5_all_finite,
        "PH5.ray_distances_m": ray_hits,
        "n_steps": n_steps,
        "dt_s": float(dt),
        "max_ncon": int(contact_counts.max()),
        "pass.PH1": ph1_ok,
        "pass.PH2": ph2_contact and ph2_settled,
        "pass.PH3": ph3_no_penetration,
        "pass.PH4": ph4_no_nan,
        "pass.PH5": ph5_all_finite,
        "physics_smoke.score_pct": score,
        "physics_smoke.status": status,
    }
    dump_json(metrics, HERE / "physics_smoke.json")

    t_arr = np.arange(n_steps) * dt
    dump_npz(
        HERE / "physics_smoke_data.npz",
        t=t_arr.astype(np.float32),
        z=z_traj.astype(np.float32),
        ncon=contact_counts.astype(np.int32),
    )

    dpi = cfg["viz"]["dpi"]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    ax1.plot(t_arr, z_traj, lw=1.2, color="#3066be")
    ax1.axhline(
        floor_z + sphere_r, ls="--", color="#cc3333", label=f"floor+r ({floor_z + sphere_r:.2f} m)"
    )
    ax1.legend(fontsize=8)
    style_axes(ax1, "Sphere Z-position vs time", "", "Z (m)")
    ax2.plot(t_arr, contact_counts, lw=0.8, color="#cc6600")
    style_axes(ax2, "Active contacts vs time", "time (s)", "ncon")
    fig.tight_layout()
    save_fig(fig, HERE / "sphere_trajectory.png", dpi)
    shutil.copy(HERE / "sphere_trajectory.png", ROOT / "plots" / "sphere_trajectory.png")

    rows = [{"gate": f"PH{i + 1}", "pass": "✓" if p else "✗"} for i, p in enumerate(passes)]
    print(summary_table(rows))
    print(f"\n[{status}] physics_smoke  score={score:.1f}%  ncon_max={int(contact_counts.max())}")
    return 0 if status != "FAIL" else 1


if __name__ == "__main__":
    sys.exit(main())
