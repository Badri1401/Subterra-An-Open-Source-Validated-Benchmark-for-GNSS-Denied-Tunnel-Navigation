# MuJoCo Tunnel Model

3-D MuJoCo model of the Shield tunnel, generated directly from the
`Shield_tunnel*.txt` pose logs in `../dataset/`.

## Files

- `generate_mujoco_tunnel.py` — builds the centerline from the TXT files,
  derives or accepts the bore diameter, and writes the mesh + XML.
- `tunnel.xml` — generated MuJoCo model (world coordinates).
- `tunnel_wall_outer.obj` / `tunnel_wall_inner.obj` — generated wall meshes
  (two single-sided shells separated by `WALL_THICKNESS_M`).
- `tunnel_floor.obj` — clipped floor mesh (plate intersected with the bore).
- `tunnel_centerline.csv` — generated centerline polyline (`x,y,z` in metres).

## How to generate

The script resolves paths relative to its own location, so it works from
anywhere:

```
python3 mujoco/generate_mujoco_tunnel.py
```

Outputs are written next to the script.

## How to view (MuJoCo viewer)

If `simulate` is on your PATH:

```
simulate mujoco/tunnel.xml
```

Otherwise call it by full path:

```
~/.mujoco/mujoco-*/bin/simulate mujoco/tunnel.xml
```

## What the model contains

- **Wall**: two OBJ meshes forming a thin shell — an outer shell with
  outward-facing normals and an inner shell with inward-facing normals,
  separated by `WALL_THICKNESS_M` (default 0.15 m). This avoids z-fighting
  (no two triangles are coplanar) and properly occludes interior structure
  when viewed from outside. Visual-only — mesh collision in MuJoCo reduces
  to a convex hull (a solid log), so the wall doesn't collide and the
  floor + rails carry physics.
- **Floor**: a single mesh formed by clipping a flat plate at the bore bottom
  against the circular bore. The plate is placed at the bottom (rise set by
  `FLOOR_THICKNESS_M`) and the width is requested as a fraction of the
  diameter, then clipped to the available chord so nothing protrudes.
- **Rails**: per-segment capsules, standard gauge (1.435 m), collidable.
  Toggleable via `RAILS_ENABLED`.
- **Axis marker** at the tunnel entrance (red = +X, green = +Y, blue = +Z).
- **Sky + headlight** for sensible default lighting.

The free camera is auto-framed via `<statistic>` (centre and extent are
computed from the centerline).

## Configurable parameters (top of `generate_mujoco_tunnel.py`)

| Name | Default | What it does |
|---|---|---|
| `TUNNEL_DIAMETER_M` | `None` | `None` = auto-derive from data; or a float in metres |
| `AUTO_DIAMETER_MARGIN_M` | `0.5` | Padding added to the auto-derived diameter |
| `WALL_THICKNESS_M` | `0.15` | Radial gap between inner and outer wall shells |
| `FLOOR_THICKNESS_M` | `0.2` | Rise of the floor top above the bore bottom point |
| `FLOOR_WIDTH_FRACTION` | `0.9` | Desired floor width as a fraction of the diameter (clipped to the bore) |
| `FLOOR_ARC_SAMPLES` | `16` | Arc resolution of the floor bottom curve |
| `RAILS_ENABLED` | `True` | Include rails or not |
| `RAIL_GAUGE_M` | `1.435` | Distance between the two rails |
| `RAIL_RADIUS_M` | `0.04` | Rail capsule radius |
| `RAIL_HEIGHT_FROM_FLOOR_M` | `0.05` | Rail tops above the floor |
| `SEGMENT_STEP_M` | `1.0` | Centerline resample step |
| `BIN_SIZE_M` | `1.0` | PCA-frame bin size for mean-per-x |
| `SMOOTH_WINDOW_Y` | `61` | Heavy moving-average window for the cross-track centerline |
| `SMOOTH_WINDOW_Z` | `1` | Z smoothing window (1 = no smoothing) |
| `PRESERVE_Z_RANGE` | `True` | Rescale centerline Z to match raw min/max from TXT data |
| `MESH_SIDES` | `24` | Polygonal ring resolution |
| `SHIFT_TO_ORIGIN` | `False` | If `True`, translate the model so the entrance is at (0,0,0) |

## Auto-derived diameter

When `TUNNEL_DIAMETER_M = None` (default), the diameter is the smallest
circular bore that contains every observed pose: for each pose, the residual
to the nearest centerline point is split into the component perpendicular to
the local tangent (XY) and the vertical component, and the diameter is
`2 * max(max_perp, max_vert) + margin`.

This is the most honest "from the data" estimate, but it includes
cross-run localisation drift — see `updates.md` for the caveat.

---

## Unitree B2 quadruped in the tunnel

`tunnel_b2.xml` is the tunnel scene with the Unitree **B2** dropped in at the
portal, on the floor, facing down-tunnel. It is generated (don't hand-edit):

    python scripts/build_b2_tunnel_scene.py     # tunnel.xml + ../task/b2_model/b2.xml -> tunnel_b2.xml

Drive it through and cover the whole tunnel:

    python run_b2_tunnel.py --gif b2_tunnel.gif        # headless animated GIF (PIL)
    python run_b2_tunnel.py --viewer                   # interactive (needs a display)
    python run_b2_tunnel.py --gif b2_tunnel.gif --speed 3 --snapshots 5

Default `--mode kinematic` glues the base to the real centerline (floor height =
centerline_z − 2 m, heading = tangent) and runs a trot gait on the 12 leg joints,
so it is collision-free and always completes the ~351 m traverse. `--mode physics`
is an experimental full-dynamics PD trot (expect stumbling; a hook for a trained
locomotion policy). Only `MUJOCO_GL=glfw` works on this box.
