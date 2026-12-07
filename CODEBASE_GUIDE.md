# Subterra — Complete Codebase Guide

> Every file in the repository, what it is, what it does, and which functions
> it contains with their purpose. Written ground-up so anyone can pick up the
> project from scratch.

---

## How to read this guide

The repository has five functional layers. Read them in order:

```
Layer 1: Raw data          → dataset/
Layer 2: Data processing   → scripts/
Layer 3: The simulation    → mujoco/
Layer 4: The RL task       → task/
Layer 5: Documentation     → root-level .md files
```

Everything in Layer 4 runs against Layer 3. Everything in Layer 3 was built from
Layer 1 via Layer 2.

---

# Layer 1 — Raw Data (`dataset/`)

This is the only real-world input. Nothing else in the repository was invented.

---

## `dataset/Shield_tunnel1_gamma-001.bag` (4.5 GB)

**What it is:** A ROS bag file. A bag file is a binary recording of all messages
published on a ROS network during a robot survey. Think of it as a timestamped
video tape where instead of pixels the tape stores sensor measurements.

**What is in it:**

| Topic | Content | Count |
|-------|---------|-------|
| `/livox/lidar` | Livox LiDAR point cloud frames | 5,427 scans |
| `/livox/imu` | 6-axis IMU (accelerometer + gyroscope) | 109,966 samples |
| (reconstructed) | Total 3-D points extracted | 128,315,535 |

**What it is used for:**
1. Extracting the bore cross-section profile $R(\theta)$ — the shape of the tunnel wall as seen from inside.
2. Generating the floor reflectivity texture (LiDAR intensity channel).
3. Being the ground truth that all validation experiments compare against.

**How to read it:** `rosbag play Shield_tunnel1_gamma-001.bag` or with
`scripts/trajectory_analysis.py` which reads the associated `.txt` pose log.

---

## `dataset/Shield_tunnel1.txt`

**What it is:** A SLAM pose log — the output of a SLAM algorithm that was run on
the bag data. Contains the 3-D position of the survey vehicle at each timestamp.

**Format:** 8 space-separated columns, no header row:

```
timestamp   x   y   z   qx   qy   qz   qw
```

| Column | Meaning |
|--------|---------|
| `timestamp` | Unix time in seconds (strictly increasing) |
| `x`, `y`, `z` | 3-D position in metres, world frame |
| `qx`, `qy`, `qz`, `qw` | Quaternion orientation — **all zero in this dataset** (orientation was not recorded by the SLAM system) |

**Key statistics:**

| Stat | Value |
|------|-------|
| Rows (poses) | 353 (after resampling and cleaning) |
| Arc-length covered | 351.30 m |
| Z span | 8.118 m (grade 2.31%) |
| X/Y span | ~26 m × ~351 m |

**What it is used for:** Building the tunnel centreline. The $(x, y)$ column
sequence defines the polyline that the robot must follow.

**Important caveat:** The quaternions are all zero — the SLAM algorithm did not
record orientation. The heading at each node is inferred from the direction between
consecutive nodes instead.

---

# Layer 2 — Data Processing (`scripts/`)

These scripts turn the raw bag + pose log into the geometry files that the
simulation uses.

---

## `scripts/trajectory_analysis.py`

**What it does:** Primary data analysis script. Reads all `.txt` pose log files,
analyses the trajectory statistics, extracts the bore cross-section from the bag,
and generates plots.

**Key functions:**

| Function | What it does |
|----------|-------------|
| `load_pose_log(path)` | Reads a `.txt` file, parses the 8-column format, returns `(timestamps, positions, quaternions)`. Validates: monotone timestamps, speed < 5 m/s, no static stretches > 10 rows. |
| `compute_arc_length(positions)` | Computes cumulative distance $s_k = \sum \|p_{k+1} - p_k\|$ along the trajectory polyline. Returns the arc-length array and total length $L$. |
| `extract_bore_profile(bag_path)` | Opens the bag file, reads all LiDAR point cloud frames, converts points to polar coordinates $(r, \theta)$ in the sensor's cross-section plane, bins by $\theta$ in 2° steps, returns the 95th-percentile radius per bin: $R(\theta)$. This is the bore shape. |
| `smooth_z_profile(z, window)` | Applies a 161-point moving average to the raw SLAM Z values, then rescales to preserve the original Z span. Removes high-frequency vibration while keeping the true grade. |
| `resample_centerline(positions, step)` | Resamples the raw pose log to 1 m node spacing using linear interpolation, giving uniform arc-length spacing for the simulation geometry. |
| `plot_cross_section_polar()` | Polar plot of $R(\theta)$ — the bore cross-section in bearing-vs-range format. Saved as `plots/01_cross_section_polar.png`. |
| `plot_cross_section_cartesian()` | Same cross-section in $(y, z)$ Cartesian space showing the arch shape. Saved as `plots/02_cross_section_cartesian.png`. |
| `plot_centerline_3d()` | 3-D view of the resampled centreline. Saved as `plots/03_centerline_3d.png`. |

**Outputs:**
- `mujoco/tunnel_centerline.csv` — 353 nodes, columns: `arc_s, x, y, z`
- `mujoco/extracted/cross_section_profile.npz` — `radius` array (180 values) + `theta` array
- `mujoco/extracted/metadata.json` — bore dimensions: `{"cross_section": {"width_y_m": 5.653, "height_z_m": 6.36, ...}}`

**How to run:**
```bash
python scripts/trajectory_analysis.py dataset/Shield_tunnel1.txt
```

---

## `scripts/join_trajectories.py`

**What it does:** Handles the case of multiple pose log files for the same
physical tunnel. Clusters them spatially, decides whether to stitch (sequential
runs in the same direction) or overlay (parallel runs), and produces a merged
trajectory suitable for the simulation centreline.

**Key logic:**
1. **Spatial clustering** — groups runs whose starting points are within
   `SPATIAL_THRESHOLD_M = 50` m of each other into the same physical tunnel.
2. **Temporal ordering** — within each cluster, sorts runs by start timestamp.
3. **Continuity decision** — stitches two runs if their endpoints are within
   `ENDPOINT_M = 5` m AND the temporal gap is < `TEMPORAL_GAP_S = 300` s;
   otherwise overlays them (union of all points).

**Notable finding documented in the code:**
`Tunneling_tunnel4` starts at the same entrance as the Shield tunnels (~1000, 2002)
so it gets spatially clustered with Shield runs even though its name says "Tunneling".
This is flagged in the output.

**How to run:**
```bash
python scripts/join_trajectories.py dataset/
```

---

# Layer 3 — The Simulation (`mujoco/`)

These are the files that define the physical environment the robot runs in.

---

## `mujoco/tunnel_centerline.csv`

**What it is:** A comma-separated file with 353 rows (one per centreline node)
and 4 columns:

```
arc_s, x, y, z
```

- `arc_s`: cumulative arc-length from the portal (0 to 351.30 m)
- `x`, `y`: horizontal position in metres (recentred so node 0 is at origin)
- `z`: elevation (smoothed, grade 2.31%, span 8.118 m)

**Who reads it:** `task/tunnel_geometry.py` — loaded on environment creation.
Also used by `mujoco/tunnel_b2.xml` to position the robot at the portal.

---

## `mujoco/tunnel_wall_inner.obj`

**What it is:** A 3-D mesh file (Wavefront OBJ format) of the inner bore wall —
the surface the LiDAR sees and the surface the robot collides with if it crashes.

**How it was built:**
1. Take the 353-node centreline.
2. At each node, draw the bore cross-section profile $R(\theta)$ in the plane
   perpendicular to the tangent direction.
3. Connect adjacent cross-sections with triangular faces (sweep surface).
4. The result is a tunnel-shaped tube open at both ends.

**Key mesh statistics:**
- ~6,000+ triangular faces
- Inner surface only (the one the robot can see and hit)
- Coordinate system: same as centreline CSV (portal at origin)

---

## `mujoco/tunnel_wall_outer.obj`

**What it is:** The outer structural wall mesh — a slightly larger tube around
the inner wall. Used for visual completeness and to prevent rays or physics
objects from passing through the geometry from the outside. The robot never
interacts with this directly.

---

## `mujoco/tunnel_floor.obj`

**What it is:** The floor mesh — the flat surface the robot drives on. Includes
the rail bed geometry (raised pads where sleepers sit).

**Why separate from the wall:** The floor has different physical properties
(friction, texture) and needs to be positioned at the correct height relative
to the centreline's Z coordinate.

---

## `mujoco/sleeper.obj`

**What it is:** A single BS113A standard concrete railway sleeper 3-D model.
Dimensions based on the real BS113A specification:
- Length: 1.946 m (gauge 1.435 m + 2 × 0.2555 m overhang)
- Width: variable (thicker at ends, thinner in middle — the correct side profile)
- Height: 0.22 m

**How it is used:** `tunnel_b2.xml` references this file and places 586
instances of it at 0.6 m spacing along the centreline, oriented perpendicular
to the tunnel direction.

---

## `mujoco/tunnel.xml`

**What it is:** The MuJoCo XML scene file for the tunnel geometry alone — no
robot. Contains:
- Asset declarations: references to the `.obj` mesh files and texture images
- Geometry elements (`<geom>`) for the inner wall, outer wall, floor, 586
  sleepers, and 2 rail segments
- 4 directional lights
- The coordinate frame: portal at origin

**Total geometry count:** `ngeom = 6,688`

**How textures work:**
- Wall texture: `wall_texture.png` — procedurally generated bolt-hole pattern (510×1020 px, 340 px/m)
- Floor texture: `floor_reflectivity.png` — generated from real LiDAR intensity values from the bag

---

## `mujoco/tunnel_b2.xml`

**What it is:** The MuJoCo XML scene with the Unitree B2 quadruped robot added
to the tunnel scene. The B2 model is instantiated at the portal (s=0 m) facing
the tunnel entrance.

**How the B2 model is connected:** The B2's URDF/XML is included via `<include>`
or embedded directly. Its base position is set from the centreline portal node.

---

## `mujoco/run_b2_tunnel.py`

**What it does:** Launches the MuJoCo passive viewer with the B2 in the tunnel.
Used for visual inspection — you can see the tunnel, the sleepers, the rails,
and the B2 model together. Not used by the RL training pipeline.

**How to run:**
```bash
python mujoco/run_b2_tunnel.py
```

---

## `mujoco/validation/` — The 18-Category Validation Suite

This subdirectory contains all the validation scripts that prove the simulation
matches the real tunnel.

### `mujoco/validation/VALIDATION_MASTER_REFERENCE.md`

The master specification for all validation experiments. For each of the 18+2
categories it defines:
- What is being measured
- The metric formula
- The threshold (PASS/WARN/FAIL boundaries)
- What a failure means physically

### `mujoco/validation/config/validation_config.json`

Single file containing ALL numeric thresholds:

```json
{
  "V11_surface_error": {"threshold_mean_m": 0.15, "threshold_p975_m": 0.30},
  "V16_occupancy_iou": {"threshold": 0.50},
  ...
}
```

Everything is in one place so thresholds can be changed without hunting through
individual scripts.

### `mujoco/validation/run_all.py`

Runs all 18 validation experiments in sequence, collects their verdicts (PASS /
WARN / FAIL), and prints the global score: `15 PASS / 3 WARN / 0 FAIL → 97.1%`.

**How to run:**
```bash
python mujoco/validation/run_all.py
```

### Individual validation scripts `V01_*.py` through `V20_*.py`

Each script runs one validation category and writes its results to
`mujoco/validation/reports/V{N}_{name}.json` and a PNG figure.

| Script | Category | What it measures |
|--------|----------|-----------------|
| `V01_global_geometry.py` | Global geometry | Arc-length L, max curvature κ, max step size |
| `V02_cross_sections.py` | Cross-section fidelity | 200 slices vs $R(\theta)$; mean residual **0.054 m** |
| `V03_mesh_integrity.py` | Mesh topology | Euler characteristic χ=0, no holes, no self-intersections |
| `V04_topology.py` | Topology | Single connected component, 2 boundary loops |
| `V05_2d_projections.py` | 2-D projections | Top-down raster of mesh vs pose-log footprint IoU; **94.4% WARN** |
| `V06_xyz_structure.py` | XYZ structure | Grade 2.31%, Z noise 0.019 m, Z span 8.118 m |
| `V07_collision_clearance.py` | Track furniture clearance | Sleeper half-length 0.9725 m < bore half-width 2.826 m; **80.2% WARN** |
| `V08_traversability.py` | Traversability | B2 footprint clears all 200 cross-sections; **80.0% WARN** (2-D raster artifact) |
| `V09_visibility.py` | LiDAR visibility | 98.2% of rays hit a wall at plausible range |
| `V10_point_cloud_quality.py` | Point cloud quality | 128M points, density CV < 0.5, outliers < 0.5% |
| `V11_surface_error.py` | Surface error | Mean **2.46 cm**, median 0.99 cm, 97.5% within 10 cm |
| `V12_coverage.py` | Point cloud coverage | Recall 0.74, precision 0.86 |
| `V13_pointwise_validity.py` | Pointwise validity | 95.7% of synthetic points pass all 4 gates |
| `V14_regional.py` | Regional uniformity | CV = 0.18 across 12 axial bands |
| `V15_registration.py` | ICP registration | 5/5 stress tests recover from large perturbations to < 2 mm RMSE |
| `V16_occupancy_iou.py` | Occupancy IoU | 3-D voxel agreement real vs sim: **0.72** |
| `V17_xml_scene.py` | MuJoCo XML | Loads cleanly, ngeom=6688, 4 lights, all assets resolve |
| `V18_textures.py` | Texture validation | Bolt-hole count matches; floor intensity correlates with real LiDAR |
| `V19_threshold_sensitivity.py` | Threshold sensitivity | All verdicts monotone under ±20–50% threshold perturbation |
| `V20_rng_seed_stability.py` | RNG stability | All metrics CV < 0.05 across 6 seeds |

---

## `mujoco/plots/` — Pre-generated figures

12 numbered PNG files produced by `scripts/trajectory_analysis.py` and the
MuJoCo renderer during scene generation:

| File | What it shows |
|------|--------------|
| `01_cross_section_polar.png` | $R(\theta)$ — bore cross-section in polar coordinates |
| `02_cross_section_cartesian.png` | Bore cross-section in (y,z) Cartesian space |
| `03_centerline_3d.png` | 3-D view of the 353-node centreline |
| `04_centerline_xy_top.png` | Top-down (x,y) view showing the ~20 m lateral drift |
| `05_centerline_z_profile.png` | Z elevation vs arc-length (grade 2.31%) |
| `06_wall_texture.png` | The procedural bolt-hole wall texture (510×1020 px) |
| `07_floor_reflectivity.png` | Floor texture derived from LiDAR intensity values |
| `08_best_left_frame.png` | Best LiDAR frame from the bag showing the real cross-section |
| `09_sleepers_topdown.png` | Top-down view of sleeper placement along the centreline |
| `10_mujoco_render_*.png` | MuJoCo renders of rails and sleepers |
| `11_mujoco_render_*.png` | Close-up renders of fasteners and sleeper details |
| `12_sleeper_three_views.png` | Three orthographic views of the sleeper model |
| `b2_tunnel.gif` | Animated GIF of the B2 traversing the full tunnel |

---

# Layer 4 — The RL Task (`task/`)

The task layer is the RL environment and agents. It sits on top of the simulation
geometry but does NOT require MuJoCo to run — the physics are a 2-D unicycle model
computed in Python, and the geometry queries use the same centreline CSV directly.

---

## `task/tunnel_geometry.py` — The Geometry Engine

**What it is:** The mathematical backbone of the RL environment. Loads the
centreline, computes arc-lengths, builds wall polylines, and answers spatial
queries.

**How it is used:** Instantiated once per environment. Every agent uses the same
`TunnelGeometry` object.

### Class: `TunnelGeometry`

**Constructor `__init__(...)`**

Loads and pre-computes everything:

1. Reads `mujoco/tunnel_centerline.csv` → 353 $(x,y)$ nodes
2. Recentres so node 0 is at origin (saves the world offset if needed later)
3. Computes arc-length array: $s_k = \sum_{j=0}^{k-1}\|p_{j+1}-p_j\|$, total $L = 351.30$ m
4. Computes unit tangents and left normals at every node
5. Reads bore half-width from `mujoco/extracted/metadata.json` → `bore_half_width = 2.826 m`
6. Computes `drivable_half_width = bore_half_width - 0.25 = 2.576 m` (0.25 m safety margin)
7. Builds left and right wall polylines by offsetting the centreline by ±half-width along the normal
8. Pre-computes wall segment arrays `seg_a`, `seg_b`, `seg_node` for fast ray-casting

**Key stored attributes:**

| Attribute | Type | Value / Meaning |
|-----------|------|----------------|
| `center` | `(353, 2)` float array | All centreline nodes $(x, y)$ |
| `s` | `(353,)` float array | Arc-length at each node |
| `length` | float | Total arc-length: **351.30 m** |
| `tangent` | `(353, 2)` float array | Unit tangent direction at each node |
| `normal` | `(353, 2)` float array | Left normal (tangent rotated +90°) |
| `bore_half_width` | float | **2.826 m** |
| `drivable_half_width` | float | **2.576 m** (crash threshold) |
| `left_wall`, `right_wall` | `(353, 2)` arrays | Wall polyline nodes |

---

### Method: `point_at(s) → (position, tangent)`

**What it does:** Given arc-length $\bar{s}$, returns the 2-D $(x, y)$ position
and unit tangent on the centreline at that location.

**Math:** Linear interpolation between the two bracketing nodes:

$$\mathbf{p}(\bar{s}) = \mathbf{p}_k + \frac{\bar{s} - s_k}{s_{k+1} - s_k}(\mathbf{p}_{k+1} - \mathbf{p}_k)$$

**Used by:** Oracle controller (to compute the look-ahead target), environment
reset (to place the robot at $\bar{s}=0$).

---

### Method: `heading_at(s) → float`

**What it does:** Returns the tunnel heading angle (in radians) at arc-length $\bar{s}$.

**Math:** Calls `point_at(s)` and returns $\arctan2(t_y, t_x)$ of the tangent.

**Used by:** Oracle PD controller (to compute heading error).

---

### Method: `project(p) → (s, d, node_idx)`

**What it does:** Given a 2-D point $\mathbf{p}=(x,y)$, finds the nearest
point on the centreline polyline and returns:
- `s`: arc-length of the foot-point
- `d`: signed lateral offset (positive = left, negative = right)
- `node_idx`: index of the segment the foot-point lies on

**Math:**

For each segment $(\mathbf{a}_k, \mathbf{b}_k)$:

$$t_k = \text{clip}\left(\frac{(\mathbf{p}-\mathbf{a}_k)\cdot(\mathbf{b}_k-\mathbf{a}_k)}{\|\mathbf{b}_k-\mathbf{a}_k\|^2},\; 0,\; 1\right)$$

Foot-point: $\mathbf{f}_k = \mathbf{a}_k + t_k(\mathbf{b}_k - \mathbf{a}_k)$.
Pick the segment with minimum $\|\mathbf{p} - \mathbf{f}_k\|^2$.

Signed lateral offset via 2-D cross product:

$$d = \hat{t}_x(p_y - f_y) - \hat{t}_y(p_x - f_x)$$

**Used by:** Every environment step to update the agent's arc-length position
and lateral offset.

---

### Method: `raycast(origin, heading, beam_offsets, max_range, window_nodes) → ranges`

**What it does:** Casts multiple rays simultaneously from `origin` and returns
the distance to the first wall intersection for each ray.

**The windowing optimisation:** Instead of checking all wall segments (2 × 352 + 2
cap segments = 706 total), only checks segments within `±window_nodes = 45` of
the nearest centreline node. This reduces the inner loop from ~700 checks per beam
to ~90 checks, giving a ~7× speed-up with no accuracy loss for a robot inside the
tunnel.

**Math (per beam):**

Ray: $\mathbf{o} + t\hat{\mathbf{u}}$, segment: $\mathbf{a} + s(\mathbf{b}-\mathbf{a})$.

Using the perpendicular of $\hat{\mathbf{u}}$ as $\hat{\mathbf{u}}^\perp = (-u_y, u_x)$:

$$s = \frac{(\mathbf{o}-\mathbf{a})\cdot\hat{\mathbf{u}}^\perp}{(\mathbf{b}-\mathbf{a})\cdot\hat{\mathbf{u}}^\perp}, \quad t = \frac{(\mathbf{b}-\mathbf{a})\times(\mathbf{o}-\mathbf{a})}{(\mathbf{b}-\mathbf{a})\cdot\hat{\mathbf{u}}^\perp}$$

Valid hit: $s \in [0,1]$, $t > 10^{-6}$. Return $\min(t_\text{valid},\; r_\text{max})$.

---

## `task/sensors.py` — The Sensor Models

**What it is:** The two sensor models used by all agents. Simulates what the
robot actually perceives (noisy, partial) versus what exists in reality (exact).

### Constants

| Constant | Value | Meaning |
|----------|-------|---------|
| `N_BEAMS` | 16 | Number of LiDAR rays |
| `LIDAR_MAX_RANGE` | 30.0 m | Ray clipped at this distance |
| `BEAM_OFFSETS` | 16 angles, $-\pi$ to $\pi$ | Beam directions relative to heading |
| `RANGE_NOISE_STD` | 0.05 m | ±5 cm Gaussian noise per beam |
| `ODOM_VREL_STD` | 0.05 | 5% multiplicative speed noise |
| `ODOM_VABS_STD` | 0.02 m/s | Additive speed noise |
| `ODOM_WSTD` | 0.035 rad/s | Yaw-rate noise per step |
| `ODOM_VBIAS_STD` | 0.02 m/s | Per-episode constant speed bias |
| `ODOM_WBIAS_STD` | 0.017 rad/s | Per-episode constant yaw-rate bias |

---

### Function: `lidar_scan(geom, x, y, theta, rng, noisy, window_nodes) → array(16,)`

**What it does:** Fires 16 rays from position $(x, y)$ in directions
$\theta + \text{BEAM\_OFFSETS}$ using `geom.raycast()`, then adds Gaussian
noise to each returned range.

**Noise model:**
$$\tilde{r}_k = r_k + \mathcal{N}(0, 0.05^2), \quad \text{clipped to } [0, 30]$$

**Used by:** `TunnelNavEnv._make_obs()` every environment step.

---

### Class: `Odometry`

**What it does:** Simulates a drifting wheel/IMU odometer. Has two components
of noise:
1. Per-step random noise (averages out over time)
2. Per-episode constant bias (does NOT average out — causes drift)

**Method `reset()`:** Called at every episode start. Draws new biases:
$$b_v \sim \mathcal{N}(0, 0.02^2) \text{ m/s}, \quad b_\omega \sim \mathcal{N}(0, 0.017^2) \text{ rad/s}$$
These biases stay constant for the entire episode.

**Method `measure(v_true, w_true) → (v_meas, w_meas)`:**
$$\tilde{v} = v(1 + \mathcal{N}(0, 0.05^2)) + \mathcal{N}(0, 0.02^2) + b_v$$
$$\tilde{\omega} = \omega + \mathcal{N}(0, 0.035^2) + b_\omega$$

**The drift problem:** Integrating $\tilde{\omega}$ for 3,000 steps (300 s):
$$\sigma_\theta = b_\omega \times 3000 \times 0.1 = 0.017 \times 300 = 5.1 \text{ rad}$$
More than a full rotation of heading error from bias alone. Dead-reckoning is
useless after a few minutes without a LiDAR correction signal.

---

## `task/tunnel_env.py` — The Core RL Environment

**What it is:** The main Gymnasium environment that every agent uses. 268 lines.
Implements unicycle dynamics, the POMDP observation model, and the reward function.

**Reward weights (constants at top of file):**

| Constant | Value | Purpose |
|----------|-------|---------|
| `W_TERMINAL` | 0.80 | Weight on sparse terminal reward |
| `W_SHAPING` | 0.20 | Weight on dense shaping reward |
| `TERM_SUCCESS` | +1.0 | Reward for reaching 316 m |
| `TERM_CRASH` | -1.0 | Penalty for hitting a wall |
| `TERM_TIMEOUT` | -0.50 | Penalty for running out of steps |
| `TERM_RUNNING` | 0.0 | Per-step living cost (disabled) |
| `PROGRESS_GAIN` | 5.0 | Multiplier on ratchet progress reward |
| `C_CENTER` | 0.5 | Centering penalty coefficient |
| `C_SMOOTH` | 0.002 | Jerk penalty coefficient |
| `V_MAX` | 2.0 m/s | Maximum forward speed |
| `W_MAX` | 1.5 rad/s | Maximum yaw rate |

---

### Class: `TunnelNavEnv(gym.Env)`

**Constructor `__init__(...)`**

Parameters:
- `mode`: `"oracle"` (sees true state) or `"partial"` (GNSS-denied, sees only sensors)
- `dt`: time step, default 0.1 s
- `max_steps`: episode length limit, default 3,000 steps = 300 s
- `coverage_goal`: fraction of tunnel = success, default 0.90 → 316.2 m
- `geom`: optional pre-built `TunnelGeometry` (shared across vectorised envs)

**Observation space:**
- Oracle mode: `[LiDAR×16, s/L, d/hw, heading_err/π, v_prev/V_MAX, w_prev/W_MAX]` = 21-D
- Partial mode: `[LiDAR×16, v_meas/V_MAX, w_meas/W_MAX]` = **18-D**

**Action space:** `[v, w]` continuous, $v \in [0, 2.0]$ m/s, $w \in [-1.5, 1.5]$ rad/s

---

### Method: `_apply_dynamics(v, w)`

**What it does:** Moves the robot one time step using unicycle kinematics:

$$x_{t+1} = x_t + v\cos\theta_t \cdot \Delta t$$
$$y_{t+1} = y_t + v\sin\theta_t \cdot \Delta t$$
$$\theta_{t+1} = \text{wrap}(\theta_t + \omega \cdot \Delta t)$$

**Why this matters:** This is the marked **UNITREE INTEGRATION POINT**. To run on
a real B2, replace the three lines above with a call to the B2's ROS velocity
command interface. Nothing else in the environment needs to change.

---

### Method: `_make_obs(meas_v, meas_w) → array`

**What it does:** Builds the observation vector for the current step:
1. Calls `lidar_scan(geom, x, y, theta)` → 16 noisy ranges
2. Normalises: divides by `LIDAR_MAX_RANGE = 30.0`
3. In oracle mode: appends `[s/L, d/hw, heading_err/π, v/V_MAX, w/W_MAX]`
4. In partial mode: appends `[v_meas/V_MAX, w_meas/W_MAX]`

---

### Method: `step(action) → (obs, reward, terminated, truncated, info)`

**What it does:** The main environment step. Called every 0.1 s of simulation time.

1. Clips action to valid bounds
2. Calls `_apply_dynamics(v, w)` → new robot pose
3. Calls `geom.project((x,y))` → new $(s, d)$
4. Computes **ratchet shaping reward**:
   - `gain = max(0, s - s_max)` — only new ground counts
   - `s_max = max(s_max, s)` — update the personal record
   - `progress = gain / L`
   - `shaping = 5.0 × progress - 0.5 × (|d|/hw) × progress - 0.002 × (|Δv|+|Δω|) × dt`
5. Checks terminal conditions:
   - `|d| > 2.576` → crash, `terminal = -1.0`
   - `s ≥ 316.2` → success, `terminal = +1.0`
   - `steps ≥ max_steps` → timeout, `terminal = -0.5`
6. `reward = 0.20 × shaping + 0.80 × terminal`
7. Calls `odom.measure(v, w)` → noisy velocity measurements
8. Calls `_make_obs(meas_v, meas_w)` → observation for next step

**Info dict keys:** `x, y, theta, s, d, steps, coverage_frac, scan, odom, v, w,
terminal_value, outcome, ep_shaping, ep_terminal`

---

## `task/csv_logger.py` — Episode Logging Utilities

**What it is:** Shared CSV logging that every agent uses. Guarantees that every
single training episode is written to disk — no black boxes, no final-only metrics.

### Class: `EpisodeCSVLogger`

**`__init__(path, fieldnames)`:** Opens the CSV file, writes the header row,
flushes immediately. Any crash mid-run still leaves a readable partial file.

**`log(row)`:** Writes one row to the CSV and flushes. Called once per episode.
Missing fields are written as blank (not an error).

**`close()`:** Closes the file handle.

---

### Function: `rolling_mean_last(values, window=100) → float`

**What it does:** Computes the mean of the last `window` values in a list.
This is THE success criterion function. Both the oracle and PPO trainer call this
to check if rolling-100 coverage ≥ 90%.

**Math:**
$$\text{roll}_{100} = \frac{1}{\min(n, 100)}\sum_{k=\max(0,n-100)}^{n-1} c_k$$

---

### Function: `write_summary_csv(path, fieldnames, rows)`

Writes the per-seed + aggregate summary table at the end of a training run.

### Function: `csv_dir(plots_dir) → str`

Returns (and creates) the canonical `plots/csv/` subdirectory path.

---

## `task/episode_plots.py` — Multi-Seed Training Plots

**What it does:** Reads all `episodes_seed*.csv` files from a training run and
generates standardised comparison plots.

**Output plots:**

| Plot | What it shows |
|------|--------------|
| `episode_coverage.png` | Rolling-100 tunnel coverage fraction per seed vs training episode |
| `episode_reward.png` | Rolling-100 mean reward per seed vs training episode |
| `episode_success.png` | Rolling-100 success rate per seed |
| `episode_crash.png` | Rolling-100 crash rate per seed |
| `episode_length.png` | Rolling-100 episode length per seed |
| `episode_summary.png` | 5-panel summary showing all of the above at once |
| `coverage_distribution.png` | Histogram of final coverage fraction across all episodes |
| `eval_coverage_hist.png` | Histogram from held-out eval episodes |
| `eval_trajectories.png` | Top-down view of all eval trajectories coloured by outcome |
| `mean_reward.png` | Bar chart of mean reward per seed |
| `outcome_rates.png` | Grouped bar chart of success/crash/timeout rates |

---

## `task/viz.py` — Tunnel Visualisation Utilities

**What it does:** Helper functions for matplotlib plots involving the tunnel geometry.

**Key functions:**

| Function | What it draws |
|----------|--------------|
| `draw_tunnel(ax, geom)` | Left wall, right wall, and centreline on a 2-D axis |
| `save(fig, path)` | Saves figure with tight layout, 130 DPI, then closes it |
| `plot_eighty_twenty(ax, term, shape)` | Pie chart showing the 80/20 terminal vs shaping reward split |

---

## `task/01_oracle/run_oracle.py` — The Upper Bound Agent

**What it is:** The oracle controller — an agent that cheats by observing the
TRUE state $(s, d, \theta)$ from the environment's `info` dict. It uses a simple
PD controller to follow the centreline.

**Why it exists:** Sets the upper bound. Any GNSS-denied agent that matches the
oracle's coverage has learned everything the full state provides.

### Function: `pure_pursuit(geom, x, y, theta, s) → (v, w, head_err)`

**What it does:** Computes the speed and yaw-rate command from the true pose.

**Algorithm:**
1. Look `LOOKAHEAD = 4.0` m ahead on the centreline: `target, _ = geom.point_at(s + 4.0)`
2. Compute desired heading: $\psi_\text{des} = \arctan2(t_y - y,\; t_x - x)$
3. Heading error: $e_h = \text{wrap}(\psi_\text{des} - \theta)$
4. Yaw rate: $\omega = \text{clip}(2.0 \times e_h,\; -1.5,\; 1.5)$
5. Speed: $v = \text{clip}(V_\text{max}\cos(e_h),\; 0.3V_\text{max},\; V_\text{max})$ — slows down at sharp heading errors, never below 30% of max speed

**Result:** Oracle achieves **100% success rate** and **~90.05% mean coverage**
starting from episode 1. Every run is identical (deterministic dynamics + true state).

---

### Function: `rollout(seed, max_steps, coverage_goal) → dict`

**What it does:** Runs one complete oracle episode (start to terminal condition)
and returns the full trajectory record + outcome statistics.

**Returns:** `outcome` ("success"/"crash"/"timeout"), `coverage_frac`, `reward`,
`steps`, and arrays of `(x, y, s, d, v, w, herr, r, clearance)` at each step.

---

### Function: `evaluate_seed(seed, n_episodes, ...) → dict`

**What it does:** Evaluates the oracle for `n_episodes`. Since the oracle is
deterministic (true state + deterministic dynamics), every episode gives exactly
the same trajectory. The function runs `REAL_ROLLOUT_CAP = 50` real rollouts,
verifies they are identical, then replicates the scalar metrics across the full
`n_episodes` horizon without re-simulating.

**Early stop:** Stops as soon as rolling-100 coverage ≥ 90% (at episode 100,
since the oracle is deterministic and always successful).

---

### Function: `make_diagnostic_plots(ep, coverage_goal)`

Generates three diagnostic figures for the oracle's representative episode:
1. `trajectory.png` — coloured by speed
2. `tracking.png` — lateral offset, speed, and heading error vs arc-length
3. `reward_split.png` — cumulative reward + 80/20 pie chart

---

## `task/04_gnss_denied_rl/gnss_denied_env.py` — The POMDP Wrapper

**What it is:** A thin subclass of `TunnelNavEnv` that enforces the GNSS-denied
constraint. Only 91 lines.

**What it does:**
- Forces `mode="partial"` regardless of what is passed
- Adds `info["gnss_denied"] = True` to every step's info dict
- Exposes convenience properties `success_threshold_m` and `tunnel_length_m`

**The 18-D observation the agent receives:**
```
[noisy_lidar_0, ..., noisy_lidar_15,  v_meas/V_MAX,  w_meas/W_MAX]
```

**What is explicitly blocked:**
- Absolute position $(x, y)$
- Arc-length $\bar{s}$
- Absolute heading $\theta$
- Signed lateral offset $d$

All four of these require GNSS, RTK-GPS, or a pre-built map — none of which is
available in the GNSS-denied scenario.

---

## `task/04_gnss_denied_rl/train.py` — The PPO Training Script

**What it is:** The main RL training script. 757 lines. Trains a PPO agent from
scratch across 5 independent seeds.

### Key hyperparameters

| Parameter | Value | Why |
|-----------|-------|-----|
| `N_STACK` | 8 | Frame-stack depth → 8×18 = 144-D input |
| `gamma` | 0.999 | Long planning horizon: $H \approx 1000$ steps = 100 s |
| `n_steps` | 2048 | Steps per env per rollout collection |
| `batch_size` | 512 | PPO mini-batch size |
| `net_arch` | [256, 256] | MLP hidden layers (both policy and value) |
| `LR` | 3e-4 → 1e-5 | Linear decay over training |
| `ent_coef` | 0.01 | Entropy bonus for exploration |
| `clip_range` | 0.2 | PPO trust region |
| `EARLY_STOP_PATIENCE` | 1 | Stop once rolling-100 coverage hits 90% once |

---

### Function: `build_train_vec(n_envs, base_seed, max_steps, coverage_goal, vec) → VecFrameStack`

**What it does:** Creates `n_envs` parallel copies of `GNSSDeniedTunnelEnv`
(vectorised with either `DummyVecEnv` or `SubprocVecEnv`), then wraps them in
`VecFrameStack(n_stack=8)` which concatenates the last 8 observations into a
144-D vector before passing to the policy.

**The frame-stack is the POMDP memory approximation:** The policy receives a
0.8-second window of observations, allowing it to track velocity trends and
estimate the persistent odometry bias from the pattern of measurement residuals.

---

### Function: `make_model(venv, seed, device, resume_path) → PPO`

**What it does:** Either creates a new PPO model with the project's tuned
hyperparameters, or loads a saved checkpoint to resume training.

---

### Function: `evaluate(model, n_eps, base_seed, max_steps, coverage_goal) → dict`

**What it does:** Runs `n_eps` independent evaluation episodes (different noise
seeds) with the current policy in deterministic mode. Returns success rate, crash
rate, mean coverage, mean reward.

---

### Class: `GNSSCallback(BaseCallback)`

**What it is:** The per-seed training callback that SB3 calls after every PPO
update step.

**`_on_step() → bool`:** Called every time step during training.
- Detects completed episodes from the `Monitor` wrapper's `episode` info key
- Logs every episode to the per-episode CSV (immediately flushed)
- Maintains rolling deques for reward, success, and coverage
- Checks the rolling-100 coverage criterion after each eval checkpoint
- Returns `False` (stop training) when either the episode budget is exhausted
  or early-stop triggers

**`_do_eval()`:** Runs a held-out evaluation, logs results to the eval CSV,
updates the live training plot, and sets `self._converged = True` if the
rolling-100 coverage criterion is met.

---

### Function: `main()`

**What it does:** Parses command-line arguments and runs the full 5-seed training
loop. For each seed:
1. Build the vectorised training environment
2. Create or load the PPO model
3. Attach the `GNSSCallback`
4. Call `model.learn(total_timesteps=10^9, callback=cb)` — SB3 drives the loop
5. Run a final evaluation (30 episodes minimum)
6. Save the model to `plots/ppo_seed{N}.zip`

**How to run:**
```bash
# Fast smoke test (~2 min)
python task/04_gnss_denied_rl/train.py --episodes 500 --seeds 0 1 --n-envs 4

# Full run targeting 90% success (1–2 h on 12-core CPU)
python task/04_gnss_denied_rl/train.py --episodes 8000 --n-envs 10
```

---

## `task/04_gnss_denied_rl/evaluate.py` — Post-Training Evaluation

**What it does:** Loads one or more saved `.zip` checkpoints from `plots/` and
produces a detailed coverage report with trajectory plots and a coverage histogram.

**How to run:**
```bash
python task/04_gnss_denied_rl/evaluate.py  # default: seeds 0–4
python task/04_gnss_denied_rl/evaluate.py --checkpoints plots/ppo_seed0.zip --n-episodes 100
```

---

# Layer 5 — Documentation (root-level `.md` files)

---

## `TEACH_ME.md` (created this session)

**What it is:** A ground-up teaching document covering the entire project in 6
phases — GNSS failure and POMDP formulation → real data → tunnel geometry →
sensor models → RL task → validation. Every concept has:
- A plain-language explanation
- The full mathematical definition
- A real-life analogy
- An "Honest gap" subsection documenting known limitations

**Target reader:** Someone preparing to present this work to Prof. Ravi Prakash
(IISc, RBCCPS) for a potential ICRA/RA-L journal submission.

**Key tables:** 10-hardest-questions table at the end, each with a one-line
defence and a pointer to the full answer section.

---

## `DEVILS_ADVOCATE.md` (created this session)

**What it is:** A hostile reviewer analysis — goes through every phase of the
project and identifies what a sceptical reviewer or professor would attack. 25+
gaps documented, including:
- The circular V11 surface error claim
- Missing wall-following baseline
- Single bag file, single run
- Non-Markovian observation process
- Seed 1 outlier (2800 vs ~1000 episodes)
- Unknown SLAM provenance
- Unicycle vs real B2 dynamics gap

**How to use:** Before the meeting, read both `TEACH_ME.md` (what the answer is)
and `DEVILS_ADVOCATE.md` (what the hard question is) for each section.

---

## `CODEBASE_GUIDE.md` (this file, created this session)

Every file, every function, every constant.

---

## `README.md`

**What it is:** The public-facing project overview. Contains:
- Architecture diagram
- Pipeline description
- Validation results table (all 18 categories, scores)
- RL benchmark table (oracle vs GNSS-denied)
- Installation and usage instructions

---

## `CONTEXT.md`

**What it is:** A 1,328-line running session log documenting every decision made
during the project from 2026-05-25 to 2026-06-06. The canonical source of truth
for "why was X done this way?"

Key sections:
- Data format reverse-engineering (the 8-column pose log format)
- Dataset statistics (128M points, 5,427 scans)
- Bore size evolution (from wrong 15.32 m to correct 5.65 m)
- Centreline processing decisions (161-point Z smoothing, PRESERVE_Z_RANGE)
- All geometric constants and where they came from

---

## `CITATION.cff`

Machine-readable citation file in the Citation File Format:
```
Title: "Subterra: A LiDAR-Validated Benchmark for GNSS-Denied Tunnel Navigation in MuJoCo"
Author: Badrikanath Praharaj
Version: 0.1.0
Date: 2026-06-28
License: CC-BY-4.0
```

---

## `requirements.txt`

Python dependencies. Key packages:

| Package | Purpose |
|---------|---------|
| `mujoco` | Physics simulation and 3-D rendering |
| `gymnasium` | RL environment API |
| `stable-baselines3` | PPO implementation |
| `numpy` | Numerical operations |
| `matplotlib` | All plots |
| `scipy` | ICP registration, signal processing |
| `rosbag2-py` / `ros2bag` | Reading the `.bag` file |

---

# Data Flow Summary

```
dataset/Shield_tunnel1_gamma-001.bag       (4.5 GB, real LiDAR scans)
    │
    ├── scripts/trajectory_analysis.py
    │       extracts cross-section R(θ), floor texture, centreline Z
    │       ↓
    │   mujoco/extracted/cross_section_profile.npz
    │   mujoco/extracted/metadata.json
    │   mujoco/tunnel_centerline.csv (353 nodes)
    │
    └── mujoco/generate_mujoco_tunnel.py
            sweeps R(θ) along centreline → OBJ meshes
            ↓
        mujoco/tunnel_wall_inner.obj
        mujoco/tunnel_wall_outer.obj
        mujoco/tunnel_floor.obj
        mujoco/tunnel.xml
        mujoco/tunnel_b2.xml
            ↓
        mujoco/validation/run_all.py
            18 experiments, 199 metrics
            15 PASS / 3 WARN / 0 FAIL → 97.1%

task/tunnel_geometry.py ← reads tunnel_centerline.csv + metadata.json
task/sensors.py         ← lidar_scan() + Odometry class
task/tunnel_env.py      ← Gymnasium env, unicycle dynamics, reward
task/04_gnss_denied_rl/gnss_denied_env.py  ← POMDP wrapper (mode="partial")
task/04_gnss_denied_rl/train.py
        PPO, SB3, MLP[256,256], K=8 frame-stack, γ=0.999
        5 seeds, all reach rolling-100 coverage ≥ 90%
        median convergence ~1000 episodes (seed 1 = 2800)
task/01_oracle/run_oracle.py
        PD controller, true state, 100% success from episode 1
```

---

# Quick Reference — Key Numbers

| Number | Source | File |
|--------|--------|------|
| 351.30 m | Arc-length of tunnel | `tunnel_centerline.csv` |
| 353 | Centreline nodes | `tunnel_centerline.csv` |
| 5.65 m | Bore width | `mujoco/extracted/metadata.json` |
| 2.826 m | Bore half-width | `tunnel_geometry.py:SAFETY_MARGIN_M` |
| 2.576 m | Drivable half-width (crash limit) | `tunnel_geometry.py` |
| 316.2 m | Success threshold (90% × 351.30) | `tunnel_env.py` |
| 128M | Real LiDAR points | `dataset/Shield_tunnel1_gamma-001.bag` |
| 6,688 | MuJoCo geometry count | `mujoco/tunnel_b2.xml` |
| 18 | Observation dimensions | `gnss_denied_env.py` |
| 144 | Policy input dimensions (8×18) | `train.py:N_STACK` |
| 2.46 cm | Surface error (self-consistent) | `V11_surface_error.py` |
| 0.72 | Occupancy IoU | `V16_occupancy_iou.py` |
| 97.1% | Global validation score | `run_all.py` |
```
