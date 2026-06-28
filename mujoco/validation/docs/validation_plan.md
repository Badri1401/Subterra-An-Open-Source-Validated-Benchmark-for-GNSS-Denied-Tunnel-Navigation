# Tunnel Environment — Validation Plan

This plan describes the **experimental design** of the validation suite,
in the form expected of a methods section in an IEEE Robotics and Automation
Letters submission. For every validation category we state the **research
question**, **method**, **metric**, **visualisation**, **expected outcome**,
and **failure modes**.

## Design principles

1. **Single source of truth.** All thresholds, sampling rates, tolerances, and
   paths are declared once in `config/validation_config.json`. Scripts read
   from there; nothing is hard-coded.

2. **Per-feature template.** Every feature in `feature_inventory.md` is tested
   with the same eight-row template (`feature_name`, `why_it_matters`,
   `validation_question`, `method`, `metric`, `visualisation`,
   `pass_criteria`, `failure_modes`). See `experiment_matrix.md` for the
   filled-in matrix.

3. **Quantitative and visual.** Every script produces (a) a structured metric
   file (`.json` or `.csv`) and (b) at least one figure (overlay, heatmap,
   histogram, or 3-D rendering). Numeric outcomes are reported as both
   spatial distributions and aggregate percentages.

4. **No modification of the environment.** Scripts read the tunnel
   assets; they never write to them.

5. **Reproducibility.** A fixed RNG seed (`rng_seed` in the config) is used for
   any sampling. Sub-sampling is logged in metric files.

6. **Reviewer-facing structure.** Each script prints a concise pass/fail summary
   in a fixed format that the final report compiler ingests verbatim.

## Validation categories

### 1. Global geometry

- **Research question.** Is the generated tunnel geometry internally consistent
  with the centerline polyline derived from the bag data, and is the
  centerline smooth enough for a physically realistic robot path?
- **Method.** Compute axis-aligned and PCA-oriented bounds; integrate arc
  length; build parallel-transport Frenet frames; derive curvature κ(s),
  torsion τ(s), and slope dZ/ds.
- **Metric.** Total length (m), mean / median / max κ, max consecutive step
  jump (m), slope band ([p5, p95]).
- **Visualisation.** Curvature heatmap along the centerline; tangent field
  overlay; slope profile; step-distribution histogram.
- **Pass criteria.** Median κ ≤ `thresholds.centerline_smoothness_max_curvature_1pm`;
  no consecutive jump exceeds `thresholds.centerline_consecutive_jump_max_m`;
  total length within ±0.5 m of arc-length from the raw CSV.
- **Failure modes.** Spikes in κ at resample boundaries; missing samples;
  bookkeeping error in arc length.

### 2. Cross-section / bore

- **Research question.** Are local bore dimensions consistent with the nominal
  cross-section reported in `metadata.json` and the radius-vs-theta profile?
- **Method.** Slice the inner wall mesh with planes perpendicular to the
  centerline tangent at uniformly spaced arc-length stations; fit a circle and
  an ellipse to each polygon; compute area, perimeter, circularity, residuals,
  eccentricity, width(Y), height(Z).
- **Metric.** Mean radius vs reference (`top_arch_radius_m` / `width_y_m`);
  σ and CV of radius; mean residual error; circularity 4πA/P²; eccentricity.
- **Visualisation.** Radius/area/perimeter vs s; section overlays at first /
  mid / last station; circle-fit residual histogram.
- **Pass criteria.** Width CV ≤ `width_consistency_cv_max`; mean residual ≤
  `cross_section_radius_residual_max_m`; circularity passing fraction ≥
  `circularity_pass_pct`.
- **Failure modes.** Slice intersects wall ring boundary (mesh too sparse);
  bore not actually circular at some station; centerline drift outside bore.

### 3. Mesh integrity

- **Research question.** Are the OBJ meshes hygienic enough for a
  reproducible MuJoCo simulation and for any downstream tool (Blender,
  Open3D, trimesh) that expects watertight, manifold input?
- **Method.** Count vertices, faces, duplicates within `duplicate_vertex_tolerance_m`,
  degenerate triangles (area < threshold), edge-length distribution, aspect
  ratios; check manifold and watertight flags via `trimesh`; compute
  inner-to-outer vertex-pair distance distribution for the wall.
- **Metric.** Per-mesh % degenerate, % duplicate, manifold/watertight flags,
  surface area, wall thickness median / σ.
- **Visualisation.** Aspect-ratio histograms; edge-length histograms;
  wall-thickness histogram.
- **Pass criteria.** Degenerate ≤ `manifold_self_intersection_max_pct`; wall
  thickness median within ± `wall_thickness_tolerance_m` of nominal.
- **Failure modes.** Quad faces tasked as tris; OBJ row truncation;
  numerical jitter in resampled rings.

### 4. 2-D structure (XY / XZ / YZ)

- **Research question.** When projected onto each principal plane, does the
  environment present a consistent, gap-free silhouette with a centerline that
  tracks the geometry?
- **Method.** Bin inner-wall vertices into a 2-D grid per projection; compute
  occupancy fraction; overlay the centerline; measure per-bin width.
- **Metric.** Coverage % (fraction of expected projection bins occupied);
  per-bin width CV; centerline offset to projection centroid.
- **Visualisation.** Occupancy maps; centerline overlay; width-vs-coordinate
  plot.
- **Pass criteria.** Coverage ≥ 95 %; centerline offset < 0.5 m.
- **Failure modes.** Wall shell open at end caps; centerline does not lie
  inside the bore in some projection.

### 5. 3-D XYZ structure

- **Research question.** Are the X, Y, Z distributions of the wall vertices
  consistent with a tubular shell, and is the sampling spatially uniform along
  the axis?
- **Method.** Compute per-axis range, σ, IQR; bin vertices into coarse and
  fine voxel grids; compute vertex-count histogram per voxel; compute distance
  from each vertex to the nearest centerline point; compute per-vertex local
  PCA eigenvalues from k-NN.
- **Metric.** Per-axis CV of vertex count along the principal axis;
  clearance band [p5, p95] (m); local PCA flatness (λ₃/Σλ).
- **Visualisation.** XYZ histograms; voxel slice heatmaps; local-PCA
  histograms.
- **Pass criteria.** Clearance band tight around `top_arch_radius_m`; local
  flatness < 0.05 for >95 % of vertices (wall is locally planar).
- **Failure modes.** Vertex bunching at ring boundaries; local non-planar
  artefacts at end caps.

### 6. Collision & clearance

- **Research question.** Is the environment physically traversable, and are
  collision boundaries internally consistent (e.g. sleepers above floor, rails
  above sleepers)?
- **Method.** Walk the centerline; at each station compute distance from the
  centerline to the inner wall, floor, and nearest sleeper/rail; check that
  sleepers/fasteners/rails do not penetrate the floor.
- **Metric.** Min clearance radius (m); height-clearance band; intersection
  count (must be 0).
- **Visualisation.** Clearance heatmap along the axis; bottleneck map.
- **Pass criteria.** Clearance ≥ `min_traversable_width_m / 2`; height ≥
  `min_traversable_height_m`; zero penetration events.
- **Failure modes.** Mis-placed sleepers; rail capsules dipping into floor.

### 7. Visibility & occlusion

- **Research question.** From representative tunnel poses, what fraction of the
  inner wall is visible to a forward-looking sensor, and where do persistent
  blind spots live?
- **Method.** Sample 40 poses along the centerline; cast 64 directions covering
  a 90° forward cone; intersect with the inner wall mesh; record hits.
- **Metric.** Per-pose visibility ratio; per-vertex visibility count.
- **Visualisation.** Heatmap along the wall coloured by visibility count;
  per-pose coverage curve.
- **Pass criteria.** Median visibility ≥ `visibility_pass_pct`.
- **Failure modes.** Forward-cone wholly clipped by a sleeper; mesh hole that
  makes rays escape.

### 8. Point cloud

- **Research question.** Is the LiDAR point cloud faithful to the tunnel
  geometry, with controlled noise, controlled outliers, and adequate coverage?
- **Method.** kNN local PCA for roughness and outlier scores; nearest-triangle
  query for surface error; bin by (θ, s) in the centerline-aligned frame for
  coverage and density.
- **Metric.** Surface-error mean / p95; outlier %; density CV; coverage %
  (fraction of (θ, s) bins with ≥ 1 point).
- **Visualisation.** 3-D coloured point cloud; coverage heatmap;
  surface-error histogram; density-vs-s plot; intensity histogram.
- **Pass criteria.** Surface error p95 ≤ `pointcloud_surface_error_pass_m`;
  outlier % ≤ 5 %; density CV ≤ `pointcloud_density_uniformity_cv_max`;
  coverage ≥ 80 %.
- **Failure modes.** Bag-frame misregistration; ego-vehicle reflection
  outliers; sparse scans behind sleepers.

### 9. Occupancy

- **Research question.** Do the mesh occupancy and the point-cloud occupancy
  agree at a useful spatial resolution?
- **Method.** Voxelise mesh vertices at `voxel_size_m` and `fine_voxel_size_m`;
  voxelise the point cloud at the same grid; compute IoU; identify false-occupied
  and false-free voxels.
- **Metric.** IoU global and per-axial bin; false-occupied / false-free %.
- **Visualisation.** Slice-by-slice agreement heatmap; mismatched voxels.
- **Pass criteria.** IoU ≥ `occupancy_iou_pass` (coarse).
- **Failure modes.** PC missing where mesh covers (occlusion); PC has points
  where mesh has none (texture detail, noise).

### 10. Traversability

- **Research question.** Could a wheeled mobile robot actually navigate this
  tunnel, given measured corridor widths, slope, and turn radii?
- **Method.** Combine floor planarity check, rail gauge, sleeper spacing, and
  curvature into a per-station traversability score.
- **Metric.** Per-station score in [0,100]; bottleneck count;
  rail gauge mean / σ; sleeper spacing CV; max slope (rad).
- **Visualisation.** Traversability heatmap; bottleneck overlay; rail-gauge
  profile.
- **Pass criteria.** Median score ≥ 80; rail gauge within ± `rail_gauge_tolerance_m`.
- **Failure modes.** Floor mesh dips below sleepers; gauge violated at a
  curved segment.

### 11. XML scene

- **Research question.** Does the XML scene compile and contain the expected
  number of geoms, sites, materials, and meshes consistent with the centerline?
- **Method.** Parse the XML; count geoms/sites by class; cross-check with
  expected counts from centerline length and sleeper spacing; attempt to load
  with `mujoco.MjModel.from_xml_path`; record compile errors.
- **Metric.** Counts; ratio of fasteners-to-sleepers (must be 8); ratio of
  rails-to-sleepers (must be 2 per side); compile success flag.
- **Visualisation.** Counts table; sleeper-spacing histogram; rail-gauge
  profile.
- **Pass criteria.** Compile success; ratios within ±1 %.
- **Failure modes.** Truncated XML; missing asset; bad quaternion.

### 12. Textures & reference data

- **Research question.** Do the textures and reference (metadata + npz) files
  encode dimensions and statistics consistent with the generated mesh?
- **Method.** Load the PNG textures; compute luminance / reflectance stats;
  load `cross_section_profile.npz`; compare its radius to slice radii from
  Section 2.
- **Metric.** Texture dims & channels; mean luminance; radius mean
  difference (mesh vs npz).
- **Visualisation.** Histogram of luminance and reflectance; npz radius vs
  mesh radius polar plot.
- **Pass criteria.** Mesh radius within ± 0.1 m of npz reference.
- **Failure modes.** Texture wrong colourspace; npz captured at wrong scale.

## Execution order

1. Build directory structure (done).
2. Write feature inventory, validation plan, experiment matrix, metrics doc.
3. Implement shared utils.
4. Implement per-category Python scripts.
5. Run scripts; collect metrics + figures.
6. Compile reviewer-facing summary in `reports/final_validation_summary.md`.

## Reproducibility statement

- Python deps: NumPy, SciPy, scikit-learn, trimesh, Pillow, matplotlib,
  MuJoCo. All pinned implicitly through the project virtualenv.
- Random seed: `validation_config.json::rng_seed = 20260531`.
- Outputs are organised under `mujoco/validation/<category>/`. Plots are
  duplicated in `mujoco/validation/plots/` so a reviewer can browse them
  flat.
- Every script prints a 4-line pass/fail summary in a fixed
  `[PASS]/[WARN]/[FAIL]` format consumed by
  `reports/compile_validation_summary.py`.
