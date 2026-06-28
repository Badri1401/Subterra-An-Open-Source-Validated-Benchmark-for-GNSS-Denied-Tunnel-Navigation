# Experiment Matrix (as implemented)

This matrix maps each validation **area** to the script that owns it, the metric
key-prefix it emits (into a `*.json`), the raw data it persists (so any figure
can be regenerated without recomputation), and the figures it produces. It
reflects the **implemented** suite; see *Deviations* at the end for where the
implementation consolidates or extends the original `feature_inventory.md`.

Run everything with `python3 run_all.py`; it executes the scripts below in order
and then `reports/compile_validation_summary.py`.

| Area (features) | Script | Metric prefix | Raw data | Figures |
|---|---|---|---|---|
| Global geometry (G1–G8) | `geometry/validate_global_geometry.py` | `geom.*` | `global_geometry_profile.csv` | `axis_range, length_overlay, tangent_field, curvature_profile, torsion_profile, step_histogram, slope_profile, obb_overlay` |
| Cross-section / bore (C1–C8) | `geometry/validate_cross_sections.py` | `C1..C8` | `cross_sections_data.npz`, `cross_sections_per_slice.csv` | `cross_section_overlay, radius_residual_hist, width_height_profile, circularity_profile, wall_thickness_hist` |
| Mesh integrity & quality (M1–M9) | `geometry/validate_mesh_integrity.py` | `M2,M3,M9` + `per_mesh` | `mesh_integrity_data.npz`, `mesh_stats.csv` | `aspect_ratio_hist, edge_length_hist, wall_thickness_hist` |
| Topology & integrity (T1–T6) | `topology/validate_topology.py` | `T1..T6` | `topology_data.npz` | `edge_incidence, components_ends` |
| 2-D projections (P1–P4) | `2d_validation/validate_projections.py` | `P1..P4` | `projections_data.npz` | `proj_xy, proj_xz, proj_yz, footprint_overlay` |
| 3-D XYZ structure (D1–D6) | `3d_validation/validate_xyz_structure.py` | `D1..D6` | `xyz_structure_data.npz` | `voxel_shell_slices, clearance_hist, slice_montage, knn_outlier_hist` |
| Track furniture & collision fit (X1–X5, K3/K4/K6) | `collision/validate_collision_clearance.py` | `X1..X5`, `collision.*` | `collision_clearance_data.npz` | `gauge_profile, sleeper_spacing_hist, rail_height_hist, track_offset_profile` |
| Traversability (R1–R6 ≙ K1,K2,K5,T1,T2,T5,T6,T7) | `traversability/validate_traversability.py` | `R1..R6` | `traversability_data.npz` | `corridor_profile, bottleneck_map, turn_radius_hist, floor_roughness` |
| Visibility / occlusion (V1–V4) | `visibility/validate_visibility.py` | `V1..V4` | `visibility_data.npz`, `visibility_per_pose.csv` | `visibility_heatmap, fov_coverage` |
| Point-cloud quality (Q1–Q4, Q11) | `pointcloud/validate_pointcloud_quality.py` | `Q1..Q4,Q11` | `quality_data.npz` | `outliers, intensity_hist, roughness_hist` |
| Point-cloud coverage (Q5–Q6) | `pointcloud/validate_pointcloud_coverage.py` | `Q5,Q6` | `coverage_data.npz` | `coverage_heatmap, density_vs_s` |
| Point-cloud surface error (Q7–Q8) | `pointcloud/validate_pointcloud_surface_error.py` | `Q7,Q8` | `surface_error.npz` | `surface_error_hist, radial_distance_hist, surface_error_vs_s` |
| Per-point validity (Q9–Q10, multi-criterion) | `pointcloud/visualize_pointwise_validity.py` | `Q9` | `pointwise_validity_data.npz` | `pc_validity_3d, pc_projections, validity_criteria` |
| Per-region axial-band stats (Q12, Phase 2) | `pointcloud/validate_pointcloud_regional.py` | `Q12` | `regional_data.npz`, `regional_stats.csv` | `regional_panels` |
| Registration quality / stress test (Q13, Phase 2) | `pointcloud/validate_registration_quality.py` | `Q13` | `registration_quality_data.npz`, `registration_quality.csv` | `registration_recovery` |
| Occupancy consistency (O1–O5) | `occupancy/validate_occupancy_consistency.py` | `O1..O5` | `occupancy_data.npz` | `mesh_voxel_occ, pc_voxel_occ, mismatch_slices` |
| XML scene & frame (S1–S8, F1–F4) | `xml_scene/validate_xml_scene.py` | `S1..S8,F1..F4` | `counts/asset_refs/frame_check/name_uniqueness.json`, `compile.log` | `led_spacing` |
| Textures & reference (TX1–TX6) | `textures/validate_textures.py` | `TX1..TX6` | `textures_data.npz` | `wall_luminance_hist, floor_reflectance_hist, xs_ref_radius` |
| Roll-up | `reports/compile_validation_summary.py` | `global_score` | `results_index.json` | `global_scorecard` |

All figures are mirrored into `plots/` for the paper appendix.

## Phase 2 hardening (point-cloud axis)

- Surface error now uses **exact point-to-triangle distance**
  (`utils.geometry.point_to_mesh_distance`, verified bit-exact vs brute force),
  removing the surface-sampling floor that previously inflated the error; the
  recovered error (~1.6 cm mean) reflects the true sensor noise.
- **Per-region** (12 axial bands) statistics localise error/coverage/density/
  outliers instead of a single aggregate (`Q12`).
- **Registration quality** (`Q13`) is a stress test: known rigid perturbations
  (up to 10 m / 40°) are recovered by the production pipeline to ~mm RMSE (5/5),
  and the as-provided cloud is quantitatively shown non-registrable (z-extent
  ratio 4.9, residual 0.47 m).
- **Per-point validity** is multi-criterion (surface consistency vs the declared
  sensor-noise model + outlier + density + radial), with per-criterion means
  reported.

## Phase 4 robustness (meta-analyses, not folded into the global score)

| Area | Script | Metric prefix | Raw data | Figures |
|---|---|---|---|---|
| Threshold-stringency sweep | `robustness/threshold_sensitivity.py` | `ts.*` | `threshold_sensitivity.csv`, `threshold_sensitivity_data.npz` | `fig_threshold_global, fig_threshold_per_exp` |
| RNG-seed stability | `robustness/seed_stability.py` | `ss.*` | `seed_stability_metrics.csv`, `seed_stability_decisions.csv`, `seed_stability_data.npz` | `fig_seed_scores, fig_seed_cv` |

Both re-run the **real** `main()` of the relevant core experiments under an
in-memory perturbation (a threshold mutator, or a seed override) via the
`robustness/_robust_common.py` shim, which monkey-patches `load_config`,
`dump_json`/`dump_csv`/`dump_npz`, `synthetic_lidar.generate_synthetic_cloud`
and `savefig` so that **no canonical Phase 1–3 artefact is touched**. They emit
the standard flat schema (`feature_group`, `<group>.score_pct`,
`<group>.status`, `pass.*`) so the compiler ingests them, but it reports them in
a dedicated "Phase 4 — Robustness & sensitivity" section instead of averaging
them into the 18-experiment headline. Full methodology: `docs/robustness_plan.md`.

## Point-cloud registration (shared dependency)

The four point-cloud scripts and the occupancy script all consume one cached,
reproducible registration of the sensor cloud into the mesh frame
(`pointcloud/registered_cloud.npz`, produced by `utils/pointcloud_reg.py`:
PCA-spine → curve-to-curve Kabsch → ICP). The registration residual (ICP RMSE)
is reported in every dependent experiment so agreement metrics are read with the
registration quality in view.

## Deviations from the original `feature_inventory.md`

1. **2-D projections** (P1–P7) are implemented in a single
   `validate_projections.py` (one file per *category*) rather than three
   per-plane files; all three planes (XY/XZ/YZ) plus the footprint overlay are
   produced.
2. **Topology** was promoted to its own script/folder (a required deliverable)
   instead of living only inside mesh integrity (M4); it adds connected
   components, boundary-loop counting and manifoldness per shell.
3. **3-D structure** keys use the `D*` prefix (D1–D6) and add an explicit
   free-space volume integral and a cross-section montage.
4. **Rail gauge / sleeper spacing / fastener pairing** are validated in the
   collision/track-furniture script (`X*` keys) while corridor width/height,
   bottlenecks, turn radius, grade and floor roughness are in traversability
   (`R*` keys). Together they cover the original K* and T* feature sets.
5. The compiler cross-checks that every script emitting a `feature_group`
   appears in the roll-up; **18 core experiments** are scored into the headline
   global mean, and the **2 Phase-4 robustness studies** are reported separately
   (see the Phase 4 section above).
