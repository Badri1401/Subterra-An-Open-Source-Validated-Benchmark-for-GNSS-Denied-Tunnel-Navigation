# Metrics Definition

This document specifies the metrics emitted by the validation scripts. Every
metric has a unique key, a unit, a definition, and an aggregation rule. The
keys are used verbatim in JSON outputs and in the final summary report.

## Notation

- N : number of inner-wall vertices
- M : number of triangles
- P : number of points in the LiDAR point cloud
- s : arc length along centerline (m)
- r̂(s) : nominal bore radius (m) (from `metadata.json::top_arch_radius_m`)
- s_total : total centerline arc length (m)

## Core metric keys

### Geometry

| Key | Unit | Definition | Aggregation |
|-----|------|------------|-------------|
| `geom.total_length_m`           | m  | Σ‖p_{i+1}-p_i‖ over centerline | scalar |
| `geom.bbox_min`, `geom.bbox_max`| m  | axis-aligned bounds of inner wall | vector(3) |
| `geom.bbox_extent_m`            | m  | bbox_max - bbox_min            | vector(3) |
| `geom.obb_axes`                 | -  | rows = principal axes          | 3×3       |
| `geom.obb_half_extents_m`       | m  | half lengths along OBB axes    | vector(3) |
| `geom.kappa_median_1pm`         | 1/m | median curvature              | scalar    |
| `geom.kappa_p95_1pm`            | 1/m | 95-pct curvature              | scalar    |
| `geom.kappa_max_1pm`            | 1/m | max curvature                 | scalar    |
| `geom.step_max_m`               | m   | max consecutive step in CSV   | scalar    |
| `geom.slope_band_rad`           | rad | [p5, p95] of dz/ds            | vector(2) |

### Cross-section

| Key | Unit | Definition |
|-----|------|------------|
| `xs.radius_mean_m` / `xs.radius_p95_m` | m | mean and 95-pct of circle-fit radius across N sections |
| `xs.radius_cv` | - | coefficient of variation of circle-fit radius |
| `xs.area_mean_m2` / `xs.area_cv` | m² / - | cross-section area stats |
| `xs.perimeter_mean_m` / `xs.perimeter_cv` | m / - | perimeter stats |
| `xs.circularity_pass_pct` | % | fraction of sections with 4πA/P² ≥ 0.9 |
| `xs.residual_mean_m` / `xs.residual_p95_m` | m | circle-fit residuals |
| `xs.eccentricity_mean` | - | ellipse-fit eccentricity |
| `xs.width_y_band_m` | m | per-section Y range [p5,p95] |
| `xs.height_z_band_m` | m | per-section Z range [p5,p95] |

### Mesh integrity

| Key | Unit | Definition |
|-----|------|------------|
| `mesh.<name>.n_vertices` / `n_faces` | int | counts |
| `mesh.<name>.duplicate_pct` | % | fraction of duplicate vertices within ε |
| `mesh.<name>.degenerate_pct` | % | fraction of triangles with area < ε² |
| `mesh.<name>.manifold` | bool | `trimesh.is_winding_consistent` |
| `mesh.<name>.watertight` | bool | `trimesh.is_watertight` |
| `mesh.<name>.surface_area_m2` | m² | Σ triangle areas |
| `mesh.wall_thickness_median_m` | m | median nearest-vertex distance inner↔outer |
| `mesh.wall_thickness_cv` | - | CV of wall thickness |

### Projection (2-D)

| Key | Unit | Definition |
|-----|------|------------|
| `proj.<plane>.coverage_pct` | % | fraction of bins in 2-D occupancy that contain ≥1 vertex (over the convex hull) |
| `proj.<plane>.centerline_offset_m` | m | RMS offset of centerline projection from local centroid |
| `proj.<plane>.width_mean_m` / `width_cv` | m / - | width stats |

### 3-D XYZ

| Key | Unit | Definition |
|-----|------|------------|
| `xyz.axis_range_m` | vector(3) | per-axis range |
| `xyz.axis_std_m` | vector(3) | per-axis σ |
| `xyz.voxel_occupied_coarse` | int | number of occupied coarse voxels |
| `xyz.voxel_occupied_fine` | int | number of occupied fine voxels |
| `xyz.clearance_band_m` | vector(2) | [p5,p95] of vertex-to-centerline distance |
| `xyz.local_planarity_pass_pct` | % | fraction of vertices with local λ₃/Σλ < 0.05 |

### Collision / clearance

| Key | Unit | Definition |
|-----|------|------------|
| `clr.min_radius_m` | m | min wall-clearance radius around centerline |
| `clr.height_band_m` | vector(2) | [p5, p95] of floor-to-ceiling height |
| `clr.sleeper_below_floor_count` | int | number of sleepers below floor surface (target 0) |
| `clr.bottleneck_count` | int | stations failing `min_traversable_width_m` |

### Visibility

| Key | Unit | Definition |
|-----|------|------------|
| `vis.visibility_median_pct` | % | median per-pose visible-vertex fraction |
| `vis.visibility_band_pct` | vector(2) | [p5, p95] of per-pose ratio |
| `vis.persistent_blind_pct` | % | fraction of vertices never seen by any pose |

### Point cloud

| Key | Unit | Definition |
|-----|------|------------|
| `pc.n_points` | int | total points |
| `pc.bbox_min` / `pc.bbox_max` | vector(3) | bounds |
| `pc.outlier_pct` | % | kNN-distance z-score > τ |
| `pc.intensity_mean` / `pc.intensity_p95` | - | reflectance stats |
| `pc.surface_error_mean_m` / `pc.surface_error_p95_m` | m | nearest-triangle distance |
| `pc.surface_error_pass_pct` | % | fraction within `pointcloud_surface_error_pass_m` |
| `pc.density_mean_per_m2` | 1/m² | wall-surface density |
| `pc.density_cv` | - | CV of bin densities |
| `pc.coverage_pct` | % | fraction of (θ,s) bins with ≥1 point |
| `pc.roughness_p95_m` | m | local-PCA λ₃ p95 |

### Occupancy

| Key | Unit | Definition |
|-----|------|------------|
| `occ.iou_coarse` | - | |mesh ∩ pc| / |mesh ∪ pc| at coarse voxel |
| `occ.iou_fine` | - | same at fine voxel |
| `occ.false_occupied_pct` | % | voxels in pc but not in mesh |
| `occ.false_free_pct` | % | voxels in mesh but not in pc |

### Traversability

| Key | Unit | Definition |
|-----|------|------------|
| `trav.floor_planarity_max_m` | m | max |z - plane_fit| over floor verts |
| `trav.rail_gauge_mean_m` / `trav.rail_gauge_std_m` | m | gauge stats |
| `trav.sleeper_spacing_mean_m` / `trav.sleeper_spacing_cv` | m / - | spacing stats |
| `trav.bottleneck_count` | int | stations failing widths/height thresholds |
| `trav.turn_radius_min_m` | m | 1/κ_max |
| `trav.slope_max_rad` | rad | max |dz/ds| |
| `trav.score_median` | - | median per-station 0-100 score |

### XML scene

| Key | Unit | Definition |
|-----|------|------------|
| `xml.geom_total` | int | total `<geom>` count |
| `xml.site_total` | int | total `<site>` count |
| `xml.material_count` / `xml.mesh_count` | int | asset counts |
| `xml.sleeper_count` / `xml.rail_count` / `xml.fastener_count` | int | parts counts |
| `xml.compile_success` | bool | MuJoCo MjModel.from_xml_path succeeded |
| `xml.compile_error` | str  | message if any |
| `xml.statistic_center_offset_m` | m | distance between XML `<statistic center>` and computed centroid |

### Texture & reference

| Key | Unit | Definition |
|-----|------|------------|
| `tex.<name>.shape` | tuple | (H,W,C) |
| `tex.<name>.luminance_mean` / `.._p95` | - | grayscale luminance stats |
| `tex.<name>.dtype` | str | array dtype |
| `xs_ref.radius_mean_m` | m | mean of `npz::radius` |
| `xs_ref.mesh_vs_ref_radius_delta_m` | m | mesh − npz mean radius |
| `xs_ref.coverage_pct` | % | fraction of 180 angle bins with non-zero `count` |

### Phase-4 robustness (meta-analyses)

These keys are emitted by the two Phase-4 studies. They describe the *stability
of the 18 verdicts above*, not a feature of the tunnel, and are reported in a
dedicated report section rather than folded into the headline global score.

#### Threshold-stringency sweep (`robustness/threshold_sensitivity.json`)

A single scalar stringency `p` perturbs every threshold at once: upper-bound
gates → `thr·(1−p)`, lower-bound gates → `thr·(1+p)`. `p>0` is stricter.

| Key | Unit | Definition |
|-----|------|------------|
| `ts.stringency_grid` | list | the swept `p` values (default −10..+10 %) |
| `ts.global_score_baseline` | % | mean of the 18 scores at `p=0` (must equal the headline) |
| `ts.global_score_at_minus10pct` / `ts.global_score_at_plus10pct` | % | global score at the grid extremes |
| `ts.global_score_drop_at_plus10pct` | pts | baseline − score at `p=+10 %` |
| `ts.n_baseline_pass` | int | # experiments PASS at `p=0` (the affirmative claims) |
| `ts.n_verdicts_stable_full_grid` | int | # experiments whose verdict never changes across the whole grid |
| `ts.frac_verdicts_stable_full_grid` | frac | the above as a fraction of all experiments |
| `ts.verdict_flips` | list | catalogue of every verdict change: `{group, baseline, to, at_stringency}` |
| `ts.nearest_status_flip_stringency` | frac | smallest \|p\| at which any verdict degrades (`null` ⇒ none in grid) |
| `ts.n_fail_baseline` | int | # FAIL experiments at `p=0` |
| `ts.most_sensitive_experiments` | list | per-experiment score-vs-stringency slope, ranked |
| `ts.baseline_xcheck_ok` | bool | captured `p=0` scores match the canonical on-disk JSONs (±0.5) |
| `pass.baseline_matches_disk` | bool | gate: shim faithfully reproduces the real pipeline |
| `pass.pass_verdicts_robust_within_5pct` | bool | gate: every baseline-PASS experiment stays PASS for \|p\|≤5 % |
| `pass.no_pass_verdict_lost_within_10pct` | bool | gate: no baseline-PASS experiment drops below PASS for \|p\|≤10 % |

The gates deliberately test the robustness of the **affirmative (PASS) verdicts**.
Borderline WARN experiments are already disclosed as WARN in the headline, so
their proximity to the WARN/FAIL line is *reported* (`ts.verdict_flips`,
`ts.nearest_status_flip_stringency`) rather than collapsing the whole study into
a single FAIL bit.

#### RNG-seed stability (`robustness/seed_stability.json`)

The nine Monte-Carlo experiments are re-run over `N_SEEDS` seeds
(`seed = rng_seed + 1000·i`).

| Key | Unit | Definition |
|-----|------|------------|
| `ss.n_seeds` / `ss.seeds` | int / list | panel size and seed values |
| `ss.n_stochastic_experiments` | int | experiments exercised (deterministic ones excluded) |
| `ss.decision_stability_frac` | frac | fraction of all decision items (statuses + `pass.*` gates) invariant across seeds (target 1.0) |
| `ss.max_metric_cv` / `ss.median_metric_cv` | frac | coefficient of variation across seeds, worst / typical metric |
| `ss.frac_metrics_cv_under_5pct` | frac | share of tracked metrics with CV < 5 % |
| `ss.n_high_cv_metrics` / `ss.high_cv_metrics` | int / list | the metrics with CV ≥ 5 %, named (descriptive/physical quantities that do not drive a verdict) |
| `ss.max_score_spread_pts` | pts | largest score range any experiment shows over the panel |
| `pass.all_decisions_seed_invariant` | bool | gate: every verdict and `pass.*` gate identical across seeds |
| `pass.all_scores_seed_invariant_within_3pts` | bool | gate: no experiment's score moves more than 3 points |
| `pass.bulk_metrics_seed_stable` | bool | gate: ≥ 90 % of all tracked metrics vary < 5 % CV across seeds |

As with the threshold study, the gates test the **conclusions** (verdicts +
scores). A handful of descriptive/physical metrics (e.g. a discrete
connected-component count, or the achieved recovery RMSE) legitimately vary as
the synthetic cloud is re-drawn; these are reported (`ss.high_cv_metrics`)
rather than allowed to fail the study, since the experiments owning them are
score-stable.

Both studies use the standard `<group>.score_pct` / `<group>.status` keys, scored
as `100 × (#gates passed / #gates)` and bucketed `PASS ≥ 95`, `WARN ≥ 60`, else
`FAIL`.

## Score normalisation

For every category, a single normalised score in `[0, 100]` is reported as
`<category>.score_pct`. The convention:

```
score_pct = 100 × clip( 1 − violation_fraction , 0 , 1 )
```

where `violation_fraction` is the share of inspected entities that fall
outside the corresponding tolerance band. The exact definition is given inside
each script and echoed into the per-script JSON.

## Aggregation rule

The final report compiles the per-script JSON files into a single table:

```
<category>  <score_pct>  [PASS|WARN|FAIL]  <one-line summary>
```

`PASS` requires `score_pct >= 95`; `WARN` is `[80, 95)`; `FAIL` is `< 80`.
Reviewers can drill down into the per-script outputs from there.
