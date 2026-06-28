# Tunnel Environment — Feature Inventory

This document enumerates **every** feature of the MuJoCo tunnel environment that
can be objectively validated. The inventory is exhaustive by design — features
that are not relevant to a particular validation axis are still listed so a
reviewer can see they were considered and either dismissed with reason or
covered elsewhere.

Each row in the inventory carries:

- **Feature** – the property under test
- **Source artefact** – file or block where the property is defined
- **Why it matters** – relevance to simulation fidelity, robot evaluation, or
  point-cloud agreement
- **Validation script(s)** – the script that owns the test
- **Outputs** – the figure/metric/table produced

Cross-reference for inputs:

| Artefact                              | Role |
| ------------------------------------- | ---- |
| `mujoco/tunnel.xml`                   | Scene description (worldbody, materials, geoms, sites) |
| `mujoco/tunnel_centerline.csv`        | Generating polyline (x,y,z) in world coordinates |
| `mujoco/tunnel_wall_inner.obj`        | Inner shell (inward normals) |
| `mujoco/tunnel_wall_outer.obj`        | Outer shell (outward normals) |
| `mujoco/tunnel_floor.obj`             | Floor mesh (plate intersected with bore) |
| `mujoco/sleeper.obj`                  | Single railway sleeper template |
| `mujoco/extracted/pointcloud_sensor.npz` | LiDAR voxelised point cloud reference |
| `mujoco/extracted/cross_section_profile.npz` | Radius-vs-angle cross-section reference |
| `mujoco/extracted/metadata.json`      | Bag/scan metadata, target cross-section dims |
| `mujoco/extracted/wall_texture.png`   | Wall colour/reflectivity texture |
| `mujoco/extracted/floor_reflectivity.png` | Floor reflectivity texture |

## 1. Global geometry

| # | Feature | Source | Why it matters | Script | Outputs |
|---|---------|--------|----------------|--------|---------|
| G1  | Axis-aligned bounds (X,Y,Z) of full scene | meshes + XML | Defines simulation working volume | `geometry/validate_global_geometry.py` | bounds.json, axis_range.png |
| G2  | Oriented bounding box (PCA) | inner wall verts | Reveals true tunnel axis | same | obb.json, obb_overlay.png |
| G3  | Total tunnel length (arc) | centerline.csv | Reproducibility check against TXT logs | same | length.json, length_overlay.png |
| G4  | Centerline tangent field | centerline.csv | Inputs to curvature / cross-section validators | same | tangent_field.png |
| G5  | Centerline curvature κ(s) | centerline.csv | Detect discontinuities & smoothness | same | curvature_profile.png |
| G6  | Centerline torsion τ(s) | centerline.csv | 3-D path twist (out-of-plane) | same | torsion_profile.png |
| G7  | Consecutive sample step distribution | centerline.csv | Detect resample artefacts | same | step_histogram.png |
| G8  | Slope / grade dZ/ds | centerline.csv | Trafficability + agreement with TXT log | same | slope_profile.png |

## 2. Cross-section / bore

| # | Feature | Source | Why it matters | Script | Outputs |
|---|---------|--------|----------------|--------|---------|
| C1 | Cross-section radius along arc | inner wall mesh sliced perp. to T | Bore consistency | `geometry/validate_cross_sections.py` | radius_vs_s.png |
| C2 | Cross-section area along arc | sliced mesh | Detect collapse / inflation | same | area_vs_s.png |
| C3 | Cross-section perimeter along arc | sliced mesh | Surface scaling check | same | perimeter_vs_s.png |
| C4 | Cross-section circularity (4πA/P²) | sliced mesh | Roundness audit | same | circularity_hist.png |
| C5 | Per-section circle-fit residual | sliced mesh | Local geometry artefacts | same | radius_residual_hist.png |
| C6 | Cross-section eccentricity (ellipse fit) | sliced mesh | Asymmetry detection | same | eccentricity_hist.png |
| C7 | Section overlay (start / mid / end) | sliced mesh | Visual reviewer aid | same | sections_overlay.png |
| C8 | Width(Y) & height(Z) profile vs s | sliced mesh | Match metadata.json targets | same | width_height_profile.png |

## 3. Mesh integrity

| # | Feature | Source | Why it matters | Script | Outputs |
|---|---------|--------|----------------|--------|---------|
| M1 | Triangle count, vertex count per mesh | all OBJs | Sanity baseline | `geometry/validate_mesh_integrity.py` | mesh_stats.csv |
| M2 | Degenerate-triangle ratio | all OBJs | Render / physics warnings | same | degenerate_report.json |
| M3 | Duplicate-vertex ratio (within ε) | all OBJs | Topology hygiene | same | duplicates.json |
| M4 | Watertight / euler-character / manifold flag | inner wall, floor, sleeper | Volume integrity | same | manifold_report.json |
| M5 | Surface area per mesh | all OBJs | Cross-check against analytic estimate | same | surface_area.csv |
| M6 | Bounding box per mesh | all OBJs | Per-component layout | same | mesh_bounds.csv |
| M7 | Aspect ratio histogram of triangles | all OBJs | Mesh quality | same | aspect_ratio_hist.png |
| M8 | Edge-length distribution | all OBJs | Resampling consistency | same | edge_length_hist.png |
| M9 | Inner/outer wall vertex pair offset | wall_inner / wall_outer | Wall thickness fidelity | same | wall_thickness.json + histogram |

## 4. 2-D structure

| # | Feature | Source | Why it matters | Script | Outputs |
|---|---------|--------|----------------|--------|---------|
| P1 | XY top-view occupancy footprint | inner wall verts | Plan-view sanity | `2d_validation/validate_xy_projection.py` | xy_occupancy.png |
| P2 | XY centerline overlay vs verts | centerline + wall | Alignment audit | same | xy_overlay.png |
| P3 | XY footprint width (perp. to centerline) | inner wall verts | Width consistency in plan view | same | xy_width_profile.png |
| P4 | XZ side-view profile | inner wall verts | Elevation consistency | `2d_validation/validate_xz_projection.py` | xz_profile.png |
| P5 | XZ centerline overlay | centerline + wall | Vertical agreement | same | xz_overlay.png |
| P6 | YZ front-view + centerline | inner wall verts | Cross-section silhouette | `2d_validation/validate_yz_projection.py` | yz_overlay.png |
| P7 | 2-D coverage percentage per view | binned wall verts | Holes / gaps in projection | each | coverage.json |

## 5. 3-D XYZ structure

| # | Feature | Source | Why it matters | Script | Outputs |
|---|---------|--------|----------------|--------|---------|
| X1 | Per-axis range, mean, σ, IQR | inner wall verts | Frame consistency | `3d_validation/validate_xyz_structure.py` | xyz_distribution.png + .json |
| X2 | Per-axis vertex histogram | inner wall verts | Sampling uniformity | same | hist_per_axis.png |
| X3 | Voxelised occupancy (coarse + fine) | inner wall verts | Volume coverage | same | voxel_occupancy.json |
| X4 | Clearance envelope (radius from centerline) | inner wall verts | 3-D bore audit | same | clearance_hist.png |
| X5 | Per-voxel vertex count heatmap | inner wall verts | Density uniformity | same | voxel_density_slice.png |
| X6 | Coordinate symmetry (mirror error) | inner wall verts | Intentional symmetry check | same | symmetry.json |
| X7 | Local 3-D PCA eccentricity (k-NN) | inner wall verts | Local geometric consistency | same | local_pca_hist.png |

## 6. Collision & clearance

| # | Feature | Source | Why it matters | Script | Outputs |
|---|---------|--------|----------------|--------|---------|
| K1 | Free-space radius around centerline | inner wall | Drivable corridor | `collision/validate_collision_clearance.py` | clearance_profile.png |
| K2 | Floor-to-ceiling height profile | floor + inner wall | Height clearance | same | height_profile.png |
| K3 | Sleeper vs floor intersection | sleeper geoms + floor | Avoid impossible geometry | same | intersection.json |
| K4 | Rail vs sleeper intersection | rail capsules + sleeper | Sanity of rail placement | same | rail_intersection.json |
| K5 | Min corridor width at each station | floor + inner wall | Bottleneck detection | same | bottleneck_map.png |
| K6 | Fastener vs sleeper intersection | XML | XML invariant | same | fastener_check.json |

## 7. Visibility & occlusion

| # | Feature | Source | Why it matters | Script | Outputs |
|---|---------|--------|----------------|--------|---------|
| V1 | Per-pose visible-vertex ratio | inner wall + centerline | Sensor observability | `visibility/validate_visibility.py` | visibility_per_pose.csv |
| V2 | Global visibility heatmap | inner wall | Persistent blind spots | same | visibility_heatmap.png |
| V3 | FOV coverage from each pose | rays | Sensor coverage realism | same | fov_coverage.png |
| V4 | Sensor-axis occlusion at LED sites | LED positions | Lighting realism | same | led_visibility.json |

## 8. Point cloud

| # | Feature | Source | Why it matters | Script | Outputs |
|---|---------|--------|----------------|--------|---------|
| Q1 | Point count vs voxel claim | pointcloud_sensor.npz | Data integrity | `pointcloud/validate_pointcloud_quality.py` | quality.json |
| Q2 | XYZ bounds / centroid vs mesh | pc vs inner wall | Frame agreement | same | bounds_compare.json |
| Q3 | Statistical outlier ratio | pc kNN distance | Sensing noise control | same | outliers.png + .json |
| Q4 | Intensity distribution | xyzr[:,3] | Reflectivity audit | same | intensity_hist.png |
| Q5 | Radial coverage on inner wall | binned theta×s | Coverage gaps | `pointcloud/validate_pointcloud_coverage.py` | coverage_heatmap.png |
| Q6 | Axial density vs arc length | binned s | Scan-line artefacts | same | density_vs_s.png |
| Q7 | Point-to-surface error to inner wall | pc → mesh kNN | Geometry agreement | `pointcloud/validate_pointcloud_surface_error.py` | surface_error_hist.png |
| Q8 | Point-to-centerline distribution | pc → centerline | Radial agreement | same | radial_distance_hist.png |
| Q9 | Per-point validity heatmap (combined) | error + density + outlier | Reviewer-grade view | `pointcloud/visualize_pointwise_validity.py` | pc_validity_3d.png |
| Q10 | 2-D projection scatter (XY/XZ/YZ) | pc | Cross-axis sanity | same | pc_projections.png |
| Q11 | Local roughness (std of normal residual) | pc kNN PCA | Sensor noise model | `pointcloud/validate_pointcloud_quality.py` | roughness_hist.png |

## 9. Occupancy

| # | Feature | Source | Why it matters | Script | Outputs |
|---|---------|--------|----------------|--------|---------|
| O1 | Voxelised wall occupancy (mesh) | inner wall verts | Reference occupancy | `occupancy/validate_occupancy_consistency.py` | mesh_voxel_occ.png |
| O2 | Voxelised PC occupancy | pc | Sensor occupancy | same | pc_voxel_occ.png |
| O3 | IoU (mesh ∩ pc) / union | both | Agreement metric | same | iou.json |
| O4 | False-occupied / false-free per voxel | both | Where mismatch lives | same | mismatch_slices.png |
| O5 | Free-space continuity (connected components) | mesh occupancy | Stranded voids | same | connectivity.json |

## 10. Traversability

| # | Feature | Source | Why it matters | Script | Outputs |
|---|---------|--------|----------------|--------|---------|
| T1 | Floor planarity per slice | floor mesh verts | Wheeled / tracked agent | `traversability/validate_traversability.py` | floor_planarity.png |
| T2 | Floor Z roughness | floor verts | Path smoothness | same | floor_roughness.png |
| T3 | Rail gauge consistency | rail L vs R foot positions | Track sanity | same | gauge_profile.png |
| T4 | Sleeper spacing distribution | sleeper positions | Construction realism | same | spacing_hist.png |
| T5 | Minimum traversable corridor | floor + inner wall | Where robot will fail | same | corridor_pass.png |
| T6 | Turn-radius feasibility | curvature κ(s) | Wheeled agents only | same | turn_feasibility.png |
| T7 | Slope feasibility | dz/ds | Grade limits | same | slope_feasibility.png |

## 11. XML scene

| # | Feature | Source | Why it matters | Script | Outputs |
|---|---------|--------|----------------|--------|---------|
| S1 | Geom / site counts vs expected | tunnel.xml | Build sanity | `xml_scene/validate_xml_scene.py` | counts.json |
| S2 | Sleeper count vs centerline length | XML + centerline | Sleeper density realism | same | sleeper_density.json |
| S3 | Fastener-per-sleeper invariant | XML | 8 fasteners per sleeper | same | fastener_ratio.json |
| S4 | Rail count vs sleeper count | XML | 1 rail seg per sleeper | same | rail_ratio.json |
| S5 | LED site spacing distribution | XML | Lighting realism | same | led_spacing.png |
| S6 | Material / mesh asset references resolve | XML | No missing assets | same | asset_refs.json |
| S7 | Site / geom name uniqueness | XML | Schema sanity | same | name_uniqueness.json |
| S8 | MuJoCo XML loads & compiles | XML | The big one | same | compile.log |

## 12. Textures & reference data

| # | Feature | Source | Why it matters | Script | Outputs |
|---|---------|--------|----------------|--------|---------|
| TX1 | Wall texture dimensions / format | wall_texture.png | Sampling sanity | `textures/validate_textures.py` | texture_stats.json |
| TX2 | Wall texture luminance distribution | wall_texture.png | Lighting realism | same | wall_luminance_hist.png |
| TX3 | Floor reflectivity stats | floor_reflectivity.png | Reflectance realism | same | floor_reflectance_hist.png |
| TX4 | Cross-section reference radius mean | cross_section_profile.npz | Compare to mesh radius | same | xs_ref_radius.png |
| TX5 | Reference radius gap distribution | npz radius vs theta | Detect sampling holes | same | xs_ref_gap.json |
| TX6 | Metadata bag self-consistency | metadata.json | Reported dims agree | same | metadata_consistency.json |

## 13. Coordinate frame

| # | Feature | Source | Why it matters | Script | Outputs |
|---|---------|--------|----------------|--------|---------|
| F1 | XML `statistic/center` matches mesh centroid | XML + meshes | Camera framing | `xml_scene/validate_xml_scene.py` | frame_check.json |
| F2 | XML `statistic/extent` matches mesh extent | XML + meshes | Camera framing | same | frame_check.json |
| F3 | Tunnel-start site at centerline[0] | XML + CSV | Frame consistency | same | frame_check.json |
| F4 | Axis marker geoms at start | XML | Orientation reference | same | axis_marker.json |

## Summary

Every numbered feature above is implemented in at least one script and emits at
least one quantitative metric and (where geometrically meaningful) one
figure / heatmap / overlay. See `validation_plan.md` for the experimental design
and `experiment_matrix.md` for the row-level feature → script → output mapping.
