#!/usr/bin/env python3
"""
_robust_common.py  —  shared machinery for the Phase-4 robustness analyses.

Both robustness studies (threshold sensitivity and RNG-seed stability) work by
re-running the REAL validation `main()` of each experiment under a controlled
perturbation, and reading back the metrics the experiment itself computes.

To do that without (a) mutating the shared config on disk, (b) overwriting any
canonical result/figure, or (c) re-implementing the per-experiment scoring, we
monkey-patch a few seams of the utils layer *before* importing each experiment
module by file path:

  * utils.io_loaders.load_config  -> returns a cfg passed through a mutator
                                     (perturbs thresholds, or changes rng_seed)
  * utils.io_loaders.dump_json    -> captured in memory, never written
  * utils.io_loaders.dump_csv/npz -> no-ops
  * utils.synthetic_lidar.generate_synthetic_cloud -> regenerated from the
                                     (possibly seed-changed) cfg, memoised per
                                     seed, and NEVER written to the on-disk cache
  * utils.plotting.save_fig / matplotlib savefig -> no-ops

Each experiment writes its metrics via `dump_json(metrics_dict, path)`; the
flat metrics dict carries `feature_group`, the raw metric keys, a
`"<group>.score_pct"` key, a `"<group>.status"` key, and `pass.*` booleans.
We capture that dict and parse it generically.
"""

import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
VROOT = os.path.dirname(HERE)
sys.path.insert(0, VROOT)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import utils.io_loaders as IO
import utils.plotting as PLOT
import utils.synthetic_lidar as SL

# ---- the 18 experiments: (group, script_rel, json_rel) --------------------
EXPERIMENTS = [
    ("global_geometry", "geometry/validate_global_geometry.py", "geometry/global_geometry.json"),
    ("cross_section", "geometry/validate_cross_sections.py", "geometry/cross_sections.json"),
    ("mesh_integrity", "geometry/validate_mesh_integrity.py", "geometry/mesh_integrity.json"),
    ("topology", "topology/validate_topology.py", "topology/topology.json"),
    ("projections", "2d_validation/validate_projections.py", "2d_validation/projections.json"),
    (
        "xyz_structure",
        "3d_validation/validate_xyz_structure.py",
        "3d_validation/xyz_structure.json",
    ),
    (
        "track_furniture",
        "collision/validate_collision_clearance.py",
        "collision/collision_clearance.json",
    ),
    (
        "traversability",
        "traversability/validate_traversability.py",
        "traversability/traversability.json",
    ),
    ("visibility", "visibility/validate_visibility.py", "visibility/visibility.json"),
    ("pointcloud_quality", "pointcloud/validate_pointcloud_quality.py", "pointcloud/quality.json"),
    (
        "pointcloud_coverage",
        "pointcloud/validate_pointcloud_coverage.py",
        "pointcloud/coverage.json",
    ),
    (
        "pointcloud_surface_error",
        "pointcloud/validate_pointcloud_surface_error.py",
        "pointcloud/surface_error.json",
    ),
    (
        "pointwise_validity",
        "pointcloud/visualize_pointwise_validity.py",
        "pointcloud/pointwise_validity.json",
    ),
    (
        "pointcloud_regional",
        "pointcloud/validate_pointcloud_regional.py",
        "pointcloud/regional.json",
    ),
    (
        "registration_quality",
        "pointcloud/validate_registration_quality.py",
        "pointcloud/registration_quality.json",
    ),
    ("occupancy", "occupancy/validate_occupancy_consistency.py", "occupancy/occupancy.json"),
    ("xml_scene", "xml_scene/validate_xml_scene.py", "xml_scene/xml_scene.json"),
    ("textures", "textures/validate_textures.py", "textures/textures.json"),
]

# Experiments whose result depends on an RNG seed (Monte-Carlo surface
# sampling, synthetic LiDAR casting, local-roughness subsample, ICP/registration
# jitter).  The rest are deterministic given the assets, so they are
# seed-invariant by construction and excluded from the seed-stability panel.
STOCHASTIC_GROUPS = {
    "projections",
    "xyz_structure",
    "pointcloud_quality",
    "pointcloud_coverage",
    "pointcloud_surface_error",
    "pointwise_validity",
    "pointcloud_regional",
    "registration_quality",
    "occupancy",
}

# Threshold classification (config/validation_config.json::thresholds).
#  upper-bound  : metric must be <= threshold  (tighten => decrease)
#  lower-bound  : metric must be >= threshold  (tighten => increase)
UPPER_BOUND_THRESHOLDS = {
    "centerline_smoothness_max_curvature_1pm",
    "centerline_consecutive_jump_max_m",
    "width_consistency_cv_max",
    "height_consistency_cv_max",
    "cross_section_radius_residual_max_m",
    "wall_thickness_tolerance_m",
    "rail_gauge_tolerance_m",
    "sleeper_spacing_cv_max",
    "pointcloud_surface_error_pass_m",
    "pointcloud_density_uniformity_cv_max",
    "manifold_self_intersection_max_pct",
}
LOWER_BOUND_THRESHOLDS = {
    "circularity_pass_pct",
    "min_traversable_width_m",
    "min_traversable_height_m",
    "occupancy_iou_pass",
    "visibility_pass_pct",
}


# --------------------------------------------------------------------------
# patch state
# --------------------------------------------------------------------------
_CUR_MUTATOR = [None]  # callable(cfg)->cfg, applied to every load_config()
_CAPTURE = {}  # basename(path) -> last metrics dict
_CLOUD_MEMO = {}  # rng_seed -> synthetic cloud dict

_orig_load_config = IO.load_config
_orig_dump_json = IO.dump_json
_orig_dump_csv = IO.dump_csv
_orig_dump_npz = IO.dump_npz
_orig_gsc = SL.generate_synthetic_cloud
_orig_save_fig = getattr(PLOT, "save_fig", None)
_orig_savefig = plt.savefig


def _patched_load_config(*a, **k):
    cfg = _orig_load_config(*a, **k)
    mut = _CUR_MUTATOR[0]
    return mut(cfg) if mut is not None else cfg


def _patched_dump_json(obj, path):
    try:
        if isinstance(obj, dict):
            _CAPTURE[os.path.basename(str(path))] = obj
    except Exception:
        pass
    # never write


def _noop(*a, **k):
    return None


def _noop_savefig(fig=None, *a, **k):
    # swallow the save, but CLOSE the figure so 100+ in-process runs don't leak
    try:
        if fig is not None:
            plt.close(fig)
    except Exception:
        pass
    return None


def _patched_gsc(cfg=None, cache=True, recompute=False):
    c = cfg if cfg is not None else _orig_load_config()
    seed = int(c.get("rng_seed", 0))
    if seed not in _CLOUD_MEMO:
        # regenerate with the (possibly mutated) seed; never touch on-disk cache
        _CLOUD_MEMO[seed] = _orig_gsc(c, cache=False, recompute=True)
    return _CLOUD_MEMO[seed]


def install_patches():
    IO.load_config = _patched_load_config
    IO.dump_json = _patched_dump_json
    IO.dump_csv = _noop
    IO.dump_npz = _noop
    SL.generate_synthetic_cloud = _patched_gsc
    if _orig_save_fig is not None:
        PLOT.save_fig = _noop_savefig
    plt.savefig = _noop


def restore_patches():
    IO.load_config = _orig_load_config
    IO.dump_json = _orig_dump_json
    IO.dump_csv = _orig_dump_csv
    IO.dump_npz = _orig_dump_npz
    SL.generate_synthetic_cloud = _orig_gsc
    if _orig_save_fig is not None:
        PLOT.save_fig = _orig_save_fig
    plt.savefig = _orig_savefig


def clear_cloud_memo():
    _CLOUD_MEMO.clear()


def run_experiment(script_rel, json_rel, mutator):
    """Run one experiment's main() under `mutator`; return its captured metrics
    dict (the flat dict it passed to dump_json). Returns None on failure."""
    _CUR_MUTATOR[0] = mutator
    key = os.path.basename(json_rel)
    _CAPTURE.pop(key, None)
    path = os.path.join(VROOT, script_rel)
    name = "_robust_" + os.path.splitext(os.path.basename(script_rel))[0] + "_" + str(len(_CAPTURE))
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    import warnings

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            spec.loader.exec_module(mod)
            if hasattr(mod, "main"):
                try:
                    mod.main()
                except SystemExit:
                    pass
    except Exception as e:
        print(f"    [ERR] {script_rel}: {type(e).__name__}: {e}")
        return None
    finally:
        _CUR_MUTATOR[0] = None
        try:
            plt.close("all")  # release any figures the script left open
        except Exception:
            pass
    return _CAPTURE.get(key)


# --------------------------------------------------------------------------
# generic parsers for the flat metrics schema
# --------------------------------------------------------------------------
def extract_score(d):
    if not isinstance(d, dict):
        return None
    for k, v in d.items():
        if k.endswith("score_pct") and isinstance(v, (int, float)) and not isinstance(v, bool):
            return float(v)
    for k, v in d.items():
        if k.endswith(".score") and isinstance(v, (int, float)) and not isinstance(v, bool):
            return float(v)
    return None


def extract_status(d):
    if not isinstance(d, dict):
        return None
    for k, v in d.items():
        if k.endswith(".status") and isinstance(v, str):
            return v
    for k, v in d.items():
        if k == "status" and isinstance(v, str):
            return v
    return None


def numeric_metrics(d):
    """Return {key: float} for scalar numeric metrics, excluding the
    score/booleans/pass-flags (which are tracked separately)."""
    out = {}
    if not isinstance(d, dict):
        return out
    for k, v in d.items():
        if isinstance(v, bool):
            continue
        if k.endswith("score_pct"):
            continue
        if isinstance(v, (int, float)):
            out[k] = float(v)
    return out


def pass_flags(d):
    """Return {check_name: bool} from the `pass.*` keys."""
    out = {}
    if not isinstance(d, dict):
        return out
    for k, v in d.items():
        if k.startswith("pass.") and isinstance(v, bool):
            out[k] = bool(v)
    return out


def make_threshold_mutator(p):
    """p>0 == stricter: upper bounds *= (1-p), lower bounds *= (1+p)."""

    def mut(cfg):
        th = cfg.get("thresholds", {})
        for k in list(th.keys()):
            if k in UPPER_BOUND_THRESHOLDS:
                th[k] = th[k] * (1.0 - p)
            elif k in LOWER_BOUND_THRESHOLDS:
                th[k] = th[k] * (1.0 + p)
        return cfg

    return mut


def make_seed_mutator(seed):
    def mut(cfg):
        cfg["rng_seed"] = int(seed)
        return cfg

    return mut
