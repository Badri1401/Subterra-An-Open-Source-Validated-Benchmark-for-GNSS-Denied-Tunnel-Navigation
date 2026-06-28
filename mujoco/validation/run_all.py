#!/usr/bin/env python3
"""Run the complete tunnel validation suite end-to-end.

Executes every validation script in dependency order (point-cloud scripts share
the cached synthetic registration produced by the first of them), then the
Phase-4 robustness analyses, then compiles the reviewer-facing summary.
Prints a per-experiment PASS/WARN/FAIL roll-up.

Usage:
    python3 run_all.py            # run everything
    python3 run_all.py --fast     # skip the slow trimesh-slicing scripts
    python3 run_all.py --no-robust  # skip the Phase-4 robustness analyses
"""

import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent

# (relative path, is_slow)
SCRIPTS = [
    ("geometry/validate_global_geometry.py", False),
    ("geometry/validate_cross_sections.py", True),
    ("geometry/validate_mesh_integrity.py", False),
    ("topology/validate_topology.py", False),
    ("2d_validation/validate_projections.py", False),
    ("3d_validation/validate_xyz_structure.py", True),
    ("collision/validate_collision_clearance.py", False),
    ("traversability/validate_traversability.py", True),
    ("visibility/validate_visibility.py", False),
    ("pointcloud/validate_pointcloud_quality.py", False),
    ("pointcloud/validate_pointcloud_coverage.py", False),
    ("pointcloud/validate_pointcloud_surface_error.py", False),
    ("pointcloud/visualize_pointwise_validity.py", False),
    ("pointcloud/validate_pointcloud_regional.py", True),
    ("pointcloud/validate_registration_quality.py", True),
    ("occupancy/validate_occupancy_consistency.py", False),
    ("xml_scene/validate_xml_scene.py", False),
    ("textures/validate_textures.py", False),
]

# Phase-4 robustness analyses (run after the 18 core experiments exist).
ROBUSTNESS = [
    ("robustness/threshold_sensitivity.py", False),
    ("robustness/seed_stability.py", True),
]


def run_one(rel):
    t0 = time.time()
    print(f"\n>>> running {rel}")
    r = subprocess.run([sys.executable, str(HERE / rel)], capture_output=True, text=True)
    dt = time.time() - t0
    tail = "\n".join(r.stdout.strip().splitlines()[-3:])
    if r.returncode != 0:
        print(f"  !! returncode={r.returncode}\n{r.stderr.strip()[-1500:]}")
    print(f"  {tail}\n  [{dt:.1f}s]")
    return (rel, r.returncode, dt)


def main():
    fast = "--fast" in sys.argv
    do_robust = "--no-robust" not in sys.argv
    results = []

    for rel, slow in SCRIPTS:
        if fast and slow:
            print(f"  SKIP (fast)  {rel}")
            continue
        results.append(run_one(rel))

    if do_robust:
        for rel, slow in ROBUSTNESS:
            if fast and slow:
                print(f"  SKIP (fast)  {rel}")
                continue
            results.append(run_one(rel))

    print("\n>>> compiling summary")
    subprocess.run([sys.executable, str(HERE / "reports/compile_validation_summary.py")])

    print("\n" + "=" * 72)
    print("RUN-ALL ROLL-UP")
    print("=" * 72)
    for rel, rc, dt in results:
        print(f"  rc={rc}  {dt:6.1f}s  {rel}")
    n_fail = sum(1 for _, rc, _ in results if rc != 0)
    print(f"\n{len(results)} scripts, {n_fail} non-zero exit(s).")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
