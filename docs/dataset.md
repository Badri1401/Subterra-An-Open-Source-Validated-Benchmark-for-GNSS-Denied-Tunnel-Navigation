# Dataset

Subterra's tunnel geometry and all validation targets are derived from a real
**Shield-tunnel LiDAR + odometry** capture of a ~351 m cut-and-cover rail tunnel.

## What ships in the repository

The lightweight, derived artifacts needed to **use** the environment are tracked:

- `dataset/Shield_tunnel*.txt` — pose logs (`timestamp x y z qx qy qz qw`, space
  separated, no header). Orientation quaternions are all-zero in this dataset
  (orientation was not recorded).
- `mujoco/tunnel_centerline.csv` — the reconstructed centerline.
- The generated MuJoCo model (`mujoco/tunnel*.xml`, wall/floor/sleeper OBJ meshes).

## What does **not** ship (and how to obtain it)

The following are git-ignored because they exceed GitHub's 100 MB per-file limit
and/or are regenerable:

| Artifact | Size | How to obtain / regenerate |
|---|---|---|
| `dataset/*.bag` (source rosbag) | ~4.2 GB | Obtain from the dataset author (contact the maintainer). Optionally version it via Git LFS — see `.gitattributes`. |
| `mujoco/b2_tunnel.gif` | ~89 MB | Regenerate: `python mujoco/run_b2_tunnel.py --gif mujoco/b2_tunnel.gif` |
| `mujoco/validation/pointcloud/*.npz` | ~60 MB | Regenerate: `python mujoco/validation/run_all.py` |

To extract ground-truth point clouds from the rosbag once you have it:

```bash
python mujoco/scripts/extract_bag_ground_truth.py
```

## Pose-log format

```
timestamp  x  y  z  qx  qy  qz  qw
```

- `timestamp` — Unix time in seconds (float64, strictly monotonically increasing)
- `x y z` — position in metres
- `qx qy qz qw` — quaternion (all zero in this dataset)

Two environments are present: a large **Shield** cluster (~10 runs, ~350 m) and
smaller **Conventional / drill-and-blast** runs.

## License and redistribution

The derived products in this repo are released under [CC BY 4.0](../LICENSE).
The **raw rosbag is third-party data** and is not redistributed here — see
[NOTICE.md](../NOTICE.md). Confirm your redistribution rights for any derived
data before publishing a fork.
