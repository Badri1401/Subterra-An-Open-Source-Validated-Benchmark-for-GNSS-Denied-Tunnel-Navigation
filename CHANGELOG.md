# Changelog

All notable changes to this project are documented here. The format is based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project
adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- Public open-source scaffolding: `README.md`, `LICENSE` (CC BY 4.0), `NOTICE.md`,
  `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, `SECURITY.md`, `CITATION.cff`,
  GitHub Actions CI, issue/PR templates, and pre-commit configuration.
- `docs/dataset.md` describing how to obtain the source rosbag.

## [0.1.0] - 2026-06-28

### Added
- **Tunnel reconstruction pipeline.** Parse and validate real Shield-tunnel
  LiDAR/odometry pose logs (`scripts/trajectory_analysis.py`), cluster and join
  runs into one physical tunnel (`scripts/join_trajectories.py`), and generate a
  ~351 m MuJoCo model — walls, clipped floor, rails, and sleepers
  (`mujoco/scripts/generate_mujoco_tunnel.py`).
- **Unitree B2 scene.** Drop the B2 quadruped into the tunnel and drive it the
  full traverse, headless GIF or interactive viewer (`mujoco/run_b2_tunnel.py`).
- **Validation suite.** 18 categories / 199 metrics comparing the synthetic
  environment to the source point cloud, headlined by a **2.46 cm** mean surface
  error and **0.72** occupancy IoU (`mujoco/validation/run_all.py`).
- **GNSS-denied RL benchmark.** A shared 2-D tunnel environment with an oracle
  upper-bound agent (`task/01_oracle/`) and a GNSS-denied PPO agent
  (`task/04_gnss_denied_rl/`). Across 5 seeds the PPO agent reaches the 90%
  coverage goal — a learnability check that standard algorithms can solve the
  released task.
- Packaging (`pyproject.toml`), pinned `requirements.txt`, and a `tests/` suite.

[Unreleased]: https://github.com/Badri1401/Tunnel_RSS/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/Badri1401/Tunnel_RSS/releases/tag/v0.1.0
