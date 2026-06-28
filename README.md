# Subterra

**A LiDAR-validated benchmark for GNSS-denied tunnel navigation in MuJoCo.**

[![CI](https://github.com/Badri1401/Tunnel_RSS/actions/workflows/ci.yml/badge.svg)](https://github.com/Badri1401/Tunnel_RSS/actions/workflows/ci.yml)
[![License: CC BY 4.0](https://img.shields.io/badge/License-CC%20BY%204.0-lightgrey.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![Code style: Ruff](https://img.shields.io/badge/code%20style-ruff-261230.svg)](https://github.com/astral-sh/ruff)

Subterra reconstructs a real ~351 m shield-tunnel as a physically faithful
MuJoCo environment **directly from LiDAR + odometry pose logs**, validates it
against the source point cloud, and ships a GNSS-denied navigation task you can
train and evaluate on. The goal: a reproducible, honestly-measured sandbox for
underground robot navigation research.

> **Reconstruction fidelity:** the synthetic tunnel matches the real LiDAR
> capture to a **2.46 cm** mean surface error and **0.72** occupancy IoU, across
> 199 metrics in 18 validation categories.

---

## Table of contents

- [Why Subterra](#why-subterra)
- [Architecture](#architecture)
- [Pipeline](#pipeline)
- [Installation](#installation)
- [Quickstart](#quickstart)
- [Validation results](#validation-results)
- [GNSS-denied RL benchmark](#gnss-denied-rl-benchmark)
- [Repository layout](#repository-layout)
- [Dataset](#dataset)
- [Citing](#citing)
- [License](#license)
- [Contributing](#contributing)

---

## Why Subterra

GNSS does not work underground. Robots in tunnels and mines must navigate from
**noisy, relative** observations — LiDAR and drifting odometry — with no absolute
position fix. Most simulation environments for this are either hand-built (so
their geometry is arbitrary) or unvalidated against reality (so results don't
transfer). Subterra is:

- **Data-grounded** — the tunnel geometry is reconstructed from a real capture,
  not authored by hand.
- **Validated** — every geometric and sensing claim is backed by a number
  measured against the source point cloud (no normalized or cherry-picked
  metrics).
- **Reproducible** — installable package, pinned dependencies, CI, tests, and a
  one-command validation suite.

## Architecture

```mermaid
flowchart TB
    subgraph Data["Real capture"]
        A[Shield-tunnel LiDAR + odometry<br/>pose logs &middot; source rosbag]
    end
    subgraph Recon["Reconstruction"]
        B[Trajectory parse &amp; validate]
        C[Cluster &amp; join runs &rarr; centerline]
        D[Generate MuJoCo model<br/>walls &middot; floor &middot; rails &middot; sleepers]
    end
    subgraph Sim["Simulation"]
        E[MuJoCo tunnel scene]
        F[Unitree B2 quadruped traverse]
    end
    subgraph Eval["Evaluation"]
        G[Validation suite<br/>geometry &middot; sensing &middot; point cloud]
        H[GNSS-denied RL task<br/>oracle &middot; PPO]
    end
    A --> B --> C --> D --> E
    E --> F
    E --> G
    E --> H
```

## Pipeline

```mermaid
flowchart LR
    txt[".txt pose logs"] -->|trajectory_analysis.py| val["validated tracks + plots"]
    val -->|join_trajectories.py| cl["centerline CSV"]
    cl -->|generate_mujoco_tunnel.py| model["tunnel.xml + meshes"]
    model -->|build_b2_tunnel_scene.py| b2["tunnel_b2.xml"]
    model -->|run_all.py| report["validation report<br/>2.46 cm &middot; IoU 0.72"]
    model -->|train.py / evaluate.py| rl["PPO benchmark<br/>5 seeds &rarr; 90% coverage"]
```

## Installation

Requires Python 3.10+. Install the package with the extras you need:

```bash
git clone https://github.com/Badri1401/Tunnel_RSS.git
cd Tunnel_RSS
python -m venv .venv && source .venv/bin/activate

pip install -e ".[sim]"        # tunnel reconstruction + validation pipeline
pip install -e ".[rl]"         # RL benchmark (oracle + GNSS-denied PPO agents)
pip install -e ".[sim,rl,dev]" # everything, including ruff + pytest
```

For an exactly-pinned, known-good environment instead of the floating extras:

```bash
pip install -r requirements.txt
```

## Quickstart

```bash
# 1. Parse + validate the raw pose logs and render trajectory plots
python scripts/trajectory_analysis.py

# 2. Cluster the runs into physical tunnels and build a joinable centerline
python scripts/join_trajectories.py

# 3. Generate the MuJoCo tunnel model (walls, floor, rails, sleepers)
python mujoco/scripts/generate_mujoco_tunnel.py

# 4. Drop the Unitree B2 quadruped in and drive the full ~351 m traverse
python mujoco/run_b2_tunnel.py --gif mujoco/b2_tunnel.gif   # headless
python mujoco/run_b2_tunnel.py --viewer                     # interactive (needs a display)

# 5. Run the validation suite (compares the synthetic env to the real capture)
python mujoco/validation/run_all.py

# 6. Train / evaluate the GNSS-denied RL benchmark
python task/04_gnss_denied_rl/train.py
python task/04_gnss_denied_rl/evaluate.py
```

> The MuJoCo viewer needs OpenGL (`MUJOCO_GL=glfw` on a machine with a display);
> the GIF/headless paths render offscreen.

## Validation results

The reconstructed environment is measured against the source LiDAR point cloud
across **18 categories / 199 metrics** — geometry and mesh integrity, structure
and navigability, sensor faithfulness, point-cloud agreement, and robustness to
threshold and RNG-seed choices. Headline sim-vs-real agreement:

| Metric | Value |
|---|---|
| Mean surface error (synthetic vs. real) | **2.46 cm** |
| Occupancy IoU | **0.72** |
| Validation categories / metrics | 18 / 199 |

Every script emits flat-schema JSON plus re-plottable `.npz`/`.csv`, so any
number can be drilled into and reproduced. See
[`mujoco/validation/`](mujoco/validation/) for the full suite and reference.

## GNSS-denied RL benchmark

The benchmark is a shared 2-D tunnel POMDP: the true state is `(x, y, θ, s, d)`
but the agent observes only a noisy 16-beam (bearing-only) LiDAR and drifting
odometry — **no GNSS, no map, no absolute heading**. The action is the standard
high-level locomotion command `[v, ω]`, so a real Unitree stack is a drop-in at
a single integration point. **Success** = covering ≥ 90% of the tunnel (≥ 316 m
of 351 m) in one episode without hitting a wall.

| Agent | What it sees | Role | Result (5 seeds) |
|---|---|---|---|
| **Oracle** (`task/01_oracle/`) | true pose | upper bound | 100% success, ~90.1% coverage |
| **GNSS-denied PPO** (`task/04_gnss_denied_rl/`) | noisy LiDAR + odometry | learned policy | all 5 seeds reach the 90% goal (~90.0% rolling-100, ~1000 episodes) |

> **Scope note.** The RL agent is a **learnability / usability check** — evidence
> that standard algorithms (PPO) can learn in the released environment — **not** a
> contribution in itself. The oracle is the upper bound; the gap between it and a
> GNSS-denied policy is the price of not knowing where you are. All metrics are
> per-seed raw numbers logged to CSV (`evaluate.py`).

## Repository layout

```
.
├── scripts/                 # trajectory parsing, validation, run-joining
│   ├── trajectory_analysis.py
│   └── join_trajectories.py
├── mujoco/                  # MuJoCo tunnel model + scene tooling
│   ├── scripts/             #   generate_mujoco_tunnel.py, build_b2_tunnel_scene.py, ...
│   ├── run_b2_tunnel.py     #   drive the B2 quadruped through the tunnel
│   ├── tunnel*.xml          #   generated models (do not hand-edit)
│   └── validation/          #   18-category / 199-metric validation suite
├── task/                    # GNSS-denied RL benchmark
│   ├── tunnel_env.py        #   shared Gymnasium env (oracle + partial modes)
│   ├── 01_oracle/           #   oracle upper-bound agent
│   ├── 04_gnss_denied_rl/   #   PPO train.py / evaluate.py
│   └── b2_model/            #   Unitree B2 description (third-party; see NOTICE.md)
├── dataset/                 # pose logs (.txt); source rosbag is git-ignored
├── docs/                    # dataset notes and supporting docs
├── tests/                   # pytest suite
├── pyproject.toml           # installable package + ruff/pytest config
└── requirements.txt         # pinned, known-good environment
```

## Dataset

The tunnel is reconstructed from a real Shield-tunnel LiDAR + odometry capture.
The lightweight pose logs and derived artifacts (centerline, generated meshes)
are tracked; the **4.2 GB source rosbag and other large/regenerable artifacts
are git-ignored**. See [`docs/dataset.md`](docs/dataset.md) for the format and
how to obtain or regenerate them, and [`NOTICE.md`](NOTICE.md) for third-party
attribution and redistribution caveats.

## Citing

If you use Subterra, please cite it using the metadata in
[`CITATION.cff`](CITATION.cff) (GitHub renders a ready-to-copy citation in the
sidebar).

## License

[CC BY 4.0](LICENSE). Bundled third-party assets (e.g. the Unitree B2 model) and
the source dataset remain under their own terms — see [`NOTICE.md`](NOTICE.md).

## Contributing

Contributions are welcome — see [`CONTRIBUTING.md`](CONTRIBUTING.md) and the
[Code of Conduct](CODE_OF_CONDUCT.md). For vulnerabilities, see
[`SECURITY.md`](SECURITY.md).
