# Contributing to Subterra

Thanks for your interest in improving Subterra. This project is a research
benchmark, so contributions that improve **reproducibility, correctness, and
clarity** are especially welcome.

## Ways to contribute

- Report bugs or unexpected results (open an issue with the template).
- Improve documentation, the validation suite, or the RL baselines.
- Add support for additional robots, sensors, or tunnel geometries.
- Improve test coverage.

## Development setup

```bash
git clone https://github.com/Badri1401/Tunnel_RSS.git
cd Tunnel_RSS
python -m venv .venv && source .venv/bin/activate
pip install -e ".[sim,rl,dev]"      # everything; use a subset of extras if you prefer
pre-commit install                   # optional but recommended
```

The source rosbag is not shipped in the repo — see
[docs/dataset.md](docs/dataset.md) if you need to regenerate data products.

## Before you open a pull request

Run the same checks CI runs:

```bash
ruff format --check .
ruff check .
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest        # the system ROS 2 pytest plugin is broken
```

> **Note:** `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1` avoids a crash from a broken
> pytest plugin shipped by a system ROS 2 install. CI sets it automatically.

Guidelines:

- Keep changes focused; one logical change per PR.
- Match the style of the surrounding code (ruff enforces formatting and lint).
- Add or update tests for behavior changes.
- Update `CHANGELOG.md` under **Unreleased** and relevant docs.
- Do **not** commit large binaries (rosbags, GIFs, point-cloud `.npz`,
  third-party PDFs) — they are git-ignored for a reason. See `.gitattributes`
  for the Git LFS path if you genuinely need to version a large file.

## Reporting results honestly

This is a benchmark. Please report metrics as raw numbers with their definitions
and seeds, and avoid normalized or cherry-picked figures. The validation suite
and RL evaluation already emit per-seed CSVs — include them.

## Code of Conduct

By participating you agree to abide by our
[Code of Conduct](CODE_OF_CONDUCT.md).
