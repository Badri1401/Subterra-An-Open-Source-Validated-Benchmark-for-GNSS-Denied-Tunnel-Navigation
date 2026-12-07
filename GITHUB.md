# Making This Repository GitHub-Ready

This document records everything that was done to turn the original working
folder into a clean, public, open-source-ready repository. It is a changelog of
*process* (the cleanup and conventions), complementary to [`CHANGELOG.md`](CHANGELOG.md)
which tracks releases.

---

## 1. Starting point

The original folder was a 91 MB research working directory with:

- a nested `Mining Env/` package plus a duplicate top-level layer (two READMEs,
  duplicate scripts, a stub `rl_training.py` and launcher stubs),
- multiple training runs (`rllib_runs_long/`, several `outputs/` runs),
- drafts and PDFs (`Draft/`, paper drafts, PyBullet design docs),
- temporary and machine-generated files (`_tmp_env_*.xml`, `MJMODEL.TXT`,
  `MJDATA.TXT`, logs),
- ~10 AI-generated "status" markdown/txt files,
- a coverage-reporting mechanism that displayed inflated numbers, and
- no license, no packaging, no tests, no CI, and it was not a git repository.

---

## 2. Cleanup and restructure

**Removed**
- All training runs **except** the published 5-seed run.
- `Draft/`, paper-draft PDFs, and outdated PyBullet design docs.
- MuJoCo debug dumps (`MJMODEL.TXT`, `MJDATA.TXT`), `_tmp_env_*.xml` scene files,
  logs, WhatsApp images, and `.odt` notes.
- ~10 redundant "status" docs and the duplicate top-level READMEs.
- The unused standalone `rl_training.py` and the two launcher stubs.
- 1,186 **duplicate** rock meshes under `runtime_scene/` (verified identical by
  checksum) — the viewer scene was repointed at the canonical `assets/meshes/`.

**Restructured (flattened to a single clean package)**
- Promoted `Mining Env/` contents to the repository root: one `mining_env/`
  package, one `scripts/`, one `docs/`.
- Renamed the asset folder `mining information xml/` → `assets/` (no spaces) and
  updated every path reference accordingly.
- Renamed `mining_env_validation/` → `validation/`.
- Moved the kept run to `results/ppo_5seeds/`.

Result: tracked files dropped from ~2,500 to ~1,300; tracked content is ~34 MB.

---

## 3. Honest results reporting

The kept run had been trained with a coverage **normalization** that divided raw
coverage by 0.5 and capped at 1.0 — so ~48–52% real tunnel coverage was displayed
as "90–100%".

- Removed the inflation from the training code (`_normalize_coverage()` and the
  `--effective-map-fraction` flag). **Coverage is now reported as the raw fraction
  of the tunnel grid explored.**
- Documented both definitions transparently in [`docs/results.md`](docs/results.md)
  and the README: raw headline (mean ≈ 48%, best ≈ 52%) with the normalized figure
  kept only as a clearly-defined, side-by-side metric.

---

## 4. Documentation

- A professional [`README.md`](README.md) with badges, table of contents,
  Mermaid **system-architecture** and **pipeline** diagrams, an environment
  spec table (grounded in `config.py`), results, and contributor sections.
- [`docs/architecture.md`](docs/architecture.md) — layered architecture, step/
  control-flow, observation breakdown, and pipeline flowcharts.
- [`docs/results.md`](docs/results.md) — full per-seed results, raw vs. normalized.
- Refreshed [`CLAUDE.md`](CLAUDE.md) and [`validation/README.md`](validation/README.md)
  for the new layout; added [`results/README.md`](results/README.md).
- Kept the original design spec (`docs/rl_exploration.md`) and development plan.

---

## 5. Licensing and attribution

- Added the [MIT `LICENSE`](LICENSE).
- Added [`NOTICE.md`](NOTICE.md) attributing the source mine map (Leung et al.,
  2017) and the third-party software stack, and flagging that the dataset's
  redistribution rights must be verified before publishing.

---

## 6. Packaging and reproducibility

- [`pyproject.toml`](pyproject.toml) — installable package (`pip install -e ".[dev]"`),
  replacing `sys.path` hacks; includes ruff and pytest configuration.
- [`requirements.txt`](requirements.txt) — pinned core dependencies.
- Made `mining_env` importable without the heavy deps (PEP 562 lazy `__getattr__`),
  so config/tests work in a minimal environment.

---

## 7. Quality automation

- Formatted the entire codebase with **ruff** and fixed all lint findings.
- Fixed a real bug surfaced by linting (missing `import tempfile`) and removed
  dead variables.
- Added tests:
  - [`tests/test_config.py`](tests/test_config.py) — config invariants (no heavy deps).
  - [`tests/test_env_smoke.py`](tests/test_env_smoke.py) — dependency-guarded
    reset/step smoke test asserting the 223-D observation and 2-D action spaces.
- Added **GitHub Actions CI** ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)):
  ruff lint + format check and pytest on every push/PR.
- Added [`.pre-commit-config.yaml`](.pre-commit-config.yaml), [`.editorconfig`](.editorconfig),
  and [`.gitattributes`](.gitattributes) (binary handling + Git LFS guidance).

---

## 8. Community health files

- [`CONTRIBUTING.md`](CONTRIBUTING.md)
- [`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md) (Contributor Covenant 2.1)
- [`SECURITY.md`](SECURITY.md)
- [`CITATION.cff`](CITATION.cff)
- [`CHANGELOG.md`](CHANGELOG.md) (Keep a Changelog + SemVer)
- `.github/` issue templates (bug, feature), issue `config.yml`, and PR template.

---

## 9. Pre-publish safety

- Scrubbed leaked local absolute paths (`/mnt/storage/...`) from the committed run
  snapshots and made the Ray temp-dir selection portable.
- Confirmed `.vscode/` caches, `outputs/`, `__pycache__/`, and local Claude
  settings are git-ignored and never tracked.
- Renamed the default branch `master` → `main`.

---

## 10. Git history

- Initialized the repository and created clean commits:
  1. Prepare repository for public release (cleanup + restructure + honest results).
  2. Harden repository for open-source release (governance, packaging, tests, CI, safety).
  3. Add maintainer contact information.
- Tagged **`v0.1.0`**.

---

## 11. Remaining steps for the maintainer

These require decisions or credentials outside the repository:

1. **Verify data redistribution rights** for `research/mine_map.png` (Leung et al.,
   2017) before pushing public — see [`NOTICE.md`](NOTICE.md).
2. **Decide on the ~15 MB of `.pkl` checkpoints** — keep committed, or move to a
   GitHub Release / Git LFS (migration commands are in [`.gitattributes`](.gitattributes)).
3. **Run the environment end-to-end** once after `pip install -e .` to confirm the
   simulation runs (it could not be executed in the preparation environment).
4. **Publish:**
   ```bash
   git remote add origin https://github.com/<you>/mine-exploration-env.git
   git push -u origin main --tags
   ```
   Then cut the `v0.1.0` Release, enable branch protection on `main`, and add repo
   topics/description.
