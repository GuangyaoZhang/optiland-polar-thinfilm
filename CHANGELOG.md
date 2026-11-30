# Changelog

All notable changes to `optiland-polar-thinfilm` will be documented in this file.

## [0.2.0] - 2026-11-30

### Added
- `polar_thinfilm.sensitivity`: Per-layer TMM autograd Jacobian sensitivity breakdown (`compute_layer_sensitivities` reporting `dR/dd_k`, `dD/dd_k`, `d(delta)/dd_k`, and RSS variance shares) and optical-monitoring quarter-wave optical thickness (QWOT) recipe exporter (`export_coating_recipe_markdown`).
- `experiments/run_polar_thinfilm_study.py`: CLI flags (`--config`, `--output-dir`, `--seed`, `--skip-plots`) for flexible experiment reproduction.
- `tests/test_sensitivity.py`: Exact central finite-difference verification of per-layer TMM sensitivities and QWOT recipe calculations.
- `.github/workflows/ci.yml`: Automated GitHub Actions CI running all 8 unit tests on Python 3.12.

## [0.1.0] - 2026-11-28

### Added
- Initial release coupling Optiland's differentiable Abelès TMM (`_tmm_coh`), Chipman parallel-transported exit-pupil Jones analysis, 3D `VectorialFFTPSF` (X-linear and RCP vortex depolarization), and Monte Carlo coating thickness tolerancing on a diffraction-limited NA = 0.75 N-LASF44 objective.
