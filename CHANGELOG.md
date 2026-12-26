# Changelog

## 0.2.0 candidate

- Added an optional PyTorch API for calibrated batches, replaceable plane-sweep components, and native MVSNet and CasMVSNet training.
- Added seeded experiments, YAML inheritance, checkpoint recovery with input identity checks, prediction export, colored PLY fusion and paired evaluation.
- Added strict CasMVSNet author-weight compatibility, a pinned MVSFormer++ inference adapter and independent DTU laser diagnostics.
- Kept the v0.1 CPU scene format and command entry points. DTU point scoring also runs with the base CPU dependencies.

See the [release notes and upgrade guide](docs/RELEASE_CANDIDATE_V02.md) for installation, support levels and known limitations.

## 0.1.0

- Initial paper index, replaceable CPU pipeline, calibrated synthetic scene and paired coverage diagnostics.
