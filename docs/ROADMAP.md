# Development roadmap

## v0.2 acceptance

- Ship the optional PyTorch packages, baseline configs and stable legacy CLI.
- Verify native MVSNet and Cascade forward, backward, optimizer updates, resume, depth export and common fusion on bounded calibrated inputs.
- Verify strict CasMVSNet author weight import and compare stage logits, depth and confidence against the pinned source. Keep the original TensorFlow MVSNet in its separate author runtime.
- Publish only permitted source, configuration, synthetic demonstration assets and independently shareable evidence.

## v0.3 integration

- Add uncertainty-aware models, complete checkpoint runners and tests for real camera metadata, calibration and staged predictions.
- Preserve the exact model graph and pre/post-processing for externally maintained models. Move components into the common registry after semantics and reproducibility checks.
- Complete the original TensorFlow MVSNet runtime and checkpoint test. Pin MVSFormer++ dependencies and checkpoint provenance before increasing its support level.
- Add larger data-loader and distributed tests with separately approved budgets. Schedule official benchmark comparisons only after dataset roles, inputs and native/common evaluator settings are frozen.

## Reading sequence

| Period | Key change | Starting points |
|---|---|---|
| 2018–2019 | Learned variance volume and recurrent depth scans | MVSNet, R-MVSNet |
| 2020 | Multiresolution plane sweeps and posterior uncertainty | CasMVSNet, UCS-Net, CVP-MVSNet |
| 2021–2022 | Learned candidate propagation and transformer feature context | PatchmatchNet, TransMVSNet, RobustMVD |
| 2023–2024 | Prior geometry and pretrained transformers | GeoMVSNet, MVSFormer, MVSFormer++, GoMVS |
| 2025–2026 | Zero-shot multi-domain depth, mono/multiview fusion and all-view prediction | MVSAnywhere, MonoMVSNet, MVSMamba, BridgeMVS, S2S-MVS |

See [method decomposition and upstream pins](METHOD_MATRIX.md) and the [research question index](PAPERS.md).
