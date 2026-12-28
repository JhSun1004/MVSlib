# v0.3 and v0.4 candidate review

The released baseline is v0.2.0. Build review wheels from the draft heads and identify results by commit and artifact digest. The candidate package versions continue to use development metadata pending a release decision.

| Review | Dependencies | Review scope |
|---|---|---|
| PR #3 | Stable main and merged PRs #1, #2 and #4 | Original and native model adapters, strict author checkpoint restoration, separate author/common DTU TRAIN evaluation, scoped attention loading |
| PR #5 | Stable main | Native per-stride candidate overrides and paired depth/confidence diagnostics |
| PR #6 | PR #3 as GitHub base; incorporates the PR #5 changes with the existing conflict resolutions | Native modular composition, manifest benchmark, fixed-weight ablation, plugin locking and broader TRAIN arithmetic controls |

A dry merge of #3 with #5 conflicts in `docs/COMPONENT_TUTORIAL.md` and `tests/test_neural.py`; the actual v0.4 ancestry retains both sides. For a separately scoped v0.3 approval, review #3 against main first. After maintainer approval and integration of #3, retarget #6 to the resulting main, since #6 already carries the resolved #5 changes. If maintainers choose to land #5 independently, resolve and test those changes explicitly before retargeting. Preserve ancestry or verify equivalence after rewriting history.

## Review gates

- Compare changed and generated files against the exact base revisions. Verify the independent methods/weight links, project license scope, private path audit and excluded binary assets.
- Run the CPU-only and optional PyTorch paths from outside the development checkout, including the wheel-installed entry points, all available unit tests, and reproducible catalog generation.
- Keep the released v0.2 reference pipeline and checkpoint schemas usable. An opt-in plugin lock introduces a stronger recorded identity. A resume or inference run must reproduce whichever identity the checkpoint enrolled.
- Reproduce actual operator settings and flag non-equivalence. Site-specific reproducibility settings, pre-trained weights, and hidden partitions retain their own approval and evaluation roles.
- Treat the synthetic fixtures and controlled DTU TRAIN diagnostics as engineering evidence. Author-default reconstruction, complete original training schedules and official split parity retain the remaining gates documented in [the verification scope](V04_VERIFICATION.md).

## Arithmetic controls

Use explicit `--attention-backend` with MVSFormer++ and choose `--sdpa-kernel auto|flash|math` only for the substituted attention calls. Other uses of PyTorch attention inside the author graph retain their dispatch settings. Each loaded graph applies and restores its own author-global bindings during forward. The loaders reject accidentally cached modules from a different author checkout.

GeoMVSNet author prediction accepts `--cudnn-tf32 off|on|runtime-default` independently of `--deterministic`. The result records the actual cuDNN and CUDA matmul flags. A deterministic local repeat and cross-backend parity are separate checks.

## TRAIN arithmetic impact

DTU TRAIN scan2 engineering diagnostics use the same calibrated 49 references
and a common geometric fusion and seeded laser evaluation. FlashAttention and
forced math SDPA in MVSFormer++ have a maximum paired depth difference of
109.993 mm, with P95/P99/P99.9 of 1.287/4.227/12.983 mm. The paired fused
Overall is 0.310198 and 0.310324 mm, respectively. At 0.5 mm there are 8,567
newly covered and 8,561 lost fixed laser queries.

With GeoMVSNet, cuDNN TF32 on and off have a maximum paired depth difference
of 484.807 mm, with P95/P99/P99.9 of 1.255/9.939/55.837 mm. The paired fused
Overall is 0.712492 and 0.711535 mm, respectively. At 0.5 mm there are 13,587
newly covered and 13,121 lost fixed laser queries. The extreme GeoMVSNet
pixel switches between distant, nearly tied first-stage posterior modes.

Backend identity is part of experiment provenance. These pairs establish
small aggregate metric changes on this scene alongside changes in local
geometry. Statistical and downstream task equivalence require declared
tolerances and multiple independent scenes.
