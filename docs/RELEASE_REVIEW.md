# v0.3 and v0.4 candidate review

The released baseline is v0.2.0. Build review wheels from the draft heads and identify results by commit and artifact digest. The candidate package versions continue to use development metadata pending a release decision.

| Review | Dependencies | Review scope |
|---|---|---|
| PR #3 | Stable main and merged PRs #1, #2 and #4 | Original and native model adapters, strict author checkpoint restoration, separate author/common DTU TRAIN evaluation, scoped attention loading |
| PR #5 | Stable main | Native per-stride candidate overrides and paired depth/confidence diagnostics |
| PR #6 | PR #3 as GitHub base; incorporates the PR #5 changes with the existing conflict resolutions | Native modular composition, manifest benchmark, fixed-weight ablation, plugin locking and broader TRAIN arithmetic controls |

## Maintainer release sequence

1. Review PR #3 against stable main `22e04d6` and approve its
   validated candidate `e369530` independently. Preserve ancestry when
   integrating it. Issue a v0.3 release only after separate approval and
   verification of the final tag and artifact identity.
2. Confirm `e369530` is an ancestor of the resulting main and retarget
   PR #6 to it. Review the resulting PR diff and CI. If PR #3 was
   squash-merged or rebased, compare its landed tree and rebase the
   reviewed v0.4 delta onto that result, then recheck the resulting tree.
3. Track PR #5 as superseded after confirming `a36cf9b` and its
   diagnostics and coverage tests are represented in #6. The integration
   merge is `de61dd4`. A direct #3/#5 merge conflicts in
   `docs/COMPONENT_TUTORIAL.md` and `tests/test_neural.py`. If #5 is
   approved separately, resolve both conflicts and reconcile the #6 diff
   with the landed result before updating its base.
4. Review the final v0.4 tree, approve its release separately, and
   fingerprint the artifacts for the approved release commit.

Current evidence and candidate revisions are in the
[reproducibility matrix](REPRODUCIBLE_CANDIDATES.md).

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

## Algorithm and benchmark stack

The review chain is **#3 → #6 → #7 → #8 → #9 → integration candidate**. PR #5's reviewed depth-axis and
prediction-diagnostics changes are already ancestors of #6 via
`de61dd4`. Track #5 as absorbed after confirming the committed coverage
tests and compatibility checks. Its direct merge into #3 conflicts in the
component tutorial and neural tests.

| Draft | Verified parent | Review boundary |
|---|---|---|
| #3 | stable main at v0.2.0 | Author adapters and numerical controls |
| #6 | #3 | Research hooks, resolved #5 changes and component validation |
| #7 | #6 | Unified algorithm CLI, catalog and reproducible benchmark entry |
| #8 | #7 | Primary paper ledger, DTU TRAIN replay and fixed-camera COLMAP preparation |
| #9 | #8 | Sealed multi-scene DTU cohort and diagnostics |
| Integration candidate | #9 | Scalar archive, author-native launch routes, YAML benchmark and ETH3D scorer adapter |

Retarget each downstream PR after the approved predecessor lands, checking
the actual contents against the reported base. An ancestry-preserving
merge makes it possible to verify each predecessor by commit. If the
maintainer chooses a squash, verify the landed tree and replay only the
downstream patch delta. The earlier notes above cover separate handling
of #5 if needed.

For the eventual stable release, require maintainer approval, clean-copy
CPU and optional PyTorch installations, isolated wheel and CLI checks,
expected author-source/license boundaries, deterministic generated docs,
and public-asset review of the actual tag. Keep official, author, common
and engineering results labeled by protocol. Record the SHA-256 of the
source and wheel for the final release commit. Validate the registered scene
population and identify all incomplete benchmarks in the release notes.
