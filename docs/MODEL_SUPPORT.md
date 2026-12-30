# Model support

Support levels attach to an individual path and protocol.

| Level | Evidence |
|---|---|
| L0 | Publication indexed or author source analysed |
| L1 | Pinned executable route with contract checks |
| L2 | Independent reusable component verified |
| L3 | Complete graph forward executed |
| L4 | Optimizer update and checkpoint recovery executed |
| L5 | Author checkpoint and numerical comparison against the pinned author graph |
| L6 | Formal benchmark reproduced |

| Model | Runtime path | Draft | v0.2.0 | Evidence |
|---|---|---:|---:|---|
| MVSNet | [mvsnet](../mvslib/neural/models.py) | L4 | L4 | synthetic cpu, real cuda train, resume, common fusion. [Protocol](../docs/TRAIN_AUTHOR_VERIFICATION.md) |
| MVSNet | [mvsnet_author](../tools/mvsnet_tf.py) | L3 | L1 | pinned entry, checkpoint shard preflight, original dtu step150000 restore, one train ref cpu tf2 v1 compat forward, tf compat 49 train references, common fusion native grid. [Protocol](../docs/V04_VERIFICATION.md) |
| CasMVSNet | [casmvsnet](../mvslib/neural/models.py) | L4 | L4 | synthetic cpu, real cuda train, resume, common fusion. [Protocol](../docs/TRAIN_AUTHOR_VERIFICATION.md) |
| CasMVSNet | [casmvsnet_author](../tools/author_scene.py) | L5 | L5 | author checkpoint, synthetic stage parity, real cuda train inference, eth3d public dev official evaluator. [Protocol](../docs/TRAIN_AUTHOR_VERIFICATION.md) |
| UCS-Net | [ucsnet](../mvslib/neural/models.py) | L4 | — | synthetic cpu, resume, common fusion, real cuda train optimizer resume, real train five reference prediction, train depth diagnostic. [Protocol](../docs/TRAIN_AUTHOR_VERIFICATION.md) |
| UCS-Net | [ucsnet_author](../tools/upstream_predict.py) | L3 | — | pinned author source, strict weights, legacy align corners true, real cuda 49 view train, common fusion. [Protocol](../docs/TRAIN_AUTHOR_VERIFICATION.md) |
| PatchmatchNet | [patchmatchnet](../tools/upstream_predict.py) | L3 | — | author checkpoint strict load, synthetic cpu forward, real cuda 49 view train, common fusion, real train author filter two votes, ten source author filter five votes. [Protocol](../docs/V04_VERIFICATION.md) |
| GeoMVSNet | [geomvsnet](../tools/upstream_predict.py) | L3 | — | synthetic cpu forward untrained, author checkpoint strict load, real cuda 49 view train, common fusion, single reference numerical sensitivity, same ref deterministic zero repeat, full scene tf32 ablation, author pcd alternative. [Protocol](../docs/V04_VERIFICATION.md) |
| MVSFormer++ | [mvsformerpp](../tools/author_scene.py) | L3 | L3 | pinned author source, strict weights, real cuda 49 view train, four stage trace, common fusion, native flash attention bf16, paired attention traces, tf32 and amp controls, full scene math sdpa paired common fusion. [Protocol](../docs/V04_VERIFICATION.md) |
| GoMVS | [gomvs](../tools/upstream_predict.py) | L3 | — | pinned author graph, untrained cpu synthetic forward, explicit rgb grid normal inputs. [Protocol](../docs/ALGORITHM_PLATFORM.md) |
| BridgeMVS | [bridgemvs_low](../tools/author_dtu_native.py) | L1 | — | pinned native launch plan, historical author scene reconstructions. [Protocol](../docs/EXTENDING_BENCHMARK.md) |
| BridgeMVS | [bridgemvs_high](../tools/author_dtu_native.py) | L1 | — | pinned native launch plan. [Protocol](../docs/EXTENDING_BENCHMARK.md) |
| MonoMVSNet | [monomvsnet](../tools/author_dtu_native.py) | L1 | — | pinned native launch plan, historical author predictions. [Protocol](../docs/EXTENDING_BENCHMARK.md) |
| COLMAP | [colmap](../tools/colmap_dense.py) | L3 | — | workspace plan fixture, cuda pycolmap cpu preflight, real fixed scan17 camera workspace, real cuda patchmatch scan17 49, real native and common fusion, independent seeded scan17 scores. [Protocol](../docs/ENGINEERING_BENCHMARKS.md) |

Use `mvslib list-models --all` for source-analysis and literature records.
See the [platform quickstart](ALGORITHM_PLATFORM.md) and [method matrix](METHOD_MATRIX.md).
No path has a recorded formal L6 reproduction.
