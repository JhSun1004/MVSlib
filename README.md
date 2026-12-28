# MVSlib

MVSlib is a research framework for calibrated multi-view stereo. It provides a CPU reference reconstruction, a modular PyTorch stack, pinned author-model adapters, and a curated index of MVS papers and code. Its evaluation tools measure both geometric error and where a change recovers or loses coverage.

[中文文档](docs/README.zh.md) · [v0.2.0 release notes](docs/RELEASE_V02.md) · [Paper and code index](docs/PAPERS.md) · [Roadmap](docs/ROADMAP.md)

## Architecture

```mermaid
flowchart LR
    A["RGB, cameras, ordered views"] --> B["Features and depth hypotheses"]
    B --> C["Plane sweep and per-source evidence"]
    C --> D["Aggregation and regularization"]
    D --> E["Depth and confidence"]
    E --> F["Multi-view fusion"]
    F --> G["Point cloud and paired evaluation"]
    E --> H["Masked loss and checkpointed training"]
```

The [PyTorch guide](docs/PYTORCH.md) explains data contracts, model construction, experiment configuration and units. Author graph comparisons use their own pinned execution paths.

## Install and run a five-minute example

Use Python 3.10 or later. The CPU demo requires neither a dataset nor a checkpoint.

```bash
git clone --branch v0.2.0 https://github.com/JhSun1004/MVSlib.git
cd MVSlib
python -m pip install .
mvslib demo runs/fixture
mvslib run runs/fixture runs/cpu --reference runs/fixture/reference.npy
```

The demo writes a colored PLY and depth, confidence, and evaluation outputs. The generated scene contains two textured surfaces, an occlusion boundary and non-contiguous camera IDs.

For synthetic PyTorch training, install the optional extra and use the bundled experiment config.

```bash
python -m pip install '.[torch]'
mvslib-torch --threads 2 train --config configs/experiments/mvsnet_fixture.yaml \
  --scene runs/fixture --out runs/train
mvslib-torch --threads 2 reconstruct --config configs/experiments/mvsnet_fixture.yaml \
  --scene runs/fixture --checkpoint runs/train/model.ckpt --out runs/neural
```

![Depth and confidence from the synthetic Cascade component tutorial](docs/assets/synthetic-cascade-run.png)

*Shown above is the generated MVSlib fixture, a synthetic Cascade engineering example.*

## Model support in v0.2.0

| Model and path | Level | Verified scope |
|---|---:|---|
| MVSNet native | L4 | Real DTU TRAIN training and checkpoint recovery |
| MVSNet original TensorFlow | L1 | Pinned external adapter and checkpoint-shard validation |
| CasMVSNet native | L4 | Real DTU TRAIN training and checkpoint recovery |
| CasMVSNet author FPN | L5 | Strict weights and numerical checks against the pinned author graph |
| MVSFormer++ author | L3 | Strict weights, four stages, and 49-view DTU TRAIN prediction and fusion |

L0 is indexed, L1 is adapted, L2 has a reusable independent component, L3 has run the full forward, L4 has trained and resumed, L5 has author-weight numerical comparison, and L6 is formal evaluation. See the [method matrix](docs/METHOD_MATRIX.md) and [release notes](docs/RELEASE_V02.md) for details.

## Reconstruct and compare

- [Real reconstruction example](docs/FULL_SCENE_REPRODUCTION.md) uses DTU TRAIN scan2, 49 calibrated references and an independent laser reference. It runs author-weight inference, colored PLY reconstruction and separate common and CasMVSNet author fusion. This is engineering acceptance on a TRAIN scene.
- [Module replacement tutorial](docs/COMPONENT_TUTORIAL.md) trains a custom 3D regularizer and scores a paired reconstruction. The [CPU module API](docs/MODULES.md) covers the reference pipeline.
- [Benchmark protocol](docs/FULL_SCENE_REPRODUCTION.md#dtu-point-cloud-evaluation) records accuracy, completeness, F-scores, fixed laser-query gains and losses, runtime and memory. Keep common fusion, author protocols and formal evaluation splits explicitly identified.
- [Papers and upstream sources](docs/PAPERS.md) organizes linked articles and implementations by research question.

For your own data, supply rectified RGB, a world-to-camera transform, pixel-grid intrinsics and an ordered pair file. Depth values express positive camera-Z. The [dataset and unit contract](docs/PYTORCH.md) explains conversion and input validation.

## Contribute and cite

Read the [contribution guide](CONTRIBUTING.md), [roadmap](docs/ROADMAP.md), and [third-party provenance audit](docs/THIRD_PARTY.md). Cite [MVSlib](CITATION.cff) and the original papers for each model used.

MVSlib project code covered by the maintainers' authorization uses [Apache-2.0](LICENSE). External sources, model checkpoints, and datasets retain their applicable terms.

## v0.3 model verification

The draft adds the [v0.3 support matrix](docs/MODEL_SUPPORT.md) and [controlled DTU TRAIN verification](docs/TRAIN_AUTHOR_VERIFICATION.md). The v0.2 table above documents the released baseline.

For v0.4 development see [module contracts, external plugins and benchmark tracks](docs/RESEARCH_FRAMEWORK.md).
