# MVSlib v0.2.0

MVSlib adds an optional PyTorch path for calibrated multi-view stereo while keeping the base CPU reconstruction path. This release includes native MVSNet and CasMVSNet training, replaceable matching components, seeded experiments, checkpoint recovery, depth and confidence export, colored point-cloud fusion, and independent DTU diagnostics.

## Install and upgrade

Use Python 3.10 or later. Install the wheel locally or clone the tag. The base install provides the CPU CLI and independent DTU scorer. Install the `torch` extra for native training and prediction. Use `repro` when preparing the external model recipes. Install PyTorch from your platform's compatible distribution if you require a particular accelerator or CPU build.

```bash
python -m pip install ./mvslib_research-0.2.0-py3-none-any.whl
python -m pip install './mvslib_research-0.2.0-py3-none-any.whl[torch]'
mvslib demo fixture
mvslib-torch train --help
mvslib-dtu --help
```

Existing calibrated CPU scenes remain usable. Install the release in a fresh environment and preserve previous run directories. Native checkpoints keep their architecture, settings and dataset fingerprint checks on resume. Author checkpoints require the corresponding external runtime or conversion path. The wheel contains the package, entry points and paper catalog. Example YAML and external runners live in the repository.

## Evidence and limitations

| Path | Level | Verified scope |
|---|---:|---|
| MVSNet native | L4 | Synthetic and real CUDA TRAIN optimizer steps and recovery |
| Original TensorFlow MVSNet | L1 | Pinned command adapter and checkpoint-shard checks |
| CasMVSNet native | L4 | Native CUDA TRAIN training and recovery |
| CasMVSNet author FPN | L5 | Released checkpoint and numerical comparison against the author graph, including DTU TRAIN scan2 |
| MVSFormer++ author | L3 | Strict weights and 49 training-scene references, stage traces and common fusion |

Levels are L0 indexed, L1 adapter, L2 independent component, L3 complete forward, L4 training and recovery, L5 author checkpoint numerical agreement and L6 formal Benchmark. The [real-scene report](FULL_SCENE_REPRODUCTION.md) covers DTU TRAIN engineering results and the distinct author and common fusion protocols. No formal L6 evaluation is included. Training uses one CPU or CUDA device per process.

The release adopts [Apache-2.0](../LICENSE) for authorized MVSlib code. See the [third-party audit](THIRD_PARTY.md) and [changelog](../CHANGELOG.md).
