# MVSlib

**Change one part of a calibrated multi-view stereo pipeline and measure which parts of a surface it recovers or loses.**

[中文快速上手](docs/README.zh.md) · [56 papers and resources](docs/PAPERS.md) · [External models](docs/ADAPTERS.md) · [Module API](docs/MODULES.md)

MVSlib pairs a research index with an executable CPU reference pipeline. Plane sweeping, multi-view verification and paired 3D diagnostics run offline after installation. You can reuse camera and prediction files exported by external systems. No dataset or model download is needed for the example.

| What you can use | Scope in v0.1 |
|---|---|
| Reading index | 2018–2026, sorted by research question, with paper and code links where available |
| Reference implementation | 17 interchangeable components in eight stages, plus a supervised temperature calibrator |
| External programs | Argument builders for CasMVSNet and MVSFormer++, plus an optional local GMCE bridge |
| Evaluation | Colored PLY, per-view depth and confidence, source hashes, elapsed times and fixed-query coverage deltas |

## PyTorch development preview

See the [v0.2 candidate release and upgrade guide](docs/RELEASE_CANDIDATE_V02.md) and [changelog](CHANGELOG.md).

| Method | Implemented | Trained | Reproduced / official evaluation |
|---|---|---|---|
| MVSNet | Native single-stage pipeline with masked variance and 3D regularization | Synthetic CPU and real CUDA TRAIN | Original TensorFlow reproduction and formal evaluation pending |
| CasMVSNet | Native three-stage cascade plus separate author FPN checkpoint path | Synthetic CPU and real CUDA TRAIN | Pinned author stage parity and 49-view TRAIN inference. Formal evaluation pending |
| UCS-Net | Native U-Net and uncertainty cascade | CUDA TRAIN, including checkpoint recovery | Independent variant, with five-reference TRAIN diagnostics |
| PatchmatchNet, GeoMVSNet | Pinned author graphs and strict checkpoints | Author checkpoint inference | 49-view TRAIN inference and common fusion |
| MVSFormer++ | Pinned four-stage author graph with strict checkpoint loading | Author checkpoint inference | 49-view CUDA TRAIN with FlashAttention and SDPA, stage comparisons and common fusion |

See the [PyTorch API and architecture](docs/PYTORCH.md), [method matrix](docs/METHOD_MATRIX.md), [repository audit](docs/REPOSITORY_AUDIT.md), [CPU validation](docs/CPU_VALIDATION.md), and [GPU acceptance contract](docs/GPU_ACCEPTANCE.md).

```bash
python -m pip install -e '.[torch]'
python -m mvslib demo runs/torch-fixture
python tools/train.py --threads 2 --config configs/experiments/mvsnet_fixture.yaml \
  --scene runs/torch-fixture --out runs/mvsnet-train
python tools/reconstruct.py --threads 2 --config configs/experiments/mvsnet_fixture.yaml \
  --scene runs/torch-fixture --checkpoint runs/mvsnet-train/model.ckpt --out runs/mvsnet-recon
python tools/evaluate.py --cloud runs/mvsnet-recon/fusion/cloud.ply \
  --reference runs/torch-fixture/reference.npy
```

Use [the cascade config](configs/experiments/casmvsnet_fixture.yaml) and separate output directories to run the same fixture with CasMVSNet. Run `python tools/benchmark.py --help` for a paired comparison with explicit configs and checkpoints. The same-scene CPU runs verify training, artifact generation and common fusion.

## Run a five-camera experiment

From the project root, using Python 3.10 or newer:

~~~bash
python -m pip install -e .
python -m mvslib demo runs/example
python -m mvslib compare runs/example runs/ablation \
  configs/base.json configs/peak.json configs/robust.json configs/inverse.json \
  --reference runs/example/reference.npy
~~~

The generated scene has two textured surfaces at 500 and 600 mm, an occlusion boundary and five non-contiguous camera IDs. The first configuration sets the baseline. Each following run changes one component. Inspect `runs/ablation/paired.csv`, the individual `run.json` reports and the colored `cloud.ply` files. Use a new output directory for each invocation.

### Example from the synthetic fixture

| Change | F@2 mm | Newly covered | Lost | Net |
|---|---:|---:|---:|---:|
| Baseline, linear depth sweep | 99.33% | 0 | 0 | 0 |
| Local expectation around the peak | 99.08% | 0 | 0 | 0 |
| Aggregate the two lowest valid costs | 99.87% | 48 | 3 | +45 |
| Inverse-depth sweep | 20.22% | 0 | 4,390 | −4,390 |

**Why the large last-row drop?** The 41 linear slots include both fixture planes exactly. The inverse grid moves the nearest samples, and the evaluation uses a tight 2 mm threshold. The reference is the central camera's visible surface. This is a useful sensitivity test of sampling and metrics. These numbers do not rank algorithms on real scenes.

## Run your own calibrated scene

~~~bash
python -m mvslib run data/scene runs/cloud --config configs/base.json
python -m mvslib evaluate runs/cloud/cloud.ply data/scene/reference.npy
python -m mvslib papers candidate
python -m mvslib modules
~~~

Use MVSNet-style `images/00000000.png`, `cams/00000000_cam.txt`, and `pair.txt`. Camera files have an `extrinsic` block with a 4×4 world-to-camera matrix and an `intrinsic` block with a 3×3 pinhole matrix. Supply rectified RGB, pixel-space intrinsics, positive camera-Z and millimetres throughout. The pair file lists the number of references, then a reference ID line and a source-count line with alternating source ID and score per reference. The order is used as supplied. Every source also needs a reference entry. Set `near`, `far`, `sources` and `votes` for your scene. The sample configuration assumes 450–650 mm, four sources and two votes. Try small images first. The reference CPU implementation materializes a D×H×W cost volume.

Evaluation expects finite aligned N×3 NPY arrays or scalar XYZ vertex properties in ASCII or binary little-endian PLY. Accuracy averages prediction-to-reference distances. Completeness averages the reverse direction. Overall averages both. Thresholds are inclusive. The F values in JSON are fractions. Coverage deltas count unique **row indices** of the same reference array within 2 mm. No registration, masks or downsampling are applied. This is a raw diagnostic protocol, separate from official DTU MATLAB scoring.

## Calibrate and extend

~~~bash
python -m mvslib demo runs/train --seed 42
python -m mvslib fit runs/train runs/fitted
python -m mvslib run runs/example runs/calibrated --config runs/fitted/config.json
python -m unittest discover -s tests -v
~~~

Fit learns one positive softmax temperature from per-camera `labels/00000000.npy` depth labels. It optimizes nearest-slot negative log likelihood. It changes confidence and expectation-based readouts, leaving the raw argmax unchanged. The two demo seeds change texture and share geometry. For research, use disjoint real training and evaluation scenes. The torch preview has its own train and reconstruction commands.

See the [module contracts](docs/MODULES.md) for adding components and the [adapter guide](docs/ADAPTERS.md) for GPU environment requirements. The legacy CPU path and synthetic neural training are covered by tests. See the [full-scene report](docs/FULL_SCENE_REPRODUCTION.md) for real CUDA TRAIN inference, fusion and independent diagnostics.

## Provenance and contribution

The separation of components and experiment commands is inspired by [PFLlib](https://github.com/TsingZ0/PFLlib). [Awesome-MVS](https://github.com/walsvid/Awesome-MVS) and [Awesome-Learning-MVS](https://github.com/XYZ-qiyh/Awesome-Learning-MVS) helped locate primary papers. [RobustMVD](https://github.com/lmb-freiburg/robustmvd) is a related reference for multi-view depth evaluation. See [contribution guidelines](CONTRIBUTING.md) for inclusion criteria.

External papers, repositories, datasets, and weights remain subject to their own terms. This repository contains independently written code and metadata. No redistribution license for third-party content is implied. No project-wide open-source license has been selected yet.

## Author checkpoints and controlled experiments

See the [author semantics audit](docs/AUTHOR_PARITY.md) for strict CasMVSNet checkpoint conversion, numerical comparison and the separate original TensorFlow MVSNet entry. Run the [matched cascade matrix](configs/ablations/matched_cascade.yaml) to retrain eight component arms under shared settings.

```bash
python -m mvslib demo runs/train-texture
python -m mvslib demo runs/score-texture --seed 17
python tools/ablate.py --matrix configs/ablations/matched_cascade.yaml \
  --train-scene runs/train-texture --score-scene runs/score-texture \
  --reference runs/score-texture/reference.npy --out runs/cascade-matrix
python tools/visualize.py --image runs/score-texture/images/00000011.png \
  --prediction runs/cascade-matrix/fpn_variance/prediction/00000011.npz \
  --out runs/cascade-view11.png
```

For live experiment logging, install `.[torch,logging]` and add `--tensorboard` to `tools/train.py`. Each run also writes a line-delimited `steps.jsonl` journal. The native training engine accepts an optional event sink for other loggers.

![Synthetic cascade prediction rendered from an actual CPU run](docs/assets/synthetic-cascade-run.png)

[Development roadmap](docs/ROADMAP.md) · [License options](docs/LICENSE_OPTIONS.md)

## Full-scene reproducibility

[Run pinned author models and score DTU point clouds](docs/FULL_SCENE_REPRODUCTION.md) · [Train a custom 3D cost regularizer](docs/COMPONENT_TUTORIAL.md) · [v0.2 release candidate notes](docs/RELEASE_CANDIDATE_V02.md)

## v0.3 model integration branch

The [support matrix](docs/MODEL_SUPPORT.md) tracks independent evidence for native UCS-Net, the published PatchmatchNet checkpoint and the pinned GeoMVSNet forward adapter. MVSFormer++ uses the [pinned author checkpoint runner](docs/FULL_SCENE_REPRODUCTION.md).
