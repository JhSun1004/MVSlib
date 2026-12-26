# Full-scene reproduction

The same calibrated scene can drive the configurable MVSlib models, the CasMVSNet author-compatible FPN, and the external MVSFormer++ graph. The author paths require local checkpoints and pinned public source. MVSlib saves the input manifest and run reports so prediction and fusion stay independently auditable.

```mermaid
flowchart LR
    C["Rectified RGB, intrinsics, poses and ordered pairs"] --> I["Calibrated input"]
    I --> A["Pinned CasMVSNet FPN and author oracle"]
    I --> F["Pinned MVSFormer++ and strict author weights"]
    A --> T["Stage axes, logits, probabilities, depths and confidence"]
    F --> T
    T --> P["Depth and confidence NPZ by physical camera ID"]
    P --> U["Common or CasMVSNet normal fusion"]
    U --> E["DTU deterministic point-cloud evaluation"]
    G["Independent laser, ObsMask and ground plane"] --> E
```

## Input and environment

Install the reproduction extra and use a compatible PyTorch CUDA distribution for your platform.

```bash
python -m pip install '.[repro]'
```

Prepare an authorized calibrated scene with `images/`, `cams/` and `pair.txt`. Each input must have its RGB-grid intrinsics, world-to-camera pose and camera-Z range fields in millimetres. All physical camera IDs and source order are retained. Use consistently prepared image dimensions divisible by 32 for CasMVSNet and 64 for the MVSFormer++ adapter. The checked 49-view recipe uses a common 512×384 RGB grid, four sources, 192 input depth slots and a 1.06 interval multiplier. For a resized input, document the camera transform. The validated full-scene recipe used OpenCV bilinear resizing and the scale-only K convention of the author-style loaders. DTU evaluation assets have a separate root and never enter the forward or fusion paths.

Use the exact author revisions listed in the CLI documentation and a SHA-256 obtained through an authorized source. The adapter accepts the pinned official FPN CasMVSNet graph and the DINOv2-base MVSFormer++ architecture. Maintain separate output directories for each run.

## CasMVSNet and independent author comparison

```bash
python tools/author_scene.py --model casmvsnet --repo path/to/cascade-stereo \
  --checkpoint weights/casmvsnet.ckpt --sha256 "$CAS_SHA256" \
  --scene data/train-scene --out runs/cas --sources 4 --device cuda \
  --oracle --trace-refs 0 18 48
python tools/fuse_cascade_author.py --repo path/to/cascade-stereo \
  --scene data/train-scene --prediction runs/cas --out runs/cas-normal \
  --confidence 0.9 --votes 2
python tools/fuse_cascade_author.py --repo path/to/cascade-stereo \
  --scene data/train-scene --prediction runs/cas/oracle --out runs/cas-oracle-normal \
  --confidence 0.9 --votes 2
```

CasMVSNet defaults to CUDA FP32 convolution and matrix math with TF32 disabled for both graphs. Use `--cas-kernels runtime-default` to audit an unmodified kernel configuration or `--cas-kernels aten` for a convolution-backend control. The run report records the actual settings. The example executes the original `homo_warping` through the pinned author graph with explicit historical corner handling. The reference oracle records all stages on the same RGB, cameras and input axis. The per-reference report compares candidate values, logits, probability, depth and confidence. The optional normal fusion runner uses the pinned author's round-trip reprojection and bilinear source depth test with its 1-pixel and 1% relative depth thresholds. It averages the accepted source depths with the reference depth. Common fusion uses the MVSlib-engine geometry and absolute depth checks. Keep the two protocols labelled.

## MVSFormer++ weights and stages

```bash
python tools/author_scene.py --model mvsformerpp --repo path/to/MVSFormerPlusPlus \
  --checkpoint weights/model_best.pth --sha256 "$FORMER_SHA256" \
  --scene data/train-scene --out runs/former --sources 4 --device cuda \
  --bf16 --trace-refs 0 18 48
python tools/fuse.py --config runs/former/config.json --scene data/train-scene \
  --predictions runs/former --out runs/former-common
```

The adapter reads the original checkpoint configuration as inert metadata, removes the author evaluation script's positional-cache keys, and strictly restores all graph tensors. Input RGB uses ImageNet channel normalization, with explicit stride-scaled projection packages. The forward wrapper exposes four `FormerStage` objects and preserves the author's candidate order and score conventions. The output depth uses the configured inference temperatures. Stage probability traces record the author's untempered posterior field. Use `--trace-refs` to record shapes, extrema, probability-sum error and FP32 tensor identities on selected views. Each native stage object provides candidates, logits, probabilities, camera-Z depth and confidence directly to Python callers.

The portable backend implements the authors' FlashAttention layout contract through torch SDPA. The optional `--attention-backend flash-attn` selects the original extension path when available. Backend identity and BF16 use are recorded. Weight loading and complete-scene execution establish checkpoint-backed inference. Cross-backend end-to-end parity requires a separately verified control and formal evaluation requires a frozen evaluation split.

## DTU point-cloud evaluation

```bash
mvslib-dtu --role train --laser data/scan-assets/stl002_total.ply \
  --obs-mask data/scan-assets/ObsMask2_10.mat --ground-plane data/scan-assets/Plane2.mat \
  --arm cas_normal runs/cas-normal/cloud.ply runs/cas/run.json runs/cas-normal/run.json \
  --arm oracle_normal runs/cas-oracle-normal/cloud.ply runs/cas/run.json runs/cas-oracle-normal/run.json \
  --baseline cas_normal --out runs/score
```

The seeded Python point-cloud protocol uses 0.2 mm radius suppression, the 60 mm observation-grid padding convention, the DTU observed prediction population and above-plane independent laser queries. Accuracy and completeness means apply a strict 20 mm cutoff. Inclusive F@0.5/1/2/4 mm and paired query gains/losses use the full eligible populations. The score reports point counts, allocator peak, parameter count, model and fusion time and all denominators. A TRAIN score is an engineering result on an independent laser reference. Declare the prepared resolution, author weight exposure, fusion treatment and evaluation split if comparing with external results. [DTU dataset and evaluation material](https://roboimagedata.compute.dtu.dk/?page_id=36) · [Python protocol reference](https://github.com/jzhangbs/DTUeval-python)

The original TensorFlow MVSNet path and short-step randomly initialized native models keep separate model and protocol identifiers. [Author semantics audit](AUTHOR_PARITY.md)
