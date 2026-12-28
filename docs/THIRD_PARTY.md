# Source and license audit for v0.2.0

Apache-2.0 applies to independently developed MVSlib project code for which
the maintainers have licensing authority. The wheel includes the license
text and notice. Original doc examples, synthetic fixtures, and interfaces
are identified in the tracked source. References and citations retain their
source attribution.

| Item | Scope in v0.2.0 | Provenance |
|---|---|---|
| CPU and PyTorch project source, tools, tests and configs | MVSlib code | Tracked project history and synthetic tests |
| CasMVSNet | Independent checkpoint-compatible implementation and external author oracle call | [Pinned MIT repository](https://github.com/alibaba/cascade-stereo/tree/2ae7da65515c82025383a0fbee8d6fe063dc7101) |
| Original TensorFlow MVSNet | External command adapter | [Pinned author tree](https://github.com/YoYo000/MVSNet/tree/3ae2cb2b72c6df58ebcb321d7d243d4efd01fbc5) |
| MVSFormer++ | External strict checkpoint loader and layout adaptation | [Pinned Apache-2.0 license](https://github.com/maybeLx/MVSFormerPlusPlus/blob/bdd980cfbae9a863b5489e2ed973612b192d11a5/LICENSE) |
| DTU | Independent Python implementation using published metric definitions, with caller-supplied reference assets | [DTU evaluation](https://roboimagedata.compute.dtu.dk/?page_id=36), [protocol reference](https://github.com/jzhangbs/DTUeval-python) |
| Local research adapters | Public command adapters for independently provisioned executables | [Adapter interfaces](ADAPTERS.md) |
| Dependencies | Installed separately through package metadata | [Dependency declarations](../pyproject.toml) |
| Documentation image | Render generated from the MVSlib synthetic fixture | [Fixture and reproduction commands](COMPONENT_TUTORIAL.md) |

The [method matrix](METHOD_MATRIX.md) gives source-level pins and observed
licenses. External repository licenses govern their source. Weight
redistribution permission requires a separate determination for each artifact.
The source and wheel omit external model trees, checkpoint payloads, DTU
assets, and private local implementations. Repository links and runtime
adapters are the access boundary for those assets.

## v0.3 and v0.4 external sources

The pinned top-level license metadata was rechecked against the author
repositories. Source-use scope and weight redistribution are reviewed
separately. The here-listed license governs the top-level author source;
check nested source and dependency terms for the specific files used.

| Author source | Pinned license | MVSlib integration boundary |
|---|---|---|
| Original MVSNet | [MIT](https://github.com/YoYo000/MVSNet/blob/3ae2cb2b72c6df58ebcb321d7d243d4efd01fbc5/LICENSE) | External TensorFlow runtime and checkpoint. Native MVSlib model is separate. |
| CasMVSNet | [MIT](https://github.com/alibaba/cascade-stereo/blob/2ae7da65515c82025383a0fbee8d6fe063dc7101/LICENSE) | Independent compatible implementation, external author oracle and checkpoint passed by caller. |
| UCS-Net | [MIT](https://github.com/touristCheng/UCSNet/blob/a1361810f47b420941a1e7b32e24f37c305f0953/LICENSE) | Caller-provided author checkout and checkpoint. |
| PatchmatchNet | [MIT](https://github.com/FangjinhuaWang/PatchmatchNet/blob/8dc6cb40bdb7053e856598b378425c76a9dcf5e0/LICENSE) | Caller-provided author checkout for prediction and author fusion. |
| GeoMVSNet | [Apache-2.0](https://github.com/doubleZ0108/GeoMVSNet/blob/8ee8fd2cb06989f589e201cc9d15ad3189e4c563/LICENSE) | Caller-provided author checkout for prediction and author fusion. |
| MVSFormer++ | [Apache-2.0](https://github.com/maybeLx/MVSFormerPlusPlus/blob/bdd980cfbae9a863b5489e2ed973612b192d11a5/LICENSE) | Caller-provided author checkout and weights. Review DINO-derived dependencies, attention runtimes and their terms separately. |
| BridgeMVS, MonoMVSNet, GoMVS | [BridgeMVS MIT](https://github.com/JianfeiJ/BridgeMVS/blob/623a9840489c8ea997b90839423537d9754f0beb/LICENSE), [MonoMVSNet MIT](https://github.com/JianfeiJ/MonoMVSNet/blob/04858189f0f69b9299750a7c5d2fd168c64086e7/LICENSE), [GoMVS MIT](https://github.com/Wuuu3511/GoMVS/blob/3ff3c51603480247e39889496c6a2caaaa00fe95/LICENSE) | Source-level component analysis. BridgeMVS carries separate notices for bundled dependencies. |
| External matcher, plugin or fusion executable | Terms of the selected external package and corresponding artifacts | MVSlib consumes explicit coordinates, predictions, or registered callables. RoMa packages, weights and private implementations remain external. |

No redistribution grant was established for the author weight files in
this review. Retain the upstream notices and review the actual license and
terms for any future vendored file or artifact. The existing candidate
wheels contain project packages, metadata and notices. Dataset assets,
author checkouts and private experiment materials are provisioned separately.
