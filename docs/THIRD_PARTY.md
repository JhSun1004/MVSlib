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
