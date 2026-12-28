# Contributing

A method entry needs a unique name, year, primary paper URL, main research focus and a question worth testing. Prefer an author repository. Leave the code field empty when unknown. Edit `mvslib/catalog.csv`, run `python tools/catalog.py` and include the updated index.

* **indexed** means a bibliographic entry.
* **adapter** means that a local command contract is available and tested on fixtures.
* A **reproduction** requires a pinned revision, environment, weights provenance, authorized data protocol, camera checks, timing, memory and comparable results.
* A **modular** component needs a documented tensor contract, fallback behavior and a regression test.
* **validated** requires paired evaluation under a stated protocol. Report losses as well as gains.

For code changes run `python -m unittest discover -s tests -v`. Keep checkpoints, real data, private code, machine paths, credentials, and third-party copies out of the entire commit history. Summarize licenses and obtain permission before adding assets.

For neural changes, install the `torch` extra and run the legacy and neural test suite. Keep the method matrix machine-readable by editing `mvslib/algorithms.json` and running `python tools/algorithm_tables.py`, `python tools/method_matrix.py`, and `python tools/catalog.py`. An implementation, a training run, a reproduction and an official evaluation need separate evidence. Record padding, resize, candidate order and camera semantics before claiming a component matches an upstream method. Publish source citations and code license evidence independently from any weight download or redistribution grant.

When proposing a pretrained adapter, pin the author commit and checkpoint digest, distinguish input/trace preprocessing from fusion, and keep all weights and author source outside the patch. Document missing and unexpected key behavior, stable stage conventions, and where the declared protocol was executed. Record data roles and score denominators. Use the [component tutorial](docs/COMPONENT_TUTORIAL.md) for a minimal trainable plugin.
