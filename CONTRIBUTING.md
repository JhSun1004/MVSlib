# Contributing

A method entry needs a unique name, year, primary paper URL, main research focus and a question worth testing. Prefer an author repository. Leave the code field empty when unknown. Edit `mvslib/catalog.csv`, run `python tools/catalog.py` and include the updated index.

* **indexed** means a bibliographic entry.
* **adapter** means that a local command contract is available and tested on fixtures.
* A **reproduction** requires a pinned revision, environment, weights provenance, authorized data protocol, camera checks, timing, memory and comparable results.
* A **modular** component needs a documented tensor contract, fallback behavior and a regression test.
* **validated** requires paired evaluation under a stated protocol. Report losses as well as gains.

For code changes run `python -m unittest discover -s tests -v`. Keep checkpoints, real data, private code, machine paths, credentials, and third-party copies out of the entire commit history. Summarize licenses and obtain permission before adding assets.
