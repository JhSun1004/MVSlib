# Repository audit

The released licensing scope and external sources are recorded in the [provenance audit](THIRD_PARTY.md). The remainder of this page records the candidate review.


The v0.1.0 baseline uses main commit [f08b6696](https://github.com/JhSun1004/MVSlib/commit/f08b669676e032bffc352af4fbd4d9c153afdefa). The clone advertised main at that commit and no `refs/tags/v0.1.0`. The package metadata identifies v0.1.0.

The baseline had 25 tracked files, 53 paper and resource rows, 17 registered CPU components in eight stages, 12 tests, and CI for Python 3.10 and 3.12. The CPU reference provides offline plane sweep, RGB PLY, geometric consistency, a one-parameter confidence calibration fit and paired raw diagnostics. Adapter tests cover argument construction and depth export fixtures. The versioned baseline had neither neural training nor CUDA validation.

The macOS baseline run passed 11 tests. The external-command test asserted a literal temporary path where the adapter correctly used a canonical path. The updated test compares the resolved path. Core CPU commands and default installation remain available. The PyTorch layer is an opt-in package extra.

## Historical license review

No project-level license has been selected. Apache-2.0 is a candidate for an independently implemented research core with an express patent grant and familiar notice obligations. MIT offers a shorter permissive license. BSD-3-Clause is another permissive option and includes a non-endorsement clause. Selection belongs to the maintainers. Treat dependency source, datasets and each weight artifact as separate provenance items. The method matrix records authors, pins and code terms for evaluation and future adapter design.

The reviewed changes add independently written code, synthetic test logic, public references and docs. Keep third-party code and weights, private innovations, scene files, infrastructure details and credentials outside the repository. The repository's existing external plugin command bridge continues to accept local paths to separately installed implementations.
