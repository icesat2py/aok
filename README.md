# AOK: code accompanying the 2026 Kdph paper

The study implementation accompanying the paper is in [`paper_code/`](paper_code/).
Run it using `paper_code/run_study.py`, following the installation and input-data
instructions in [`paper_code/README.md`](paper_code/README.md).

This branch preserves the study implementation for reproducibility. Ongoing AOK
development is available on the [`development` branch](https://github.com/icesat2py/aok/tree/development).

## Study implementation

The study code is derived from Chao Wang's
[`Kd_calculation_package`](https://github.com/ChaoEcohydroRS/Kd_calculation_package),
with the study settings and input adapters. Its original script names and internal
directory structure are retained. The study settings are documented in
[`paper_code/README.md`](paper_code/README.md).

The `aok/` and `doc/` directories inherited when this branch was created are a
snapshot of the separate AOK development implementation. The entry point for
reproducing the paper's retrieval is **`paper_code/run_study.py`**.

## Attribution and licenses

Software attribution is recorded in the citation and contributor files supplied
with the release. The original MIT license for the study implementation is
preserved in [`paper_code/LICENSE`](paper_code/LICENSE). The existing AOK license
remains in [`LICENSE`](LICENSE).


