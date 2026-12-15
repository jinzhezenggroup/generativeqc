# DF and DFT Basis Fixtures

Permanent independent basis-set fixtures promoted from `benchmarks/results/` so runtime/CUDA tests and benchmark runners depend on `tests/reference_data/` rather than historical benchmark result directories:

- `cc-pvdz.json` (promoted byte-for-byte from `benchmarks/results/issue206-practical-auxiliary/identity/cc-pvdz.json`)
- `cc-pvdz-jkfit.json` (promoted byte-for-byte from `benchmarks/results/issue206-practical-auxiliary/identity/cc-pvdz-jkfit.json`)
- `def2-svp-ho.json` (promoted byte-for-byte from `benchmarks/results/pbe0-def2-svp-20261003/def2-svp-ho.json`)
