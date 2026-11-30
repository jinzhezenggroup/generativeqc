# R4 audit-seed disposition qualification

This is the original qualification on the pre-merge #3227 head. It is retained
as history; the current master-based qualification is in
[`restack-f27646a.md`](restack-f27646a.md).

## Source and build

- Exact parent: #3227 head `cae0b1f2283006ae90ea8bfcf934e8b1fb8ce9c1`.
- Native source identity: `1690d56b9302bfd4f127e35bba81cfd328d55042da118dfa3a09f4dc04aa363b`.
- CPU Release library SHA-256: `fd5e8d14e0bfe05de2609441f5de71cf2c1a4657167855b7f8d8407e823420f3`.
- Incremental build: `cmake --build build/r4-audit-seed-cpu --parallel 4`.
- Compiler cache: `sccache 0.16.0`; before/after build and focused-test stats are
  retained beside this receipt.

## Focused verification

- `tests/python/test_native_precision_execution.py`,
  `tests/python/test_precision_batch.py`, and
  `tests/python/test_native_api_contracts.py`: 170 passed, 25 subtests passed.
- The native API inventory checker reports 190 C functions, 7 callbacks,
  13 C++ types, and 70 C++ operations.
- Ruff check, Ruff format check, Python byte-compilation, and `git diff --check`
  passed.
- Receipts: `focused-tests-stacked-v1.log`,
  `api-contract-check-stacked-v1.log`, and `native-build-final.log`.

## Independent endpoint

`endpoint-e-f-cpu.py` compares prepared CPU H2 RHF/STO-3G energy and force against
PySCF RHF converged to `1e-14 Eh`. Two prepared replays passed: the first
independent audit was cold and the second restored its own retained seed. Energy
error was `1.1321832360522421e-10 Eh`; maximum force error was
`1.2714387320755804e-9 Eh/bohr`. The reference result is retained in
`endpoint-e-f-stacked-v1.log`.

The focused lifecycle regression also proves a failed-comparison verification
is cold and that the next regular audit still receives the independent auditor's
distinct retained density. The native query never reads or owns snapshot storage.

All qualification here is CPU-only; no GPU or Slurm work was run.
