# R4 audit-seed disposition: master restack qualification

## Source and build

- Exact master base: `f27646a26a523bc38f9db9e45ee2e1d1068c4e66` (#3227 merge).
- Restacked source: #3230 audit-seed disposition change from `42f5559f5` and
  its formatting follow-up `36231eeeb`.
- The API-contract regression test uses the exact reviewed file from
  `cacd37622a344355c8ba429af2af825ac0945068` (also used by #3226/#3235); its
  blob SHA-256 is `622cec30b88c1126235b1d1f61d37ea7ab9e0bbc14496a6c9cec6adfa611eaf4`.
- CPU Release library built from this restack with `sccache 0.16.0` using
  `cmake --build build/r4-audit-seed-restack --target generativeqc --parallel 4`.
- Native source identity: `56fa41426b452fbacc404d540d323b97549bf4ff02568552464e0993d641f663`.
- Library SHA-256: `dca43993c38859d65fc6cc69fadd26d3792e38f873bda3c5fb0c36139a2bbd1e`.
- Configure, build, cache, and focused-test receipts are in
  `qualification/r4-audit-seed/restack-f27646a/`; the full compiler transcript
  is retained there as `native-build.log`.

## Verification

- Focused native/Python suites (`test_native_precision_execution.py`,
  `test_precision_batch.py`, and `test_native_api_contracts.py`): 170 passed,
  25 subtests passed.
- The exact reviewed API test independently passes 25 tests and 25 subtests;
  API inventory totals 190 C functions, 7 callbacks, 13 C++ types, and 70 C++
  operations.
- Ruff check, Ruff format check, Python byte-compilation, native API contract
  validation, and `git diff --check` pass.

## Independent endpoint

The CPU H2 RHF/STO-3G energy/force endpoint was rebuilt against this library and
compared with PySCF RHF converged to `1e-14 Eh`. The independent audit was cold
on the first replay and restored its own retained seed on the second. Energy
error was `1.1321832360522421e-10 Eh`; maximum force error was
`1.2714387320755804e-9 Eh/bohr`. Full result:
`restack-f27646a/endpoint-e-f-cpu.log`.

All qualification is CPU-only; no GPU or Slurm work was required.
