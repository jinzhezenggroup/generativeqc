# R4 audit-seed disposition: current-master qualification

## Source and build

- Exact upstream `master` base: `7c593374e54df1f91ae60c1e711ad95c1001bc24`.
- Restacked implementation source commit: `b6d7da302eb7a4abb940299689ea2bae44eebfb1`; its parent is the exact base above.
- The shared API-contract regression is byte-identical to the reviewed file
  from `cacd37622a344355c8ba429af2af825ac0945068` (Git blob
  `f7f3a1367f2a843172f5974b9e1b1c69a5cc2cc3`).
- Rebuilt the Release `generativeqc` target with `sccache 0.16.0` using
  `cmake --build build/r4-audit-seed-restack --target generativeqc --parallel 4`.
- Native source identity: `805f8a8342d68d07eda08b92fd8dfd9a3bdc5575291529c0c48256b162284cae`.
- Library SHA-256: `0dd3d578735f143978a7893ac7d3f551940411f22c5a66a00cb6ad447b31b2d2`.
- Build, compiler-cache, source identity, and library-hash receipts are in
  `qualification/r4-audit-seed/restack-7c593374/`.

## Verification

- Focused precision/native/API suites: 170 passed, 25 subtests passed.
- The API-contract suite independently passes 25 tests and 25 subtests; the
  inventory checker reports 190 C functions, 7 callbacks, 13 C++ types, and
  70 C++ operations.
- The independent CPU H2 RHF/STO-3G endpoint passes both a cold audit and a
  warm replay. Against PySCF RHF converged to `1e-14 Eh`, energy error is
  `1.1321832360522421e-10 Eh` and maximum force error is
  `1.2714387320755804e-9 Eh/bohr`.
- Ruff check/format, Python byte-compilation, `git diff --check`, the native API
  contract checker, and all changed-file pre-commit hooks pass.
- Full logs and the endpoint runner are retained under
  `qualification/r4-audit-seed/restack-7c593374/`.

This is CPU-only qualification. The changed source and tests remain limited to
the precision audit-seed lifecycle; no #3229 stack or checkout was modified.
