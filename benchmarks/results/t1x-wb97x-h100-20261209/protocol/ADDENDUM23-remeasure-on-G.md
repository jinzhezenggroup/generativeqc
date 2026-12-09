**Addendum 23 (Claude): replacement re-measurement on G, which contains the #3608 frontier fix.** Written 2026-12-09, 00:15Z, before any G timing.

## Why

The F measurement (batch `20261208a`, published in #3607) has one DF-cap exceedance in 1200 L5 measure structures, `t1x:C3H3NO3/rxn6966:201`.
- **Cause.** The GenerativeQC L5 DF and Direct arms converged to a closed-shell internal saddle, 0.110 Eh above the ground state that GPU4PySCF reaches.
- **Fix.** Issue #3606, fixed in #3608, merged as `fdea752f4`.

**User decision, 2026-12-08:**
- re-measure the measure block and the extension block at L3 and L5 on a master that contains the fix;
- publish the result as a new results PR;
- the paper then replaces the build-F numbers.

This is the measure block's second re-measurement, and the user authorized it explicitly. The F records stay published as they are.

## What changes from addendum 22

**Build G.**
- **Revision.** G is origin/master `0f79e8c2f80a186ba1d2b0f636bfad522f964796`, tree `9a6568982068f6ad69c73ba2b3a4e96e26ebbcf2`, fetched 2026-12-08T23:53:15Z.
- **Commits since F,** in order (native areas touched in parentheses):

  | Commit | PR | Change | Native areas |
  | --- | --- | --- | --- |
  | `cfd58c395` | #3597 (#3588 Part 5) | F12 AOT, C ABI v2, CUDA stage execution | cmake, include, src/api, src/posthf |
  | `506212338` | #3598 (#3588 Part 6) | F12 qualification, shell-hoisted integrals | cmake, src/integrals, src/posthf, src/solver (`orbital_stability.cpp`) |
  | `f37182742` | #3600 | RTX 5090 results | none |
  | `2f88a6bb5` | #3603 | runtime-AOT codegen, DF-RCCSD virtual ladder on BLAS AOT | cmake, src/posthf, src/tensor |
  | `e9be8c185` | #3604 | robust-DF pair matrices and (T)/(T+) kernels on BLAS/cuBLAS AOT | cmake, src/posthf |
  | `5a074c7f7` | #3607 | F results | none |
  | `fdea752f4` | #3608 | the frontier fix | src/dft, src/methods |
  | `7aed5f357` | #3611 | ECP centres kept contracted in DLU-X2C, CABS cutoff 1e-8 | include, src/integrals, src/posthf |
  | `0f79e8c2f` | #3610 | l ≤ 6 Br/I MDF ECP, RI-space integrals, F12 auxiliary C API | cmake, include, src/api, src/integrals, src/molecule |

  Between F and G, `src/dft` and `src/methods` change only through #3608, and `src/scf` is unchanged.
- **Recipe.** The build recipe is F's `build-entry-gate-on-F.sh` with only its labels changed (`remeasure-G/build-remeasure-on-G.sh`). It uses:
  - the same archived base staging (`bundle-v4`) and the same `prior-master.patch`;
  - a source lock `source-lock/remeasure-on-g.json`, and the patch `git diff --binary a0db0526f G` (sha `dc41f1ef…`).
- **Native source identity:** `e802b23a…`. It was computed with the build's own `tools/generate_build_identity.py`. The same computation on F reproduces F's lock (`50b5e8a0…`), and `git diff --binary a0db0526f F` reproduces F's patch sha (`b625ad6e…`).
- **Build placement.** NB5 `gqc-dft-t1x-wb97x-1208e` (`qb-prod-gpu196`) builds G under `/tmp/gqc-remeasure-on-G-0f79e8c2f` and packs `snapshot/` into `remeasure-G/NB5/snapshot-remeasure-on-G.tar`.

**Pre-launch checks, on the snapshot bytes:**
1. **The 42-call qualification.** It uses the PR session's harness (`requal-G/qual-input`), with the plan's arm revision and the ledger label set to G. The harness's internal arm label stays "F". The same pass rule applies: every selection, route, rank, panel, tile, provider and A/C engagement matches the qualified C2 record, under the frozen DF caps.
2. **Saddle check** (`qual-saddle-G.sh`). Runs at default settings, with the frontier probe on, through `arm_exec.py` under the G campaign config:
   - rxn6966:201 at L3–L7;
   - the two #3599 cases at L3 and L5;
   - GenerativeQC DF and Direct.

   **Expected:** 201 at L4/L5 restarts to the ground state, and every other call reports outcome 1 (stable).

**No new entry gate.** The F entry gate decided the goal. This run replaces those numbers on the user's decision and is reported as measured, whatever the ratios are.

**Launcher.** `remeasure-G/run-remeasure-G.sh` is `run-remeasure-F.sh` with these changes:
- the G snapshot tar, work path, library, config and tar SHA-256;
- revision G;
- `remeasure-G/frozen`, which is F's frozen directory with the native readback replaced by G's;
- local directories `/tmp/gqc-remeasure-G-*`;
- `remeasure-G-` ledger labels.

The block inputs, manifest, driver, worker `75930d71…`, gates, caps, arm order, process boundaries, cache rules, thread settings, steps and barrier are unchanged. The run-once slots are under `remeasure-G/timed/`.

**Placement.** Same as batch `20261208a`. Each run launches through `launch-on-notebook-G.sh`, which moves an existing G work path aside, so every run extracts the tar.

| Run | Notebook |
| --- | --- |
| `measure-l5` | NB4 `gqc-dft-t1x-wb97x-1208d` |
| `measure-l3` | NB6 `gqc-dft-t1x-wb97x-1208f` |
| `extension-l3` | NB5 `gqc-dft-t1x-wb97x-1208e` |
| `extension-l5` | NB2 `gqc-dft-t1x-wb97x-1207b` |

Launch rules:
- The 45-minute idle-clock rule of addendum 22 applies.
- No notebook is stopped on purpose.
- During the runs, the notebooks run nothing else.

**Expected effect.** On the tune block, the probe costs +1.6% (DF L3) to +4.0% (Direct L5) of GenerativeQC wall time, with identical iterations on all 666 stable configurations (issue #3606 evidence). The four ratios should therefore fall by a few percent relative to F.

## After the runs

- **Reduction and items.** The frozen reduction and the per-block items of addendum 22 apply unchanged.
- **Comparison with F.** The analysis also lists:
  - two sets of configurations, per arm and grid, each with energies, iterations and Fock builds on F and on G:
    1. configurations whose GenerativeQC energy differs from the F record by more than the DF cap;
    2. configurations whose iteration or Fock-build count differs from the F record, in either direction.

  The frozen worker does not record the new `ks_frontier_*` result fields, so restarts are not counted directly.
  - Set 1 catches a restart that ends in a state F did not reach.
  - Set 2 also catches a restart that ends in the ground state F reached directly. On the tune block the probe left iterations unchanged on every stable configuration, and F..G changes the SCF path only through #3608.
  - A difference in set 2 that has no matching restart is listed as such. One possible cause is run-to-run spread at a convergence boundary.
- **Publication.** G is published as a new results PR, alongside the first measurement (589b5c1) and the F re-measurement.
