# Decision: align frozen-VV10 proposal handoff with AO-max gate and extend strict shared-reciprocal bilateral pair kernel to stationary forces

Status: implemented; RTX 5090 paired cold and moved-geometry qualification passed
Date: 2026-12-13
Supersedes in part: [2026-11-06-vv10-provisional-rms-handoff.md](2026-11-06-vv10-provisional-rms-handoff.md)
Extends: [2026-11-06-vv10-scf-shared-reciprocal.md](2026-11-06-vv10-scf-shared-reciprocal.md)

## Problem

Under Issue #3177 (`perf(cuda-dft): qualify faster SM90 energy and forces across geometry updates`),
profiling the real `PreparedBatch(..., warm_start=True)` production endpoint on `paper-water96`
(`ωB97M-V/def2-SVP` Direct FP64, cold `step 7` followed by moved `step 8`, `max_disp = 0.038 bohr`)
on an NVIDIA GeForce RTX 5090 (`sm_120`, `sccache 0.16.0`, CUDA 12.9) exposed two remaining exact
work/kernel bottlenecks:

1. **Frozen-VV10 outer-loop ping-pong (`nonlocal_rms_handoff` on frozen inner steps)**:
   `2026-11-06-vv10-provisional-rms-handoff.md` introduced spin-RMS proposal handoff to save two
   provisional semilocal `seed` Focks (`9 -> 7`) while noting a frozen-stage side effect
   (`target, frozen*2, target, frozen, target, frozen, target*2`). Once `skip_nonlocal_cold_seed_stage`
   removed the cold semilocal seed stage for Standard full-Direct owners (and moved geometries
   already start on `full-target`), applying spin-RMS handoff to `pending_nonlocal_frozen` saved
   zero seed Focks and instead caused frozen inner solves to exit prematurely while the AO-element
   maximum residual still exceeded `target_residual_gate` (`src/dft/cuda_ks.cpp`). Each premature
   exit triggered a 1-step `full-target -> frozen -> DIIS clear -> full-target` ping-pong that
   repeated 1–2 entire full VV10 pair sweeps (`~16.7 s` per sweep on RTX 5090).

2. **Un-specialized stationary-force VV10 bilateral pair kernel (`Geometry=true`)**:
   `2026-11-06-vv10-scf-shared-reciprocal.md` emitted the compiler-owned shared-reciprocal kernel
   `pair_vv10_bilateral_scf` and strict no-census packet dispatch (`StrictFeatures=true`) only for
   `Geometry=false` (SCF features). Stationary forces (`Geometry=true`, `32.14 s` on RTX 5090)
   remained on the non-shared-reciprocal `pair_vv10_bilateral_g1` inside the mixed-capable packet
   loop with per-pair `++strict_pairs` census and redundant `±2.0` and `factor * dphi_dr2`
   multiplications per pair.

## Decision

1. **Restrict `nonlocal_rms_handoff` to the provisional semilocal seed stage (`nonlocal_stage_proposal_residual`)**:
   - Add `nonlocal_stage_proposal_residual(rms_handoff, seed_stage, residual, maximum_residual)` in
     `src/dft/application_precision.hpp` and use it in `src/dft/cuda_ks.cpp`.
   - Frozen VV10 inner loops (`pending_nonlocal_frozen`) always evaluate the AO-element maximum
     residual consistently with `target_residual_gate`, eliminating premature 1-step target
     refreshes and redundant full VV10 pair sweeps on both cold and moved-geometry runs while
     preserving spin-RMS handoff when an explicit semilocal seed stage is active.
   - All physical convergence gates, fresh energy epochs, canonical E/F proofs, CDIIS clears,
     and finite iteration budgets remain untouched.

2. **Emit compiler-owned `pair_vv10_bilateral_force` and strict force packet dispatch (`Geometry=true`)**:
   - Extend `tools/generate_nonlocal_pair_native.py` to emit `pair_vv10_bilateral_force`
     (`geometry=True, shared_reciprocal_derivatives=True`) and `pair_values_vv10_bilateral_force`
     from the single shared TensorIR pair builder.
   - Generalize `StrictFeatures` to `StrictPair` in `python/generativeqc_compiler/method/nonlocal_pair_cuda.py`
     (`vv10-parallel-bilateral-warp-packet-strict-v7`) for both `Geometry=false` and `Geometry=true`,
     factoring `radial_row = factor * pair.dphi_dr2` / `radial_partner = row_factor[row] * pair.dphi_dr2`
     and hoisting the exact power-of-2 `±2.0` scale to the per-tile `atomicAdd`.
   - Route strict `!mixed_pair_arithmetic` force evaluations in
     `src/dft/nonlocal_correlation/vv10_runtime_cuda.cu` to
     `parallel_pair_packet_kernel<Geometry, false, true, ArithmeticCensus>`, preserving
     `GENERATIVEQC_VV10_PAIR_SCHEDULE=parallel-packet` as a same-binary rollback and mixed-domain
     arithmetic paths unchanged.

## Rejected alternatives and moving-geometry ERI negative disposition

- **Reusing the resident range-separated ERI table across moved geometries (`21.85 s` in `ks_begin`)**:
  Measured at `1,942,601,384` FP64 ERIs (`15.54 GiB`) on `paper-water96` `def2-SVP`. Every
  primitive two-electron integral depends nonlinearly on interatomic displacements; reusing stale
  coordinate-dependent ERIs violates exact Direct `ωB97M-V` physics, and incremental shell-pair
  invalidation cannot help general molecular dynamics / geometry-optimization steps where all
  nuclear coordinates move (`max_disp = 0.038 bohr`). Retaining exact per-geometry resident range
  ERI preparation is therefore the documented physical boundary for moved-geometry updates.
- **Changing SCF convergence tolerances, VV10 grid density, or screening thresholds**:
  Rejected; all independent GPU4PySCF 1.9.0 Direct energy and force oracle gates remain unchanged.

## Invariants

- Provisional frozen-VV10 inner steps never authorize physical convergence or force publication.
- All 6 outputs of `pair_values_vv10_bilateral_force` match 90-digit `Decimal` reference arithmetic
  (`tests/python/test_nonlocal_bilateral_pair_codegen.py`).
- Mixed-precision VV10 pair admission, `GENERATIVEQC_VV10_PAIR_SCHEDULE=parallel-packet` rollback,
  and all physical SCF / stationary-force acceptance gates remain intact.

## Evidence

Measured on `n1` NVIDIA GeForce RTX 5090 (`sm_120`, 32 GiB, Slurm `--partition=main --gres=gpu:5090:1`,
CUDA 12.9, `sccache 0.16.0`, `OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4`),
`paper-water96` (`ωB97M-V/def2-SVP` Direct FP64, `PreparedBatch([step7], warm_start=True)` ->
`execute([step8_coords], properties=("energy", "forces"))`, `max_disp = 0.038 bohr`):

| Configuration | Cold `step 7` E+F (s) | Cold Focks / SCF VV10 sweeps | Moved `step 8` E+F (s) | Moved Focks / SCF VV10 sweeps | Moved `stationary_force` (s) |
| --- | ---: | --- | ---: | --- | ---: |
| Unmodified baseline (`master`) | 159.623 | 12 / 5 | 139.238 | 9 / 4 | 32.140 |
| Baseline + `RMS_HANDOFF=0` ablation | 128.076 (-19.8%) | 15 / 3 (+1 hit) | 120.066 (-13.8%) | 9 / 3 | 32.14 |
| Candidate (`parallel-packet` rollback) | 131.959 (-17.3%) | 15 / 3 (+1 hit) | 123.655 (-11.2%) | 9 / 3 | 31.025 |
| **Candidate default (both changes)** | **129.723 (-18.7%)** | **15 / 3 (+1 hit)** | **120.935 (-13.1%)** | **9 / 3** | **30.410 (-5.4%)** |

Independent GPU4PySCF 1.9.0 Direct oracle parity at moved `step 8` (identical across baseline,
candidate default, and rollback):
- `|dE| / atom`: `4.52e-7 Eh` (gate `<= 1e-5 Eh`)
- `max|dF|`: `1.11e-5 Eh/bohr` (gate `<= 1e-4 Eh/bohr`)
- `RMS|dF|`: `4.86e-6 Eh/bohr` (gate `<= 3e-5 Eh/bohr`)

Same-binary paired comparison (`Candidate default` vs `GENERATIVEQC_VV10_PAIR_SCHEDULE=parallel-packet`):
- Cold `step 7`: `129.723 s` vs `131.959 s` (`-2.236 s`, `-1.7%`)
- Moved `step 8`: `120.935 s` vs `123.655 s` (`-2.720 s`, `-2.2%`), with `stationary_force`
  `30.410 s` vs `31.025 s` (`-0.615 s`, `-2.0%`; vs unmodified baseline `32.140 s`, `-1.730 s`, `-5.4%`)
  and `nonlocal_pair_features` (3 sweeps) `50.042 s` vs `51.747 s` (`-1.705 s`, `-3.3%`).

Qualification tests passed:
- Host: `tests/python/test_nonlocal_bilateral_pair_codegen.py`, `tests/python/test_application_precision_admission.py`,
  `tools/check_compiler_structure.py` (686 modules, 0 errors), `tools/check_electronic_structure_boundaries.py` (0 errors).
- Real RTX 5090 CUDA: `tests/python/test_native_stationary_nonlocal_reuse_cuda.py` (7/7 passed against
  live GPU4PySCF oracle) and `tests/python/test_nonlocal_pair_admission_cuda.py -k "packet-scf"`
  (412/412 passed) covering both `Geometry=false` and `Geometry=true` strict shared-reciprocal kernels.
- Compiler cache (`sccache 0.16.0`): `71,469 -> 71,595` hits, `0` timeouts, `0` write errors.

## Consequences

- Both cold and moved-geometry `ωB97M-V` Direct FP64 endpoints cut 1–2 full SCF VV10 pair sweeps
  and run stationary VV10 force sweeps on the strict shared-reciprocal TensorIR kernel with zero
  precision loss and minimal maintenance surface.
- `GENERATIVEQC_VV10_PAIR_SCHEDULE=parallel-packet` continues to provide an immediate rollback for
  the strict packet kernel.

## Revisit when

- Revisit moving-geometry ERI reuse only if a future algorithm provides exact coordinate-localized
  partial-geometry updates (e.g., QM/MM or constrained-subsystem updates where a strict subset of
  atoms moves) with explicit shell-pair invalidation proofs.
- Revisit on SM90 SXM5 hardware if `#3181` resumes full SM90 cold-3 benchmark publication.

## References

- Issue #3177
- `.agents/notes/implemented/performance/2026-11-06-vv10-provisional-rms-handoff.md`
- `.agents/notes/implemented/performance/2026-11-06-vv10-scf-shared-reciprocal.md`
- `src/dft/application_precision.hpp`, `src/dft/cuda_ks.cpp`
- `tools/generate_nonlocal_pair_native.py`, `python/generativeqc_compiler/method/nonlocal_pair_cuda.py`,
  `src/dft/nonlocal_correlation/vv10_runtime_cuda.cu`
