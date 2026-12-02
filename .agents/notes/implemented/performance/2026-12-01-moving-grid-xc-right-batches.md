# Batch the moving-grid XC pullback across right directions

Status: implemented
Date: 2026-12-01

## Problem

A dense stationary Hessian solves CPKS one right direction at a time. The
moving-grid RHS and the solved density produce a right point covector and four
right AO jets. The Cartesian column path already reuses resident order-three
spatial AO jets and consumes all left rows of that right column. Its affine
adjoint build nevertheless visited each 4,096-point tile for every right
direction. The four cotangents of mixed AO motion depend only on the reference
AO values, density and point covector. The fused schedule also rebuilt the
same ordered ground-density products. The restricted point Jacobian can
already be cached by the existing point-linearization lease. Its exceptional
points retain the production directional evaluator.

On H100 at `74545034a`, the 24151 profile reported 2,025 logical mixed grid
contractions and approximately 1,862 launches per principal affine adjoint
kernel. The 946 profile reported approximately 1,200 launches per family in
its captured workload. The profiles also showed repeated input validation
kernels inside physical Fock maps. The right Fock potential reducer belongs to
the RHS and induced Fock path and is timed separately from the mixed pullback.

## Decision

The dense restricted Direct B3LYP path at 65–96 AOs and with the existing
explicit wide lease can reserve a four-column workspace. It tries smaller
widths down to two using the slack after ordinary grid and aggregate device
admission. An allocation refusal, a one-short arena or an unavailable full
Cartesian geometry column retains one-direction execution. A repair-exhaustion
retry continues to use the incumbent per-action geometry route. A standalone
HVP keeps the one-direction schedule.

Keep CPKS and its residual check in the existing right-direction order.
After each solved density has produced its point covector, move its AO
tangent, density tangent, point covector and mixed weights into that wave's
slots. Snapshot the remaining private Hessian components before the next
direction reuses their slots. Each affine stage uses right lanes with
independent scratch. It publishes invariant mixed-AO cotangents once per
dense attempt. The fused schedule retains its original ordered ground-density
products once and launches the varying cotangents together. The final
Cartesian contraction shares the left AO incidence and spatial derivative
loads across right lanes. Right-specific point covectors, moving weights and
mixed AO motion remain lane-specific.

Generated tables retain each independent FP64 AO reduction's input order.
The affine emitter interleaves independent reductions with the same inner
extent so the compiler can reuse loads. Each sum and its epilogue retain the
original term order and finite gates. The Cartesian contraction preserves AO
and point visit order, per-entry additions and both reduction trees. Dense
assembly still uses the original generated expression and physical checks.
Private batch failure reaches the dense audit before external publication.
The invariant cache carries its producer status until the dense attempt ends.

Within a generated input set, one bounds-checked launch scans the original
operands. Disjoint generated output panels publish together after the finite
gate. Overlapping publication retains the legacy stream order. Single-output
maps still require the gated publication step. The input scans cover the
same extents and the original symmetry checks still run.

## Invariants and evidence

- Retain FP64, admission and numerical bounds, existing grid point and Becke
  policies, and transactional Hessian publication. Preserve logical counts.
  A full 946 Hessian still owes 576 mixed contractions and 24151 owes 2,025.
- The Cartesian grid probe checks all left rows for five right directions in
  two waves against the streamed column. It covers affine and fused s/p/d
  cases, short capacity, a nonfinite lane, and recovery. Coincident AO centers
  use supplied finite measure jets. The independent physical Becke fixture
  continues to reject exact nuclear coincidence.
- At width four, the affine plan predicts 600 → 150 directional launches per
  tile family for 946 (25 point tiles), and 1,890 → 504 for 24151 (42 tiles).
  The invariant-only nodes run once per tile, giving 25 and 42 launches per
  dense attempt. These are schedule counts for one full Hessian. Actual Nsight
  counts depend on the captured range and admitted route. The fused case
  uses 6 or 12 right-lane launches plus its one shared producer.
- Run untraced matched endpoints and a separate Nsight capture. Compare the
  complete mixed-feature family, including ordered AO products, retained
  affine launches, and explicit staging costs. The 2× gate applies to
  corresponding kernel-family time. Treat four-lane launch savings as a
  scheduling result. Per-lane arithmetic and data movement still cost time.
- The implementation was generated locally without a CUDA library build.
  Real-device Hessian equality, launch counts, and elapsed time remain pending.

## H100 verification

Configure Release SM90 builds of `74545034a`, the worktree base `079cca768`,
and E4 with the same HORM Hessian inventory, `b3lyp_rks` stationary closure,
and verified compiler-cache launchers. Select
`GENERATIVEQC_ENABLE_HESSIAN_AOT_LEAVES=ON` and
`GENERATIVEQC_BUILD_TESTS=ON`.

```bash
cmake --build "$BUILD" --target generativeqc generativeqc_hessian_aot \
  generativeqc_stationary_force_manifest \
  generativeqc_cuda_grid_geometry_probe generativeqc_cuda_wb97mv_grid_probe \
  generativeqc_ks_wb97mv_grid_probe generativeqc_ks_wb97mv_hessian_probe \
  generativeqc_cuda_cpks_probe

export PYTHONPATH="$PWD/python:$PWD"
export GENERATIVEQC_LIBRARY="$BUILD/libgenerativeqc.so"
export GENERATIVEQC_CUDA_GRID_GEOMETRY_PROBE="$BUILD/generativeqc_cuda_grid_geometry_probe"
export GENERATIVEQC_CUDA_WB97MV_GRID_PROBE="$BUILD/generativeqc_cuda_wb97mv_grid_probe"
export GENERATIVEQC_KS_WB97MV_GRID_PROBE="$BUILD/generativeqc_ks_wb97mv_grid_probe"
export GENERATIVEQC_KS_WB97MV_HESSIAN_PROBE="$BUILD/generativeqc_ks_wb97mv_hessian_probe"
export GENERATIVEQC_CUDA_CPKS_PROBE="$BUILD/generativeqc_cuda_cpks_probe"
export GENERATIVEQC_WB97MV_HESSIAN_CUDA_TEST=1
python -m pytest -q \
  tests/python/test_native_grid_geometry.py \
  tests/python/test_wb97mv_nuclear_grid.py \
  tests/python/test_wb97mv_native_grid.py \
  tests/python/test_wb97mv_native_fock.py \
  tests/python/test_wb97mv_fock_lifetime.py \
  tests/python/test_ks_cpks.py \
  tests/python/test_semilocal_cartesian_hessian_cuda.py \
  tests/python/test_native_hessian_budget.py
```

Run the device tests inside the finite H100 allocation. Pin a build and
worktree per arm, record the library and input SHA-256s, and use the retained
HORM driver `horm-work/gpu-dev/gqc_hessian.py` with the same pair of sample
NPZ files and basis libraries as the profiling receipt. For each sample run
`--ids "$id,$id" --mode direct --method b3lyp-rks --representation spherical
--grid-level 3 --grid-gib 32 --integral-gib 16 --device-gib 64` in paired fresh
processes on the same device, alternating arm order. Compare each cold and
warm `H-<id>-call<index>.npy` pair before any repair or postprocessing. Require
finite FP64 matrices of shape 24×24 and 45×45, and
`max(abs(H_e4 - H_master)) <= 1e-12` Eh/bohr². Report byte equality, the
maximum-difference coordinate, raw asymmetry and translation residuals. Check
CPKS convergence, unchanged logical grid counts, induced Fock actions and
the other matched work receipts. Use a separate Nsight run to distinguish
`hessian_grid_mixed_batch`, the `panel_io` variants and the retained
`reduce_grid_potential_tile` work. Collect untraced SCF plus Hessian wall time
separately.

## H100 evidence

One H100 80GB, B3LYP/6-31G* spherical, Direct FP64, Treutler level 3, explicit
wide lease, warm SCF + Hessian, paired fresh processes in alternating order:

| base | 946 (8 atoms) | 24151 (15 atoms) |
| --- | ---: | ---: |
| master `9d0b83c23` → this change | 12.01–12.02 → 10.98–11.54 s | 30.03–30.09 → 26.34–27.42 s |
| master `74545034a` → this change | 18.76–18.80 → 17.70–17.80 s | 51.55–51.59 → 47.42–47.54 s |

- Raw Hessians differ from master by at most `1.7e-13 Eh/bohr^2`. They are not
  byte-identical.
- `grid_mixed_contractions` stays 576 and 2025, and the other work counters
  are identical.
- The grid-geometry tests (67 passed), the dense semilocal and budget Hessian
  regressions (8 passed) and the factored-admission probe pass on the newer
  base.
- With full-, long- and short-range radials, the J/K and AOT suites fail
  exactly the four tests that master fails.

## References

- `docs/developer/dft_hessian.md`
- `docs/maintainer/performance_engineering.md`
- `2026-11-29-hessian-wide-lease-factored-admission.md`
- `2026-11-30-cartesian-hessian-repair-retry.md`
- `2026-11-29-hessian-exact-jk-multi-right.md` (#3368)
