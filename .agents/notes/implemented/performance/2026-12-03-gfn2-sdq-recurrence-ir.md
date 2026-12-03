# Decision: Lower GFN2 S/D/Q CPU and CUDA Primitives from Shared Recurrence IR

Status: implemented
Date: 2026-12-03

## Problem

`python/generativeqc_compiler/integral/gfn2_sdq_cpu.py` previously emitted two
symbolically unrolled scalar DAG headers across all 100 `s/p/d` Cartesian pairs:

- `generated_gfn2_sdq_native.hpp`: **61,000 lines (2.34 MB)** for CPU primitive
  and shell-block evaluators.
- `generated_gfn2_sdq_cuda.cuh`: **39,000 lines (1.51 MB)** for CUDA device
  primitive evaluators.

The unrolled headers inflated compile time, binary size, and CUDA constant
memory (`8,424 B` in `cmem[2]`) and register pressure (`122` registers per
thread).

## Decision

Replace both unrolled scalar DAG emitters with compact 1D Obara--Saika tables
generated from the shared typed Recurrence IR (`gfn2_sdq_recurrence.py` lowered
through `recurrence_cpp.py`):

- Compute 1D overlap tables `s[3][3][6]` once per axis (`fill_sdq_overlap_1d`)
  and contract the 10 `(S, D_x..z, Q_xx..zz)` components via the exact
  multilinear origin-at-ket formula (`_sdq_10_stmts`).
- Compute 1D ket-center derivative tables `ds[3][3][5]` (`fill_sdq_deriv_1d`) by
  differentiating the 1D Obara--Saika recurrence and Gaussian prefactor directly
  with respect to the ket coordinate $B$, using the bounded ratios
  `alpha_over_p = bra_alpha / p`, `beta_over_p = ket_alpha / p`, and the
  overflow-safe reduced exponent `reduced = bra_alpha * beta_over_p`.
- Preserve identical primitive and CPU shell-block public ABIs, single Gaussian
  prefactor evaluation per CPU shell block, and bit-identical primitive vs.
  shell-block outputs on CPU (while CUDA emits `shell_blocks=False` device
  primitives only, validated separately against the incumbent CUDA DAG).
- Fail closed in `recurrence_cpp.py` when any `StaticIntTable` entry is negative
  rather than silently emitting `-1U` into an `unsigned` array.

## Rejected alternatives

- **Ket raising/lowering derivative identity `ds[a][k] = 2*beta*s[a][k+1] - k*s[a][k-1]`**:
  Rejected because (1) forming `2 * ket_alpha` overflows to `inf` when
  `ket_alpha = 0x1p+1023`, producing `inf * 0 = NaN` on coincident s--s pairs,
  and (2) when `bra_alpha << ket_alpha` (e.g., `2^-95` vs `2^-40` on coincident
  s--px), `2*beta/(2*p) - 1 = beta/p - 1` cancels to exact zero instead of
  retaining `-bra_alpha / p`.
- **Handwritten C++/CUDA header template strings**: Rejected to keep scientific
  recurrence math in the shared inspectable Recurrence IR and math-free C++
  emitter.

## Invariants

- Exact public CPU/CUDA ABIs (`Gfn2SdqPrimitive`, `evaluate_gfn2_*_primitive`,
  and CPU `evaluate_gfn2_*_shell_block`) with bit-identical primitive vs.
  shell-block results on CPU.
- One `exp()` and one `pow()` call per shell-block evaluator.
- Finite zero gradients on near-`DBL_MAX` coincident pairs and full relative
  accuracy (`rtol <= 1e-12`) on extreme exponent ratios (`bra_alpha << ket_alpha`).
- Exact Gauss--Hermite quadrature parity across all 100 `s/p/d` pairs (`rtol <= 3e-12`
  for values, `rtol <= 2e-7` against central-difference quadrature gradients).

## Evidence

- Header size: `generated_gfn2_sdq_native.hpp` shrunk from `61,000 lines (2.34 MB)`
  to `~1,450 lines (~78 KB)`; `generated_gfn2_sdq_cuda.cuh` shrunk from
  `39,000 lines (1.51 MB)` to `~540 lines (~26 KB)`.
- Real NVIDIA GeForce RTX 5090 (`sm_89`, `20,000 x 100` `s/p/d` pairs) A/B
  benchmark: nvcc compile `4.38 s -> 1.43 s` (3.1x faster), registers
  `122 -> 98`, `cmem[2]` `8,424 B -> 176 B`, kernel wall time
  `1,621.6 ms -> 346.6 ms` (4.68x faster), `max_abs = max_rel = 2.220e-16`
  across all 4,000 outputs.
- Regression suite `tests/python/test_gfn2_sdq_cpu_codegen.py` covering all 100
  Cartesian pairs against 5-point Gauss--Hermite quadrature, extreme exponent
  overflow (`ket_alpha = 0x1p+1023`), extreme exponent-ratio cancellation
  (`bra_alpha = 2^-95, ket_alpha = 2^-40`), and negative `StaticIntTable`
  rejection.

## Consequences

- Smaller generated artifacts and faster CPU/CUDA builds with improved GPU
  occupancy and zero numerical regressions on extreme exponent regimes.

## Revisit when

- If GFN2 primitives are extended beyond `d` shells (`angular > 2`), parameterize
  the `(3, 6)` / `(3, 5)` table bounds in `gfn2_sdq_recurrence.py` by
  `max_angular`.

## References

- PR #3499
- `python/generativeqc_compiler/integral/gfn2_sdq_recurrence.py`
- `python/generativeqc_compiler/integral/gfn2_sdq_cpu.py`
- `python/generativeqc_compiler/integral/recurrence_cpp.py`
- `tests/python/test_gfn2_sdq_cpu_codegen.py`
