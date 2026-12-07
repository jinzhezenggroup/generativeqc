# Decision: Retain Single-Tile 4-Jet FP64 AO Panels and Enlarge Low-FP64 XC Tiles

Status: implemented
Date: 2026-12-07

## Problem

On high-SM, low-FP64-throughput CUDA GPUs (`compute_capability_major >= 8 && fp32_fp64_ratio > 2`, e.g., RTX 5090 `sm_120` with 170 SMs), compact gradient-bearing RKS workloads (60–256 AOs, 65k–1M grid points) suffered two avoidable overheads:

1. `compact_gradient_scf_tile` rejected low-FP64 devices, leaving SCF XC tiles at `1024` points (only 8 blocks of 128 threads for point evaluation across 170 SMs) and force XC tiles at `1024` points. On `C6H12O/rxn5941:9` ωB97X/6-31G(d), point evaluation alone consumed `414 ms` (L3) / `~1,120 ms` (L5).
2. `CudaXcPlan::prepare_resident_ao` required `point_batch_arena_` and `cuda_ks.cpp` restricted it to fitted pure-GGA grids (`>= 512k` points). Consequently, hybrid/RSH RKS recomputed 4-jet FP64 AO values (`ao_radial_kernel_4`) on every SCF iteration (`158 ms` L3 / `409 ms` L5), even though the complete active-AO table fits in `<100 MB` (<12.5% of free VRAM).

## Decision

1. **Enlarge compact SCF and matched automatic force XC tiles on low-FP64 GPUs (`ks_tile_policy.hpp`, `dft_method.cpp`)**:
   - Extended `compact_gradient_scf_tile` for `compute_major >= 8 && fp32_fp64_ratio > 2`, `!requires_tau`, `nao <= 256`, `65536 <= points <= 1048576` to select up to `16384` points (stepping down `16384 -> 8192 -> 4096 -> 2048 -> 1024` within the same `1 GiB` advisory headroom reserve).
   - Matched `options_.xc_force_tile_points` to the enlarged SCF tile when force tiling is automatic on low-FP64 devices. Full-rate FP64 devices (`fp32_fp64_ratio <= 2`) keep their existing `nao <= 128`, max `4096` SCF policy unchanged.
2. **Retain 4-jet FP64 AO panels for single-tile local-AO RKS with explicit force-memory retirement (`cuda_xc.hpp`, `cuda_xc.cpp`, `cuda_ks.cpp`)**:
   - Allowed `CudaXcPlan::prepare_resident_ao` without `point_batch_arena_` for strict FP64 local-AO 4-jet RKS (`nao <= 256`, `npoint >= 65536`, `work_jets == 1`, unconstrained, `max_iterations >= 4`), bounded by the existing `available / 8` and `6 GiB` ceilings and OOM-safe fallback.
   - Added `CudaXcPlan::retire_resident_ao()` and integrated it into `CudaKsPlan::prepare_force_memory` so resident AO storage is cleanly retired under force memory pressure after draining the SCF stream.

## Rejected alternatives

- **Enabling `point_batch_arena_` for 16384-point tiles**: unnecessary when the tile itself already holds 16,384 points, and would duplicate scratch buffers.

## Invariants

- Resident AO panels are bit-identical to per-iteration `ao_radial_kernel_4` evaluation and remain subject to the `available / 8` cap, `cudaErrorMemoryAllocation` fallback, and force-memory retirement in `prepare_force_memory`.
- Explicit user/budget tile overrides and full-rate FP64 device policies remain unchanged.

## Evidence

- `tests/python/test_ks_tile_policy.py`: compile-time `static_assert` coverage of low-FP64 tile step-down (`16384 -> 1024`), `nao = 130` admission, `nao = 257` / `major = 7` / `requires_tau` rejections, and full-rate FP64 invariance.
- Source-matched cold alternating RTX 5090 benchmark vs `origin/master` and GPU4PySCF 1.9.3 accuracy verification recorded in the PR body.

## Consequences

- Cuts XC point evaluation (`range_4000a_point_provider`) by `>12x` (`414 ms -> 33 ms` L3, `~1,120 ms -> 84 ms` L5) and `ao_radial_kernel_4` by `~7x` (`158 ms -> 21 ms` L3, `409 ms -> 56 ms` L5) on RTX 5090 with zero numerical change.

## Revisit when

- If meta-GGA (`work_jets == 4` / `requires_tau == true`) low-FP64 workloads also show point-launch saturation benefits after independent memory/endpoint qualification.

## References

- `src/dft/ks_tile_policy.hpp`
- `src/methods/dft_method.cpp`
- `src/dft/cuda_xc.hpp`
- `src/dft/cuda_xc.cpp`
- `src/dft/cuda_ks.cpp`
