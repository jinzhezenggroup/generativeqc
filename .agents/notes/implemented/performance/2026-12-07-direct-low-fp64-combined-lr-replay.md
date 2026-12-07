# Decision: Retain Exact Canonical Combined Full/LR Exchange Values for Low-FP64 Direct RSH

Status: implemented
Date: 2026-12-07

## Problem

On low-FP64-throughput GPUs (`compute_capability_major >= 8 && fp32_fp64_ratio > 2`, e.g., RTX 5090 `sm_120`, ~1.6 TFLOPS FP64 vs 1.79 TB/s GDDR7), exact Direct range-separated hybrid RKS (e.g., ωB97X/6-31G(d)) recomputed both full-range K (`generated_sm120_*_shell_class_fock_rhf_*streaming_kernel`, `~3.6 s` per singlepoint on `C6H12O/rxn5941:9`) and long-range erf K (`direct_rys_value_*_lr_kernel`, `~3.0 s` per singlepoint) on every SCF iteration (~14 iterations), whereas pure Coulomb (`md_j_engine_potential`) took only `0.16 s` total. Because RTX 5090's bandwidth-to-FP64-FLOP ratio is ~20x higher than H100's, recomputing ERIs across 12–14 SCF iterations is severely FP64-compute-bound while replaying canonical GPU-resident ERIs is fast (`~13 ms` per build).

## Decision

Extended `CudaKsPlan::Impl::prepare_phase_source` in `src/dft/cuda_ks.cpp` to admit exact canonical combined full/LR exchange residency (`DirectJkExchangeCombination`) on low-FP64 GPUs (`compute_capability_major >= 8 && fp32_fp64_ratio > 2`) for cold, strict-FP64, spherical, all-electron, `maximum_angular <= 2`, `direct_nbf <= 256`, `npoint >= 65536`, non-VV10, unconstrained exact Direct RSH solves:

1. Quotes complete GPU-resident capacity after reserving `following_force_device_bytes + 256 MiB` and respects `runtime::device_resource_available(device)` (no host/disk spill).
2. Builds the single coefficient-bound combined `alpha * ERI_full + beta * ERI_lr` canonical tensor once per cold solve (`combine_source_requested = true` by default on `cache_direct_lr`, overridable via `GENERATIVEQC_KS_COMBINED_RANGE_SOURCE=0`). During SCF, primary Fock executes pure Coulomb (`md_j_engine_potential`) and range Fock replays the combined exchange once per iteration.
3. Calls `prepare_phase_source` before `prepare_geometry_lr`, so capacity refusal or explicit `GENERATIVEQC_KS_RANGE_RESIDENT_VALUES=0` cleanly falls back to geometry-only Rys recomputation (`prepare_geometry_lr`).
4. Retires the lease in `prepare_force_memory` when force memory pressure requires it.
5. Full-rate FP64 devices (`fp32_fp64_ratio <= 2`, e.g., H100) retain their existing geometry-only Rys recomputation policy unchanged.

## Rejected alternatives

- **LR-only retained replay without combining full-range K (`GENERATIVEQC_KS_COMBINED_RANGE_SOURCE=0`)**: on RTX 5090 `C6H12O/rxn5941:9` L3 Direct, LR-only replay still pays `~3.6 s` of full-range K recomputation per singlepoint, whereas combined full+LR replay cuts total standalone singlepoint time from `10.638 s` to `4.495 s` (`2.366x` vs `origin/master` `3b8432d655`) with `dE <= 3.98e-13 Eh`, `dF <= 6.20e-13 Eh/Bohr` vs baseline and the exact same retained ERI storage footprint.

## Invariants

- Strict FP64 canonical ERIs with unchanged screening tolerance; no precision or screening relaxation.
- Explicit `GENERATIVEQC_KS_RANGE_RESIDENT_VALUES=0` restores geometry-only Rys recomputation; explicit `GENERATIVEQC_KS_COMBINED_RANGE_SOURCE=0` selects LR-only replay.
- Capacity refusal never fails the solve; it falls back cleanly to `prepare_geometry_lr`.
- Full-rate FP64 devices (`fp32_fp64_ratio <= 2`) are unaffected.

## Evidence

- Source-matched cold alternating RTX 5090 benchmark vs `origin/master` (`3b8432d655`) and independent GPU4PySCF 1.9.3 accuracy verification (`dE <= 1.53e-10 Eh`, `dF <= 4.73e-6 Eh/Bohr`) recorded in the PR body, plus fallback verification under `GENERATIVEQC_KS_RANGE_RESIDENT_VALUES=0`.

## Consequences

- Delivers `1.90x–2.61x` standalone complete-endpoint speedup on exact Direct RSH energy+forces on RTX 5090 (`5.369 s -> 2.054 s` on `rxn0834:0` L3 Direct; `10.638 s -> 4.495 s` on `rxn5941:9` L3 Direct) with bounded VRAM reservation and automatic force-memory retirement.

## Revisit when

- If full-rate FP64 GPUs also benefit from combined full+LR canonical replay at larger `direct_nbf` or higher iteration counts after independent qualification.

## References

- `src/dft/cuda_ks.cpp`
- `src/scf/cuda/direct_jk_source_lease.cpp`
