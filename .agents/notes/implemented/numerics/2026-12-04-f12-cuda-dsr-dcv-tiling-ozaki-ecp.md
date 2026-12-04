# CUDA ΔSR/ΔCV Drivers, Budget-Adaptive F12 Row Tiling, Stack Reclamation, Ozaki-4 Gate, and Strided ECP Workers (#3531)

## Context

Tracking issue `#3532` (child `#3531`) addresses five GPU/host performance and memory-bound bottlenecks observed on larger 5–8 heavy-atom F12 focal runs (`ha-[T,Q]-F12`), adapted cleanly to the native `#2227` / `#3514–#3519` C++/CUDA runtime owners:

## Decisions & Invariants

1. **Device-resident CUDA `ΔCV` & `ΔSR` with budgeted 4 MiB cuBLAS pools & resident MINRES CPHF (`src/response/resident_minres.hpp`, `src/posthf/f12_corrections.{hpp,cpp}`, `src/posthf/f12_corrections_cuda.cu`)**:
   - Implemented Paige-Saunders preconditioned MINRES (`solve_minres_resident`, `kMinresVectorSlots = 9`, diagonal inverse gap preconditioner with `gap_floor = 1e-2`, `rtol = 1e-12`, explicit post-solve `minres_true_residual <= 1e-9 * max(1, ||b||_2)`) directly on `#2227`'s method-neutral `ResidentKrylovBackend`.
   - `f12_corrections_cuda.cu` executes DF-RHF J/K builds, batched MO transforms, MP2 pair contractions, and device-resident MINRES CPHF using pure cuBLAS (`Ddgmm`, `Dgemv`, `Dgemm`, `DgemmStridedBatched`, `Ddot`, `Dnrm2`, `Daxpy`, `Dscal`, `Dcopy`) with `CudaContractionContext::kOptionalWorkspaceBytes` (4 MiB workspace pool) and `CudaStackGrowthScope`, requiring zero handwritten scientific `__global__` kernels (`role = "runtime"`).
   - `ΔSR` supports retained `X2c1eState` reuse (`options.retained_x2c_state`) and warm-starts the spin-free X2C-1e/DLU-X2C-1e DF-RHF solve from the converged NR density (with safe cold fallback). Device OOM (`cudaErrorMemoryAllocation` / `CUBLAS_STATUS_ALLOC_FAILED`) falls back cleanly to the exact CPU driver.

2. **Per-thread CUDA stack reclamation & 4 MiB cuBLAS workspace pool (`src/scf/fock_prepared.cpp`, `src/posthf/f12_molecular_cuda.cu`)**:
   - Reused `#2227`'s existing context-ID-keyed `runtime::CudaStackGrowthScope` (`src/runtime/cuda_stack_lease.hpp`) around `build_cuda_one_electron_integrals(..., include_derivatives=true)` and `compute_molecular_df_mp2_f12_cuda_device`, reclaiming transient Dual-kernel stack backing without lowering active `CudaStackLease` floors.
   - Switched `f12_molecular_cuda.cu` from 0-byte cuBLAS workspace to `CudaContractionContext::kOptionalWorkspaceBytes` (4 MiB).

3. **Hard `host_budget_mib` adaptive auxiliary row tiling (`src/posthf/f12_molecular.{hpp,cpp}`)**:
   - Added whole-shell auxiliary tile planning with a 4/5 headroom ceiling and typed `HostBudgetCapacityError` (`GENERATIVEQC_STATUS_OUT_OF_MEMORY`) raised before panel allocation when even one widest auxiliary shell tile cannot fit.
   - Untiled runs incur zero overhead; tiled runs compute 2-center auxiliary metrics via a 1-shell orbital proxy and stream both forward MO transforms and weighted nuclear-derivative pullbacks by auxiliary shell tiles, preserving machine-precision E+F parity.

4. **Condition-gated Ozaki-4 full-rank CABS overlap cotangent (`src/posthf/f12_molecular.{hpp,cpp}`)**:
   - Added `cabs_overlap_cotangent_needs_ozaki_cpu` and `compute_full_rank_cabs_overlap_cotangent_cpu` with explicit `col_norm > 2.0e3` and `cond(S_oo) > 1.0e6` thresholds. Well-conditioned full-rank complements take the direct FP64 BLAS formula `-sym(O bar_C C^T) - 0.5 C sym(C^T bar_C) C^T`; ill-conditioned diffuse frames dispatch to compensated double-double arithmetic.

5. **Deterministic fixed-stride CPU ECP workers & zero-local-channel guard (`src/integrals/ecp_workers.hpp`, `src/integrals/ecp.cpp`, `python/generativeqc_compiler/integral/ecp_projector.py`)**:
   - Partitioned CPU ECP radial layers with deterministic fixed-stride interleaving (`tid, tid + nthreads, ...`) and independent per-thread accumulators reduced in ascending `tid` order for bitwise determinism.
   - Added `if (potential[0] != 0)` guard in `ecp_contract_potentials` so zero-local-channel scalar ECPs (Stuttgart Br/I MDF) skip the local angular loop with zero numerical change.
