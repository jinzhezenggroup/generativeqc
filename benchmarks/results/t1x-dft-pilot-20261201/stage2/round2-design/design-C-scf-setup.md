# Design C: SCF setup, per-build overhead, resident AO and build count (CUDA RKS ωB97X)

Revision: master checkout `src-master`, detached at `12b414de5`. All paths are relative to that checkout.
This is read-only analysis: no build, run or test was done.

Tags used throughout:
- **[V]**: verified by reading the cited code.
- **[I]**: inference, usually a timing estimate. No per-kernel millisecond figure in this report was measured.
- **[bitwise]**: the change keeps every floating-point operation and its order, so results should be bit-identical.
- **[reorder]**: the change alters a summation or rounding order. It needs explicit sign-off under the no-numerics rule.
- **[trajectory]**: the change alters proposals or the SCF path. It is excluded under the brief and listed only for diagnosis.

**Path aliases.** Bare filenames below expand as follows:
- `cuda_ks.cpp`, `cuda_xc.cpp`, `cuda_xc.hpp`, `cuda_xc_kernels.cuh`, `cuda_ks_kernels.cu`, `cuda_quadrature.cu`, `grid_spatial_order.hpp`, `ks_tile_policy.hpp`, `cuda_ks_diis_policy.hpp`, `cuda_ks_precision.hpp`, `mixed_precision_warmup.hpp`, `ks_stopping_policy.hpp` → `src/dft/…`
- `dft_method.cpp`, `dft_method_preparation.cpp`, `dft_method_preparation.hpp` → `src/methods/…`
- `scf_diis_kernels.cu`, `scf_diis_kernels.hpp`, `eigensolver.cpp`, `eigensolver_types.hpp`, `matrix_library.cpp`, `matrix_library.hpp`, `structured_matrix.cu` → `src/scf/cuda/…`
- `fock_prepared.cpp`, `preliminary_guess.cpp`, `types.hpp`, `default_controls.hpp`, `convergence_limits.hpp` → `src/scf/…`
- `huckel.cpp` → `src/scf/initial_guess/…`
- `symmetric_eigen_provider.cpp` → `src/solver/cuda/…`
- `cuda_ring_gram.cuh`, `cuda_ring_gram_staging.cuh` → `src/tensor/…`
- `cuda_component_trace.cpp` → `src/runtime/…`
- `c_api_batch.cpp` → `src/api/…`

**Not opened.** Section 2 names these stages but does not analyse their internals:
- `create_cuda_direct_jk_plan` (Schwarz and pair lists);
- the DF integral source, metric factorization and J/K plan;
- `CudaXcPlan::prepare_density` and `prepare_potential` provider setup;
- force and stationary setup;
- any JIT or module loading.

---

## 0. Which code path this workload takes

Every later attribution depends on this branch selection. All points below are [V].

- **ωB97X runs as an "automatic program".**
  - A range-point functional is refused unless `automatic_program` is non-null: `src/dft/cuda_ks.cpp:1718-1737`.
  - Automatic programs must be strict FP64 and device-fused: `src/dft/cuda_ks.cpp:1741-1758`.
  - The FP64 requirement makes the AUTO-only mixed stages unreachable: `budget_fock` and `fitted_xc_warmup` require `GENERATIVEQC_PRECISION_AUTO` (`src/dft/cuda_ks.cpp:1918-1947`, `1956`).
  - With an FP64 or unset mode, `resolve_cuda_ks_precision_schedule` sets every region strict (`automatic` is false at `src/dft/cuda_ks_precision.hpp:52`; regions at `74-110`). `precision_schedule.any_lower_precision()` is therefore false.
- **The legacy host-controlled loop is used.**
  - `device_chunk_mode` requires `!automatic_program` and a chunk width of 2: `src/dft/cuda_ks.cpp:3027-3033`.
  - The default chunk width is 1: `src/dft/cuda_ks.cpp:3119-3130`.
  - Every iteration therefore runs `enqueue_legacy` (`src/dft/cuda_ks.cpp:4209-4498`) and `finish_legacy` (`src/dft/cuda_ks.cpp:4500-5046`).
- **Basis representation.**
  - The DF arm of ωB97X refuses anything other than spherical shells up to d: `src/methods/dft_method.cpp:5080-5097`.
  - The Standard ωB97X stopping model requires a spherical basis, maximum angular momentum ≤ 2, and Becke partition order 3: `src/dft/cuda_ks.cpp:2101-2105`.
  - The brief's "Cartesian AOs" is read here as an AO count. Both arms are assumed spherical.
  - **If the Direct arm actually ran Cartesian 6-31G(d)**, `standard_wb97x_model` is false. `standard_convergence_active()` then fails (`src/dft/cuda_ks.cpp:961-973`), and the strict AO rule applies instead: RMS and maximum residual below `min(1e-9, density_tolerance)` (`src/dft/cuda_ks.cpp:984-989`). That would add many builds.
  - Check: the trace counter `physical_orbital_gradient_checks` is emitted once per build only when the orbital policy is active (`src/dft/cuda_ks.cpp:4393-4405`).
- **Stopping rule (defaults: E = 1e-9, D = 1e-5).**
  - Defaults are set in `src/scf/default_controls.hpp:13-14`.
  - The rule is `orbital_ks_converged`: ΔE < 1e-9 and ‖2F_vo‖ < √1e-9 (`src/dft/ks_stopping_policy.hpp:90-92`, `113-119`).
  - Every converged candidate then passes the canonical final-state probe (`src/dft/cuda_ks.cpp:4754-4756`), and the solve exits through `src/dft/cuda_ks.cpp:4911-4918`.
  - The final-closure branch (`src/dft/cuda_ks.cpp:4919-4928`) is never reached on acceptance, so there is no confirmation build.
- **Tile size.**
  - Every arm first gets 1024 from `automatic_ks_scf_tile` in the unconstrained, non-nonlocal case (`src/methods/dft_method.cpp:856-858`; `src/dft/ks_tile_policy.hpp:67-71`).
  - DF (fitted, at most 128 AOs, 65,536 to 2^20 points) then enters the `compact_fitted` block and gets `compact_fitted_scf_tile`. That is 4096 on an H100 with enough free memory (`src/methods/dft_method.cpp:869-898`; `src/dft/ks_tile_policy.hpp:33-51`).
  - The block at `dft_method.cpp:878` is DF-only here. Direct therefore keeps 1024, and the device-facts and `cudaMemGetInfo` calls inside that block (`879-893`) run only for DF.
  - This is the measured "4× more XC tiles" for Direct. The DF arm also falls back to 1024 above 128 AOs.
- **No resident range source.** `prepare_phase_source` returns early for range-corrected owners without device VV10 (`src/dft/cuda_ks.cpp:602-607`). The warm-energy rebase (`src/dft/cuda_ks.cpp:3443-3459`, `3499-3546`) is therefore never reached.
- **Occupied-orbital XC is on by default.**
  - `GENERATIVEQC_CUDA_KS_OCCUPIED_XC` is unset, so the feature is enabled: `src/dft/cuda_ks.cpp:400-403`.
  - It is admitted while the previous build's AO residual RMS exceeds 1e-4 (`src/dft/cuda_ks.cpp:3789-3801`). A GGA fits it when N_occ ≤ (active − 1)/2 (`src/dft/cuda_xc.hpp:141-151`).
  - These builds are provisional (Section 4).

---

## 1. Per-build overhead outside J, K and XC

### 1.1 What runs in each build

Each step below runs once per build in `enqueue_legacy`/`finish_legacy`. All steps are [V].

| Step | Code | Launches and transfers |
| --- | --- | --- |
| Fock assembly | `cuda_ks.cpp:4373-4376` (`cuda_ks_kernels.cu:361-369`) | 1 kernel |
| Physical residual FDS − SDF | `cuda_ks.cpp:4383-4388` | 4 GEMMs, 4 masked-copy kernels, 1 subtract kernel |
| Orbital gradient X^T R X (orbital policy) | `cuda_ks.cpp:4393-4405`; kernel `cuda_ks_kernels.cu:409-428` | 2 GEMMs, 2 copies, 1 kernel (one 256-thread block) |
| DIIS update and extrapolation | `cuda_ks.cpp:4440-4456` → `scf_diis_kernels.cu:453-488` | 1 kernel, **grid 1 × 32 threads** |
| Orthogonalize F_eff | `cuda_ks.cpp:4468-4469` | 2 GEMMs, 2 copies |
| Eigensolver | `cuda_ks.cpp:4470-4471` → `src/scf/cuda/eigensolver.cpp:162-182`, `199-241` | 1 sanitize kernel, then `cusolverDnXsyevd` |
| Back-transform | `cuda_ks.cpp:4472` | 1 GEMM, 1 copy |
| Density from C_occ | `cuda_ks.cpp:4477` → `structured_matrix.cu:178-187` (weighted Gram) | library product(s) |
| Energies, norms and errors | `cuda_ks.cpp:4479-4485` → `cuda_ks_kernels.cu:189-294`, `430-443` | 1 kernel, **one 256-thread block** |
| Readback | `cuda_ks.cpp:4514-4532` | 1 D2H of `Scalars` (~100 B) and **1 `cudaStreamSynchronize`** |
| Accept proposal | `cuda_ks.cpp:4968-4988` | 2 D2D copies (density ← proposal, warm_orbitals ← C) |

**Synchronizations.** There is exactly one host synchronization per build [V]. It is required by the host-controlled stopping logic.
- The convergence record is downloaded at `cuda_ks.cpp:4514-4532`. This is the brief's earlier pointer 4497-4531.
- Extra D2H copies happen only for mixed, incremental or VV10 counters, and none is active here (`cuda_ks.cpp:4516-4531`).

**Allocations.** There are none per build [V]. All buffers live in one arena partitioned at construction (`cuda_ks.cpp:196-283`).

**Eigensolver.**
- Dimensions above `kSmallEigensolverLimit = 16` use cuSOLVER `Xsyevd` in FP64 (`src/scf/cuda/eigensolver_types.hpp:26`, `eigensolver.cpp:77-122`, `symmetric_eigen_provider.cpp:67-80`).
- The workspace is queried once at construction (`eigensolver.cpp:94-109`). It is not queried again per call [V].
- Each call adds one sanitize kernel (`eigensolver.cpp:199-210`).
- A host workspace is queried and passed to cuSOLVER (`eigensolver.cpp:104`, `symmetric_eigen_provider.cpp:77-78`). Whether Xsyevd runs a host stage that blocks the CPU at about 100 AOs is not visible in source [I].

**Matrix products.**
- Every product goes through cuBLAS in pedantic math mode (`src/scf/cuda/matrix_library.cpp:58-83`; enabled for ≥ 17 AOs at `src/scf/cuda/matrix_library.hpp:42-44`).
- Because KS always passes the `enabled` mask, each product writes into `masked_matrix_output` and then launches a copy kernel (`matrix_library.cpp:243-254`, `159-168`).
- In legacy mode `enabled` is set to 1 by `reset_control` and never cleared (`cuda_ks_kernels.cu:60-70`; the only clearing write is in the device-chunk `advance_kernel` at `cuda_ks_kernels.cu:341`) [V]. **Every masked copy in legacy KS is therefore redundant.** There are 9 or more per build.

**The DIIS kernel is the clearest structural inefficiency** [V].
- Below 512 AOs, KS disables the Gram cache: `src/dft/cuda_ks_diis_policy.hpp:34-43` (line 38). With no cache, `raw_gram` is null (`cuda_ks.cpp:246-250`).
- The launch `launch_update_diis_kernel(1, 32, ...)` (`cuda_ks.cpp:4451-4454`) therefore instantiates `update_diis_kernel<false,false>` (`scf_diis_kernels.cu:486-487`). That is **one warp on one SM**, which:
  - recomputes the **full** count × count Gram matrix every build, one lane per (i, j) pair, each lane running a serial dot of length n² over global memory (`scf_diis_kernels.cu:285-336`, serial loop at `333-336`);
  - copies F and R into the history ring with 32 threads (`scf_diis_kernels.cu:233-236`);
  - extrapolates n² elements × count with 32 threads (`scf_diis_kernels.cu:439-450`).
- With history 8 (`src/scf/types.hpp:115`), a full window means 64 dots per build, 2 serial n²-length dots per lane, on a single SM.

**Other single-block kernels.**
- The diagnostics reduction (`cuda_ks_kernels.cu:438`) and the orbital-gradient reduction (`cuda_ks_kernels.cu:426`) are one block each.
- In the XC body, `accumulate_compensated_xc_totals<<<1,32>>>` runs per batch (`cuda_xc_kernels.cuh:357`, `382`). That is XC territory.

**Trace caveat** [V].
- When `GENERATIVEQC_DF_TRACE` or `GENERATIVEQC_DF_PROGRESS_TRACE` is set, every `TraceOperation` destructor calls `cudaEventSynchronize` (`src/runtime/cuda_component_trace.cpp:281-294`, line 286-287).
- `enqueue_legacy` ("ks_iteration"), `stage_xc` ("cuda_ks_xc_shared", `cuda_ks.cpp:3763`) and `finish_legacy` ("ks_finish") each open one. Traced runs therefore add about 2 extra host drains per build.
- If the 4.5 ms per-build figure came from a traced run, part of the GQC−GPU4PySCF gap is trace-induced idle time [I]. When tracing is off, the guard returns early at line 255 with no cost.

### 1.2 Changes that keep numerics bit-identical

| Item | Change | Tag | Expected saving per build |
| --- | --- | --- | --- |
| C1 | Admit the existing *ordered cached Gram* for KS below 512 AOs (`cuda_ks_diis_policy.hpp:38`). It refreshes only the new row with `generated::ordered_history_dot` (`src/tensor/cuda_ring_gram.cuh:38-63`). | [bitwise] | 0.05–0.3 ms [I] |
| C2 | For KS, route below 512 AOs to the wide branch: CTA-staged ordered row `pending_ordered_ring_gram` (`src/tensor/cuda_ring_gram_staging.cuh:22-70`) plus the 256-thread `WideVectors` update (`scf_diis_kernels.cu:501-513`). Make the `nbf >= 512` gate a KS parameter so HF is untouched. | [bitwise] | adds 0.05–0.3 ms [I] |
| D | In legacy mode, pass `active = nullptr` to `multiply_spin`, `multiply_matrix` and `build_density` (`cuda_ks.cpp:1004-1030`). This drops the copy kernel after each cuBLAS call. | [bitwise] | 0.03–0.1 ms [I] |
| E | Skip the `launch_sanitize_inactive_solver_input_kernel` when the mask is known all-ones in legacy mode (`eigensolver.cpp:199-210`). | [bitwise] | ≤ 0.01 ms [I] |

Why C1 and C2 are bitwise [V]:
- The incumbent dot is `dot += r_i[e]*r_j[e]` in element order from zero (`scf_diis_kernels.cu:333-336`).
- `ordered_history_dot` is the same loop, `value += left[e]*right[e]` (`tools/generate_scf_array_native.py:301-308`). The staged variant only carries `value` across tiles (`cuda_ring_gram_staging.cuh:51`).
- Both are compiled into the same translation unit (`src/scf/cuda/scf_diis_kernels.cu` includes both headers, lines 13-15), so the FMA contraction is identical. Products commute.
- The extrapolation uses the same `ordered_history_combination` in either schedule.
- The code states this intent: "Automatic promotion preserves the original scalar dot order" (`cuda_ks.cpp:1886-1891`).
- A bitwise A/B is still required before adoption.

**A/B without rebuilding** (C1 only, still one warp):
- `GENERATIVEQC_SCF_INCREMENTAL_DIIS_GRAM=1` selects the cache (`src/dft/cuda_ks_diis_policy.hpp:36-37`).
- `GENERATIVEQC_SCF_INCREMENTAL_DIIS_GRAM_REDUCTION=ordered` selects the ordered reducer (`scf_diis_kernels.cu:99-105`, `cuda_ks.cpp:1888-1891`).
- **Do not** set only the first variable. That selects the cooperative 256-thread tree reducer (`launch_diis_pending_gram`, `scf_diis_kernels.cu:137-156`), which is [reorder].
- The ordered launcher's host preflight accepts this call [V]. `validate_ordered_gram_launch` (`scf_diis_kernels.hpp:21-45`) requires `block.x == 32`, grid ≥ batch, and a cache distinct from the solve matrix. The KS call is `(1, 32)` with `raw_gram` as the cache and `gram` as the solve (`cuda_ks.cpp:4441-4444`), and `raw_gram` is allocated whenever the cache is on (`cuda_ks.cpp:247-248`).

**Excluded ideas, because they change numerics:**
- Computing FDS − SDF from one product and its transpose changes association, so SDF loses its own rounding [reorder].
- A Jacobi or custom eigensolver changes the eigenvectors [reorder].
- Re-partitioning the single-block diagnostic reductions [reorder]. Only a load-staging rewrite that keeps each thread's contiguous partition and the lane-0 merge order would be [bitwise].

**Can 4.5 ms reach about 2.5 ms?**
- Not from what is visible in code alone. C1, C2, D and E together are estimated at 0.15–0.6 ms per build [I], about 2–7 ms per endpoint.
- The rest of the 2.1 ms gap must be located with a profile first. Candidates:
  - (a) the Xsyevd call itself, including any host stage;
  - (b) GPU idle time after the per-build synchronization, while the host re-enqueues J/K and hundreds of XC tile launches;
  - (c) trace-induced drains.
- Profile command: `nsys profile` of two or three builds with traces off.
- **Eigensolves outside the per-build loop** [V]. If the 4.5 ms figure was SCF time divided by builds, some of these may be folded into it. Per endpoint:
  - S and core-H in `prepare_initial_state` (`cuda_ks.cpp:1628`, `1642`);
  - two in seed validation (`cuda_ks.cpp:1494-1562` via `proposal_control.cpp:55`, `74`);
  - the DF cold factor (`cuda_ks.cpp:2716`);
  - at least one convergence probe (`cuda_ks.cpp:5185`), plus one more per rejected probe.
  - That is 5 or 6 per endpoint beyond one per build. Each eigensolve is followed by a host synchronization, except the probe's, which synchronizes inside its products.

**A scheduling option with possibly more value, outside "J/K/XC excluded"** (DF arm only):
- The separate long-range K provider runs on its own stream. The main stream waits on it immediately (`cuda_ks.cpp:3693-3694`), and the input event is recorded only after the primary J/K submission (`cuda_ks.cpp:3672`, `4348-4358`). Long-range K, primary J/K and XC are therefore serialized.
- The change: record `range_input_ready` before the primary J/K, and move the main-stream wait to just before `assemble_fock` (after `stage_xc`, `cuda_ks.cpp:4368`).
  - This lets long-range K overlap primary J/K and XC.
  - Both consumers only read `density` and `tmp1`. `tmp1` is not rewritten until the residual products at `cuda_ks.cpp:4383` [V].
  - Tag [bitwise], because outputs are disjoint and each kernel is unchanged.
- Saving: at most min(t_LR-K, t_XC) per build. Long-range K time is unknown, so measure it first [I].
- Direct has no such stream: it uses the fused RSH value path on the primary provider (`cuda_ks.cpp:4300-4314`).

---

## 2. Preparation

### 2.1 Work done per geometry

Every new geometry rebuilds the whole owner [V]: `src/methods/dft_method.cpp:3995-4013` calls `make_plan`, which constructs a fresh `KsPreparedState` (`dft_method.cpp:4662-4709`). In order:

1. **Primary `PreparedFockPlan`** (`dft_method.cpp:753-779`). For both kinds:
   - CUDA one-electron integrals plus a host spherical transform (`src/scf/fock_prepared.cpp:483-491`).
   - **Direct**: `create_cuda_direct_jk_plan` (`fock_prepared.cpp:510-520`).
   - **DF**: memory probe, DF integral source and metric (`fock_prepared.cpp:498-499`, `638-641`), optional raw source (`695-712`), DF J/K plan (`779-784`), and host panels (`797-799`).
2. **Grid**, generated on the GPU by `MolecularGrid::from_cuda` (`dft_method.cpp:787-790` → `src/dft/cuda_quadrature.cu:48-268`).
   - Host side: per-element Treutler rules and per-pair radius adjustments (`cuda_quadrature.cu:119-136`). These are cheap; the angular rules are generated tables (`src/dft/grid.cpp:285-297`).
   - Device side: points, distances, the Becke–Treutler partition and normalization, tiled (`cuda_quadrature.cu:205-246`).
   - **Then a full host export**: three host vectors are zero-filled (`cuda_quadrature.cu:107-109`), every tile is copied D2H into pageable memory (`247-250`), and one synchronization follows (`254`). The device copy is retained for borrowing.
3. **Initial-guess policy** (`dft_method.cpp:808`).
4. **Range provider** (`dft_method.cpp:811` → `3502-3568`).
   - **DF arm**: a second, separate DF `PreparedFockPlan` for the long-range operator (`dft_method_preparation.cpp:867-874`, `dft_method.cpp:3525-3531`). It has its own one-electron integrals, long-range metric, 3-centre source and host panels.
   - The fitted long-range route can be refused on any *initial* `make_plan` (`dft_method_preparation.hpp:104-110`, `dft_method.cpp:3534-3550`, `4667`). The whole `KsPreparedState` is then rebuilt with exact long-range K (`dft_method.cpp:4680-4702`), repeating steps 1 to 4.
   - If the benchmark creates a new prepared calculation for every geometry, every call is "initial". `src` cannot tell which harness pattern is used.
   - **Direct arm**: no second provider. The correction reuses the primary (`cuda_ks.cpp:1806-1808`).
5. **Tile policy**: DF only (Section 0) runs `cuda_device_facts` and `cudaMemGetInfo` (`dft_method.cpp:879-893`).
6. **`CudaKsPlan` constructor** (`cuda_ks.cpp:1702-2661`). It:
   - allocates the arena and memsets it (`2374-2386`, `2450`);
   - creates a cuBLAS handle plus two cudaMemGetInfo calls (`2411-2413` → `matrix_library.cpp:53-98`);
   - builds the eigensolver: `cudaGetDeviceProperties`, `cusolverDnCreate` and a workspace query (`2419` → `eigensolver.cpp:67-109`);
   - allocates the XC arena (`2428-2449`) and builds the XC plan: basis H2D plus a synchronization, with a borrowed grid (`2468-2471` → `cuda_xc.cpp:283-409`, `378-391`);
   - runs **spatial ordering** (`2491-2517`);
   - runs **AO-map discovery** (`2518-2524`);
   - prepares the density and potential providers (`2547-2581`) and point batches (`2585-2631`);
   - runs `prepare_initial_state` (`2654` → `1598-1700`).
7. **Hückel guess** (`dft_method.cpp:4025` → `1155-1196`).
8. **`begin()`** (`dft_method.cpp:4115` → `cuda_ks.cpp:2763-3117`).
   - Host normalization of the seed (`cuda_ks.cpp:1564-1590` → `src/scf/initial_guess/density.cpp:82-…`).
   - Pageable H2D of the seed plus a synchronization (`cuda_ks.cpp:3071-3077`).
   - **DF only**: `prepare_cold_fitted_factor`, which runs an eigensolve, a D2H, a synchronization, an H2D, a density build and an error check, then a second synchronization (`cuda_ks.cpp:3082-3083` → `2701-2761`).

**Where the DF−Direct preparation gap comes from** (about 160 ms at L3) [V for the structure, I for the attribution]:
- DF runs two full fitted providers (steps 1 and 4) plus the cold-factor step. Direct runs one Direct plan.
- This is J/K-provider preparation, outside SCF setup. Confirming it needs timing scopes around `fock_prepared.cpp:638-799`. The only existing stage marker is `df_progress::Scope "prepared_df_resource_policy"` (`fock_prepared.cpp:748`).
- Check the exported `range_exchange_route` (`dft_method.cpp:4042-4045`) on the first DF geometry. **Exact** there means the full rebuild in step 4 happened.

### 2.2 Work that scales with grid size (the L5 − L3 growth)

Tile counts (tile = 4096 for DF at ≤ 128 AOs, 1024 for Direct):

| Arm | L3 tiles (~170k pts) | L5 tiles (~465k pts) | Extra tiles |
| --- | ---: | ---: | ---: |
| DF | 42 | 114 | 72 |
| Direct | 167 | 455 | 288 |

1. **AO-map discovery, `HostTiles` schedule (the default)** [V].
   - With `GENERATIVEQC_CUDA_KS_AO_DISCOVERY` unset, the host schedule is chosen (`cuda_ks.cpp:2237-2241`, `2519-2521`).
   - Per tile, `select_ao` runs 2 memsets, a **dense** AO evaluation over all AOs and 4 jets, and a flag kernel (`src/dft/cuda_xc_kernels.cuh:81-107`).
   - It then does a pageable D2H of `nao` flags plus a status word, **a `cudaStreamSynchronize`** (`cuda_xc_kernels.cuh:98-101`), a host scan, and a pageable H2D of the indices (`src/dft/cuda_xc.cpp:824-843`).
   - That is one synchronizing round trip per tile: Direct L5 has 455, L3 167; DF has 114 and 42.
   - The existing `DeviceChunks` schedule batches up to 128 tiles per synchronization (`cuda_xc.cpp:810-822`, `cuda_xc_kernels.cuh:109-142`). It uses the same `active_ao_columns` predicate and writes ascending IDs, so the maps should be identical [bitwise; confirm by comparing offsets and IDs].
   - With it, Direct L5 needs 4 synchronizations and DF needs 1.
   - Device chunks do **not** remove the dense AO evaluation over every point × AO × 4 jets, which also grows with the grid.
   - Measured time is already exported as `cuda_ao_selection.discovery_seconds` (`cuda_xc.cpp:889-890`, `src/api/c_api_batch.cpp:902`).
   - The Direct−DF difference in growth (60 − 42 = 18 ms against 216 more extra tiles) is consistent with about 80 µs per host round trip [I].
2. **Spatial grid ordering** (center grouping; bisection is refused for range-separated functionals, `src/dft/ks_tile_policy.hpp:16-22`) [V].
   - The admission conditions are at `cuda_ks.cpp:2494-2497`. Each geometry also calls **`cudaGetDeviceProperties`** (`2499`).
   - The host pass `spatial_grid_order` loops serially over points × atoms (`src/dft/grid_spatial_order.hpp:116-130`).
   - It then gathers 4N doubles into fresh host staging and does a pageable H2D plus a synchronization (`cuda_xc.cpp:455-465`).
   - Estimated cost [I]: about 10–30 ms at L5 and 4–12 ms at L3, so 6–18 ms of growth.
3. **Grid host export** [V]: 36 B per point is allocated and first touched (`cuda_quadrature.cu:107-109`), and 32 B per point is copied D2H into pageable memory (`247-250`).
   - Estimated 2–5 ms at L5 and 1–2 ms at L3 [I].
   - The host copies feed spatial ordering, which needs host points, and the host reference and force APIs.
4. **The partition and point kernels are O(points × atoms²)** on the device. Estimated at a few ms at most [I].
5. **Point-batch descriptors** are a host loop over tiles with one H2D and one synchronization (`cuda_xc.cpp:513-544`). This is minor.

Items 1 to 3 sum to roughly 25–60 ms [I].
- They explain the arm ordering (Direct grows more because it has 4× the discovery round trips).
- They explain only part of the measured growth (42 ms DF, 60 ms Direct). Roughly 15–25 ms of growth common to both arms remains unattributed [I].
- Candidates for that remainder are the dense discovery AO compute, the partition kernels, and stages not opened here (Section 0, "Not opened").
- The `discovery_seconds` A/B is the decisive first check.

### 2.3 Redundant or recomputed work that does not scale with grid size

| # | Redundancy | Code | Tag | Estimated cost [I] |
| --- | --- | --- | --- | --- |
| R1 | Core-Hamiltonian guess always computed: 3 products, 1 eigensolve, 2 kernels, 1 synchronization. With a Hückel seed it is used only on the cold *retry* (`cuda_ks.cpp:3078-3080`, `dft_method.cpp:4099-4102`). Fix: compute it lazily in `begin()` when `input == nullptr`. | `cuda_ks.cpp:1640-1699` | [bitwise] | 1–3 ms |
| R2 | Hückel atomic RHF solved again every geometry. Each unique element gets a CPU `PreparedFockPlan` and DIIS loop. The cache is local to one call. Fix: a process-wide cache keyed by element and pruned shell data (the `same_problem` comparison already exists). | `src/scf/initial_guess/huckel.cpp:142-178`, `201-210` | [bitwise] | 1–5 ms |
| R3 | Seed validation runs 2 GPU eigensolves, each with H2D, D2H and a synchronization (`cuda_ks.cpp:1494-1562`). It also runs **7 host O(n³) products**: 2 per eigen-frame check (`src/scf/solver/eigen_frame.cpp:113-116`), the square root and the root·P·root products (`src/scf/solver/proposal_control.cpp:55-74`), and a naive i-k-j loop (`src/scf/reference/linalg.cpp:27-38`). GPU products are disabled below 512 AOs (`cuda_ks.cpp:1454-1457`). The overlap eigenpairs repeat the solve in `prepare_initial_state` (`cuda_ks.cpp:1626-1638`). | `preliminary_guess.cpp:214-216` | reuse of S eigenpairs: [bitwise] (same solver, same input bits); moving products to cuBLAS or OpenBLAS (env `GENERATIVEQC_SCF_VALIDATION_GEMM=1`, `validation_products.hpp:23-27`): validation-only [reorder] that cannot change the seed but could in principle flip a 1e-7 gate | 3–15 ms at n ≈ 130 |
| R4 | DF arm only: the long-range provider rebuilds the CUDA one-electron integrals and their spherical transform, which are identical to the primary's. A values-taking constructor exists (`fock_prepared.cpp:838-…`), but its CUDA DF support is unchecked. | `fock_prepared.cpp:483-491` (runs once per provider) | [bitwise] | 1–5 ms |
| R5 | Per-geometry library and device setup: `cublasCreate` (`matrix_library.cpp:58`), `cusolverDnCreate` and parameters (`eigensolver.cpp:91-93`), `cudaGetDeviceProperties` (`eigensolver.cpp:68`, `cuda_ks.cpp:2499`). The codebase already notes these properties are expensive (`src/runtime/cuda_architecture.hpp:7-10`). Fix: a process-wide handle pool with the same math mode and workspace settings, and `cudaDeviceGetAttribute` instead of the properties call. | as cited | [bitwise] | 1–5 ms |
| R6 | Final-state products computed twice on the same F[D]: once by the convergence probe (`cuda_ks.cpp:5221`) and again by the force weights (`cuda_ks.cpp:5336-5348`), with identical limits for this workload. Fix: reuse the probe's diagnostic when the token is unchanged. [I]: `prepare_resident_weights` is reached through `prepare_resident_final_stationary_weights` (`cuda_ks.cpp:5871-5897`, line 5878); not traced whether the ωB97X force path calls it. | `cuda_ks.cpp:5205-5258`, `5324-5360` | [bitwise] | 0.3–1 ms |

**Is the Hückel guess cost included in "preparation"?**
- The guess is built after `make_plan` and before `begin()` (`dft_method.cpp:4016-4027`). Whether the measured "preparation" boundary includes it cannot be derived from `src`.
- Its exact wall time is exported as `initial_guess.preparation_seconds` (`dft_method.cpp:1162-1178`; CLI JSON at `src/cli/main.cpp:1285`). It covers R2 and R3, but not the H2D of the seed in `begin()`.
- `preliminary_fock_builds` counts the atomic CPU RHF builds (`huckel.cpp:161`). These are tiny s/p-only atomic problems, unrelated to target-size Fock builds.

---

## 3. Extending the resident AO publisher to fitted RSH (ωB97X)

**What it does** [V].
- `CudaXcPlan::prepare_resident_ao` (`src/dft/cuda_xc.cpp:569-622`) evaluates the selected AO jets once per geometry with `populate_selected_ao` (`cuda_xc_kernels.cuh:155-166`).
- That is the *same* `scheduled_ao` call, with the same arguments, as the per-build path (`cuda_xc_kernels.cuh:252-257`). Each later evaluation then reads `resident_ao` and skips AO evaluation entirely (`cuda_xc_kernels.cuh:231-233`, `252`).
- The change is therefore **[bitwise]**.

**What blocks it today** [V]. There are three layers of blockers.

1. **Owner admission gate** (`cuda_ks.cpp:2632-2636`):
   - `fitted_coulomb` excludes the Direct arm.
   - `!has_exchange && !has_range_correction` excludes all hybrids, including ωB97X.
   - `compact_gga_grid(nao, npoint)` requires **npoint ≥ 2^19 = 524,288** (`src/dft/ks_tile_policy.hpp:26-28`). That excludes every L3 geometry and most L5 geometries (~465k on average; only the largest molecules may exceed it), for *any* functional.
2. **XC-plan precondition: point batches.**
   - `prepare_resident_ao` returns unless `point_batch_arena_` exists (`cuda_xc.cpp:573`).
   - `prepare_point_batches` returns unless the point binding has `launch_batch` (`cuda_xc.cpp:491`).
   - ωB97X (`HYB_GGA_XC_WB97X`, `src/dft/host_range_program.hpp:33-36`) is neither one of the five curated families (`src/dft/semilocal_family.hpp:19-25`) nor a registered split hybrid (`manifests/cuda_split_hybrids.json` lists only M06-2X and MN15).
   - It therefore resolves to the automatic point entry, which the generator emits **without a batch launcher**: `{program->launch, nullptr, program}` (`python/generativeqc_compiler/dft/ao_cuda.py:1210-1212`).
   - **So for ωB97X today there are no point batches and no resident AO, even if the gate is changed.** The XC evaluation also runs one point launch per tile, which is relevant to the Direct XC gap but is XC territory.
3. **Range correction: not a blocker.**
   - It lives entirely in J/K (`cuda_ks.cpp:3632-3699`) and never touches AO values.
   - The resident read path in `cuda_xc_detail::enqueue` (`cuda_xc_kernels.cuh:231-233`, `252`, `372`) does not depend on the functional.

**Force ownership.**
- The force-memory handoff retires only optional DF/anchor/phase storage: the nonlocal anchor, fast anchor, phase source and density provider (`cuda_ks.cpp:6250-6322`).
- It has **no retirement path for `resident_ao_`**, and the resident AO stays allocated until the XC plan is destroyed (`cuda_xc.cpp:903-912`).
- An E+F extension should add `CudaXcPlan::retire_resident_ao()` and call it in `prepare_force_memory` when `additional_device_bytes > free`.
- The force consumer evaluates its own derivative AO jets on the canonical grid, so it does not reuse the SCF panel.

**Memory.**
- Storage is `point_ao_visits × 4 jets × 8 B`. The visit count is exported as `cuda_ao_selection.point_ao_visits` (`c_api_batch.cpp:894`).
- The dense upper bound at 130 AOs is about 0.71 GB at L3 and 1.93 GB at L5; local maps reduce this.
- The existing admission keeps it below free memory / 8 and below the 6 GiB argument (`cuda_xc.cpp:582-589`, `cuda_ks.cpp:2637`). That is comfortable on an 80 GB H100 [I].

**Plausible saving** (upper bound from the traced AO time, 12.375 builds, one population pass charged to preparation):

| Grid | Per build | Per endpoint |
| --- | --- | --- |
| L3 | ≤ 2.2 ms | ≤ (12.375 − 1) × 2.2 ≈ **25 ms** |
| L5 | ≤ 6.0 ms | ≤ 11.4 × 6.0 ≈ **68 ms** |

- Both DF and Direct benefit, since they share point–AO visits.
- The non-resident path also writes its AO panels into a point-batch arena much larger than L2, so the resident read adds little traffic [I].
- These figures assume the traced 2.2 / 6.0 ms is all `xc_ao` region time.

**Concrete change.** All three steps are needed; the gate change alone does nothing for ωB97X.
1. **Replace the gate** at `cuda_ks.cpp:2632-2636` with:
   - strict FP64 and RKS;
   - `work_jets == 1` or the meta-GGA equivalent;
   - no nonlocal correlation, no ledger, no reference budget;
   - `max_iterations ≥ 4`;
   - a byte-based admission instead of `compact_gga_grid`.
   - Leave the 6 GiB and free/8 bounds unchanged.
2. **Unblock the point-batch precondition.** Pick one:
   - (a) **Relax `point_batch_arena_` in `prepare_resident_ao` (`cuda_xc.cpp:573`)** so the single-tile path reads resident panels. Tag [bitwise]: with `batch_tiles == 1` the code computes `batch_ao = resident_ao + ao_offsets[tile]·tile·jets` and the same contractions run [I, needs a test]. **Preferred.**
   - (b) Emit a batched point launcher for automatic programs (`ao_cuda.py:1210-1212`). This changes XC point and total grouping, so it must be checked for [reorder] in the compensated totals.
3. **Add force-side retirement** (`retire_resident_ao` called from `prepare_force_memory`).

Qualify on DF and Direct at L3 and L5: bitwise E/F, no out-of-memory, and the memory high-water mark.

---

## 4. Build count

**Counters for this workload** [V].
- `mixed_stage_fock_builds` is incremented only when the build used mixed J, density, point, contractions, range or VV10 work (`cuda_ks.cpp:4573-4578`). **Expected 0**, because FP64 automatic programs admit no mixed stage (Section 0).
- `strict_stage_fock_builds` is incremented for every other build (`cuda_ks.cpp:4579-4580`). **Expected to equal `iterations`**.
  - This includes the provisional occupied-XC builds, because `completed_mixed` does not test `pending_occupied_xc` (`4573-4576`).
- `post_scf_fock_builds` is incremented only in `rebase_warm_energy` (`cuda_ks.cpp:3541-3546`). That function needs a resident range source, which is never prepared here (`602-607`). **Expected 0.**
- Field definitions: `src/scf/types.hpp:88-93`. Total `fock_builds` is incremented once per `finish_legacy` (`cuda_ks.cpp:4557`).
- Like GPU4PySCF's 11.5, GQC counts the first F[D_guess] build.

**No closure or post-SCF build on the accept path** [V].
- Acceptance exits through `(automatic_program || canonical_final_probe) && converged` (`cuda_ks.cpp:4911-4918`) without another build.
- The final-closure branch (`4919-4928`) and the warm rebase are unreachable for this workload.

**Structural sources of extra builds** (each can add ≥ 1 build, and only conditionally):

1. **Canonical final-state probe** on every orbital-converged candidate (`cuda_ks.cpp:4754-4756`, `5205-5258`) [V].
   - Besides ΔE and ‖F_vo‖, it requires AO maximum commutator ≤ 1e-5, canonical density RMS and Löwdin maximum ≤ 1e-5, canonical error ≤ 1e-8, and trace and idempotency ≤ 1e-8 (`src/scf/solver/final_state.cpp:256-274`; tolerance `min(1e-5, D)` from `src/scf/convergence_limits.hpp:51-58`).
   - GPU4PySCF has no such gate.
   - A rejection continues the solve, costing at least one more build. In the DF arm it also drops the occupied factor, so the next K is dense (`cuda_ks.cpp:4971-4976`).
   - Each probe also costs 1 eigensolve, 3 products, the resident products and 1 synchronization.
   - Small-gap geometries such as transition states are where gradient ≤ √1e-9 does not imply a canonical density error ≤ 1e-5 [I].
2. **Occupied-XC → strict handoff** [V].
   - While occupied XC has executed, the stage cannot converge: `converged = false` (`cuda_ks.cpp:4713-4719`).
   - At handoff (`MixedPrecisionWarmup{1e-4, 12}`, `src/dft/mixed_precision_warmup.hpp:33-40`) the energy epoch is reset: `previous_energy = ∞` (`cuda_ks.cpp:5015-5018`). The first strict build therefore can never be accepted.
   - This costs exactly one build only when a standard DIIS solve would have converged on that build. Because the handoff happens at AO residual RMS ≤ 1e-4, which is far above the √1e-9 gradient gate, this should be rare [I].
   - The handoff build is visible in `dft_diagnostic.history` as `energy_change == -1.0` (`cuda_ks.cpp:4602-4612`).
3. **Guess quality.** Hückel versus GPU4PySCF's MINAO is outside this design. The brief already reports that a native MINAO-like trial saved about 0.5 builds.

**Do not assign the 0.875-build gap yet.** Discriminate first:
- Trace counters `early_final_rejects` and `early_final_accepts` (`cuda_ks.cpp:5253`), and `occupied_xc_provisional` (`3808`).
- The history entry with energy change −1 (the handoff index).
- As a diagnostic only, an A/B with `GENERATIVEQC_CUDA_KS_OCCUPIED_XC=0` (`cuda_ks.cpp:400-403`). This is **[trajectory]**: it changes proposal rounding, so it is a measurement, not a proposal.
- Removing the epoch reset or loosening the probe would change acceptance rules. Both are excluded.

---

## 5. Ranked options

Endpoint = one cold E+F geometry with about 12.4 builds. Savings are upper bounds unless measured. All [I] unless marked otherwise.

| Rank | Option | Files and functions | Saving per endpoint: L3 | Saving per endpoint: L5 | Tag | Risks | Qualification |
| ---: | --- | --- | --- | --- | --- | --- | --- |
| 1 | **Resident AO for strict-FP64 RKS GGA, including fitted and Direct RSH** | `cuda_ks.cpp:2632-2639` (gate); **plus** relax the `point_batch_arena_` precondition in `CudaXcPlan::prepare_resident_ao` (`cuda_xc.cpp:573`), because ωB97X has no batched point launcher (Section 3); new `retire_resident_ao` called from `CudaKsPlan::prepare_force_memory` (`cuda_ks.cpp:6250-6322`) | ≤ 25 ms (both arms) | ≤ 68 ms (both arms) | [bitwise] (single-tile resident path needs a test) | The gate change alone does nothing for ωB97X; device memory ≤ 1.9 GB at 130 AOs and L5; contention with the force allowance; population adds one AO pass to preparation | Bitwise E/F on DF and Direct at L3 and L5 against master; out-of-memory and high-water-mark audit with forces; endpoint A/B |
| 2 | **AO discovery on device chunks** | Default for strict-FP64 SCF owners at `cuda_ks.cpp:2237-2241`, `2519-2521`; uses `select_ao_chunk` | Direct ≈ 5–13 ms; DF ≈ 1–3 ms | Direct ≈ 14–36 ms; DF ≈ 3–9 ms (bounded by the 60 / 42 ms growth) | [bitwise] (identical maps) | Chunk scratch reuse is already bounded (`cuda_xc.cpp:811-813`) | First run `GENERATIVEQC_CUDA_KS_AO_DISCOVERY=device` and compare `discovery_seconds` and map offsets/IDs; then bitwise E/F |
| 3 | **Take spatial ordering off the critical path** | (a) Compute `spatial_grid_order` on a host worker right after grid materialization in the `KsPreparedState` constructor (`dft_method.cpp:787-790`) and pass the order into `CudaXcPlan::prepare_spatial_grid` (`cuda_xc.cpp:416-478`). (b) Or a device kernel reproducing the exact host FP64 distance rounding plus a stable counting sort. Either way, replace `cudaGetDeviceProperties` at `cuda_ks.cpp:2499` with `cudaDeviceGetAttribute`. | ≈ 4–12 ms | ≈ 10–30 ms | (a) [bitwise]; (b) [bitwise] only if the permutation matches exactly, else [reorder] | (b) is sensitive to FMA contraction in the host build; (a) needs thread-safe access to the grid | Permutation equality on a corpus; bitwise E/F |
| 4 | **Prep redundancies R1–R6** | `prepare_initial_state` (lazy core guess); `huckel_density` (process cache); `validate_seed` and `seed_eigen` (reuse S eigenpairs); long-range provider one-electron integrals; handle and properties pool; probe/force product reuse | ≈ 7–30 ms combined | ≈ 7–30 ms combined | [bitwise], except R3's product swap, which is validation-only [reorder] | Cache invalidation (R2: key on the exact pruned shells); lifetime of pooled handles across devices and streams | Bitwise seeds and E/F; `preparation_seconds` before and after; memory audit for pooled handles |
| 5 | **Long-range K and XC overlap (DF arm)** | `enqueue_range_correction` and its call site: move `range_input_ready.record` before the primary J/K, and the `cudaStreamWaitEvent(stream, range_output_ready)` (`cuda_ks.cpp:3693-3694`) to just before `assemble_fock` (`4373`) | ≤ min(t_LR-K, 17.8 ms) × 12.4 | ≤ min(t_LR-K, 48 ms) × 12.4 | [bitwise] | Other `tmp1` writers between submission and wait; GPU contention could slow both | Profile t_LR-K first; check hazards (`tmp1`, range provider scratch); bitwise E/F |
| 6 | **DIIS ordered cached Gram plus wide CTA below 512 AOs** | `cuda_ks_diis_policy.hpp:38`; KS flag for the `nbf >= 512` branch in `launch_update_diis_cached_gram` (`scf_diis_kernels.cu:501`); partition already sizes `raw_gram` (`cuda_ks.cpp:247-248`) | ≈ 1–5 ms | ≈ 1–5 ms | [bitwise] | Must not enable the cooperative reducer by accident; HF path must stay unchanged | Env A/B (Section 1.2) with bitwise energies and history; then code change |
| 7 | **Drop the redundant masked copies and sanitize kernel in legacy KS** | `multiply_spin`, `multiply_matrix`, `build_density` and `eigensolver->launch` call sites in `enqueue_legacy` (`cuda_ks.cpp:4378-4477`) | ≈ 0.5–1.5 ms | ≈ 0.5–1.5 ms | [bitwise] | Device-chunk mode still needs masks; branch on `device_chunk_mode` | Bitwise E/F |
| 8 | **Grid host export: pinned or asynchronous, or skip when no host consumer** | `MolecularGrid::from_cuda` (`cuda_quadrature.cu:107-109`, `247-250`) | ≈ 1–2 ms | ≈ 2–5 ms | [bitwise] | Host points/weights are used by spatial ordering and the reference/force APIs | Bitwise E/F |

**Measure before coding** (no rebuild needed):
1. **Ranks 2 and 6.** `GENERATIVEQC_CUDA_KS_AO_DISCOVERY=device`, and `GENERATIVEQC_SCF_INCREMENTAL_DIIS_GRAM=1` together with `GENERATIVEQC_SCF_INCREMENTAL_DIIS_GRAM_REDUCTION=ordered`. Compare final energies, forces and history bitwise, and record `discovery_seconds` and the per-build wall time.
2. **Section 2.3.** Read `initial_guess.preparation_seconds` and `preliminary_fock_builds` to size R2 and R3.
3. **Section 1.** Run `nsys` on one endpoint per arm and level, traces off, to split the 4.5 ms per build. The candidates are Xsyevd, the DIIS kernel, post-synchronization idle time and products. Tracing itself drains the stream (`cuda_component_trace.cpp:286-287`).
4. **Section 4.** Read `early_final_rejects`, `occupied_xc_provisional`, `physical_orbital_gradient_checks` and the history index with energy change −1 to attribute the 0.875-build gap.

**Excluded under the brief:**
- Eigensolver replacement, residual via transpose and reduction re-partitioning: [reorder].
- Turning off occupied XC, removing the energy-epoch reset, and probe or tolerance changes: [trajectory] or acceptance changes.
- Native MINAO: [trajectory]; already trialled.
