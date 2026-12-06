# Design B: fitted DF endpoint for ωB97X RKS in the dense layout (code analysis)

Checkout: `src-master` at `12b414de5` (origin/master). All `path:line` citations refer to that tree.
P3/P4 hunks are quoted from their worktrees (`git diff b76b717f6 HEAD`) and are labelled as such; their line
numbers are not master line numbers.

Legend: **[V]** verified by reading code; **[I]** inference (numbers, performance attribution, or behaviour
that depends on runtime values not visible in code). Read-only analysis: nothing was built or run.

Working dimensions used for byte estimates [I]: the prep raw pass makes about naux/128 panels (≈5.5) and the
erf force makes about naux/64 blocks (≈10.54), so naux ≈ 650–700. A typical 12-atom control has nbf ≈ 100,
the largest nbf ≈ 130, and rank r (occupied) ≈ 15–35.

---

## 0. Which routes the measured controls take

1. **Storage = Dense (enum 0)** [V]. `DfPairStorage{Dense, SymmetricLower, SymmetricLowerSingle}`
   (`src/scf/df_value_storage.hpp:19`). Under the Automatic request the planner returns the dense plan
   whenever it stores the full tensor and n²·naux·8 < 1 GiB (`src/scf/density_fitting.cpp:1449-1454`;
   1 GiB is the threshold at line 1451 when the plan also serves K).
2. **Dense auxiliary tile = min(naux,128)** [V] (`density_fitting.cpp:1012-1014`; occupied_exchange is
   false because `df_occupied_exchange_requested()` with default arguments needs a nonzero rank,
   `src/scf/df_exchange_policy.hpp:113-120`). This single choice causes three things:
   - prep makes about naux/128 raw panels (`src/scf/cuda/df_plan_setup.cpp:250-252`);
   - `retain_raw` is off (`df_plan_setup.cpp:253-256` requires `auxiliary_tile == naux`);
   - `full_scratch` is off in the force (`src/scf/cuda/df_force_response.cpp:331-334`).
3. **Two independent owners, full then erf** [V for the erf owner; the `fock_` construction lines were
   seen only through grep]. The full-range `fock_` is built in the KsPreparedState constructor
   (`src/methods/dft_method.cpp:753-780`). `prepare_range_exchange` (`dft_method.cpp:811`,
   `3502-3551`) then builds a second `PreparedFockPlan` with its own integral source
   (`src/scf/fock_prepared.cpp:638-641`, erf forced to `value_math=0` at 637), its own metric eigensolve and
   its own materialisation.
4. **Force, full-range** [V]. One J+K summed term (`fock_prepared.cpp:1055-1066`). The whitened B is lent
   only for a full-rank metric (`df_force_response.cpp:615-628`). The bridge's `read_fitted` reads B
   (`src/scf/cuda/df_gradient_bridge.cu:2183-2256`) and the response runs `contract_full_rank_panels`
   (`src/scf/cuda/df_response_weights.cu:1988-1990`, body `745-858`). The tile is `panel_capacity/2`
   (`df_gradient_bridge.cu:1716`), which covers all of naux, so there is 1 block [I: budget].
5. **Force, erf** [V]. The occupied C is borrowed from the other radial provider
   (`df_force_response.cpp:370-382`, `710-725`). `packed_raw` is cleared (721), and `whitened` is cleared
   because the metric is truncated (722-723). In the bridge this gives `spectral_occupied`
   (`df_gradient_bridge.cu:1078-1081`), which dispatches to `contract_spectral_occupied_exchange`
   (`df_response_weights.cu:1897-1905`, body `1811-1878`).
6. **erf derivative execution** [V for the predicates; I for the runtime values]. The route is
   `range_shell_eligible` → `promoted_range` → shell (`df_gradient_bridge.cu:1319-1321`, `1351`,
   `1383-1385`). It needs two runtime conditions:
   - n²·naux ≥ 2^18 (`src/scf/df_derivative_policy.hpp:17-23,33-37`), true for the 8–19-atom controls [I];
   - `schedule == 0` (bridge `1324`, `1385`). That value is `data.df_gradient_mapping`
     (`fock_prepared.cpp:534`, from `diagnostic.variant.df_derivative_mapping`), which I did not trace
     further [I].

   Trace counter `response_derivative_shell_execution`=1 (bridge `1393`) confirms both.
   - There is no default force screen: the default `shell_target=1e-10` is set only for `promoted_default`,
     which requires ω=0 (`df_gradient_bridge.cu:1331`, `1404-1408`).
   - The caller variant is "warp", not "compact" (`1448-1457`). The generated production policy still
     overrides the variant per qualified class (`src/scf/cuda/df_shell_derivatives.cu:29-45`).

---

## 1. Dense-layout erf force path

### 1.1 What the erf spectral response computes [V]

In `contract_spectral_occupied_exchange` (`df_response_weights.cu:1803-1878`), C is the occupied factor
(n×r) and A_Q is the raw erf (μν|Q). The algorithm:

1. **Projection.** For every Q: `read_values(Q)` returns the raw AO slice, then
   `P_Q = C^T A_Q C` (r×r), using 2 cuBLAS GEMMs per Q (`1836-1843`).
2. **Fit.** `Z = P·R`, where P is rr×naux and R is the truncated M^{-1/2} (`1844-1846`).
3. **Metric seed.** `bar_R = s·P^T Z` (`1847-1849`), with s = −2·c_K·w².
   - w = 2 (`df_force_response.cpp:714`).
   - c_K = −½·LR coefficient (`fock_prepared.cpp:1069-1071`).
4. **Retained adjoint.** `bar_P = s·Z·R^T`, written in place over P (`1851-1853`).
5. **Metric reverse map.** `launch_symmetric_inverse_sqrt_vjp(U, λ, τ, bar_R)` produces bar_M, which is
   consumed once as kind 1, the metric derivative (`1854-1859`).
6. **Three-centre weights.** For each `tile`-wide block of Q, form `W_Q = C·bar_P_Q·C^T` (2 GEMMs per Q),
   then `consume(0, …)`, the three-centre derivative contraction (`1860-1872`).

### 1.2 Which raw tensor is regenerated, and why [V]

**What.** The packed lower-pair erf raw (μ≥ν | Q) is regenerated in panels of `tile` auxiliary columns:
`generate_cuda_density_fitting_packed_raw_tile(source, …, 0, n(n+1)/2, p, tile, …)`
(`df_gradient_bridge.cu:2341-2363`). Each Q is then expanded to a symmetric dense slice by
`launch_unpack_df_values(…, symmetric=true, …)` (`2360-2361`). The panel sits in the otherwise dead weight
interval (`2347`; the layout is in `src/scf/df_response_tile_budget.hpp:41-70`).

**Why.**
- P_Q must be the raw C^T A_Q C, including the discarded metric directions (doc comments at
  `df_response_weights.cu:1803-1810` and `df_force_response.cpp:711-712`).
- The dense erf owner keeps only B = A·R (`df_plan_setup.cpp:306-316`, GEMM with the truncated `inverse`).
  B·U_d = 0, so the discarded components cannot be recovered. The code states this explicitly
  (`df_plan_setup.cpp:259-261`, `1059-1062`; `df_force_response.cpp:561-563`;
  `df_response_weights.cu:2019-2022`).
- In dense mode there is no Hermite raw source. `try_prepare_cuda_df_md_raw_source` is gated on packed
  storage (`fock_prepared.cpp:673-712`, gate at 695), and the Hermite path is used only for `packed_pairs`
  (`src/scf/cuda/df_source.cpp:172`). The regeneration therefore uses the same per-element kernel as prep
  (`df_source.cpp:177-184`).

### 1.3 Lifetime of the raw (ij|P) produced in preparation [V]: transient, not kept

In the rank-deficient dense branch (`df_plan_setup.cpp:290-317`), each pair panel is handled as follows:

1. It is generated into `plan.auxiliary_tile_values`, a K scratch buffer of 128·n² doubles
   (`df_plan_setup.cpp:459`, `684-686`).
2. It is immediately whitened into `plan.three_center`.
3. It is overwritten by the next panel.

`retain_raw` is false (§0.2). Even when it is true, the raw values go into `exchange_contributions`
(`274-277`), and the spectral-occupied path cannot borrow them: the occupied validation rejects `borrowed`
(`df_gradient_bridge.cu:1085`). After setup, SCF K reuses both scratch buffers
(`src/scf/cuda/df_exchange.cpp:117,159,265,314,415`; `src/scf/cuda/df_occupied_exchange.cpp:34,500-522`).
So nothing in a plan buffer survives to the force.

There is no host copy either [V]. `prepare_cuda_density_fitting_host_panels`, which is called for K owners at
`fock_prepared.cpp:797-799`, returns at once unless `plan->streamed` (`src/scf/cuda/df_plan.cpp:203-205`).
Dense resident plans are not streamed (`df_plan_setup.cpp:433-434`), so `host_raw_three_center`
(`df_plan_internal.hpp:171`, read by `df_host_panels.hpp:31-62`) stays empty.

### 1.4 Dense raw lease design: an immutable packed erf raw tensor, prep to force

**Owner.** The erf `CudaDensityFittingJkPlan`, in a new dedicated field `double* truncated_raw` plus
`bool truncated_raw_valid` (`src/scf/cuda/df_plan_internal.hpp`, next to `packed_raw` at 59).
- It is a separate allocation and never aliases the SCF scratch.
- It is freed in `src/scf/cuda/df_plan_lifetime.cpp` next to line 54.
- Do not reuse `plan->packed_raw`: other code treats it as a packed-storage owner
  (`df_plan_setup.cpp:1116`, `1177-1180`).

**Layout.** Pair-major packed lower pairs with all of naux contiguous, `[p(μ≥ν)][Q]`. This is exactly what
the packed generator writes (`src/scf/cuda/df_source_kernels.cu:242-243`) and what
`launch_unpack_df_values(n, a, 0, n, Q, 1, true, …)` already reads for `packed_raw`
(`df_gradient_bridge.cu:2336-2338`). It can also feed `launch_project_packed_df` directly
(`src/scf/cuda/df_packed_values.hpp:28-33`, `df_packed_values.cu:44-76`).

**Capacity quote.** `bytes = batch × n(n+1)/2 × naux × 8`, with batch = 1 required.

| Case | Packed lease | Dense alternative (n²·naux·8, not recommended) |
| --- | ---: | ---: |
| nbf=100, naux=650 | 26 MB | — |
| nbf=130, naux=800 | 54.5 MB | 108 MB |

Charge it to the erf owner's value budget:
- In `fock_prepared.cpp` after the tile plan (around 713-783), request it only when all of these hold:
  `data.range_omega > 0`, `df_derivatives`, `reserved_rank != 0`, Restricted, Dense storage,
  `tiles.stores_full_three_center`.
- Admit it if `tiles.peak_workspace_bytes + bytes ≤ plan_budget`. Otherwise consult the optional ceiling,
  using the same pattern as the MD raw-source rebalance (`653-712`).
- Add the bytes to `tiles.peak_workspace_bytes`.
- In setup, add them to `persistent_device_bytes` (`df_plan_setup.cpp:1114-1121`) and report them in
  `diagnostic.raw_factor_bytes` (`1177-1180`).

**Fill (no new integral work).**
- Add a request flag `DfValueStorageOptions::retain_truncated_raw` (`src/scf/df_value_storage.hpp`, the
  struct at 79). Validate it with the other storage checks (`df_plan_setup.cpp:366-375`): Dense
  storage, a source, and `retain_three_center`.
- After the rank decision (`df_plan_setup.cpp:886-928`), allocate only if:
  - `!metric_full_rank[0] && metric_response_valid[0] && batch_size == 1`;
  - the allocation succeeds. It is optional: on `cudaErrorMemoryAllocation`, clear the error and continue
    without a lease.
- In `materialize_generated_tensor`'s rank-deficient branch (`df_plan_setup.cpp:290-305`), right after each
  `generate_cuda_density_fitting_raw_tile`, launch a new gather kernel
  `launch_gather_lower_pairs(stream, n, naux, pair, pairs, begin, count, auxiliary_tile_values, lease)` in
  `src/scf/cuda/df_packed_values.{hpp,cu}`.
  - It maps dense index d to (i=d/n, j=d%n) and, if i≥j, copies row d into packed i(i+1)/2+j at auxiliary
    offset `begin`.
  - Dense panels may start mid-row, so the kernel must handle arbitrary ranges.
  - Cost: about 5.5 memory-bound launches over ≤54 MB, below 0.1 ms [I].
- Set `truncated_raw_valid=true` after the loop.

**Bit-identity with today's regenerated values [V].**
- Dense prep and force regeneration both call `generate_cuda_density_fitting_transformed_tile_impl` with
  `apply_metric_transform=false`. The mapping is therefore `raw_value_mapping` in both
  (`df_source.cpp:136-138`), the math is `value_math=0` (erf, `fock_prepared.cpp:637`), and the
  instantiation is `build_cuda_df_transformed_tile_kernel<false,Math>` (`df_source_kernels.cu:407-412`).
- `packed_pairs` only changes the index decode (`df_source_kernels.cu:175-184`). A dense element (i,j) with
  i≥j is evaluated with first=i and second=j (`171-176`), exactly like packed row i, column j.
- Each element is computed by one thread, or one warp with a fixed shuffle reduction (`234-243`), so
  tiling does not change the value.
- The force expands lower pairs symmetrically in both cases, so every dense slice, and hence P, is
  bit-identical.
- Caveat: if P4's paired prep kernel is active, prep erf values come from a different instantiation
  (P4 worktree, `df_source_kernels.cu` `Paired=true`). The lease then matches the forward B rather than
  today's regeneration. That is self-consistent but not bit-identical to master.

**Lifetime.**
- Created and filled during plan setup.
- Immutable through every SCF iteration: no SCF writer touches it, since K writes only
  `auxiliary_tile_values` and `exchange_contributions` (cited in §1.3).
- Read-only in each force call on the plan stream; reusable across force replays of the same geometry.
- Freed when the plan is destroyed. A geometry change builds a new plan.
- It is bound to `plan->factor_basis_identity` and to the metric view, the same identity used for the
  occupied view (`df_force_response.cpp:717`).

**Consumption (force).**
- Add `const double* spectral_raw{}; std::size_t spectral_raw_pairs{}` to `CudaDfOccupiedResponseView`
  (`src/scf/cuda_df_gradient.hpp:101-117`).
- In `df_force_response.cpp:710-725`, set it when all of these hold: `!metric.full_rank`,
  `plan->truncated_raw_valid`, `matching_source`, `batch_size == 1`, `system == 0`, and
  `GENERATIVEQC_DF_RAW_REUSE` is not `off` (the existing kill switch, `480-501`).
- In the bridge:
  - Validate it in the occupied block (`df_gradient_bridge.cu:1082-1111`): requires `spectral_occupied`,
    `spectral_raw_pairs == n(n+1)/2`, and the owner identity.
  - In `read_values`, add a branch before the regeneration branch at 2341:
    `launch_unpack_df_values(stream, n, a, 0, n, p, 1, true, occupied->spectral_raw, values)`.
  - Charge the bytes as borrowed.
- **Do not route it through the `packed_raw` parameter.** That trips the occupied rejection
  (`df_gradient_bridge.cu:1085`) and drops `range_shell_eligible` (`1320` requires `!packed_raw`), which
  silently demotes the erf derivative to the generic route. P3 had to patch both hunks for this reason
  (P3 worktree: bridge hunks at its 1085/1320 and `df_force_response.cpp` at its 718-723).

**Fallback.** With no lease, the existing regeneration path is unchanged (`df_gradient_bridge.cu:2341-2363`).
This covers: refused quote, allocation failure, packed storage, full rank, batch > 1, `RAW_REUSE=off`.

**Expected saving.** Up to the measured 63.8 ms of regenerated erf raw per endpoint. Today's per-Q unpack
remains (≈naux launches) unless option R2 below also lands. Net ≈ 55–63 ms [I], about 7–8% at L3 and
4.5–5% at L5.

**Qualification.**
1. Diagnostic hash of P (rr×naux) with the lease on and off: must be bit-equal.
2. Endpoint forces equal within run-to-run noise. The derivative uses `atomicAdd`
   (`src/scf/cuda/df_shell_kernel.cuh:140`), so bitwise equality is not expected.
3. Forced-refusal test: shrink the value budget, expect the regeneration fallback.
4. Packed-storage and full-rank owners: the lease must not engage.
5. Rank-crossing case: the existing refusal stays (`df_force_response.cpp:604-607`).
6. Trace counter `response_spectral_raw_lease_slices` equals naux, and `response_spectral_packed_raw_panels`
   equals 0. Check these before timing; this is how P3 failed silently.

---

## 2. The 10.54 auxiliary blocks

### 2.1 Why erf has ~10.5 blocks and full has 1 [V]

The spectral route hard-caps the tile:
`capacity = spectral_occupied ? std::min<std::size_t>(64, panel_capacity) : …` (`df_gradient_bridge.cu:1709-1717`).
Both the raw staging panel (`2350`) and the derivative weight panel (`df_response_weights.cu:1860-1872`) use
this `tile`, so blocks = ⌈naux/64⌉ ≈ 10.5. The full route uses `panel_capacity/2` (`1716`), which reaches
naux [I].

What sets the width:
1. **The literal 64** [V]. The response floor guarantees only "a bounded 64-Q W panel"
   (`density_fitting.cpp:1266-1276`; the same idea for borrowed scratch at `df_gradient_bridge.cu:1818-1825`).
2. **Live headroom** [V]. `panel_capacity = (min(budget−arena, free)/8 − fixed)/n²` (`1625-1634`).
3. `maximum_auxiliary_tile` is 0 for this caller [V] (`fock_prepared.cpp:1050`).
4. **The OOM/ledger halving retry** [V] (`1789-1817`).

Rank structure plays no part: the retained rank does not enter the tile.

### 2.2 One block when capacity permits [V for mechanism, I for gain]

Replace 64 by `std::min(a, panel_capacity)`, optionally capped (the full fitted route uses 512,
`df_gradient_bridge.cu:1656-1657`). The workspace is `df_spectral_occupied_workspace(…, tile)` =
4a²+2a·r²+n²+n·r+tile·n² (`df_response_tile_budget.hpp:41-54`), so tile=a adds a·n²·8, about 52–108 MB.
The existing retry loop keeps the fallback, and the packed staging (`tile·n(n+1)/2`) still fits inside the
`tile·n²` interval.

Gain bound: P3's 64→128 (12→6 panels) saved about 25 ms per endpoint across raw regeneration and contraction
together. With the lease (§1.4), the raw-panel share disappears anyway, so the extra derivative-only gain
from one block is likely 10–20 ms [I]. Numerics change only in the atomic accumulation order.

### 2.3 Why one block will not reach full K's 10.7 ms [V for differences, I for attribution]

Full K and erf use the same shell kernels, but the erf call differs in four ways:
- **No force screen** (`df_gradient_bridge.cu:1404-1408`). Full K gets `shell_target=1e-10`.
- **Warp schedule** for classes without a qualified production choice (`1448-1457` vs
  `df_shell_derivatives.cu:35-41`).
- **≈10.5× more per-class launches.** `for_each_class` launches every (A,B,C) class per panel
  (`df_shell_derivatives.cu:47-67`), so ≈30 classes × 10.5 panels. Each launch has
  tasks = shell_pairs × aux-shells-in-panel(C) (`src/scf/cuda/df_shell_launch.cuh:212-254`): small grids
  with tails.
- **The LR Boys/Rys argument** (`df_shell_kernel.cuh:283-298`, `range_omega`).
  - Unresolved discrepancy: `df_shell_dispatch.cuh:23` says the Rys lowering is Coulomb-only.
  - But the generated Rys geometry is emitted with `range_separated=True`
    (`python/generativeqc_compiler/integral/df_rys_shell.py:256-261`), and the kernel passes ω to it.
  - `select_launch` sets `rys` with no ω test (`df_shell_derivatives.cu:41`).
  - So whether LR classes actually take the Rys or the polynomial (Boys) lowering is not settled by the code
    read here [I]. It bears directly on the 69.8-vs-10.7 ms gap.

P3 shows panels alone are a minor factor. The screen is designed to bound LR as well
(`df_gradient_bridge.cu:1405-1408`: 0 ≤ erf(ωr)/r ≤ 1/r). It can be ablated with no code change:
`GENERATIVEQC_DF_SHELL_SCREEN_ABS=1e-10` leaves full K unchanged (already 1e-10) and screens erf.

### 2.4 Math of the retained/discarded cross response, and what can be precomputed

Notation: M = UΛU^T with retained set r (λ > τ·λ_max) and discarded set d. R = U_r Λ_r^{-1/2} U_r^T (the
inverse root is built as scaled-U·U^T, `df_plan_setup.cpp:936-957`). P is rr×naux. E = κ‖P R‖² with
κ = −c_K w².

- **Three-centre weights.** ∂E/∂P = 2κ P R² = 2κ (P U_r) Λ_r^{-1} U_r^T, which lives purely in the retained
  space (code: `bar_P = s·Z·R^T`, `df_response_weights.cu:1851-1853`). So W_Q = C (∂E/∂P)_Q C^T depends only
  on P U_r.
- **Metric seed.** ∂E/∂R = 2κ P^T P R. In the eigenbasis:
  - U^T(·)U = (PU)^T(PU)·diag(Λ_r^{-1/2}, 0).
  - The rr block is (PU_r)^T(PU_r)Λ_r^{-1/2}.
  - The **dr block is (PU_d)^T(PU_r)Λ_r^{-1/2}**.
  - The rd and dd blocks are 0.
- **VJP.** It symmetrises the seed, rotates it to the eigenbasis, and multiplies by the Daleckii–Krein
  divided differences (`python/generativeqc_compiler/method/matrix_function_cuda.py:47-99`):
  - G_rr = −1/(√λ_i√λ_j(√λ_i+√λ_j));
  - **G_rd = (λ_r^{-1/2} − 0)/(λ_r − λ_d) ≠ 0**;
  - G_dd = 0.
- **Consequence.** The discarded subspace enters **only** through the a_d×a_r cross Gram
  X_dr = (P U_d)^T (P U_r), weighted by G_rd/2. Since P U_d = C^T (A U_d) C, it needs raw A's discarded
  projection. That projection is absent from B (B U_d = 0). This term is the "subspace motion" that the code
  insists on keeping.

What can be precomputed at preparation:
- **Possible.** The raw packed A itself (the lease). Alternatively A·U_d (n_pair × a_d), which is
  algebraically sufficient for the cross term. The eigen-split (U, λ, R) is already retained
  (`df_plan_setup.cpp:1197-1199`). The G matrix depends only on λ, but the VJP forms it inline, so caching
  it saves little.
- **Not possible.** Anything containing C, because orbitals are final only after SCF.

Rejected restructure: "contract in the retained eigenbasis once". Reconstructing P U_r from B as
(C^T B C) U_r Λ_r^{1/2} multiplies roundoff by up to (λ_max/λ_min,ret)^{1/2}. It also contradicts the
code's explicit design (`df_response_weights.cu:2019-2022`). Rotating does not reduce the derivative work
either, because ∂(μν|Q)/∂x is indexed by raw Q and W_Q must be in the raw auxiliary basis.

---

## 3. Raw three-centre generation (~105 ms per channel in preparation)

### 3.1 Kernels and launch structure [V]

**Prep, dense.** `materialize_generated_tensor` runs one loop over pair panels (`df_plan_setup.cpp:262-319`).
Each panel does:
- one `generate_cuda_density_fitting_raw_tile` (dense pairs);
- one GEMM: erf uses the truncated `inverse` (`306-316`); full uses the 2-GEMM spectral whitening in
  `whiten_factor_panel` (`141-147`).

That is about 5.5 generation launches per channel.

Each generation is **one kernel launch**, `build_cuda_df_transformed_tile_kernel` with 128 threads
(`df_source.cpp:135-152`, `177-184`):
- One thread per public element (raw mapping 0, lanes=1, `df_source_kernels.cu:164`;
  `python/generativeqc_compiler/integral/df_policy.py:70-73`).
- The element index is aux-fastest (`df_source_kernels.cu:171-176`).
- Each element loops over the orbital and auxiliary public→Cartesian expansions (`210-229`). Each term runs
  a full primitive-triple contraction with its own Boys/Rys evaluation (`contracted_df`, `39-82`).

There are no per-class launches on this path. Per-class launches exist only in the Hermite raw source
(35 launches per call, `src/scf/cuda/df_md_raw.cu:325-344`) and in the derivatives.

### 3.2 What bounds it

- **Not launch-bound** [V]: about 5.5 launches per channel.
- **Not host-sync-bound** [V]: no sync in the panel loop. `trace_call`/`TraceRegion` add none when tracing is
  off (`src/runtime/cuda_component_trace.hpp:22-31`, `70-74`).
- **Not allocation-bound** [V]: the panel buffer is preallocated (`df_plan_setup.cpp:684-686`).
- **It is arithmetic/issue-bound in a redundancy-heavy per-element kernel** [I, mechanisms V]:
  1. **Dense pairs evaluate both (μν|P) and (νμ|P).** `pair_total = n²` unless packed
     (`df_source.cpp:87-96`), and the dense loop runs over `plan.matrix_elements = n²`
     (`df_plan_setup.cpp:263`). That is about 2× the necessary work.
  2. **No sharing across the components of a shell triple.** Gaussian products and Boys/Rys are recomputed
     per Cartesian component and per expansion term.
  3. **Aux-fastest threads** put different auxiliary shells (different L and primitive counts) in one warp,
     which causes divergence.

  Supporting evidence for (1): the force's packed regeneration (same erf kernel, about ½ the elements) takes
  63.8 ms against 104 ms for dense prep, about 0.61× despite smaller 64-wide panels.

### 3.3 How P4 works (P4 worktree diff)

1. A thread-local `DiagnosticDfRawPairScope` wraps `KsPreparedState` construction (P4 `dft_method.cpp`
   hunk at its about 4676-4742), and it is released after `prepare_range_exchange` (hunk at its 811-814).
2. The full owner's first raw panel allocates a side buffer for erf values sized by
   `DfRawPairLayout::quote(n, naux, packed)`. For dense storage that is n²·naux·8, admitted against live free
   memory.
3. Every full prep panel runs a **paired** instantiation, `build_cuda_df_transformed_tile_kernel<…,Paired=true>`
   using `PairedDfRadialValues`. It shares one primitive traversal and accumulates the Coulomb
   (`ValueMath<0>`) and erf (`LongRangeValue`) radial values separately. Packed Hermite storage uses
   `cuda_df_md_raw_tile_pair` instead.
4. The erf owner's panels then become device-to-device copies, after identity, mapping and Hermite parity
   checks.
5. Savings come only from the shared non-radial part, because Boys/Rys still runs twice.

**Gate risk** [V in P4 diff]: P4 engages only if both the orbital and auxiliary bases are **spherical**, and
also needs ℓ_orb ≤ 2, ℓ_aux ≤ 4, n ≤ 256, no explicit budgets, FP64, and full-source `value_math==0`. If the
6-31G(d) controls run Cartesian, P4 never engages, which is P3's failure mode. Check `raw_paired_outputs > 0`
before trusting an A/B.

### 3.4 Levers that can cut generation by half or more

| Lever | Effect on generation | Notes |
| --- | --- | --- |
| a. **Packed generation for dense owners** | about −45–50% per channel [I] | Generate n(n+1)/2 lower pairs. Then whiten in packed form (B_p = A_p R; this also halves the whitening GEMM) and expand into dense `three_center` with `launch_unpack_df_values(…, auxiliary_major=false)`, which gives `[row,ν,q]`, the dense pair-major layout. The erf owner's packed A *is* the lease. Numerics: B becomes exactly μν-symmetric (upper-triangle rounding changes) and needs qualification. |
| b. **Hermite prepared-E raw source for dense owners** | unmeasured | Today it is packed-only (`fock_prepared.cpp:695`, `df_source.cpp:172`), so it becomes usable only after (a). Measure first. |
| c. **P4 paired traversal** | erf channel nearly free; full channel costlier | Net unmeasured. Fixes the shared-geometry part, not the dense ×2. |
| d. **Shell-blocked value kernel** | largest potential [I] | One warp per shell triple, like the derivative shell kernels. Largest effort. |
| e. Generate directly into the whitened layout | **no** | `apply_metric_transform` re-evaluates naux integrals per output (`df_source_kernels.cu:192-233`); whitening by GEMM costs only 1.2 ms. |
| f. Batch classes / remove syncs | no lever | There are none on this path (§3.2). |
| g. Reuse the full owner's values | **no** | Different operator. Only the source metadata and geometry (P4) can be shared. |

A zero-code probe for (b) and (d): measure `GENERATIVEQC_DF_VALUE_STORAGE=packed-single`
(`df_value_storage.hpp:40-47`) end to end. That route already has packed + Hermite + the
final-projection lease. It is a broad route change, so treat it as a diagnostic.

---

## 4. Other redundancy in fitted preparation and the erf force

1. **Per-Q launch-bound algebra (erf)** [V counts, I time].
   `contract_spectral_occupied_exchange` issues 4 small GEMMs per Q (`1836-1843`, `1862-1869`) plus 1 unpack
   per Q (`df_gradient_bridge.cu:2360`). That is about 5·naux ≈ 3.3k tiny launches.
   - Full K pays 2 GEMMs + 1 kernel per Q too (`df_response_weights.cu:793-814`), about 2k launches. This
     explains much of full K's 38 − 10.7 = 27 ms that is not contraction.
   - Batched replacements exist:
     - `submit_column_batched_gemm` (`src/tensor/cuda_runtime.cuh:332-356`);
     - `launch_project_packed_df` (U[μ,i,Q] straight from packed pairs; already used at
       `df_response_weights.cu:1441`), followed by one GEMM C^T·U for all P_Q.
2. **Exact-route refusal does maximal work** [V].
   - Response validity is known right after the erf eigensolve (`df_plan_setup.cpp:886-907`), yet setup still
     materialises the whole erf tensor (`1009-1012`).
   - The refusal is raised only afterwards (`dft_method.cpp:3539-3548`).
   - `make_plan` then unwinds the whole state, including the full owner, and rebuilds it
     (`dft_method.cpp:4680-4702`).
   - Waste per refused case: the erf raw (≈104 ms) plus a rebuilt full owner (≈108 ms raw, its eigensolve,
     and source).
3. **Host round trips per owner** [V, small].
   - Metric: built on device, then stream sync and D2H into a host vector (`df_source_setup.cpp:380-394`),
     then H2D again in setup (`df_plan_setup.cpp:739-745`).
   - Eigenvalue readback with sync (`841-856`).
   - Final drain (`1185`).
   - A separate source, cuBLAS handle and cuSOLVER handle per owner (`fock_prepared.cpp:638`,
     `df_plan_setup.cpp:583-641`).
   - Each eigensolve runs once per owner, and the two metrics differ, so no eigensolve is done twice except on
     the refusal rebuild.
4. **Bridge fixed overhead per force call (both full and erf)** [V mechanism, I size: a few ms per call].
   - Host `pack` of both bases (`df_gradient_bridge.cu:1246-1247`).
   - Per-buffer `cudaMalloc` plus a synchronous `cudaMemcpy` per upload (`298-363`, `1279`).
   - `ShellMetadata` rebuilt and re-uploaded on every call (`1505-1508`).
   - Per-buffer `cudaFree` at drain, which synchronizes the device (`307-308`).
   - Two `cudaMemGetInfo` calls (`1357`, `1626`).
5. **Full and erf forces are host-serialized** [V].
   - `cudaStreamSynchronize(borrowed_factor->stream)` (`df_force_response.cpp:380`) and the end-of-call drain
     (`df_gradient_bridge.cu:2654`).
   - They already run on different streams, ordered by an event
     (`src/dft/cuda_stationary_controller.cpp:614-634`), so overlap is possible but needs both arenas alive.
6. **Owner prep is serialized** [V]. The full and erf owners each sync during setup. The erf
   source/metric/eigensolve could overlap the full owner's raw generation [I, small].

---

## Verified vs inference summary

**Verified by reading the code:**
- Dense selection and the 128 tile.
- The erf force route, the regeneration call and the reason for it.
- The transient prep raw: its SCF scratch reuse, and no host copy for dense resident plans.
- The 64 cap and its two consumers.
- The spectral algebra and its per-Q launch counts; the same per-Q pattern in full K.
- The VJP divided differences.
- The per-element single-launch raw kernel and the dense ×2 pair evaluation.
- Hermite raw gated to packed storage.
- The P4 mechanism and its spherical gate (P4 worktree diff).
- The refusal ordering.
- The bridge's per-call allocations and syncs.

**Seen only via grep or partial reads:**
- The `fock_` construction lines (`dft_method.cpp:753-780`).
- The `schedule`/`df_gradient_mapping` value.
- Whether LR shell classes use Rys or Boys.

**Inference:**
- naux, nbf and r magnitudes, and all byte estimates.
- Every ms saving except the measured bounds (63.8, 39.6, 69.8, 212 and 25 ms).
- The attribution of the 69.8-vs-10.7 ms gap among screening, panels, schedule and operator.
- The cost of the bridge's fixed overhead.
- That the response budget admits tile = naux on the measured controls.

---

## 5. Ranked implementation options for the fitted DF endpoint

Baselines are measured: 0.78 s at L3 and 1.25 s at L5. The targets are −117 ms and −187 ms. The DF savings
below do not depend on the grid level.

### R1. Dense erf raw lease (§1.4) — **no numerics change**

- **Files:**
  - `src/scf/df_value_storage.hpp` (flag);
  - `src/scf/fock_prepared.cpp` (about 713-783: quote and request);
  - `src/scf/cuda/df_plan_internal.hpp` (field);
  - `src/scf/cuda/df_plan_setup.cpp` (validate 366-375; allocate after 906; fill in 290-305; account
    1114-1121 and 1177-1180);
  - `src/scf/cuda/df_packed_values.{hpp,cu}` (gather kernel);
  - `src/scf/cuda/df_plan_lifetime.cpp` (free);
  - `src/scf/cuda_df_gradient.hpp:101-117` (view field);
  - `src/scf/cuda/df_force_response.cpp:710-725` (lend);
  - `src/scf/cuda/df_gradient_bridge.cu` (validate around 1082-1111; reader branch before 2341).
- **Saving:** −55 to −63 ms (bound: 63.8 ms measured).
- **Memory:** +n(n+1)/2·naux·8, ≈26–55 MB, resident from prep through the force on the erf value owner.
- **Risk / qualification:** the bitwise P hash and the other tests in §1.4. Keep it off the `packed_raw`
  parameter. Ledger accounting must include the bytes.

### R2. Batched spectral algebra (erf), plus the same treatment for full K's per-Q loop

- **Files:**
  - `df_response_weights.cu:1836-1843` → `launch_project_packed_df` (from the lease, or per regenerated
    panel) + 1 GEMM;
  - `1860-1872` → 1 GEMM + 1 strided-batched GEMM per block;
  - full K `793-814` → strided-batched D·B_p·D plus one weights kernel per block.
- **Saving:** erf −20 to −30 ms (bound 39.6 ms); full K −10 to −20 ms (bound about 27 ms non-contraction)
  [I].
- **Memory:** U = n·r·naux·8, about 10–25 MB, which fits the existing `tile·n²` interval when
  tile ≥ r·naux/n. No new owner.
- **Risk:** roundoff-level reordering, not bitwise. Qualify forces against master within the accuracy caps,
  using the 8 controls plus the largest nbf. Test r=1 and tail blocks.

### R3. Packed raw generation for dense owners in prep (§3.4a)

- **Files:**
  - `df_plan_setup.cpp:materialize_generated_tensor` (250-330): generate lower pairs, whiten packed, expand
    via `launch_unpack_df_values`;
  - `whiten_factor_panel` (95-154) runs unchanged on packed rows;
  - transient packed staging lives in `SetupBuffers`. For the erf owner it is the R1 lease, so R1 becomes
    free.
- **Saving:** about −80 to −105 ms (bound: 212 ms of raw generation × about 0.5) [I]. This is the single
  largest lever.
- **Memory:** +n(n+1)/2·naux·8 transient for the full owner (peak during setup only).
- **Risk:** the forward B changes at ulp level (exact μν symmetry), which affects SCF energies and forces.
  Qualify against master and the reference caps. Check the full-rank whitening on packed rows, and the
  dense-tile row-straddle logic.

### R4. Capacity-driven spectral tile (§2.2)

- **File:** `df_gradient_bridge.cu:1709-1710`.
- **Change:** 64 → `min(a, panel_capacity)` (optional cap 512), with the existing retry (1789-1817).
- **Saving:** −10 to −20 ms [I] (P3: 64→128 gave about −25 ms including raw panels).
- **Memory:** +naux·n²·8, about 52–108 MB of response scratch, inside the response budget [I] and
  capacity-checked [V].
- **Risk:** accumulation order only. Test under a tight budget so the tile halves.

### R5. LR force screen at 1e-10 (policy; numerics within a bounded budget)

- **Change:** `df_gradient_bridge.cu:1404`, enable for `promoted_range` too.
- **Saving:** unknown. Ablate first with `GENERATIVEQC_DF_SHELL_SCREEN_ABS=1e-10` (no code change).
- **Risk:** this changes forces by at most the stated budget. It needs endpoint qualification, which the
  comment at 1405-1408 explicitly requires.

### R6. P4 paired full+erf prep traversal (pending)

- **Saving:** at most the erf channel's 104 ms minus the paired overhead [I].
- **Memory:** the buffer is already allocated in P4; under R1/R3 its lifetime can extend to the lease.
- **Risk:** spherical-only gate (§3.3); the erf values differ from master's kernel at ulp level. If R3
  lands, P4 must be rebased onto packed generation.

### R7. Early refusal plus keeping the full owner (exact-route cases only)

- **Files:** `df_plan_setup.cpp` (return before materialisation at 1009 when a `require_response` storage
  flag is set and `metric_response_valid` is 0); `fock_prepared.cpp`; `dft_method.cpp:3502-3567`,
  `4680-4702`.
- **Saving:** about −104 ms (erf raw) up to −250 ms on refused geometries only; nothing on ordinary
  endpoints.
- **Risk:** reusing the full owner changes the budget split that the exact retry relies on
  (`dft_method.cpp:4697-4698`). Do the early-exit part first.

### R8. Bridge fixed overhead

- **Change:** cache HostBasis and ShellMetadata in the plan, and use stream-ordered allocation
  (`resource_cuda_malloc_async`, `src/runtime/resource_cuda.cuh:137-150`).
- **Saving:** a few ms per call × 2 calls [I].
- **Risk:** ledger accounting for the cached metadata.

### R9. Overlap the full and erf force calls, and overlap owner prep

- **Saving:** at most about 38 ms (the full K force), but realistically the latency-bound phases only [I].
- **Risk:** both arenas alive at once; event-based ordering; budget peak.

### Combined outlook [I]

| Combination | Saving | Numerics |
| --- | --- | --- |
| R1+R2+R4 | ≈ −90 to −115 ms (about 12–15% at L3) | Only R2 reorders roundoff |
| + R3 | ≈ −170 to −220 ms | Meets the L3 target and approaches or meets L5 |

The L5 target (−187 ms) needs R3 or a measured R5/R6.
