# Design A: Direct long-range (erf) exchange for RKS ωB97X on master

Checkout: `src-master` detached at `12b414de5`. All `path:line` references are on that checkout unless prefixed with `p1:` (the P1(a) worktree diff `b76b717f6..HEAD`).

Legend: **[V]** verified in code at the cited lines. **[I]** inference (performance reasoning, magnitudes, or behaviour that needs a run to confirm).

Short file names used below map to these full paths:
- `direct_jk.cpp`, `direct_coulomb.cpp`, `direct_jk_kernels.cu`, `direct_rys_values.cu`, `direct_rys_tables.cuh`, `direct_bounded_fallback.cu`, `direct_bounded_dddd.cu`, `direct_bounded_contraction.cuh`, `direct_fock_quartet.cuh`, `direct_screening.cuh`, `direct_task_encoding.cuh`, `direct_constants.hpp`, `direct_fock_lowering.hpp`, `direct_jk_plan.hpp`, `direct_md_j.cu`, `direct_md_j.hpp`, `coulomb_auxiliary.cuh` and `matrix_index.cuh` are in `src/scf/cuda/`.
- `cuda_ks.cpp` is `src/dft/cuda_ks.cpp`.
- `cuda_fock_execution.cpp` is `src/scf/cuda_fock_execution.cpp`.
- `range_moments.hpp` is `src/integrals/range_moments.hpp`.
- `production_emission.py`, `production_component_queue.py`, `production_exchange_queue.py`, `production_registry.py`, `direct_pair_materialized_cuda.py`, `direct_source_contraction_cuda.py`, `direct_recurrence_cuda.py` and `lowering/*.py` are in `python/generativeqc_compiler/integral/`.

---

## 0. Revision and measurement notes (read first)

- **[V]** The P1(a) base `b76b717f6` is an ancestor of master. `git log b76b717f6..HEAD -- src/scf/cuda src/dft/cuda_ks.cpp src/scf/cuda_fock_execution.cpp` is empty. On these paths, the P1(a) base and master are identical. The strict-FP64 Rys engine (#3523, `d384d4881`) predates both.
- **[I] The 22.3 M figure does not match 129 AOs.** For N Cartesian AOs the canonical unique-quartet count is P(P+1)/2 with P = N(N+1)/2. For N = 129 that is 35.2 M. 22.3 M corresponds to N ≈ 115. Either the counter counts something narrower, or the molecule had about 115 Cartesian AOs. Do not scale costs off 129 without resolving this.
- **The tracer changes the code path, and the "19.7 M visited" counter probably came from a traced run.**
  - **[V]** The trace counter `canonical_values_visited` is emitted under `GENERATIVEQC_DF_TRACE` (`src/scf/cuda/direct_jk.cpp:2319-2326`).
  - **[I]** Whether your figure came from that counter is an inference. A test or profiler census can also be borrowed through `plan->canonical_work_count` (`direct_jk_plan.hpp:118-120`).
  - Under `GENERATIVEQC_DF_TRACE`, every full-range or LR action allocates a census (`direct_jk.cpp:1790-1821`). A non-null census:
    - disables MD-J: `md_coulomb` requires `!census` (`direct_jk.cpp:1937-1938`), so J falls back to the generated kernels;
    - adds two same-address global `atomicAdd`s per admitted AO component in the materialized LR kernel (`python/generativeqc_compiler/integral/direct_pair_materialized_cuda.py:345-348`). The per-AO canonical kernel warp-reduces its census instead (`src/scf/cuda/direct_jk_kernels.cu:495-503`).
  - **[I]** If the 84 ms J and 293 ms LR figures come from a traced run, both are pessimistic. Re-time them untraced (nsys or CUDA events) before committing to targets.
- **[I] The supplied figures do not add up.** `ks_jk` 7.6 s / 12.4 builds ≈ 613 ms per build, but J + K + LR = 84 + 57 + 293 = 434 ms. About 180 ms per build is unexplained: transforms, projections, finite checks, launch gaps, or a different run. Every per-endpoint bound below uses the 84/57/293 figures and inherits this uncertainty.

---

## 1. Q1: what the LR erf K action executes on master

### 1.1 Call path (RKS ωB97X, Direct J/K, s/p/d basis) **[V]**

1. **Per SCF iteration.** `cuda_ks.cpp:4297` computes `jk_density` (full D, or ΔD if incremental is active).
2. **Fused RSH attempt.** `cuda_ks.cpp:4300-4314` first tries the fused RSH call, `scf::enqueue_prepared_cuda_rsh_values` (`src/scf/cuda_fock_execution.cpp:543-573`), which reaches `enqueue_cuda_direct_rsh_values_device` (`direct_jk.cpp:2336-2356`). That call returns `NOT_IMPLEMENTED` for this workload:
   - `shared_canonical` needs `!direct_jk_generated_full_range_value_available` (`direct_jk.cpp:2341-2343`), but the generated full-range owner is available.
   - `rys_generated` and `direct_jk_bounded_value_enabled` both need `bounded_value_capability` (`direct_jk.cpp:2347-2353`; `direct_jk_plan.hpp:147-151`).
3. **Full-range J/K.** Primary J and full-range K go through `enqueue_primary_jk` (`cuda_ks.cpp:4325`), then `enqueue_fock` (`cuda_ks.cpp:993-1002`), then `enqueue_prepared_cuda_fock` (`cuda_fock_execution.cpp:421-428`), then `enqueue_cuda_direct_jk_device` with a null census, into the generated (or MD) J and generated full K. This is separate from LR.
4. **LR correction.** `cuda_ks.cpp:4348-4357` calls `enqueue_range_correction`. ωB97X has no VV10, so there is no resident range source (`cuda_ks.cpp:602-607`). Direct RSH must reuse its primary provider (`cuda_ks.cpp:1806-1808`), so `range_provider == nullptr`. The call goes to `enqueue_prepared_cuda_exchange_correction` (`cuda_ks.cpp:3657-3666`; `cuda_fock_execution.cpp:575-613`), then to `enqueue_cuda_direct_jk_device(source, LR spec, ...)` (`cuda_fock_execution.cpp:611-612`).
5. **Dispatch inside `enqueue_cuda_direct_jk_device_impl`** (`direct_jk.cpp:1760-2334`):
   - `generated_exchange_available = direct_jk_generated_exchange_value_available(plan, spec)` (`direct_jk.cpp:1933-1934`). For LR this requires `direct_jk_bounded_value_enabled`, i.e. `bounded_value_opt_in && bounded_value_capability` (`direct_jk_plan.hpp:165-175`). It is false.
   - So `dispatch.canonical_exchange = true` (`direct_jk_plan.hpp:27-40`; `direct_jk.cpp:1939-1942`).
   - `rys_direct_values` also requires `bounded_value_capability` (`direct_jk.cpp:2043-2048`). It is false.
   - LR therefore enters the canonical bucket loop (`direct_jk.cpp:2059-2308`).

**The single gate behind all of this [V].**
- `bounded_value_capability = allow_bounded_shell_fallback && !shared->value_capability` (`src/scf/cuda/direct_coulomb.cpp:384`).
- `value_capability = (present & value_mask) == present` (`direct_coulomb.cpp:111-114`), where `value_mask` covers generated classes 0..19 plus native dddd (`src/scf/cuda/direct_constants.hpp:92-96`).
- An s/p/d basis is fully covered, per the constants. **[I]** The runtime mask also depends on the build's `generated::enabled_fock_shell_class_mask()`. The schedule string below is the check.
- So `bounded_value_capability == false`, and every Rys-engine and bounded-source branch for non-full-range K is off. This includes `enqueue_generated_exchange`, which refuses non-Full with `cudaErrorNotSupported` (`direct_coulomb.cpp:941-943`).
- The plan's schedule string says exactly this: `"generated-shell-coulomb+exchange/canonical-range-fallback"` (`direct_jk.cpp:1507-1510`).

### 1.2 Kernel tree inside the canonical loop **[V]**

The loop runs over 7×7 lower-triangular pair-angular buckets, i.e. 28 (first, second) launches per item. An s/p/d basis has 15 non-empty buckets (`direct_jk.cpp:2088-2092`).

- **Orders 3..9, when `plan->materialized_pair_order` exists.**
  - Kernel: `launch_materialized_canonical_jk_kernel` (`direct_jk.cpp:2245-2274`), which launches `materialized_canonical_jk_kernel` (`direct_jk_kernels.cu:143-209`, `1120-1187`) and inside it `contract_materialized_direct_pair_fock` (`direct_pair_materialized_cuda.py:101-377`).
  - Shape: one CTA per screened shell-pair×shell-pair task. Lanes are 32 for order ≤ 5 and 256 for orders 6–9 (`direct_pair_materialized_cuda.py:32-45`). The grid is ≤ 4096 CTAs (`direct_jk_kernels.cu:1131-1135`).
  - The admission condition for this LR-only call is `!fixed && !correction && 3 <= order <= 9` (`direct_jk.cpp:2245-2250`). `canonical_strict_j` is false because there is no Coulomb term.
- **Orders 0..2, and every order if materialized storage was not admitted.**
  - Kernel: `launch_canonical_jk_kernel` (`direct_jk.cpp:2275-2287`), which launches `canonical_jk_kernel` (`direct_jk_kernels.cu:375-505`).
  - Shape: **one thread per canonical AO quartet** (i≥j, k≥l, ij≥kl), with 64-thread blocks and ≤ 4096 blocks (`direct_jk_kernels.cu:1346-1351`).
- **Admission of the materialized storage.** It is optional and budget-bound (`direct_jk.cpp:1189-1355`). It needs `canonical_cartesian`, `canonical_pair_order` and the generated owner's primitive-pair cache, and it is charged after MD-J (`direct_jk.cpp:1469-1471`).
- **Which branch actually ran.** Check `plan->diagnostic.materialized_value_launches` (`direct_jk.cpp:2274`) and, under trace, the region labels `lr_direct_recompute/<bucket>` (`direct_jk.cpp:2146-2160`).
- **If the canonical source failed its budget.** `canonical_pairs == nullptr` (`direct_jk.cpp:1088-1109`), and LR goes to `launch_independent_jk_kernel` (`direct_jk.cpp:2310-2318`). Not expected at 129 AOs.

### 1.3 Granularity, precision, predicate and radial method **[V]**

- **Granularity.** Both kernels are fused value+contract: each value is evaluated and immediately scattered with `accumulate_direct_fock_integral(..., exchange_only)` (`direct_jk_kernels.cu:467-483`; `direct_pair_materialized_cuda.py:325-343`). No ERI buffer is materialized.
  - "Materialized" in the order 3–9 kernel means primitive-pair Hermite data staged in shared memory (`MaterializedDirectPairRecurrence`, `direct_pair_materialized_cuda.py:49-59`), not stored integrals.
  - K uses plain atomics. In SCF, `correction == nullptr` because it is set only for the fixed-mask route (`direct_jk.cpp:1863-1867`, `2066`, `2293-2302`).
- **Precision.** Strict FP64. `Scalar = double`; `MixedPrecisionFloat` is used only for mixed J (`direct_jk_kernels.cu:153`, `419-426`).
- **Screening predicate (the canonical geometry-only predicate).** Keep the AO quartet iff `Q_ij · Q_kl >= τ`.
  - `Q = plan->canonical_bounds`: the full-range Cartesian AO Schwarz bound from `launch_independent_jk_bounds_kernel(..., source, canonical_bounds, ..., true)` (`direct_jk.cpp:981-986`). It is row-major.
  - Per-AO gate: `direct_jk_kernels.cu:415-418`.
  - Row pre-pruning uses the same keys (`canonical_pair_rows_kernel`, `direct_jk_kernels.cu:244-262`; `direct_jk.cpp:1043-1057`).
  - The materialized route prunes shell rows by `max` of the canonical AO bounds (`materialized_pair_keys_kernel`, `direct_jk_kernels.cu:119-139`). It gates each AO on a bit-preserving column-major transpose, `materialized_bounds` (`direct_jk.cpp:1310-1318`), consumed by `direct_ao_quartet_survives_schwarz` (`direct_screening.cuh:16-24`; `direct_pair_materialized_cuda.py:184-189`). `matrix_index` is column-major (`matrix_index.cuh:8-11`).
  - The predicate has no density and no ω. Full-range Schwarz is a valid upper bound for erf/erfc (`direct_jk.cpp:465-467`).
- **Radial method.** McMurchie–Davidson-style Hermite recurrence with LR radial moments, not Rys and not a table.
  - Per-AO path: `primitive_eri_cartesian_shell_pairs` builds Hermite E for that AO and the range R tensor for every primitive quartet (`python/generativeqc_compiler/integral/direct_recurrence_cuda.py:680-735`), inside a K⁴ primitive loop per AO element (`direct_source_contraction_cuda.py:118-171`).
  - Materialized path: `fill_range_coulomb`, then `bounded_range_moments`, then `long_moments` (`src/scf/cuda/coulomb_auxiliary.cuh:163-201`).
  - `long_moments`: a positive series of up to 128 terms when θT ≤ nmax+1.5, otherwise erf plus upward recursion. A 64-point Gauss–Legendre fallback exists (`src/integrals/range_moments.hpp:57-107`, `136-207`).

### 1.4 Why LR is about 5× slower than generated full K (293 vs 57 ms)

Each mechanism is **[V]**. Their order of weight is unresolved **[I]**. It needs the per-bucket trace regions `lr_direct_recompute/<bucket>` (`direct_jk.cpp:2146-2160`), or nsys per-launch times. Note that bucket orders 3–9 (materialized) and 0–2 (per-AO) use different kernels.

1. **No sharing below the shell quartet in the per-AO kernel (orders 0–2).**
   - `canonical_jk_kernel` re-runs the whole K⁴ primitive loop, with LR moments and per-AO Hermite E, for every AO component (`direct_jk_kernels.cu:471-475` → `direct_source_contraction_cuda.py:118-171`).
   - The redundancy is small here: at most 9 components per shell quartet, e.g. (ps|ps) and (pp|ss).
   - The per-quartet primitive count is large: a 6-primitive core 1s gives 6⁴ = 1296 primitive quartets for (1s 1s|1s 1s).
   - So this bucket is likely moment-bound, not redundancy-bound. **[I]**
   - It becomes the dominant kernel for all orders only if the materialized storage was refused.
2. **Serial per-primitive-quartet preparation in the materialized kernel (orders 3–9, including (pp|pp) and every d class).**
   - Thread 0 alone prepares bra/ket Hermite E (except order 3) and the R tensor via LR moments. There are two `__syncthreads` per primitive quartet while the other lanes idle (`direct_pair_materialized_cuda.py:227-309`; axis parallelism only for order 3, `:128`).
   - Generated K kernels instead use class-specialized Rys or packed/work-bucket schedules (`direct_fock_lowering.hpp:82-133`).
3. **No density screening.** The canonical LR visits 88% of canonical values by construction. Generated full K uses density-weighted shell screening plus a coarse ket tail (`production_emission.py:495-586`).
   - Unknown: how much full K prunes on this molecule. Its admitted census (`fp64_work_count` / `admitted_shell_counts` in `direct_coulomb.cpp:802-807`) would fix the "same work" baseline.
4. **More expensive radial seed.** `long_moments` uses series/erf per primitive quartet (`range_moments.hpp:69-107`). Generated kernels use an order-specialised `boys_values` (`production_emission.py:53-91`) or fitted Rys roots (`lowering/fock_component.py:44-57`).
5. **Launch structure.** About 15 non-empty serialized bucket launches per build, each with small grids for a small molecule (`direct_jk.cpp:2089-2291`). This gives tail and occupancy loss. Generated K launches one persistent-worker kernel per class over a global task head (`direct_coulomb.cpp:796-818`).
6. **Trace overhead, if the 293 ms is a traced number.** See §0.

Scatter is not a differentiator. Generated K also scatters per integral with atomics (`lowering/fock_accumulation.py:6-100`). Only the Rys engine reduces into AO-pair registers first (`direct_rys_values.cu:3597-3606`).

---

## 2. Q2: `launch_bounded_shell_range_exchange_source`, and what P1(a) wired

### 2.1 What it computes **[V]**

- **Call chain.** `direct_jk_kernels.cu:1746-1764` → `launch_bounded_direct_range_exchange_fock_kernel` (`direct_bounded_fallback.cu:1205-1229`) → `bounded_direct_shell_quartet_kernel<U, DirectScreeningPurpose::Fock, Force=false>`, with the default template arguments `FixedRadialOperator=-1` (runtime) and `MaximumAngularOrder=12` (`direct_bounded_fallback.cu:143-158`). Launch bounds are `__launch_bounds__(kBoundedDirectThreads, 1)`.
- **Output.** It computes raw LR (or SR) K: exchange coefficient −0.5/−1.0 with `exchange_only=true` (`:1220`, `:1227`). It is a Fock contribution, not a "source" carrying extra work.
- **Screening: present, and density-weighted.** This is already a predicate change relative to canonical.
  - Block-pair screen with `system_density_bounds` (`direct_bounded_fallback.cu:248-254`; `direct_screening.cuh:99-128`).
  - Shell-quartet screen `Q_ab Q_cd · max|D_exch| >= τ` (`direct_bounded_fallback.cu:309-312`; `direct_screening.cuh:26-75`).
  - Per-AO Schwarz on `shared.schwarz` (`direct_fock_quartet.cuh:87-90`).
- **Evaluation.** With `enabled_mask = 0`, nothing is claimed as "generated" (`direct_task_encoding.cuh:193-199`), so every quartet is queued (`direct_bounded_fallback.cu:322-336`). For Fock + range, all angular orders, including 0–3, go to the warp fallback (`:525-537`, `:589-595`), then `contract_bounded_direct_fock_subtile` (runtime 13-way `__noinline__` switch, `direct_bounded_contraction.cuh:35-68`), then `contract_fock_direct_quartet_subtile`. There, **each lane evaluates one AO quartet with its own full primitive loop** (`direct_fock_quartet.cuh:76-110` → `direct_source_contraction_cuda.py:118-171`), and accumulates with atomics (`direct_fock_quartet.cuh:120-123`).

### 2.2 What P1(a) wired **[V, p1 diff]**

- **Enable switch.**
  - It sets the new flag `GeneratedExchangePlan::diagnostic_bounded_erf` (`p1: direct_coulomb.hpp +129`) when `GENERATIVEQC_DIAG_BOUNDED_ERF=1 && force_capability && value_capability && all shells <= d` (`p1: direct_coulomb.cpp +385-390`).
  - **The prototype was active only on a derivative-capable (forces) plan.**
- **Routing.**
  - `direct_jk_generated_exchange_value_available` returns true for restricted LR with no Coulomb (`p1: direct_jk_plan.hpp +172-175`).
  - `enqueue_cuda_direct_rsh_values_device` returns `NOT_IMPLEMENTED` (`p1: direct_jk.cpp +2341-2345`).
  - So LR goes to `enqueue_generated_exchange`, then to the non-Full branch.
- **It explicitly bypassed the Rys engine.** `if (!p.diagnostic_bounded_erf && direct_rys_values_enabled() ...)` (`p1: direct_coulomb.cpp +880-883`) forces `launch_bounded_shell_range_exchange_source`.
- **Unrelated parts.** The other diff hunks are resident-replay diagnostics (`GENERATIVEQC_DIAG_ERF_REPLAY*`, `DirectJkResidentProducer`) and do not touch the Direct control path.

### 2.3 Why about +2 s per build

The cost of the bounded source is ≈ 293 ms + 2.06 s ≈ 2.35 s per build: (33.1 − 7.6) s / 12.4 builds ≈ 2.06 s per build. **[I]**, assuming nothing else changed.

- **It does screen**, and density-weighted, so the slowdown is not missing screening. **[V]**
- **Per-AO recomputation without sharing across the shell quartet. [V]**
  - Every lane re-derives E coefficients and LR moments for all primitive quartets.
  - **[I]** Redundancy relative to a shell-shared recurrence scales with the component count: 9–81 for p shells, up to 1296 for (dd|dd).
  - This is the same defect as the canonical orders 0–2, but here it applies to every order. The canonical orders 3–9 at least share primitive-pair data per CTA.
- **Unspecialized instantiation. [V]**
  - Runtime radial operator, a 0..12 angular switch of `__noinline__` callees, and `__launch_bounds__(...,1)`.
  - **[I]** These imply large register/stack frames and low occupancy. The SPD stack lease is 16 KiB (`direct_coulomb.cpp:235-239`).
- **Warp-per-shell-quartet drain. [V]** Tiles of 256 AO quartets are walked in 32-lane subtiles (`direct_bounded_fallback.cu:597-716`). Small classes waste lanes. **[I]**
- Per-shell launches are not the cause: it is one persistent launch. **[V]**

### 2.4 Is it intended as a Fock-build kernel?

**No. [V]** It is the retained through-f/HF bounded fallback.
- `direct_jk_plan.hpp:17-21` and `:71-75`: SR/LR through it requires an "internal qualification switch, deliberately disabled for production".
- On master, even when `bounded_value_capability` is true, the non-Full branch uses the Rys engine by default. The bounded source is reached only with `GENERATIVEQC_DISABLE_DIRECT_RYS_VALUES=1` (`direct_coulomb.cpp:852-881`; env at `:705-708`).

**Consequence:** P1(a) says nothing about the Rys engine's LR cost.

---

## 3. Q3 (main): can LR use the class-specialized generated streaming K kernels under the canonical predicate?

**Short answer.** Not today, because the generated kernels have no erf support. It is possible with three changes, and the retained set can then be made identical to the canonical one:
- (a) attenuate the radial seed in the generator;
- (b) run on a separate density-free topology;
- (c) drive the shell prefilter and the AO gate from the canonical bounds.

### 3.1 Attenuated Boys argument: not supported **[V]**

- The streaming K ABI has no ω/range parameter (`production_emission.py:317-376`). The task signature is the same in `lowering/fock.py:353-364`.
- **Radial seeds are full-range only:**
  - Hermite/Boys lowerings call `boys_values<N>(rho · |PQ|²)` with `(−2ρ)^n` powers and the prefactor `34.98…/(pq√(p+q))` (`lowering/common.py:361-372`; `lowering/dispatch.py:950`, `:1001`).
  - Rys component-lane and shared-xy lowerings: roots at `rho·|PQ|²` (`lowering/fock_component.py:328-338`).
  - Rys-task lowering: same pattern (`lowering/fock_rys_task.py:139-144`).
- **Required change (standard identity), with θ = ω²/(ω²+ρ):**
  - Rys: roots at θT, `t² ← θ·t²`, `w ← √θ·w`. Master already implements exactly this for its Rys engine (`src/scf/cuda/direct_rys_tables.cuh:8514-8531`).
  - Hermite/Boys: `F_n(ρR²)·(−2ρ)^n` becomes `F_n(θρR²)·(−2θρ)^n` with prefactor × √θ. This is the same function as `long_moments` (`range_moments.hpp:57-58`).
  - Primitive-pair data already carries p, q and P (`src/scf/cuda/packed_basis.hpp:22-29`). **[I]** The extra cost is one division and one sqrt per primitive quartet.
- **Native dddd.** It is not generated (`direct_constants.hpp:85-96`). Its consumer, `contract_materialized_direct_pair_fock` / `contract_fock_direct_quartet_subtile`, already takes `range, omega` (`direct_bounded_dddd.cu:150-177`; `direct_pair_materialized_cuda.py:359-377`), but the call sites currently pass Full. Plumbing only.
- **Precedent for ω specialization.** The derivative AOT packages compile-time `OmegaMilli=300` (`direct_bounded_contraction.cuh:142-178`, `:216-236`). An LR value variant can follow the same pattern: compile-time ω = 0.3, plus a runtime-ω path.

### 3.2 Can density-bound skipping be disabled? Yes **[V]**

Use a topology whose density pointers are null.
- `_stream_survives` falls back to "legacy Schwarz-only" when `shell_pair_density_bounds == nullptr` (`production_emission.py:506-511`).
- The coarse tail uses `system_pair_density_bounds == nullptr ? 1.0` (`production_emission.py:435-440`, `:563-586`).
- The restricted component-admission fast loop is entered only when both density pointers are non-null (`production_component_queue.py:43-48`). Otherwise the original worker runs (`production_exchange_queue.py:316-336`).
- Native dddd runs Schwarz-only when `density_bounds == nullptr` (`direct_bounded_dddd.cu:103-115`).
- The topology is one small device struct (`direct_coulomb.cpp:583-606`). A second "LR geometry-only" copy costs `sizeof(GeneratedShellPairStream)`.

### 3.3 Would the retained set equal the canonical one? Only with canonical bounds **[V mechanism / I risk]**

- **AO gate.** The generated tasks gate each component on their `schwarz_bounds` argument (`lowering/fock.py:386-394`; `lowering/fock_rys_task.py:102-106`). Today that argument is `shared.schwarz`.
- **`shared.schwarz` comes from a different producer.** It is built by `launch_build_schwarz_and_shell_pair_bounds_packed_kernel` (`direct_coulomb.cpp:293-295`), not by the canonical `launch_independent_jk_bounds_kernel` (`direct_jk.cpp:981-986`). The code already treats bitwise threshold differences as real (`direct_jk.cpp:1310-1313`). **[I]** Using `shared.schwarz` would therefore change the predicate at the ulp level near τ.
- **Required for an identical predicate:**
  1. **AO gate:** pass `plan->materialized_bounds`, the transposed canonical bounds in the column-major `matrix_index` layout (`direct_jk.cpp:1309-1318`; `matrix_index.cuh:8-11`). If materialized storage was not admitted, allocate the transpose for this route.
  2. **Shell prefilter and coarse ket tail:** `topology.shell_pair_bounds` must be ≥ the max canonical AO bound in each shell pair, and `pair_order` must be sorted descending by the same keys. The tail `break` relies on that order (`direct_coulomb.cpp:307-314`; `production_emission.py:563-586`). Build them from `materialized_pair_keys_kernel` (`direct_jk_kernels.cu:119-139`).
  3. **Refuse the route** when `canonical_cartesian == false` (public-AO canonical source, `direct_jk.cpp:891-897`). There the AO spaces differ.
  4. **Triangle orientation.**
     - The canonical kernel stores only `first >= second` pairs (`direct_jk.cpp:914-921`) and reads that orientation (`direct_jk_kernels.cu:411-416`).
     - Consumers that reorder shells by angular momentum may read the other triangle. Examples: Rys at `direct_rys_values.cu:2568-2570`, gating on `matrix_index(i, j, n)` at `:2729`; generated tasks via `stream_populate_task`, `production_emission.py:594-686`.
     - `direct_jk.cpp:1310-1313` states the two triangles need not be bitwise equal.
     - So gate on a copy whose upper triangle mirrors the canonical lower triangle, or index by (max, min).
     - I have not opened the generated `*_matrix_index` helper or its component orientation.
- **With 1–4, the shell filters become conservative supersets and the AO gate reads exactly the canonical values. [I]** The individual gates are [V]. Retained-set equality is a design claim that must be proved by the census test in Option 1.
- **Order of evaluation differs.** Rys/fitted roots replace LR moments, so parity is at the rounding level, not bitwise. **[I]**

### 3.4 What has to change

- **Generator.** Add an attenuated variant to each K lowering that the H100 profile selects:
  - `lowering/fock_component.py:328-338` (component-lane Rys and shared-xy);
  - `lowering/fock_rys_task.py:139-144`;
  - `lowering/common.py:361-372` and `lowering/dispatch.py:950/1001` (Boys/Hermite);
  - signature: `production_emission.py:317-376`;
  - registry and launch wrappers: `production_registry.py`, `src/scf/aot_shell_registry.hpp:154-200`.
  - **[I]** H100 reports an FP32:FP64 ratio of 2, so the restricted default includes shared-Rys-xy streaming (`direct_fock_lowering.hpp:88-92`). That family must get the attenuated variant too.
- **Launcher.**
  - `enqueue_generated_exchange_prepared`, non-Full branch (`direct_coulomb.cpp:851-882`): call the attenuated launchers with the LR topology and canonical AO bounds.
  - Write into the second `direct_exchange` plane for RHF. It is `2*cartesian` and already used this way by the fused RSH path (`direct_coulomb.cpp:1611-1613`).
  - Gate: `enqueue_generated_exchange` (`direct_coulomb.cpp:941-943`), `direct_jk_generated_exchange_value_available` (`direct_jk_plan.hpp:165-175`) and the dispatch at `direct_jk.cpp:1933-1942`.
- **Plan preparation.** In `direct_jk.cpp` after `prepare_materialized_values` (`:1471`): allocate the LR topology copy, canonical shell keys, the sorted order, and the transposed bounds if absent. **[I]** Cost is O(shell pairs) plus N² doubles.
- **Accumulation and compensation ownership. [V]**
  - The SCF canonical LR uses plain atomics: `exchange_correction == nullptr` unless `fixed` (`direct_jk.cpp:1863-1867`, `2066`).
  - Generated K also writes a plain plane (`direct_coulomb.cpp:802-807`).
  - Only J owns compensation planes (`direct_coulomb.cpp:41-47`, `1433-1437`, `1521-1524`).
  - So no new compensation ownership is needed for SCF.
  - The fixed-mask, census and response consumers must stay on the canonical route. They require the canonical census (`direct_jk.cpp:1943-1944`, `2032-2048`).

### 3.5 The alternative already on master: the Rys value engine **[V]**

- **What exists.**
  - `launch_direct_rys_values` covers all 55 classes with templated kernels (`direct_rys_values.cu:3691-3826`).
  - It has dedicated LR-only kernels for s/p/d: small, subwarp, warp and CTA (`:3630-3653`; small LR kernel at `:2486ff`).
  - It uses exact LR roots via `direct_rys_roots_lr` (`:2679`) and reduces in registers before scatter (`:2745-2800`).
  - It is off for this workload only because of the §1.1 gate.
- **Not predicate-preserving as is:**
  - system density gate: `:2557-2563`, `:2594-2607`;
  - shell density gate: `rys_shell_quartet_survives(... density_bounds ...)` (`:2609-2611`, body `:199-242`; reads density bounds unconditionally);
  - geometry-only primitive cut `prim_tol = τ·1e-6` (`:2512`, `:2663`). This is not the canonical predicate.
- **To neutralize:**
  - add `bool geometry_only` to `DirectRysValueLaunch` (`direct_rys_values.hpp:20-44`);
  - under it, skip the `sys_d_max` factors and density terms and set `prim_tol = 0` in the four kernels that the LR-only dispatch (`:3630-3653`) actually launches:
    - `small_lr`: `:2512`, `:2557-2563`, `:2594-2611`, `:2663`;
    - `subwarp_lr` (`:2864ff`): `:2913`, `:2957-2961`, `:3001-3006`, `:3060`;
    - `warp_lr` (`:3246ff`): `:3296`, `:3340-3344`, `:3384-3389`, `:3443`;
    - `cta`, used for dddd: `:1537-1600`, `:1700`;
  - make `rys_shell_quartet_survives` (`:199-242`) skip its density reads in this mode;
  - pass the LR topology and canonical AO bounds as in §3.3.
- **What would still need a separate decision:** keeping any primitive cutoff. Removing it is required for canonical identity.

### 3.6 One fused full+erf K pass

- **Rys form.**
  - The radial part differs per operator, so the TRR/HRR must run for both root sets. Master's fused Rys path computes both (`direct_coulomb.cpp:1621-1653`; e.g. `direct_rys_values.cu:1129-1141`).
  - Shared: task enumeration, primitive-pair loads, geometry, AO-coefficient and density loads.
  - **[I]** Root-dependent work roughly doubles.
- **Hermite form: combine before the recurrence.**
  - `fill_range_coulomb(..., full_range_scale)` adds `s·F_n^full` into the LR moments and runs one recurrence and one contraction for `LR + s·Full` (`coulomb_auxiliary.cuh:186-201`). Today only the resident sink uses it (`direct_pair_materialized_cuda.py:281-283`).
  - **[I]** Marginal cost over full K alone is about one extra moment vector per primitive quartet.
  - The KS owner already accepts a combined slot:
    - `enqueue_primary_jk` clears K and lets the range slot carry both terms (`cuda_ks.cpp:890-902`);
    - `enqueue_combined_exchange` (`cuda_ks.cpp:3644-3648`);
    - `s = c_full/c_LR` (`src/scf/cuda/direct_jk_source_lease.cpp:22-36`).
- **Predicate union.**
  - LR must traverse the full canonical geometry set.
  - With identical AO bounds, full K's retained AO set is a subset of it: its per-component gate is pure Schwarz (§3.3). **[V gate; I subset given identical bounds]**
  - To keep full K's density predicate unchanged, give each shell quartet `s_eff = s` if the density gate passes, otherwise 0. With combined-R this is free.
  - Otherwise full K becomes geometry-screened and its cost rises toward the LR work count.
- **Bounds [I].** Fused time is at least max(full K alone, LR alone) and at most their sum. Against 57 ms and the new LR cost, the extra gain over separate passes is at most `min(57, LR_new)` ms per build.

---

## 4. Q4: incremental Direct J/K (ΔD) on master

### 4.1 Admission and what excludes RSH **[V]**

- **Auto admission at method preparation.** `options.incremental_direct_jk_auto` requires `cuda_matched_global_hybrid` and `!execution_plan.range_exchange && !nonlocal_correlation`, plus screening 1e-12 and tolerances 1e-9/1e-5 (`src/methods/dft_method_preparation.cpp:845-861`).
- **Auto admission in KS.** `admit_ks_incremental_cold_auto` requires `!has_range_correction` for both the hybrid and Coulomb domains (`cuda_ks.cpp:2133-2147`; `src/dft/ks_incremental_policy.hpp:22-31`). It also requires `standard_convergence_model` (`cuda_ks.cpp:2140`).
  - For ωB97X that is `standard_wb97x_model` (spherical basis, ≤ d, `partition_iterations == 3`, `cuda_ks.cpp:2101-2105`). A Cartesian 6-31G(d) setup would also fail this gate. **[V gate; I which applies to your runs]**
- **The explicit controller already admits RSH. [V]**
  - `GENERATIVEQC_KS_INCREMENTAL_DIRECT_JK=1` sets `options.incremental_direct_jk` (`dft_method_preparation.cpp:806-841`).
  - The policy then admits it with `range_incremental_eligible`: CUDA, exact LR, no Coulomb (`cuda_ks.cpp:2113-2117`, `2149-2153`).
  - Storage reserves `incremental_anchor_range_exchange` (`cuda_ks.cpp:225-228`), and `finalize_incremental_jk_components` adds and copies the LR anchor (`cuda_ks.cpp:4183-4185`, `4202-4204`).
  - **[V]** RSH is admitted at the policy level. **[I]** A complete ωB97X solve under the explicit controller is unverified. So the RSH exclusion appears to be auto-admission policy (qualification), not missing machinery.
- **Other delta controllers do not apply to ωB97X:**
  - `admit_fixed_anchor_delta` is ωB97M-V + VV10 only (`src/dft/application_precision.hpp:189-196`; `cuda_ks.cpp:2186-2205`);
  - `prepare_fast_anchor_jk_density` uses deltas only in VV10 stages (`cuda_ks.cpp:4036-4049`).
- **Proposal coarse screening** (1e-9 for the first 8 deltas, `ks_incremental_policy.hpp:75-81`; `cuda_ks.cpp:935-948`) needs MD-J and full-range-only K (`direct_jk.cpp:2510-2516`). Otherwise it falls back to ordinary screening.

### 4.2 Global-hybrid strict closure and final proof **[V]**

1. Once density change and residual pass, `refine_incremental_energy` switches to full-density builds (`cuda_ks.cpp:4115-4135`). Deltas are then refused (`:4094-4095`).
2. Convergence requires `incremental_energy_full_builds >= 2`, i.e. two consecutive full-density energies (`cuda_ks.cpp:4686`).
3. A Standard owner then runs `probe_current_final_state()` (`cuda_ks.cpp:4754-4756`).
4. The qualifying full build is re-accounted as the final audit and the solve closes (`cuda_ks.cpp:4901-4910`).
5. The final-state read treats the operator as ordinary only if `final_closure && incremental_energy_full_builds >= 2` (`cuda_ks.cpp:5404-5410`).
   - Its device product proof `full_range_global_hybrid` excludes range correction (`cuda_ks.cpp:5411-5423`).
   - RSH keeps the reference final-state path regardless of incremental.

### 4.3 Extending to an RSH

- **Full-range J/K.**
  - Lift the two auto gates (`dft_method_preparation.cpp:856`; `cuda_ks.cpp:2137`) for RKS ωB97X Direct.
  - Resolve the `standard_wb97x_model` basis gate.
  - Keep the existing closure in §4.2.
  - Everything else, including anchors, closure and the canonical probe, already runs (§4.1).
- **erf part.** Keep LR on the full D every build:
  - pass `density` instead of `jk_density` at `cuda_ks.cpp:4355`;
  - skip the LR anchor add/copy at `:4183-4185` and `:4202-4204`;
  - optionally drop its storage at `:225-228`.
  - **[I]** This removes an anchor+delta rounding chain at zero cost, because:
- **ΔD does not reduce erf work under the canonical geometry-only predicate. [V]**
  - Both canonical kernels screen on `Q_ij·Q_kl ≥ τ` only (`direct_jk_kernels.cu:415-418`; `direct_pair_materialized_cuda.py:184-189`). Row pruning uses geometry keys only (`direct_jk_kernels.cu:244-262`).
  - The density enters only as a multiplier inside the scatter. A ΔD build therefore visits exactly the same values as a full-D build and costs the same about 293 ms.
  - The comment at `direct_jk.cpp:2251-2254` states this ("preserving a linear signed-density operator at a fixed threshold").
  - ΔD could only reduce LR work with a density-weighted predicate, which needs a separate decision.

---

## 5. Q5: J at 84 ms versus GPU4PySCF MD J at 30 ms

- **[V] Master already has an MD/Hermite Direct J path, and it is preferred.**
  - `md_coulomb = plan->md_j.minimum_bounds && coulomb && !fixed && !mixed_j && !census && derivative_order == 0` routes J to `launch_md_j` (`direct_jk.cpp:1937-1974`).
  - `launch_md_j`: density bounds, then `md_j_density` (D contracted into Hermite space per primitive pair), then the reference/primitive engine (or reciprocal potentials), then `md_j_project` (`src/scf/cuda/direct_md_j.cu:444-486`). This is the GPU4PySCF-style structure.
  - The default engine is "primitive" (`direct_jk.cpp:205-214`, `320-343`).
  - Prepared only if all hold (`direct_jk.cpp:189-195`, `1356-1468`):
    - no `GENERATIVEQC_DISABLE_MD_J=1`;
    - `nbf >= 8`;
    - all shells ≤ d;
    - `derivative_order <= 1`;
    - `!active_device_resource_ledger || optional_coulomb`;
    - storage fits `optional_available()`, capped at `kMdJDefaultReservation = 128 MiB` under a ledger (`src/scf/cuda/direct_md_j.hpp:13-18`).
  - Discriminator: the plan schedule becomes `"md-j-primitive/retained-k"` when MD is active (`direct_jk.cpp:1529-1532`).
- **[I] Why the measurement saw generated J.** Code cannot settle this. Candidates, in order:
  1. a traced run, since the census disables MD-J (§0);
  2. a public resource ledger without the optional-Coulomb promise;
  3. budget.
- **[V/I] Why generated J is slow.** Generated J reuses the four-index Cartesian streaming kernels with the Coulomb consumer (`direct_coulomb.cpp:1490-1508`).
  - J lowering defaults to "incumbent", not the tuned K Rys-task or shared-xy (`direct_fock_lowering.hpp:30-35`; `direct_coulomb.cpp:223`).
  - It scatters into two compensated planes (`direct_coulomb.cpp:41-47`, `1521-1524`).
  - **[I]** It evaluates every Cartesian component instead of contracting D into Hermite space once per pair, which MD-J does.
- **[I] No GQC MD-J timing exists in the supplied facts.** The 30 ms is GPU4PySCF on ΔD; GQC's 84 ms is on full D. The only bound on what MD-J can save is the 84 ms per build itself.

---

## 6. Ranked implementation options for the Direct arm

Budget arithmetic (per build ≈ 12.4 builds/endpoint): LR 293 ms (≈3.6 s/endpoint), J 84 ms (≈1.0 s), K 57 ms (≈0.7 s). No LR option can save more than 293 ms per build.

### Step 0, prerequisite (no code)

- Re-time J, K and LR untraced.
- Record `diagnostic.schedule`, `materialized_value_launches`, and the generated-K admitted counts (`fp64_work_count` / `admitted_shell_counts`) for the density-screened K.
- Resolve the 22.3 M versus 129-AO mismatch.
- This sets the real baselines for every option below. **[I]**

### Option 1: LR through the existing Rys engine in a new geometry-only mode (recommended first)

- **Files and functions.**
  - `src/scf/cuda/direct_rys_values.hpp:20-44`: add `geometry_only`.
  - `src/scf/cuda/direct_rys_values.cu`: the screening sites listed in §3.5 (density terms and `prim_tol`). `launch_direct_rys_values` is unchanged.
  - `src/scf/cuda/direct_coulomb.cpp:934-947` (`enqueue_generated_exchange` gate) and `:851-870` (fill the LR request with the LR topology, canonical-transposed AO bounds and `geometry_only = true`).
  - `src/scf/cuda/direct_coulomb.hpp`: `GeneratedExchangePlan` gets an LR topology pointer and a bounds pointer.
  - `src/scf/cuda/direct_jk.cpp:1471` area: build canonical shell keys and the sorted order (reuse `materialized_pair_keys_kernel`). Also build a column-major AO-bound copy in which both triangles carry the canonical `first >= second` value (§3.3, requirement 4). Also `:1933-1942`.
  - `src/scf/cuda/direct_jk_plan.hpp:165-175`: availability.
  - Refuse the route if `!canonical_cartesian` or any f shell, unless qualified separately.
- **Expected effect. [I]**
  - LR becomes a class-specialized, register-reduced Rys pass over the same retained set as today.
  - Plausible range: 50–120 ms. That saves about 170–240 ms per build, about 2.1–3.0 s per endpoint (cap 3.6 s).
- **Risks.**
  - The Rys engine's s/p/d performance has never been qualified; it was built for through-f.
  - RHF half-scatter and symmetrization depend on the symmetric-density check (`direct_rys_values.cu:3703-3725`). A ΔD is also symmetric.
  - The radial method changes from LR moments to Chebyshev Rys roots, so results differ at roundoff.
  - The `direct_rys_lr_equals_full` shortcut is documented as asymptotic, not bitwise (`direct_rys_tables.cuh:8533-8549`). Disable it in geometry-only mode, or qualify it separately.
- **Qualification tests.**
  - **Retained-set equality:** an AO-quartet census per bucket equals the canonical census (`canonical_values_visited`), with the census reduced per warp, not per component.
  - **Matrix parity:** K_LR against canonical, max-abs and relative, on a dddd-containing molecule, at ω = 0.3 and one non-0.3 ω.
  - **SCF parity:** total energy within 1e-10 Eh, same iteration count and same convergence flags over the endpoint set.
  - UKS either refused or tested.
  - **Caps:** the route is refused when canonical storage or the LR topology does not fit, and falls back to the canonical path.
  - **Memory:** O(shell pairs) plus N² doubles, charged to the provider budget.

### Option 2: make MD-J actually run for Direct J (if Step 0 shows it was not admitted)

- **Files.**
  - `src/scf/cuda/direct_jk.cpp:1361-1364` (ledger/optional admission) and `:1937-1938`. Let the census-bearing traced runs keep MD-J; the J census is not needed for range K.
  - Or the resource-promise policy behind `direct_coulomb_optional_authorized` (`direct_jk.cpp:93-98`).
- **Expected effect. [I]** Bounded above by the 84 ms per build of J (about 1.0 s per endpoint). There is no GQC MD-J timing to set a target; GPU4PySCF's 30 ms is on ΔD. Zero if MD-J was already active untraced.
- **Risks.**
  - Ledger accounting, within the 128 MiB cap.
  - MD-J's density error cap (`kMdJDensityErrorCap = 1e-12`, `direct_md_j.hpp:19`) is a density-weighted J omission. It is already the production J contract, so no LR predicate is involved.
- **Tests.** J parity against generated J; endpoint energy and iterations; no regression in ledger-constrained public runs.

### Option 3: generated attenuated LR streaming K (generator route)

- **Files.**
  - `python/generativeqc_compiler/integral/lowering/fock_component.py:328-338`
  - `lowering/fock_rys_task.py:139-144`
  - `lowering/common.py:361-372`
  - `lowering/dispatch.py:950/1001`
  - `production_emission.py:317-376` (signature: `omega`, or a compile-time `OmegaMilli=300` variant set)
  - `production_registry.py`, `src/scf/aot_shell_registry.hpp:154-200`
  - `src/scf/cuda/direct_coulomb.cpp:851-882`: launch with the LR topology (null density, canonical keys) and the mirrored canonical AO bounds (§3.3, requirements 1–4)
  - `direct_bounded_dddd.cu:150-177`: pass `range, omega`
- **Expected effect. [I]** LR cost near generated full K (57 ms), scaled up by geometry-retained over density-retained work. Plausible 60–90 ms, saving about 200–230 ms per build, about 2.5–2.9 s per endpoint.
- **Risks.**
  - Large change touching every selected K lowering family and the registry ABI.
  - Compile time and binary size roughly double for K.
  - Boys threshold behaviour at small θT needs its own accuracy audit.
- **Tests.** As for Option 1, plus generator codegen tests for each lowering, H100 per-class timing against canonical, and class-coverage tests (no class silently left on the canonical route).
- **Why third:** Option 1 reaches the same predicate with an existing, class-specialized erf engine. Do Option 3 if Option 1's s/p/d timing disappoints.

### Option 4: auto-incremental ΔD for full-range J/K of ωB97X, with LR on full D

- **Files.**
  - `src/methods/dft_method_preparation.cpp:851-860`
  - `src/dft/cuda_ks.cpp:2133-2147` (auto gates; the `standard_wb97x_model` basis gate at `:2101-2105`)
  - `cuda_ks.cpp:4355` (LR on `density`)
  - `:4183-4185`, `:4202-4204`, `:225-228` (drop the LR anchor)
- **Measurable today without code [V admission / I end-to-end]:** `GENERATIVEQC_KS_INCREMENTAL_DIRECT_JK=1` admits RSH at the policy level, with LR on ΔD. A complete ωB97X solve under it has not been verified.
- **Expected effect. [I]** No LR savings (§4.3). Savings on delta builds come from density screening of J/K on ΔD only, so the cap is (84+57) ms × (delta builds / 12.4). Realistically about 0.3–0.8 s per endpoint. Smaller if Option 2 already moved J to MD.
- **Risks.**
  - Full-versus-delta screening alternation in energies. Mitigated by the existing two-full-build closure (`cuda_ks.cpp:4686`, `4901-4910`).
  - Auto storage admission (`ks_incremental_policy.hpp:36-41`).
- **Tests.**
  - Endpoint energies and forces against the non-incremental run.
  - Counters `delta_builds`, `post_scf_full_builds`, `incremental_energy_full_builds >= 2`.
  - The canonical probe passes.
  - Iteration count does not grow.

### Option 5: one fused full+LR K pass (after Option 1 or 3)

- **Files.**
  - Rys form: `direct_rys_values.cu` fused kernels, with per-output predicates (density for full, geometry for LR).
  - Hermite/generated form: the generator plus a combined-R `full_range_scale` path (`coulomb_auxiliary.cuh:186-201`).
  - KS combined slot: `cuda_ks.cpp:890-902` and the `enqueue_range_correction` call.
- **Expected effect. [I]** At most `min(57, LR_new)` ms per build over Option 1 or 3. Realistically 20–50 ms per build, about 0.25–0.6 s per endpoint.
- **Risks.**
  - Predicate union (§3.6).
  - Output contract: full K and LR combined into one slot, with the energy assembled from that slot.
  - Interaction with incremental, if Option 4 runs full K on ΔD while LR stays on full D. These are incompatible in one pass unless both use the same density.
- **Tests.** Parity of the combined slot against separate K and LR; energy decomposition; the per-output retained-set census.

**Not recommended:** P1(a)'s bounded source in any form. It is about 8× slower than the current canonical LR (§2.3) and already changes the predicate.
