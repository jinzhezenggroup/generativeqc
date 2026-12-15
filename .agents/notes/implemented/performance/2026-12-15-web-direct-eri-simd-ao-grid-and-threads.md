# Decision: Parallel Direct/Packed ERI Fock Contraction, Radial-Factorized SIMD128 AO Grids, Cold-Start Acceleration & 12-Thread WASM Tuning

Status: implemented
Date: 2026-12-15

## Problem

On both WebAssembly (pthreads) and native CPU hosts, several core bottlenecks limited interactive and medium-molecule SCF/DFT throughput:

1. **Serial warm Direct ERI & Packed ERI Fock contraction**:
   - `CoulombShellStream::visit` only parallelized cold-pass ERI evaluation, still ran `sink(ao, eri)` Fock accumulation serially on the main thread, and ran 100% single-threaded on every subsequent warm SCF iteration (`cache_ready == true`).
   - In addition, `#include "runtime/web_threads.hpp"` in `src/integrals/s_integrals.cpp` was guarded inside `#ifdef __EMSCRIPTEN__`, leaving `GENERATIVEQC_HAS_HOST_THREAD_POOL` undefined on native CPU builds and serializing `build_packed_coulomb_eri`, Schwarz diagonal setup, and `CoulombShellStream` on native hosts.
   - `contract_packed_orbits` in `src/scf/fock_build.cpp` was single-threaded even when contracted over packed spherical ERIs.
   - `df_host_worker_count` / `run_df_host_parallel_workers` in `src/integrals/s_integrals_internal.hpp` forced single-threaded execution on Emscripten even when pthreads were enabled.
2. **Per-primitive redundant AO jet evaluation**:
   - `AoBasis::evaluate` in `src/dft/ao_grid.cpp` evaluated polynomial derivatives and `accumulate_spatial_jets` inside the primitive contraction loop for every `(point, primitive)` with runtime switches and no tile bounding-box or per-primitive radius screening.
3. **Slow cold starts & xTB warm-start bypass in the Web bridge**:
   - `examples/web/bridge.cpp` left `options.initial_guess = nullptr` (Hcore cold start) for all RHF/RKS runs and bypassed `WarmOptimizeSession` for `gfn2-xtb`/`gfn1-xtb`.
4. **6-thread WASM pool cap and `-O2` link**:
   - `max_web_threads()` and `-sPTHREAD_POOL_SIZE` were capped at 6 threads and linked at `-O2`.

## Decision

1. **Chunk-checkpointed parallel `CoulombShellStream::visit_parallel` & parallel thread-local J/K contraction**:
   - Added `CoulombShellStream::visit_parallel(max_threads, ParallelSink)` in `src/integrals/s_integrals.hpp` / `src/integrals/s_integrals.cpp` and moved `#include "runtime/web_threads.hpp"` outside `#ifdef __EMSCRIPTEN__`.
   - On the cold pass, worker threads evaluate shell quartets and immediately contract `sink(tid, ao, eri)` in parallel, while the main thread commits retained/OPFS-spilled blocks and records adaptive chunk checkpoints (`kMaxChunks = 1024` with pairwise compaction, bounding metadata to < ~300 KB).
   - On every warm pass, all non-OPFS chunks replay in parallel across workers (`tid = 0..active-1`), restoring exact per-rank cursors (preserving Emscripten `sparse_tag` block compression). Any OPFS-spilled tail runs sequentially on `tid = 0`. Serial `visit()` retains exact canonical orbit order by flushing pending batches before cached/spilled replays.
   - `build_shell_direct_jk` and `contract_packed_orbits` in `src/scf/fock_build.cpp` allocate memory-bounded thread-local J/K buffers (capped at 32 MiB on WASM / 64 MiB on native, with `std::bad_alloc` fallback to 1T), precompute symmetrized pair charges `D_tot[p,q] + D_tot[q,p]`, and reduce deterministically across `tid = 1..nthreads-1`.
   - Routed `df_host_worker_count` / `run_df_host_parallel_workers` on Emscripten pthreads through `runtime::web_threads`.
2. **Radial-factorized, tile-screened, WASM SIMD128 `AoBasis::evaluate` + native bit-exact underflow screening**:
   - Under `#if defined(__EMSCRIPTEN__)`: precomputed rigorous per-primitive `r2` cutoffs (proven contribution < `1e-24` in the strictly decreasing tail `alpha * r^2 > 3`) and per-tile axis-aligned bounding boxes to skip distant shells and primitives before calling `std::exp`; factored contracted radial derivatives `G_k(r^2) = sum_p (-2 alpha_p)^k c_p exp(-alpha_p r^2)` for `Order <= 2` outside the primitive loop with specialized 2-wide `wasm_f64x2` SIMD128 paths for pure s, pure p, and general s/p/d/f Cartesian/spherical shells; retained explicit fallback to `generated_ao::axis_nonzero` + `accumulate_spatial_jets` for `Order == 3` and adversarial extreme exponents (`|alpha| > 1e50` or `|coeff| > 1e100`).
   - On native CPU (`!defined(__EMSCRIPTEN__)`): `tests/python/test_cpu_ao_polynomial_specialization.py` enforces exact IEEE-754 bitwise parity (including signed zero and operation/summation order) against the frozen baseline `ao_grid_9a5871dc.cpp.txt`. Native CPU therefore retains the exact per-primitive `differentiated_power` + `generated_ao::accumulate_spatial_jets` traversal while keeping one-time `ShellGroup` decoding and bit-exact IEEE-754 underflow screening on the tile AABB (`alpha > 0 && coeff * exp(-alpha * min_r2 * (1 - 1e-12)) == 0.0`).
3. **Web cold-start acceleration & xTB warm starts in `examples/web/bridge.cpp`**:
   - Enabled `GENERATIVEQC_INITIAL_GUESS_AUTO_HUCKEL_CPU` for restricted CPU HF/KS in both `Model::evaluate` and `WarmOptimizeSession` (automatic Hcore fallback for open-shell/ECP/Z>18).
   - Added two-stage coarse-to-fine DFT pre-convergence (`grid_level = 1` loose energy-only -> validated `warm_seed` transfer -> full target grid & tolerances) gated specifically to quadrature-dominated workloads (`grid_level >= 5`, or nonlocal VV10 functionals at `grid_level >= 3`).
   - Enabled `WarmOptimizeSession` for `gfn2-xtb` and `gfn1-xtb` (with tight tolerances when invoked from `gqc_web_vibrations`).
4. **12-thread WASM pool, 2 GiB MT memory ceiling & `-O3` link**:
   - Raised Emscripten pthreads cap to `[2, 12]` in `src/runtime/web_threads.hpp` and `examples/web/CMakeLists.txt`.
   - Raised `-sMAXIMUM_MEMORY` on MT builds from 1 GiB to 2 GiB (`INITIAL_MEMORY` remains 32 MiB) so 12 worker stacks + per-thread `mimalloc` segment caches (~210 MiB baseline) do not hit `std::bad_alloc` across sequential large jobs.
   - Switched web link flag from `-O2` to `-O3`.

## Rejected alternatives

- **Unconditional two-stage coarse-to-fine grid at `grid_level >= 3` for all DFT methods**:
  - Measured on Water/Ethanol/Benzene PBE, B3LYP, and DF-PBE at `grid_level = 3–4`. Because constructing a separate coarse `Batch` rebuilds 4-center/3-center ERIs twice, once Modified Hückel + radial-factorized SIMD128 AO grids + 12T ERI contraction were active, two-stage regressed wall time on `grid_level = 3` (e.g., Ethanol B3LYP/6-31G* g3: 1829 ms two-stage vs 1057 ms single-stage; Ethanol PBE/def2-svp DF g3: 4739 ms vs 3394 ms). Gating two-stage to `grid_level >= 5` or VV10 nonlocal functionals (`grid_level >= 3`) eliminated every regression while delivering wins where quadrature dominates (Water wB97M-V g3: 13.55 s -> 12.22 s, 11 -> 7 iters; Ethanol B3LYP g5: 2.45 s -> 2.37 s, 13 -> 9 iters).
- **Keeping `-sMAXIMUM_MEMORY=1073741824` (1 GiB) with 12 threads**:
  - Back-to-back Ethanol r2SCAN-3c + Benzene PBE/def2-svp reached 1024 MiB and threw `std::bad_alloc` due to 12 per-thread `mimalloc` segment pools (~210 MiB baseline). Raising `MAXIMUM_MEMORY` to 2 GiB resolved OOM completely without increasing initial memory.
- **Keeping `-O2` link**:
  - Benchmarked `-O3` vs `-O2`: `-O3` produced a 238 KB *smaller* `.wasm` binary (19,726,619 B vs 19,964,435 B) and 3–11% faster DFT runtimes for ~78 s extra link time (2m24s vs 1m06s).

## Invariants

- All J/K contractions match the exact dense ERI oracle to `< 1e-13` and produce bit-for-bit identical results across repeated warm calls.
- Serial `CoulombShellStream::visit` preserves exact canonical orbit ordering; `capacity_bytes()` excludes lazily recorded checkpoint metadata.
- `AoBasis::evaluate` preserves exact IEEE-754 bitwise parity on native CPU (`133/133` in `tests/python/test_cpu_ao_polynomial_specialization.py`), `< 1e-13 * (1 + |ref|)` parity against the independent `generated_ao` path on Emscripten WASM, exact `0.0` for far-field overflow points (`1e100`), and exact non-overflow behavior for extreme exponents (`alpha = 1e150`).
- Web two-stage pre-convergence never alters the final target grid, final SCF tolerances, or native CLI/Python SCF trajectories.

## Evidence

- Native CTests: 22/22 passed (`generativeqc_spherical_eri_projection_tests`, `generativeqc_dft_tests`, `generativeqc_wb97mv_scf_tests`, `generativeqc_fock_build_tests`, etc.), including new `< 1e-13` parallel J/K and 600-point AO grid parity gates.
- Native CPU (`Ethanol B3LYP/def2-svp shell-direct`): cold `cpu_shell_direct_jk` `815.8 ms -> 215.0 ms` (3.79x); warm `cpu_shell_direct_jk` `104.9 ms -> 18.6 ms` (5.64x); `Benzene B3LYP/def2-svp shell-direct` end-to-end `31.33 s (1T) -> 17.40 s (16T)`.
- WASM MT (`build-web-mt`, Node 22, 12T vs 6T baseline, 19.73 MB vs 19.87 MB `.wasm`):
  - Water PBE/def2-svp g3: `525.9 ms -> 398.2 ms` (1.32x, 12 -> 9 iters)
  - Water B3LYP/def2-svp g3: `507.1 ms -> 292.2 ms` (1.74x, 12 -> 10 iters)
  - Water r2SCAN-3c g3: `1068.3 ms -> 478.4 ms` (2.23x, 12 -> 10 iters)
  - Ethanol PBE/def2-svp g3: `4526.6 ms -> 2346.6 ms` (1.93x, 20 -> 16 iters)
  - Ethanol B3LYP/6-31G* g3: `3814.2 ms -> 995.0 ms` (3.83x, 20 -> 13 iters)
  - Ethanol r2SCAN-3c g3: `21087.1 ms -> 10008.3 ms` (2.11x, 20 -> 16 iters)
  - Benzene PBE/def2-svp g3: `13269.4 ms -> 6156.3 ms` (2.16x, 15 -> 12 iters)
  - Benzene B3LYP/6-31G* g3: `10345.9 ms -> 3452.7 ms` (3.00x, 13 -> 10 iters)
  - Benzene r2SCAN-3c g3 (direct ERI): `238228.7 ms -> 38137.7 ms` (6.25x, 16 -> 11 iters)
  - Ethanol GFN2-xTB opt: `146.1 ms -> 97.8 ms` (1.49x, 12 warm-start steps)

## Consequences

- Maintenance cost is localized to `s_integrals.cpp`, `fock_build.cpp`, `ao_grid.cpp`, `web_threads.hpp`, `examples/web/bridge.cpp`, and `examples/web/CMakeLists.txt`.
- WASM MT links take ~2m24s at `-O3` (vs ~1m06s at `-O2`) while shipping a smaller, faster binary.

## Revisit when

- A shared-ERI two-stage grid API is added directly inside `dft_method.cpp` / `rks.cpp` (allowing coarse and target grids to share one `PreparedFockPlan` without rebuilding ERIs twice — at which point two-stage would also win at `grid_level = 3–4`).
- Browser WASM64 or `mimalloc` arena purging eliminates per-thread segment retention overhead.
