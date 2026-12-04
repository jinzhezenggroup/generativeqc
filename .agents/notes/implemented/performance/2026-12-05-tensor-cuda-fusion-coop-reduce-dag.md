# Decision: Bounded expression-cost fusion, fuse-enabled cooperative reductions, and 4-lane CUDA Graph DAG capture

Status: implemented
Date: 2026-12-05

## Problem

On deep, fine-grained reverse-mode TensorIR graphs (hundreds to thousands of small
views, slices, elementwise ops, reductions, and batched GEMMs) running under
resident CUDA Graph replay, profiling revealed five structural bottlenecks:

1. `_slice_vjp_node` emitted one `scatter_add` per axis even for unsliced identity
   axes (`start == 0 and stop == extent`), creating thousands of no-op scatter
   barriers that blocked fusion and inflated NVCC compile time.
2. `concat`, `gather`, `indexed_gather`, and injective `scatter_add` stayed
   materialized even for single-user consumers, and `ELEMENTWISE` did not fuse
   into `reduce`, `scatter_add`, or small multi-user cheap producers.
3. Single-thread-per-output `reduce` kernels dominated device time whenever
   `stream_reductions=False`, because `cooperative_reduction_eligible` only
   activated under `stream_reductions=True`.
4. `cuda_resident_emit` launched one validation kernel per plain input, duplicated
   host launch code between `resident_run` and `resident_run_graph`, executed all
   kernels serially on `ctx.stream` even when independent branches existed inside
   a CUDA Graph, and invoked `cudaMemGetInfo()` (`ctx.device_delta()`) on every
   steady-state graph replay (~0.63 ms driver ioctl per call).
5. Unbounded DAG virtualization (e.g., enabling `stream_reductions=True` or
   multi-user fusion without tracking dynamic inline expression tree size) caused
   diamond DAGs to expand exponentially into hundreds of thousands of inlined
   device calls per thread, stalling GPU execution and NVCC compilation.

## Decision

1. **AD & IR canonicalization (`ad_program.py`, `optimize.py`)**:
   - `_slice_vjp_node` skips unsliced identity axes (`start == 0 and stop == extent`)
     and inserts a zero-cost `reshape` only if index metadata differs.
   - `optimize.py` collapses identity `gather` to `value`/`reshape` and flattens
     nested same-axis `concat` up to `MAX_CONCAT_INPUTS`.
2. **Bounded CUDA planning (`cuda_plan.py`)**:
   - Add `"cast"` to `ELEMENTWISE`.
   - Virtualize `concat` (`len(users) == 1` or `<= 4` inputs) and single-user
     `gather`/`indexed_gather` under `views=True` while keeping direct-GEMM view
     operands materialized (with the existing bounded `max_bytes` fallback) and
     keeping `scatter_add` materialized.
   - Allow `ELEMENTWISE` to fuse into `reduce`, materialized `scatter_add`,
     virtual `concat`, and `BIJECTIVE_VIEWS` while preserving single-read
     semantics for general elementwise ops and error boundaries before `slice`.
   - Allow shallow cheap ops (`add`, `multiply`, `where`, `stop_gradient`, `cast`,
     comparisons, logical ops) to inline into a bounded number of complete
     consumers (`<= 8` for comparisons/logicals, `<= 3` for arithmetic) only when
     `expr_cost <= 4`.
   - Enforce a dynamic inline expression tree cap (`expr_cost <= 16`,
     `depth <= 16`) on all view/fusion virtualization so diamond DAGs can never
     trigger exponential recomputation.
3. **Cooperative warp-shuffle reductions (`cuda_reduction.py`) & contiguous `scatter_add` (`cuda_emit.py`)**:
   - Enable `cooperative_reduction_eligible` for `reduce` steps with
     `reduction_extent >= warp_size` whenever `schedule.fuse=True` (without
     requiring `stream_reductions=True`).
   - Emit an O(1) range check (`t >= start && t < stop`) for contiguous unit-step
     `scatter_add` without index-table indirection.
4. **Resident coalesced validation, 4-lane CUDA Graph DAG, and replay ioctl skip (`cuda_graph_context.cuh`, `cuda_resident_emit.py`)**:
   - Coalesce plain (symmetry-free) `float32`, `float64`, and `bool` input
     validations into one binary-search kernel per dtype, preserving exact per-step
     error codes and keeping symmetric inputs on dedicated symmetry-check kernels.
   - Factor a single `resident_launch_steps` helper shared by `resident_run` and
     `resident_run_graph`.
   - Add a static 4-lane hazard-safe DAG scheduler (`_emit_dag_launches`) with exact
     physical-arena RAW/WAR/WAW overlap tracking, cuBLAS lane-0 pinning, vector-clock
     transitive reduction, and exact live-interval event-slot allocation across
     252 reusable `cudaEventDisableTiming` events (with automatic single-stream
     fallback if live cross-lane dependencies exceed 252). DAG lanes activate only
     for non-profiled CUDA Graph capture; ordinary and profiled runs stay strictly
     single-stream.
   - Skip `ctx.device_delta()` (`cudaMemGetInfo()`) on steady-state CUDA Graph
     replays (`ctx.graph.metrics.mode == 3 && !profile`), since a replayed graph
     cannot perform new allocations.

## Rejected alternatives

- **Enabling `stream_reductions=True` globally on general graphs**: Rejected
  because `_streaming_reduction_virtuals` intentionally streams deep shared
  subgraphs into fused reduction kernels without a tree-size bound, which caused
  a diamond subgraph to expand to 496,601 dynamic device calls per thread on a
  real workload and hang execution. Enabling cooperative block reductions directly
  under `schedule.fuse=True` captured the full reduction speedup with strict
  `expr_cost <= 16` protection.
- **Virtualizing injective `scatter_add` into consumers**: Rejected after
  `compute-sanitizer --tool memcheck` and PTX/SASS inspection on RTX PRO 6000
  Blackwell (`sm_120`, CUDA 12.9.1) revealed a real `cicc` GVN miscompilation
  when two sibling contiguous `scatter_add` guards (`if (t == 0)` followed by
  `if (t == 1)`) were inlined into the same FP64 consumer kernel: `cicc` rewrote
  `((z / 4) * 8)` to `z * 2` inside the `t == 0` branch, hoisted `p + z * 2`
  before the branch, and erroneously reused it inside the `t == 1` and `t == 3`
  branches, causing misaligned 8-byte global loads (`+2` byte offset). Keeping
  `scatter_add` materialized while fusing its elementwise producer and emitting
  O(1) table-free range checks completely eliminates the hazard.
- **Unbounded multi-user fusion or fusing past `slice`**: Rejected because
  unbounded multi-user fusion causes exponential work blowup on diamond DAGs, and
  fusing arithmetic past `slice` can drop division-by-zero or non-finite checks on
  discarded elements.
- **Assigning cuBLAS GEMMs across multiple DAG lanes**: Rejected because a single
  `Context` owns one `cublasHandle_t` bound to `ctx.stream` and one shared packed
  panel workspace; pinning all `gemm != "none"` steps to lane 0 (`ctx.stream`)
  preserves cuBLAS handle/workspace safety while still overlapping independent
  elementwise/reduction kernels on lanes 1–3.

## Invariants

- Every virtualized fusion/view step must satisfy `expr_cost <= 16` and
  `depth <= 16` (with `expr_cost <= 4` for multi-user cheap ops), bounding inline
  expression trees even on adversarial diamond DAGs.
- Arithmetic producers never fuse past a `slice` or duplicate heavy elementwise
  ops (`exp`, `log`, `divide`, trig) across multiple operand reads.
- Every physical-arena RAW/WAR/WAW hazard and every cuBLAS-to-cuBLAS ordering is
  strictly preserved by happens-before edges across the 4 DAG streams, and all
  auxiliary streams/events are unconditionally destroyed in `~GraphContext()`.
- Coalesced input validation reports the exact same step error codes (`step + 1`)
  as per-input validation.

## Evidence

- CPU proofs in `tests/python/test_tensor_slice_vjp_fusion_dag.py`: slice VJP
  finite-difference parity and node count reduction, identity `gather`/nested
  `concat` canonicalization, 24-layer diamond-DAG `expr_cost` bound, cooperative
  reduction eligibility, host-compiled coalesced validation fault injection, and a
  symbolic happens-before verifier proving 100% RAW/WAR/WAW and cuBLAS hazard
  ordering on emitted 4-lane DAG launches.
- Real-GPU end-to-end reverse-mode ML-potential benchmarks on RTX PRO 6000
  Blackwell (`sm_120`, CUDA 12.9.1) reduced kernel launches from 3,543 to 1,661
  (2.13x), NVCC compile time from 1,715s to 554s (3.1x) and 1,046s to 203s (5.2x),
  and steady-state resident CUDA Graph wall latency from 4.90 ms to 1.80 ms
  (2.72x) with strict IEEE-754 parity.

## Consequences

- Resident CUDA Graph contexts allocate 3 non-blocking auxiliary streams and 256
  non-timing events lazily upon `configure_graph(true, ...)` and release them in
  `~GraphContext()`.
- Plans with more than 252 simultaneously live cross-lane dependencies fall back
  conservatively to single-stream capture with zero correctness impact.

## Revisit when

- If a workload exhibits sustained >4-way independent kernel concurrency inside
  CUDA Graphs, `kDagStreams` / `kDagEvents` can be raised or sized dynamically.
- If a future scheduler introduces explicit multi-output / horizontal kernel
  fusion, `_emit_dag_launches` can schedule fused horizontal groups directly.

## References

- `python/generativeqc_compiler/tensor/ad_program.py`
- `python/generativeqc_compiler/tensor/optimize.py`
- `python/generativeqc_compiler/tensor/cuda_plan.py`
- `python/generativeqc_compiler/tensor/cuda_reduction.py`
- `python/generativeqc_compiler/tensor/cuda_emit.py`
- `python/generativeqc_compiler/tensor/cuda_resident_emit.py`
- `src/tensor/cuda_graph_context.cuh`
- `tests/python/test_tensor_slice_vjp_fusion_dag.py`
