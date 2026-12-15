# Decision: TensorIR Fusion v2 (Broadcast + Fused Reduce), Multi-Block CUDA Reductions, and OpenMP CPU Fused Loops

Status: implemented
Date: 2026-12-15

## Problem

End-to-end profiling of the runtime-shape TensorIR AOT lowering (`tensor/fusion.py` and `tensor/runtime_aot.py`) on AMD EPYC CPUs and an NVIDIA GeForce RTX 5090 (170 SMs) revealed three major bottlenecks:

1. **Single-SM CUDA scalar reductions**: Both standalone full-tensor `reduce` and scalar `einsum` (e.g., `einsum("ij,ij->", a, b)` and `einsum("ij,ji->", a, b)`) launched `<<<1U, 256>>>`, leaving 169 of 170 SMs idle on RTX 5090 and taking `1.39 ms` (`1024x1024`) to `5.22 ms` (`2048x2048`) for three scalar reductions.
2. **Unfused `broadcast` producers and `reduce` epilogues**: `broadcast` nodes (both scalar `axes=()` and lower-rank `axes=(...)` such as orbital denominators) and full-tensor scalar `reduce` roots stopped fusion chains, forcing `O(N)` intermediate arena allocations, DRAM round-trips, and extra kernel launches. Pure views/constants also consumed arithmetic depth budget (`max_depth=8`), blocking fusion into terminal reductions.
3. **Single-threaded CPU fused elementwise loops**: Generated CPU fused loops were serial even when built with `-fopenmp`, leaving multi-core CPU capacity unused on large tensors.

## Decision

1. **Fusion v2 (`tensor/fusion.py`)**:
   - Admit single-consumer `broadcast` producers into `FusedElementwiseGroup` (and absorb single-consumer uniform `constant` inputs directly into immediate literals while keeping non-constant lower-rank inputs external so lower-rank upstream work is never redundantly recomputed).
   - Admit full-tensor scalar `reduce` nodes (`is_full_reduce`) as fused roots consuming a single-consumer fusible elementwise DAG, eliminating the `O(N)` intermediate buffer entirely.
   - Assign zero arithmetic depth to pure views/literals (`broadcast` and uniform `constant`) and raise default `max_depth` from `8` to `12` while retaining strict `max_inputs=12` and single-consumer ownership invariants.
2. **Multi-block warp-shuffle CUDA reductions (`tensor/runtime_aot.py`)**:
   - Replace `<<<1U, 256>>>` on standalone scalar `reduce`, standalone scalar `einsum`, and fused full-tensor `reduce` with grid-stride multi-block kernels (`cuda_reduce_grid`, up to `512` blocks x `256` threads) using warp shuffles (`block_reduce_sum_256`) and native `sm_60+` FP64 `atomicAdd` into a `cudaMemsetAsync`-zeroed output scalar.
   - Emit a division-free flat-index fast path for flat-matching scalar `einsum` (such as `"ij,ij->"`), and propagate `NAN` through the reduction on any domain violation so `audit_finite_kernel` remains fail-closed.
3. **Optional `#ifdef _OPENMP` CPU parallelization (`tensor/runtime_aot.py`)**:
   - Guard `#pragma omp parallel for` (with `reduction(+:aot_acc)` for fused reductions and `reduction(|:aot_err_*)` using `int` flags for fail-closed error propagation, gated by `if(aot_n >= 16384)`) behind `#ifdef _OPENMP` so headers remain dependency-free without `-fopenmp`.
   - Prefix compiler-generated temporaries (`aot_n`, `aot_i`, `aot_acc`, `aot_v*`, `aot_c*`) so they never shadow user `RuntimeShapeSpec` dimension names such as `n`.

## Rejected alternatives

- **Absorbing non-constant lower-rank producers through `broadcast`**: Rejected because fusing e.g. 1D `exp(v)` through a 2D broadcast would amplify `O(M)` work into `O(M*N)`.
- **Emitting `atomicCAS` FP64 fallback for `< sm_60`**: Rejected because GenerativeQC CUDA AOT already requires `fp64_atomic_add` (`sm_60+`) and `test_runtime_aot_1x1_identity_selection_and_transposed_slice` guards against emitting `atomicCAS` into runtime AOT CUDA headers.
- **Two-pass scratch-buffer reduction instead of `atomicAdd`**: Rejected because changing `run_*_cuda` arena layouts for a scratch partial-sum buffer would complicate the symbolic arena ABI while `atomicAdd` into a zero-initialized scalar achieves full SM saturation with zero extra arena memory and `< 1e-12` relative error.

## Invariants

- Single-consumer ownership (`uses[src] == 1`) and `program.outputs` protection remain intact; `plan_symbolic_arena` continues to expand external reads transitively.
- Empty-tensor reductions (`iter_size == 0`) deterministically produce `0.0` on CPU and CUDA without launching reduction kernels.
- Domain failures (`divide` by zero, `sqrt(<0)`, `log(<=0)`, `power(<=0)`, nonfinite `scaled_bilinear`) remain fail-closed on both CPU (including OpenMP) and CUDA (propagating `NAN` to `audit_finite_kernel`).

## Evidence

Measured on AMD EPYC host (`c++ -std=c++17 -O3 -march=native`) and real NVIDIA GeForce RTX 5090 (SM 12.0, 170 SMs, `nvcc -std=c++17 -O3 -arch=sm_89`, median of 30 CUDA-event timings after 5 warmups) via Slurm:

- **RTX 5090 standalone scalar `reduce` + `einsum("ij,ij->")` + `einsum("ij,ji->")`**:
  - `1024x1024`: `1.392 ms -> 0.036 ms` (`38.39x` speedup)
  - `2048x2048`: `5.219 ms -> 0.084 ms` (`62.44x` speedup)
- **Broadcast + elementwise + full-tensor reduce (`1024x1024`)**:
  - Arena footprint: `4,194,305` doubles (`32.0 MiB`) -> `1` double (`8 B`) (`128.0 MiB -> 8 B` at `2048x2048`)
  - CPU 1-thread: `31.21 ms -> 25.34 ms` (`1.23x`, `rel_diff=0.00e+00`)
  - CPU OpenMP 8-thread: `28.58 ms -> 3.17 ms` (`9.02x`, `rel_diff=1.34e-14`)
  - CPU OpenMP 16-thread: `28.64 ms -> 2.77 ms` (`10.35x`, `rel_diff=1.19e-14`)
  - RTX 5090: `0.155 ms -> 0.132 ms` (`1.17x`)
- **Nonlinear chain Primal + VJP (`1024x1024` / `2048x2048`)**:
  - Total CUDA launches across benchmark bundle: `99 -> 40` (`-59.6%`)
  - CPU 1-thread `1024x1024`: `529.68 ms -> 469.74 ms` (`1.13x`)
  - CPU OpenMP 16-thread `1024x1024`: `593.77 ms -> 127.02 ms` (`4.67x`)
  - RTX 5090 `2048x2048`: `6.241 ms -> 5.369 ms` (`1.16x`), arena `736.0 -> 640.0 MiB` (`-13.0%`)
- **Tests**: `pytest tests/python/test_tensor_elementwise_fusion.py tests/python/test_tensor_runtime_aot.py tests/python/test_tensor_domain_ir_and_grouped_ops.py tests/python/test_df_cc_native_codegen.py` passed (`38 passed`) on real RTX 5090 including CPU serial, CPU `-fopenmp`, GPU multi-block parity (`< 1e-12`), empty-tensor handling, and fail-closed domain checks.

## Consequences

- Multi-block FP64 `atomicAdd` changes floating-point summation order across blocks; results match serial reductions to machine precision (`~1e-14` relative) rather than bit-for-bit reproducibility.
- Headers remain pure C++17 with zero new build dependencies unless callers opt in with `-fopenmp`.

## Revisit when

- Bitwise-deterministic cross-block CUDA scalar reduction is required by a future strict-reproducibility contract (in which case a bounded two-pass tree reduction over a fixed 512-element partial buffer can replace `atomicAdd`).
- Multi-consumer or partial-axis (`kept != []`) reduction fusion becomes a dominant bottleneck on real quantum chemistry workloads.

## References

- `python/generativeqc_compiler/tensor/fusion.py`
- `python/generativeqc_compiler/tensor/runtime_aot.py`
- `tests/python/test_tensor_elementwise_fusion.py`
