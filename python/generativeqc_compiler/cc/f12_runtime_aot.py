"""QC-local CUDA AOT emitter extensions for F12/CCSD hoisted, FP32, and ordered-sum kernels.

Builds directly on :mod:`generative_compiler.tensor.runtime_aot` without
shadowing the external ``generative_compiler`` package, adding:

- :class:`F12RuntimeAotFunction` with ``fuse_ordered_outer_sums`` opt-in for
  deterministic leading-axis outer-product sum fusion (with strict aliasing and
  single-consumer guards).
- :func:`emit_f12_runtime_aot_cuda` supporting both FP64 (``scalar_type="double"``)
  and strict IEEE FP32 (``scalar_type="float"``) AOT CUDA emission, optional
  ``include_header_preamble=False`` for multi-namespace headers, checked grid
  bounds and ``cudaGetErrorString`` diagnostics, and the optional
  ``GENERATIVEQC_AOT_CUDA_DGEMM_HOOK`` macro hook for FP64 DGEMM dispatch.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import TYPE_CHECKING

from generative_compiler.tensor.runtime_aot import (
    RuntimeAotFunction,
    RuntimeShapeSpec,
    _classify_constant,
    _coalesce_symbolic_transpose,
    _common_preamble,
    _contiguous_scatter_start,
    _emit_arena_query,
    _emit_cublas_scope_decls,
    _emit_cuda_fused_group,
    _emit_work_query,
    _execution_nodes,
    _flat_coords_expr,
    _flat_dims_coords_expr,
    _fraction_hex,
    _GemmAccumOverride,
    _grouped_gemm_recipe,
    _grouped_label_dims,
    _input_field_decls,
    _label_dims,
    _lower_aot_power,
    _ordered_inputs,
    _packed_gemm_recipe,
    _plan_runtime_program,
    _PreparedProgramPlan,
    _prod_expr,
    _ResidualAddPlan,
    _spec_size,
    _validate_aot_bundle,
)
from generative_compiler.tensor.scaled_arithmetic import emit_scaled_bilinear

if TYPE_CHECKING:
    from collections.abc import Iterable

    from generative_compiler.tensor.ir import Node
    from generative_compiler.tensor.native_arena import SymbolicArenaPlan
    from generative_compiler.tensor.program import Program


@dataclass(frozen=True)
class F12RuntimeAotFunction(RuntimeAotFunction):
    """Named TensorIR AOT entry point with optional ordered outer-product sum fusion."""

    fuse_ordered_outer_sums: bool = False


def _ordered_outer_products(
    program: Program, nodes: tuple[Node, ...], arena: SymbolicArenaPlan
) -> dict[int, Node]:
    """Find adjacent, privately consumed outer-product and leading-axis sum chains.

    Accepts zero or more contiguous single-use identity ``add`` wrappers
    (``coefficients == ((1, 1),)``) between the rank-5 leading-axis outer
    product ``einsum`` and the leading-axis reduction ``einsum``.  Keeps the
    materialized arena plan and rejects fusion whenever any intermediate has
    extra consumers or the final output slot aliases either product input.
    """
    uses = Counter(src for node in nodes for src in node.inputs)
    uses.update(program.outputs.values())
    slots = {nodes[i]: slot for i, slot in arena.node_slots.items()}
    products: dict[int, Node] = {}
    for i, total in enumerate(nodes):
        if (
            total.op != "einsum"
            or total.attrs["labels"] != ((0, 1, 2, 3, 4),)
            or total.attrs["output"] != (1, 2, 3, 4)
            or total.attrs["coefficient"] != (1, 1)
            or len(total.inputs) != 1
        ):
            continue
        cur = total.inputs[0]
        j = i - 1
        chain_ok = True
        while j >= 0 and nodes[j] is cur and cur.op == "add" and len(cur.inputs) == 1:
            if (
                cur.attrs["coefficients"] != ((1, 1),)
                or cur.spec != cur.inputs[0].spec
                or uses[cur] != 1
            ):
                chain_ok = False
                break
            cur = cur.inputs[0]
            j -= 1
        if not chain_ok or j < 0 or nodes[j] is not cur:
            continue
        product = cur
        if (
            product.op != "einsum"
            or product.attrs["labels"] != ((0, 1, 2), (0, 3, 4))
            or product.attrs["coefficient"] != (1, 1)
            or sorted(product.attrs["output"]) != [0, 1, 2, 3, 4]
            or product.attrs["output"][0] != 0
            or uses[product] != 1
            or any(slots.get(src) == slots[total] for src in product.inputs)
        ):
            continue
        products[i] = product
    return products


def _emit_ordered_outer_sum(
    product: Node,
    total: Node,
    kernel: str,
    names: dict[Node, str],
    shape: RuntimeShapeSpec,
    kernels: list[str],
    st: str,
) -> str:
    """Emit a deterministic outer-product leading-axis sum kernel.

    Rounds each scalar product before accumulation using ``__dmul_rn`` /
    ``__dadd_rn`` (or ``__fmul_rn`` / ``__fadd_rn``) to match the separate
    product and sum launches bit-for-bit, including signed-zero underflow.
    """
    dims = _label_dims(product, shape)
    size = _spec_size(total.spec, shape, checked=True)
    a, b = product.inputs
    op, zero = ("__f", "0.0f") if st == "float" else ("__d", "0.0")
    body = [
        (
            f"static __global__ void {kernel}(const {st}* a, const {st}* b, {st}* out, "
            f"std::size_t n, {shape.all_dim_params()}) {{"
        ),
        "  const std::size_t flat = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;",
        "  if (flat >= n) return;",
        "  std::size_t rem = flat;",
    ]
    for label in reversed(product.attrs["output"][1:]):
        body += [
            f"  const std::size_t l{label} = rem % ({dims[label]});",
            f"  rem /= ({dims[label]});",
        ]
    # The leading index is shared. Preserve +0 at the start of both
    # original einsums, including products which underflow to signed zero.
    body += [
        f"  {st} sum = {zero};",
        f"  for (std::size_t q = 0; q < ({dims[0]}); ++q) {{",
        f"    const {st} x = a[(q * ({dims[1]}) + l1) * ({dims[2]}) + l2];",
        f"    const {st} y = b[(q * ({dims[3]}) + l3) * ({dims[4]}) + l4];",
        f"    const {st} term = {op}add_rn({zero}, {op}mul_rn(x, y));",
        f"    sum = {op}add_rn(sum, term);",
        "  }",
        "  out[flat] = sum;",
        "}",
    ]
    kernels.append("\n".join(body))
    return (
        f"  if ({size}) {{ {kernel}<<<cuda_grid({size}), 256, 0, stream>>>("
        f"{names[a]}, {names[b]}, {names[total]}, {size}, {shape.all_dim_args()}); "
        'check_cuda_call(cudaGetLastError(), "AOT CUDA ordered outer sum"); }'
    )


def _emit_f12_cuda_helpers(
    *, include_scaled_bilinear: bool, scalar_type: str = "double"
) -> list[str]:
    if scalar_type not in ("double", "float"):
        raise ValueError(f"unsupported CUDA AOT scalar_type: {scalar_type!r}")
    is_fp32 = scalar_type == "float"
    if is_fp32 and include_scaled_bilinear:
        raise ValueError("scaled_bilinear is not supported for FP32 CUDA AOT")
    st = scalar_type
    zero_lit = "0.0f" if is_fp32 else "0.0"
    one_lit = "1.0f" if is_fp32 else "1.0"
    gemm_fn = "cublasSgemm" if is_fp32 else "cublasDgemm"
    gemm_strided_fn = (
        "cublasSgemmStridedBatched" if is_fp32 else "cublasDgemmStridedBatched"
    )
    gemm_label = "cuBLAS Sgemm" if is_fp32 else "cuBLAS Dgemm"
    gemm_strided_label = (
        "cuBLAS strided batched Sgemm" if is_fp32 else "cuBLAS strided batched Dgemm"
    )
    lines = [
        "inline int cuda_checked_int(std::size_t v) {",
        '  if (v > static_cast<std::size_t>(std::numeric_limits<int>::max())) throw std::length_error("cuBLAS dimension exceeds int");',
        "  return static_cast<int>(v);",
        "}",
        "inline unsigned cuda_grid(std::size_t n) {",
        "  if (n == 0) return 0U;",
        "  const std::size_t blocks = (n - 1U) / 256U + 1U;",
        '  if (blocks > static_cast<std::size_t>(std::numeric_limits<int>::max())) throw std::length_error("AOT CUDA grid dimension exceeds maxGridSize.x");',
        "  return static_cast<unsigned>(blocks);",
        "}",
        "inline unsigned cuda_reduce_grid(std::size_t n) {",
        "  if (!n) return 0U;",
        "  const std::size_t blocks = (n + 1023U) / 1024U;",
        "  return static_cast<unsigned>(blocks > 512U ? 512U : blocks);",
        "}",
        f"__device__ __forceinline__ {st} block_reduce_sum_256({st} val) {{",
        "  for (int offset = 16; offset > 0; offset >>= 1) {",
        "    val += __shfl_down_sync(0xffffffffU, val, offset);",
        "  }",
        f"  __shared__ {st} warp_sums[8];",
        "  const unsigned lane = threadIdx.x & 31U;",
        "  const unsigned warp = threadIdx.x >> 5U;",
        "  if (lane == 0U) warp_sums[warp] = val;",
        "  __syncthreads();",
        f"  val = (threadIdx.x < 8U) ? warp_sums[lane] : {zero_lit};",
        "  if (warp == 0U) {",
        "    for (int offset = 4; offset > 0; offset >>= 1) {",
        "      val += __shfl_down_sync(0xffffffffU, val, offset);",
        "    }",
        "  }",
        "  return val;",
        "}",
        f"static __global__ void reduce_sum_all_kernel(const {st}* a0, {st}* out, std::size_t aot_n) {{",
        f"  {st} sum = {zero_lit};",
        "  const std::size_t tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;",
        "  const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;",
        "  for (std::size_t i = tid; i < aot_n; i += stride) sum += a0[i];",
        f"  const {st} block_sum = block_reduce_sum_256(sum);",
        "  if (threadIdx.x == 0U) atomicAdd(out, block_sum);",
        "}",
        f"static __global__ void fill_value_kernel({st}* out, std::size_t n, {st} val) {{",
        "  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;",
        "  if (i < n) out[i] = val;",
        "}",
        f"static __global__ void identity_matrix_kernel({st}* out, std::size_t n) {{",
        "  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;",
        f"  if (idx < n * n) out[idx] = (idx / n == idx % n) ? {one_lit} : {zero_lit};",
        "}",
        f"static __global__ void audit_finite_kernel(const {st}* data, std::size_t n, int* flag) {{",
        "  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;",
        "  if (i < n && !isfinite(data[i])) atomicExch(flag, 1);",
        "}",
        f"static __global__ void fill_from_scalar_kernel(const {st}* __restrict__ src, {st}* __restrict__ dst, std::size_t n) {{",
        "  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;",
        "  if (i < n) dst[i] = src[0];",
        "}",
        f"static __global__ void broadcast_leading_kernel(const {st}* __restrict__ src, {st}* __restrict__ dst, std::size_t n, std::size_t repeat_inner) {{",
        "  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;",
        "  if (i < n) dst[i] = src[i / repeat_inner];",
        "}",
        f"static __global__ void broadcast_trailing_kernel(const {st}* __restrict__ src, {st}* __restrict__ dst, std::size_t n, std::size_t inner) {{",
        "  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;",
        "  if (i < n) dst[i] = src[i % inner];",
        "}",
        "// Coalesced 32x32 padded shared-memory batched transpose: (batch, rows, cols) -> (batch, cols, rows).",
        "static __global__ void transpose_32x32_batched_kernel(",
        f"    const {st}* __restrict__ src, {st}* __restrict__ dst,",
        "    std::size_t batch, std::size_t rows, std::size_t cols) {",
        f"  __shared__ {st} tile[32][33];",
        "  const std::size_t tiles_r = (rows + 31U) >> 5U;",
        "  const std::size_t tiles_c = (cols + 31U) >> 5U;",
        "  const std::size_t tiles_rc = tiles_r * tiles_c;",
        "  const std::size_t total_tiles = batch * tiles_rc;",
        "  const std::size_t rc = rows * cols;",
        "  const unsigned tx = threadIdx.x;",
        "  const unsigned ty = threadIdx.y;",
        "  for (std::size_t t = blockIdx.x; t < total_tiles; t += gridDim.x) {",
        "    std::size_t b, tr, tc;",
        "    if (total_tiles <= 0xffff0000U) {",
        "      const unsigned t32 = static_cast<unsigned>(t);",
        "      const unsigned trc32 = static_cast<unsigned>(tiles_rc);",
        "      const unsigned tc32 = static_cast<unsigned>(tiles_c);",
        "      const unsigned b32 = t32 / trc32;",
        "      const unsigned rem32 = t32 - b32 * trc32;",
        "      const unsigned r32 = rem32 / tc32;",
        "      b = b32; tr = r32; tc = rem32 - r32 * tc32;",
        "    } else {",
        "      b = t / tiles_rc;",
        "      const std::size_t rem = t - b * tiles_rc;",
        "      tr = rem / tiles_c;",
        "      tc = rem - tr * tiles_c;",
        "    }",
        "    const std::size_t base = b * rc;",
        "    const std::size_t in_col = (tc << 5U) + tx;",
        "    const std::size_t in_row0 = (tr << 5U) + ty;",
        "    if (in_col < cols) {",
        "      #pragma unroll",
        "      for (unsigned k = 0U; k < 32U; k += 8U) {",
        "        const std::size_t r = in_row0 + k;",
        "        if (r < rows) tile[ty + k][tx] = src[base + r * cols + in_col];",
        "      }",
        "    }",
        "    __syncthreads();",
        "    const std::size_t out_col = (tr << 5U) + tx;",
        "    const std::size_t out_row0 = (tc << 5U) + ty;",
        "    if (out_col < rows) {",
        "      #pragma unroll",
        "      for (unsigned k = 0U; k < 32U; k += 8U) {",
        "        const std::size_t c = out_row0 + k;",
        "        if (c < cols) dst[base + c * rows + out_col] = tile[tx][ty + k];",
        "      }",
        "    }",
        "    __syncthreads();",
        "  }",
        "}",
        "// Warp-per-row coalesced reduction over trailing contiguous axes: (outer, inner) -> (outer).",
        "static __global__ void reduce_trailing_sum_kernel(",
        f"    const {st}* __restrict__ src, {st}* __restrict__ dst,",
        "    std::size_t outer, std::size_t inner) {",
        "  const unsigned lane = threadIdx.x & 31U;",
        "  const std::size_t warp_id = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5U;",
        "  const std::size_t total_warps = (static_cast<std::size_t>(gridDim.x) * blockDim.x) >> 5U;",
        "  for (std::size_t row = warp_id; row < outer; row += total_warps) {",
        f"    const {st}* __restrict__ row_ptr = src + row * inner;",
        f"    {st} sum = {zero_lit};",
        "    for (std::size_t c = lane; c < inner; c += 32U) sum += row_ptr[c];",
        "    #pragma unroll",
        "    for (int offset = 16; offset > 0; offset >>= 1) {",
        "      sum += __shfl_down_sync(0xffffffffU, sum, offset);",
        "    }",
        "    if (lane == 0U) dst[row] = sum;",
        "  }",
        "}",
        "// Block-per-row coalesced reduction over large trailing axes: (outer, inner) -> (outer).",
        "static __global__ void reduce_trailing_block_sum_kernel(",
        f"    const {st}* __restrict__ src, {st}* __restrict__ dst,",
        "    std::size_t outer, std::size_t inner) {",
        "  for (std::size_t row = blockIdx.x; row < outer; row += gridDim.x) {",
        f"    const {st}* __restrict__ row_ptr = src + row * inner;",
        f"    {st} sum = {zero_lit};",
        "    for (std::size_t c = threadIdx.x; c < inner; c += 256U) sum += row_ptr[c];",
        f"    const {st} block_sum = block_reduce_sum_256(sum);",
        "    if (threadIdx.x == 0U) dst[row] = block_sum;",
        "    __syncthreads();",
        "  }",
        "}",
        "// Coalesced reduction over leading contiguous axes: (outer, inner) -> (inner).",
        "static __global__ void reduce_leading_sum_kernel(",
        f"    const {st}* __restrict__ src, {st}* __restrict__ dst,",
        "    std::size_t outer, std::size_t inner) {",
        "  const std::size_t tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;",
        "  const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;",
        "  for (std::size_t col = tid; col < inner; col += stride) {",
        f"    {st} sum = {zero_lit};",
        "    for (std::size_t r = 0; r < outer; ++r) sum += src[r * inner + col];",
        "    dst[col] = sum;",
        "  }",
        "}",
        "// 2D split-K coalesced reduction over large leading axes when inner is narrow.",
        "static __global__ void reduce_leading_split_sum_kernel(",
        f"    const {st}* __restrict__ src, {st}* __restrict__ dst,",
        "    std::size_t outer, std::size_t inner) {",
        "  const std::size_t col = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;",
        "  if (col >= inner) return;",
        "  const std::size_t chunk = (outer + gridDim.y - 1U) / gridDim.y;",
        "  const std::size_t r_begin = static_cast<std::size_t>(blockIdx.y) * chunk;",
        "  const std::size_t r_end = (r_begin < outer && outer - r_begin > chunk) ? (r_begin + chunk) : outer;",
        f"  {st} sum = {zero_lit};",
        "  for (std::size_t r = r_begin; r < r_end; ++r) sum += src[r * inner + col];",
        "  if (r_begin < r_end) atomicAdd(dst + col, sum);",
        "}",
        "inline void check_cuda_call(cudaError_t status, const char* msg) {",
        '  if (status != cudaSuccess) throw std::runtime_error(std::string(msg) + ": " + cudaGetErrorString(status));',
        "}",
        f"inline void launch_cuda_batched_transpose(const {st}* src, {st}* dst,",
        "                                          std::size_t batch, std::size_t rows, std::size_t cols,",
        "                                          cudaStream_t stream) {",
        "  if (batch == 0 || rows == 0 || cols == 0) return;",
        "  const std::size_t tiles_r = (rows + 31U) >> 5U;",
        "  const std::size_t tiles_c = (cols + 31U) >> 5U;",
        "  const std::size_t total_tiles = batch * tiles_r * tiles_c;",
        "  const unsigned blocks = static_cast<unsigned>(total_tiles > 65535U ? 65535U : total_tiles);",
        "  transpose_32x32_batched_kernel<<<blocks, dim3(32, 8), 0, stream>>>(src, dst, batch, rows, cols);",
        '  check_cuda_call(cudaGetLastError(), "AOT CUDA transpose");',
        "}",
        f"inline void launch_cuda_reduce_trailing(const {st}* src, {st}* dst,",
        "                                        std::size_t outer, std::size_t inner, cudaStream_t stream) {",
        "  if (outer == 0) return;",
        "  if (outer < 2048U && inner >= 1024U) {",
        "    const unsigned blocks = static_cast<unsigned>(outer);",
        "    reduce_trailing_block_sum_kernel<<<blocks, 256, 0, stream>>>(src, dst, outer, inner);",
        "  } else {",
        "    const std::size_t needed_blocks = (outer + 7U) >> 3U;",
        "    const unsigned blocks = static_cast<unsigned>(needed_blocks > 65535U ? 65535U : needed_blocks);",
        "    reduce_trailing_sum_kernel<<<blocks, 256, 0, stream>>>(src, dst, outer, inner);",
        "  }",
        '  check_cuda_call(cudaGetLastError(), "AOT CUDA reduce");',
        "}",
        f"inline void launch_cuda_reduce_leading(const {st}* src, {st}* dst,",
        "                                       std::size_t outer, std::size_t inner, cudaStream_t stream) {",
        "  if (inner == 0) return;",
        "  if (inner < 4096U && outer >= 128U) {",
        f'    check_cuda_call(cudaMemsetAsync(dst, 0, inner * sizeof({st}), stream), "AOT CUDA reduce zero");',
        "    const unsigned blocks_c = static_cast<unsigned>((inner + 255U) >> 8U);",
        "    const std::size_t max_r = (outer + 31U) >> 5U;",
        "    const std::size_t target_r = (256U + blocks_c - 1U) / blocks_c;",
        "    const std::size_t chosen_r = max_r < target_r ? max_r : target_r;",
        "    const unsigned blocks_r = static_cast<unsigned>(chosen_r > 65535U ? 65535U : (chosen_r ? chosen_r : 1U));",
        "    reduce_leading_split_sum_kernel<<<dim3(blocks_c, blocks_r), 256, 0, stream>>>(src, dst, outer, inner);",
        "  } else {",
        "    const std::size_t needed_blocks = (inner + 255U) >> 8U;",
        "    const unsigned blocks = static_cast<unsigned>(needed_blocks > 65535U ? 65535U : needed_blocks);",
        "    reduce_leading_sum_kernel<<<blocks, 256, 0, stream>>>(src, dst, outer, inner);",
        "  }",
        '  check_cuda_call(cudaGetLastError(), "AOT CUDA reduce");',
        "}",
        f"static __global__ void scale_inplace_kernel({st}* out, std::size_t n, {st} factor) {{",
        "  const std::size_t flat = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;",
        "  if (flat < n) out[flat] *= factor;",
        "}",
        "inline void check_cublas_call(cublasStatus_t status, const char* msg) {",
        "  if (status != CUBLAS_STATUS_SUCCESS) throw std::runtime_error(msg);",
        "}",
        "inline void run_cuda_row_major_gemm(cublasHandle_t handle, cudaStream_t stream,",
        "                                    generativeqc::tensor::detail::CublasExecutionScope& cublas_scope,",
        "                                    bool trans_a, bool trans_b,",
        "                                    std::size_t batch, std::size_t m, std::size_t n, std::size_t k,",
        f"                                    double alpha_in, const {st}* a, const {st}* b, {st}* c,",
        "                                    double beta_in = 0.0) {",
        "  if (batch == 0 || m == 0 || n == 0) return;",
        "  const std::size_t total = checked_product({batch, m, n});",
        f"  const {st} alpha = static_cast<{st}>(alpha_in);",
        f"  const {st} beta = static_cast<{st}>(beta_in);",
        "  if (k == 0) {",
        f"    if (beta == {zero_lit}) {{",
        f"      fill_value_kernel<<<cuda_grid(total), 256, 0, stream>>>(c, total, {zero_lit});",
        '      check_cuda_call(cudaGetLastError(), "AOT CUDA zero-k fill");',
        f"    }} else if (beta != {one_lit}) {{",
        "      scale_inplace_kernel<<<cuda_grid(total), 256, 0, stream>>>(c, total, beta);",
        '      check_cuda_call(cudaGetLastError(), "AOT CUDA zero-k scale");',
        "    }",
        "    return;",
        "  }",
        "  const cublasOperation_t op_b = trans_b ? CUBLAS_OP_T : CUBLAS_OP_N;",
        "  const cublasOperation_t op_a = trans_a ? CUBLAS_OP_T : CUBLAS_OP_N;",
        "  const int cu_m = cuda_checked_int(n);",
        "  const int cu_n = cuda_checked_int(m);",
        "  const int cu_k = cuda_checked_int(k);",
        "  const int ldb = cuda_checked_int(trans_b ? k : n);",
        "  const int lda = cuda_checked_int(trans_a ? m : k);",
        "  const int ldc = cu_m;",
        "  cublas_scope.acquire(handle, stream);",
        "  if (batch == 1) {",
        *(
            [
                f"    check_cublas_call({gemm_fn}(handle, op_b, op_a, cu_m, cu_n, cu_k,",
                f'                                  &alpha, b, ldb, a, lda, &beta, c, ldc), "{gemm_label}");',
            ]
            if is_fp32
            else [
                "#if defined(GENERATIVEQC_AOT_CUDA_DGEMM_HOOK)",
                "    check_cublas_call(GENERATIVEQC_AOT_CUDA_DGEMM_HOOK(handle, stream, op_b, op_a, cu_m, cu_n, cu_k,",
                f'                                                       &alpha, b, ldb, a, lda, &beta, c, ldc), "{gemm_label}");',
                "#else",
                f"    check_cublas_call({gemm_fn}(handle, op_b, op_a, cu_m, cu_n, cu_k,",
                f'                                  &alpha, b, ldb, a, lda, &beta, c, ldc), "{gemm_label}");',
                "#endif",
            ]
        ),
        "  } else {",
        "    const long long stride_b = static_cast<long long>(checked_product({k, n}));",
        "    const long long stride_a = static_cast<long long>(checked_product({m, k}));",
        "    const long long stride_c = static_cast<long long>(checked_product({m, n}));",
        f"    check_cublas_call({gemm_strided_fn}(",
        "        handle, op_b, op_a, cu_m, cu_n, cu_k, &alpha, b, ldb, stride_b,",
        f'        a, lda, stride_a, &beta, c, ldc, stride_c, cuda_checked_int(batch)), "{gemm_strided_label}");',
        "  }",
        "}",
    ]
    if include_scaled_bilinear:
        lines.append(
            r"""__device__ inline double finite(double value, int* error, int node) {
  if (!isfinite(value)) { if (*error == 0) *error = -(node + 1); return NAN; }
  return value;
}"""
        )
        lines.append(emit_scaled_bilinear("aot_", dtype="float64", atomic_error=False))
        lines.append(
            r"""__device__ __forceinline__ bool generated_scaled_bilinear_device(
    double a, double b, double c, double d, double e, double f, double& out) {
  int err = 0;
  out = aot_scaled_bilinear(a, b, c, d, e, f, &err, 0);
  return err == 0 && isfinite(out);
}"""
        )
    return lines


def _emit_f12_cuda_node(
    node: Node,
    node_idx: int,
    fn_name: str,
    out_ptr: str,
    names: dict[Node, str],
    shape_spec: RuntimeShapeSpec,
    kernels: list[str],
    *,
    scalar_type: str = "double",
    gemm_override: _GemmAccumOverride | None = None,
    residual_add: _ResidualAddPlan | None = None,
) -> list[str]:
    st = scalar_type
    is_fp32 = st == "float"
    zero_lit = "0.0f" if is_fp32 else "0.0"

    def _lit(expr: str) -> str:
        return f"static_cast<float>({expr})" if is_fp32 else expr

    size = _spec_size(node.spec, shape_spec, checked=True)
    dim_params = shape_spec.all_dim_params()
    dim_args = shape_spec.all_dim_args()
    kname = f"{fn_name}_k{node_idx}"
    op = node.op
    if op == "constant":
        kind, value = _classify_constant(node)
        if kind in ("scalar", "uniform"):
            return [
                f'  if ({size}) {{ fill_value_kernel<<<cuda_grid({size}), 256, 0, stream>>>({out_ptr}, {size}, {_lit(float(value).hex())}); check_cuda_call(cudaGetLastError(), "AOT CUDA const"); }}'
            ]
        if kind == "identity":
            n = shape_spec.dimension_for_index(node.spec.indices[0])
            return [
                f'  if ({n}) {{ identity_matrix_kernel<<<cuda_grid(checked_product({{{n}, {n}}})), 256, 0, stream>>>({out_ptr}, {n}); check_cuda_call(cudaGetLastError(), "AOT CUDA eye"); }}'
            ]
    if op == "reshape":
        src = node.inputs[0]
        src_size = _spec_size(src.spec, shape_spec, checked=True)
        return [
            f'  if ({src_size} != {size}) throw std::invalid_argument("AOT CUDA reshape mismatch");',
            f'  if ({size}) check_cuda_call(cudaMemcpyAsync({out_ptr}, {names[src]}, ({size}) * sizeof({st}), cudaMemcpyDeviceToDevice, stream), "AOT CUDA reshape copy");',
        ]
    if op == "einsum":
        recipe = _packed_gemm_recipe(node, shape_spec)
        if recipe is not None:
            a, b = (
                (names[node.inputs[1]], names[node.inputs[0]])
                if recipe.swapped
                else (names[node.inputs[0]], names[node.inputs[1]])
            )
            alpha_hex = (
                gemm_override.alpha_hex
                if gemm_override is not None
                else recipe.alpha_hex
            )
            beta_arg = (
                f", {gemm_override.beta_hex}" if gemm_override is not None else ""
            )
            return [
                (
                    f"  run_cuda_row_major_gemm(handle, stream, cublas_scope, {'true' if recipe.a_trans else 'false'}, "
                    f"{'true' if recipe.b_trans else 'false'}, {recipe.batch_expr}, "
                    f"{recipe.m_expr}, {recipe.n_expr}, {recipe.k_expr}, "
                    f"{alpha_hex}, {a}, {b}, {out_ptr}{beta_arg});"
                )
            ]

    if op == "add" and residual_add is not None:
        if not residual_add.terms:
            return []
        res_inputs = tuple(src for src, _ in residual_add.terms)
        res_in_params = ", ".join(f"const {st}* a{i}" for i in range(len(res_inputs)))
        res_in_args = ", ".join(names[src] for src in res_inputs)
        res_sig_inputs = (res_in_params + ", ") if res_in_params else ""
        res_call_inputs = (res_in_args + ", ") if res_in_args else ""
        terms = [
            "out[flat]",
            *(
                f"{_lit(_fraction_hex(coeff))} * a{i}[flat]"
                for i, (_, coeff) in enumerate(residual_add.terms)
            ),
        ]
        kernels.append(
            "\n".join(
                [
                    f"static __global__ void {kname}({res_sig_inputs}{st}* out, std::size_t n) {{",
                    "  const std::size_t flat = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;",
                    "  if (flat < n) out[flat] = " + " + ".join(terms) + ";",
                    "}",
                ]
            )
        )
        return [
            f'  if ({size}) {{ {kname}<<<cuda_grid({size}), 256, 0, stream>>>({res_call_inputs}{out_ptr}, {size}); check_cuda_call(cudaGetLastError(), "AOT CUDA add"); }}'
        ]

    in_params = ", ".join(
        f"{'const std::int64_t*' if src.spec.dtype == 'int64' else f'const {st}*'} a{i}"
        for i, src in enumerate(node.inputs)
    )
    in_args = ", ".join(names[src] for src in node.inputs)
    sig_inputs = (in_params + ", ") if in_params else ""
    call_inputs = (in_args + ", ") if in_args else ""

    if op == "add":
        terms = [
            f"{_lit(_fraction_hex(coeff))} * a{i}[flat]"
            for i, coeff in enumerate(node.attrs["coefficients"])
        ]
        kernels.append(
            "\n".join(
                [
                    f"static __global__ void {kname}({sig_inputs}{st}* out, std::size_t n) {{",
                    "  const std::size_t flat = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;",
                    "  if (flat < n) out[flat] = " + " + ".join(terms) + ";",
                    "}",
                ]
            )
        )
        return [
            f'  if ({size}) {{ {kname}<<<cuda_grid({size}), 256, 0, stream>>>({call_inputs}{out_ptr}, {size}); check_cuda_call(cudaGetLastError(), "AOT CUDA add"); }}'
        ]
    if op == "multiply":
        kernels.append(
            "\n".join(
                [
                    f"static __global__ void {kname}(const {st}* a0, const {st}* a1, {st}* out, std::size_t n) {{",
                    "  const std::size_t flat = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;",
                    "  if (flat < n) out[flat] = a0[flat] * a1[flat];",
                    "}",
                ]
            )
        )
        return [
            f'  if ({size}) {{ {kname}<<<cuda_grid({size}), 256, 0, stream>>>({call_inputs}{out_ptr}, {size}); check_cuda_call(cudaGetLastError(), "AOT CUDA multiply"); }}'
        ]
    if op == "divide":
        kernels.append(
            "\n".join(
                [
                    f"static __global__ void {kname}(const {st}* a0, const {st}* a1, {st}* out, std::size_t n) {{",
                    "  const std::size_t flat = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;",
                    f"  if (flat < n) {{ const {st} d = a1[flat]; out[flat] = (d == {zero_lit}) ? NAN : (a0[flat] / d); }}",
                    "}",
                ]
            )
        )
        return [
            f'  if ({size}) {{ {kname}<<<cuda_grid({size}), 256, 0, stream>>>({call_inputs}{out_ptr}, {size}); check_cuda_call(cudaGetLastError(), "AOT CUDA divide"); }}'
        ]
    if op == "stop_gradient":
        return [
            f'  if ({size}) {{ check_cuda_call(cudaMemcpyAsync({out_ptr}, {names[node.inputs[0]]}, ({size}) * sizeof({st}), cudaMemcpyDeviceToDevice, stream), "AOT CUDA stop_gradient"); }}'
        ]
    if op == "power":
        setup, expr = _lower_aot_power(
            "b", node.attrs["exponent"], cuda=True, prefix="aot_pw"
        )
        if is_fp32:
            setup = [s.replace("const double ", "const float ") for s in setup]
            expr = f"static_cast<float>({expr})"
        kernels.append(
            "\n".join(
                [
                    f"static __global__ void {kname}(const {st}* a0, {st}* out, std::size_t n) {{",
                    "  const std::size_t flat = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;",
                    "  if (flat < n) {",
                    f"    const {st} b = a0[flat];",
                    f"    if (b > {zero_lit} && isfinite(b)) {{",
                    *(f"      {stmt}" for stmt in setup),
                    f"      out[flat] = {expr};",
                    "    } else {",
                    "      out[flat] = NAN;",
                    "    }",
                    "  }",
                    "}",
                ]
            )
        )
        return [
            f'  if ({size}) {{ {kname}<<<cuda_grid({size}), 256, 0, stream>>>({call_inputs}{out_ptr}, {size}); check_cuda_call(cudaGetLastError(), "AOT CUDA power"); }}'
        ]
    if op in ("sqrt", "exp", "log"):
        cond = (
            f"x >= {zero_lit}"
            if op == "sqrt"
            else f"x > {zero_lit}"
            if op == "log"
            else "isfinite(x)"
        )
        kernels.append(
            "\n".join(
                [
                    f"static __global__ void {kname}(const {st}* a0, {st}* out, std::size_t n) {{",
                    "  const std::size_t flat = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;",
                    f"  if (flat < n) {{ const {st} x = a0[flat]; out[flat] = ({cond}) ? {op}(x) : NAN; }}",
                    "}",
                ]
            )
        )
        return [
            f'  if ({size}) {{ {kname}<<<cuda_grid({size}), 256, 0, stream>>>({call_inputs}{out_ptr}, {size}); check_cuda_call(cudaGetLastError(), "AOT CUDA {op}"); }}'
        ]
    if op == "scaled_bilinear":
        arg_list = ", ".join(f"a{i}[flat]" for i in range(len(node.inputs)))
        kernels.append(
            "\n".join(
                [
                    f"static __global__ void {kname}({sig_inputs}{st}* out, std::size_t n) {{",
                    "  const std::size_t flat = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;",
                    "  if (flat < n) {",
                    f"    {st} v = {zero_lit};",
                    f"    out[flat] = generated_scaled_bilinear_device({arg_list}, v) ? v : NAN;",
                    "  }",
                    "}",
                ]
            )
        )
        return [
            f'  if ({size}) {{ {kname}<<<cuda_grid({size}), 256, 0, stream>>>({call_inputs}{out_ptr}, {size}); check_cuda_call(cudaGetLastError(), "AOT CUDA scaled_bilinear"); }}'
        ]
    if op == "transpose":
        src = node.inputs[0]
        axes = tuple(node.attrs["axes"])
        dims = [shape_spec.dimension_for_index(idx) for idx in node.spec.indices]
        group_dims, perm = _coalesce_symbolic_transpose(dims, axes)
        g_count = len(perm)
        if g_count <= 1:
            return [
                f'  if ({size}) check_cuda_call(cudaMemcpyAsync({out_ptr}, {names[src]}, ({size}) * sizeof({st}), cudaMemcpyDeviceToDevice, stream), "AOT CUDA transpose copy");'
            ]
        if perm == [1, 0]:
            return [
                f"  if ({size}) {{ launch_cuda_batched_transpose({names[src]}, {out_ptr}, 1, {group_dims[1]}, {group_dims[0]}, stream); }}"
            ]
        if perm == [0, 2, 1]:
            return [
                f"  if ({size}) {{ launch_cuda_batched_transpose({names[src]}, {out_ptr}, {group_dims[0]}, {group_dims[2]}, {group_dims[1]}, stream); }}"
            ]
        g_vars = [f"tg{g}" for g in range(g_count)]
        g_params = ", ".join(f"std::size_t {v}" for v in g_vars)
        g_host_decls = [
            f"    const std::size_t aot_g{g} = {group_dims[g]};" for g in range(g_count)
        ]
        g_call_args = ", ".join(f"aot_g{g}" for g in range(g_count))
        src_group_vars = [g_vars[perm.index(s)] for s in range(g_count)]
        if perm[-1] != g_count - 1:
            o_last = g_count - 1
            src_o = perm[o_last]
            i_last = perm.index(g_count - 1)
            other_groups = [g for g in range(g_count) if g not in (i_last, o_last)]
            m_var = g_vars[i_last]
            n_var = g_vars[o_last]
            stride_lines: list[str] = []
            for s in range(g_count - 2, -1, -1):
                if s == g_count - 2:
                    stride_lines.append(
                        f"  const std::size_t ts{s} = {src_group_vars[g_count - 1]};"
                    )
                else:
                    stride_lines.append(
                        f"  const std::size_t ts{s} = ts{s + 1} * {src_group_vars[s + 1]};"
                    )
            for g in range(g_count - 2, -1, -1):
                if g == g_count - 2:
                    stride_lines.append(
                        f"  const std::size_t to{g} = {g_vars[g_count - 1]};"
                    )
                else:
                    stride_lines.append(
                        f"  const std::size_t to{g} = to{g + 1} * {g_vars[g + 1]};"
                    )
            other_prod = " * ".join(g_vars[g] for g in other_groups)
            body = [
                f"static __global__ void {kname}(const {st}* __restrict__ a0, {st}* __restrict__ out, {g_params}) {{",
                f"  __shared__ {st} tile[32][33];",
                *stride_lines,
                "  const unsigned tx = threadIdx.x;",
                "  const unsigned ty = threadIdx.y;",
                f"  const std::size_t tiles_r = ({m_var} + 31U) >> 5U;",
                f"  const std::size_t tiles_c = ({n_var} + 31U) >> 5U;",
                "  const std::size_t tiles_rc = tiles_r * tiles_c;",
                f"  const std::size_t total_tiles = ({other_prod}) * tiles_rc;",
                "  for (std::size_t t = blockIdx.x; t < total_tiles; t += gridDim.x) {",
                "    std::size_t batch_idx, tr, tc;",
                "    if (total_tiles <= 0xffff0000U) {",
                "      const unsigned t32 = static_cast<unsigned>(t);",
                "      const unsigned trc32 = static_cast<unsigned>(tiles_rc);",
                "      const unsigned tc32 = static_cast<unsigned>(tiles_c);",
                "      const unsigned b32 = t32 / trc32;",
                "      const unsigned rem32 = t32 - b32 * trc32;",
                "      const unsigned r32 = rem32 / tc32;",
                "      batch_idx = b32; tr = r32; tc = rem32 - r32 * tc32;",
                "    } else {",
                "      batch_idx = t / tiles_rc;",
                "      const std::size_t rem_t = t - batch_idx * tiles_rc;",
                "      tr = rem_t / tiles_c;",
                "      tc = rem_t - tr * tiles_c;",
                "    }",
                "    std::size_t brem = batch_idx;",
            ]
            other_vars = [f"tb{k}" for k in range(len(other_groups))]
            for k in range(len(other_groups) - 1, -1, -1):
                g_dim = g_vars[other_groups[k]]
                if k == 0:
                    body.append(f"    const std::size_t {other_vars[k]} = brem;")
                else:
                    body.append(
                        f"    const std::size_t {other_vars[k]} = brem % {g_dim};"
                    )
                    body.append(f"    brem /= {g_dim};")
            src_base_terms = [
                f"{other_vars[k]} * ts{perm[g]}" for k, g in enumerate(other_groups)
            ]
            out_base_terms = [
                f"{other_vars[k]} * to{g}" for k, g in enumerate(other_groups)
            ]
            body += [
                f"    const std::size_t src_base = {' + '.join(src_base_terms)};",
                f"    const std::size_t out_base = {' + '.join(out_base_terms)};",
                "    const std::size_t r_in = (tr << 5U) + tx;",
                "    const std::size_t c_in0 = (tc << 5U) + ty;",
                f"    if (r_in < {m_var}) {{",
                "      #pragma unroll",
                "      for (unsigned k = 0U; k < 32U; k += 8U) {",
                "        const std::size_t c_in = c_in0 + k;",
                f"        if (c_in < {n_var}) tile[ty + k][tx] = a0[src_base + c_in * ts{src_o} + r_in];",
                "      }",
                "    }",
                "    __syncthreads();",
                "    const std::size_t c_out = (tc << 5U) + tx;",
                "    const std::size_t r_out0 = (tr << 5U) + ty;",
                f"    if (c_out < {n_var}) {{",
                "      #pragma unroll",
                "      for (unsigned k = 0U; k < 32U; k += 8U) {",
                "        const std::size_t r_out = r_out0 + k;",
                f"        if (r_out < {m_var}) out[out_base + r_out * to{i_last} + c_out] = tile[tx][ty + k];",
                "      }",
                "    }",
                "    __syncthreads();",
                "  }",
                "}",
            ]
            kernels.append("\n".join(body))
            other_host_prod = " * ".join(f"aot_g{g}" for g in other_groups)
            return [
                f"  if ({size}) {{",
                *g_host_decls,
                f"    const std::size_t aot_tr = (aot_g{i_last} + 31U) >> 5U;",
                f"    const std::size_t aot_tc = (aot_g{o_last} + 31U) >> 5U;",
                f"    const std::size_t aot_tiles = ({other_host_prod}) * aot_tr * aot_tc;",
                "    const unsigned aot_blocks = static_cast<unsigned>(aot_tiles > 65535U ? 65535U : aot_tiles);",
                f"    {kname}<<<aot_blocks, dim3(32, 8), 0, stream>>>({call_inputs}{out_ptr}, {g_call_args});",
                '    check_cuda_call(cudaGetLastError(), "AOT CUDA transpose");',
                "  }",
            ]
        body = [
            f"static __global__ void {kname}(const {st}* __restrict__ a0, {st}* __restrict__ out, std::size_t n, {g_params}) {{",
            f"  (void){g_vars[0]};",
            "  const std::size_t flat = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;",
            "  if (flat >= n) return;",
            "  if (n <= 0xffff0000U) {",
            "    unsigned int rem32 = static_cast<unsigned int>(flat);",
        ]
        out_coords32 = [""] * g_count
        for axis in reversed(range(g_count)):
            if axis == 0:
                body.append("    const unsigned int u0 = rem32;")
            else:
                body += [
                    f"    const unsigned int d{axis} = static_cast<unsigned int>({g_vars[axis]});",
                    f"    const unsigned int q{axis} = rem32 / d{axis};",
                    f"    const unsigned int u{axis} = rem32 - q{axis} * d{axis};",
                    f"    rem32 = q{axis};",
                ]
            out_coords32[axis] = f"u{axis}"
        src_coords32 = [""] * g_count
        src_dims32 = [""] * g_count
        for out_axis, src_axis in enumerate(perm):
            src_coords32[src_axis] = out_coords32[out_axis]
            src_dims32[src_axis] = f"static_cast<unsigned int>({g_vars[out_axis]})"
        src_idx32 = _flat_dims_coords_expr(src_coords32, src_dims32)
        body += [
            f"    out[flat] = a0[{src_idx32}];",
            "    return;",
            "  }",
            "  std::size_t rem = flat;",
        ]
        out_coords = [""] * g_count
        for axis in reversed(range(g_count)):
            if axis == 0:
                body.append("  const std::size_t c0 = rem;")
            else:
                body += [
                    f"  const std::size_t c{axis} = rem % {g_vars[axis]};",
                    f"  rem /= {g_vars[axis]};",
                ]
            out_coords[axis] = f"c{axis}"
        src_coords = [""] * g_count
        for out_axis, src_axis in enumerate(perm):
            src_coords[src_axis] = out_coords[out_axis]
        src_idx = _flat_dims_coords_expr(src_coords, src_group_vars)
        body += [f"  out[flat] = a0[{src_idx}];", "}"]
        kernels.append("\n".join(body))
        return [
            f"  if ({size}) {{",
            *g_host_decls,
            f"    {kname}<<<cuda_grid({size}), 256, 0, stream>>>({call_inputs}{out_ptr}, {size}, {g_call_args});",
            '    check_cuda_call(cudaGetLastError(), "AOT CUDA transpose");',
            "  }",
        ]
    if op == "broadcast":
        src = node.inputs[0]
        axes = tuple(node.attrs["axes"])
        rank = len(node.spec.indices)
        dims = [shape_spec.dimension_for_index(idx) for idx in node.spec.indices]
        if not axes:
            return [
                f'  if ({size}) {{ fill_from_scalar_kernel<<<cuda_grid({size}), 256, 0, stream>>>({names[src]}, {out_ptr}, {size}); check_cuda_call(cudaGetLastError(), "AOT CUDA broadcast"); }}'
            ]
        if axes == tuple(range(rank)):
            return [
                f'  if ({size}) check_cuda_call(cudaMemcpyAsync({out_ptr}, {names[src]}, ({size}) * sizeof({st}), cudaMemcpyDeviceToDevice, stream), "AOT CUDA broadcast copy");'
            ]
        if axes == tuple(range(len(axes))):
            repeat_inner = _prod_expr(dims[len(axes) :], checked=True)
            return [
                f'  if ({size}) {{ broadcast_leading_kernel<<<cuda_grid({size}), 256, 0, stream>>>({names[src]}, {out_ptr}, {size}, {repeat_inner}); check_cuda_call(cudaGetLastError(), "AOT CUDA broadcast"); }}'
            ]
        if axes == tuple(range(rank - len(axes), rank)):
            inner = _spec_size(src.spec, shape_spec, checked=True)
            return [
                f'  if ({size}) {{ broadcast_trailing_kernel<<<cuda_grid({size}), 256, 0, stream>>>({names[src]}, {out_ptr}, {size}, {inner}); check_cuda_call(cudaGetLastError(), "AOT CUDA broadcast"); }}'
            ]
        body = [
            f"static __global__ void {kname}(const {st}* __restrict__ a0, {st}* __restrict__ out, std::size_t n, {dim_params}) {{",
            "  const std::size_t flat = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;",
            "  if (flat >= n) return;",
            "  std::size_t rem = flat;",
        ]
        coords = [""] * rank
        used_axes = set(axes)
        min_used = min(used_axes)
        for axis in range(rank - 1, min_used - 1, -1):
            dim = dims[axis]
            if axis in used_axes:
                if axis == 0:
                    body.append("  const std::size_t c0 = rem;")
                else:
                    body.append(f"  const std::size_t c{axis} = rem % ({dim});")
            if axis > min_used:
                body.append(f"  rem /= ({dim});")
            coords[axis] = f"c{axis}"
        src_idx = _flat_coords_expr([coords[a] for a in axes], src.spec, shape_spec)
        body += [f"  out[flat] = a0[{src_idx}];", "}"]
        kernels.append("\n".join(body))
        return [
            f'  if ({size}) {{ {kname}<<<cuda_grid({size}), 256, 0, stream>>>({call_inputs}{out_ptr}, {size}, {dim_args}); check_cuda_call(cudaGetLastError(), "AOT CUDA broadcast"); }}'
        ]
    if op == "reduce":
        src = node.inputs[0]
        reduced = sorted(node.attrs["axes"])
        src_rank = len(src.spec.indices)
        kept = [ax for ax in range(src_rank) if ax not in reduced]
        if not kept and reduced:
            src_total = _spec_size(src.spec, shape_spec, checked=True)
            return [
                f'  check_cuda_call(cudaMemsetAsync({out_ptr}, 0, sizeof({st}), stream), "AOT CUDA reduce zero");',
                f'  if ({src_total}) {{ reduce_sum_all_kernel<<<cuda_reduce_grid({src_total}), 256, 0, stream>>>({names[src]}, {out_ptr}, {src_total}); check_cuda_call(cudaGetLastError(), "AOT CUDA reduce"); }}',
            ]
        if (
            kept
            and reduced
            and kept == list(range(len(kept)))
            and reduced == list(range(len(kept), src_rank))
        ):
            inner = _prod_expr(
                [
                    shape_spec.dimension_for_index(src.spec.indices[ax])
                    for ax in reduced
                ],
                checked=True,
            )
            return [
                f"  if ({size}) {{ launch_cuda_reduce_trailing({names[src]}, {out_ptr}, {size}, {inner}, stream); }}"
            ]
        if (
            kept
            and reduced
            and reduced == list(range(len(reduced)))
            and kept == list(range(len(reduced), src_rank))
        ):
            outer = _prod_expr(
                [
                    shape_spec.dimension_for_index(src.spec.indices[ax])
                    for ax in reduced
                ],
                checked=True,
            )
            return [
                f"  if ({size}) {{ launch_cuda_reduce_leading({names[src]}, {out_ptr}, {outer}, {size}, stream); }}"
            ]
        body = [
            f"static __global__ void {kname}(const {st}* __restrict__ a0, {st}* __restrict__ out, std::size_t n, {dim_params}) {{",
            "  const std::size_t flat = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;",
            "  if (flat >= n) return;",
        ]
        if kept:
            body.append("  std::size_t rem = flat;")
        src_coords = [""] * src_rank
        for idx_k, ax in enumerate(reversed(kept)):
            dim = shape_spec.dimension_for_index(src.spec.indices[ax])
            if idx_k == len(kept) - 1:
                body.append(f"  const std::size_t c{ax} = rem;")
            else:
                body += [
                    f"  const std::size_t c{ax} = rem % ({dim});",
                    f"  rem /= ({dim});",
                ]
            src_coords[ax] = f"c{ax}"
        body.append(f"  {st} sum = {zero_lit};")
        indent = "  "
        for ax in reduced:
            dim = shape_spec.dimension_for_index(src.spec.indices[ax])
            body.append(
                f"{indent}for (std::size_t c{ax} = 0; c{ax} < ({dim}); ++c{ax}) {{"
            )
            src_coords[ax] = f"c{ax}"
            indent += "  "
        src_idx = _flat_coords_expr(src_coords, src.spec, shape_spec)
        body.append(f"{indent}sum += a0[{src_idx}];")
        for _ in reduced:
            indent = indent[:-2]
            body.append(f"{indent}}}")
        body += ["  out[flat] = sum;", "}"]
        kernels.append("\n".join(body))
        return [
            f'  if ({size}) {{ {kname}<<<cuda_grid({size}), 256, 0, stream>>>({call_inputs}{out_ptr}, {size}, {dim_args}); check_cuda_call(cudaGetLastError(), "AOT CUDA reduce"); }}'
        ]
    if op == "slice":
        src = node.inputs[0]
        ranges = node.attrs["ranges"]
        rank = len(node.spec.indices)
        if shape_spec.offset_for_slice is None:
            raise ValueError("slice lowering requires shape_spec.offset_for_slice")
        offsets = [
            shape_spec.offset_for_slice(src.spec.indices[ax], start, stop)
            for ax, (start, stop) in enumerate(ranges)
        ]
        body = [
            f"static __global__ void {kname}(const {st}* a0, {st}* out, std::size_t n, {dim_params}) {{",
            "  const std::size_t flat = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;",
            "  if (flat >= n) return;",
            "  std::size_t rem = flat;",
        ]
        src_coords = [""] * rank
        for axis in reversed(range(rank)):
            dim = shape_spec.dimension_for_index(node.spec.indices[axis])
            body += [
                f"  const std::size_t c{axis} = rem % ({dim});",
                f"  rem /= ({dim});",
            ]
            off = offsets[axis]
            src_coords[axis] = f"c{axis}" if off == "0" else f"(({off}) + c{axis})"
        src_idx = _flat_coords_expr(src_coords, src.spec, shape_spec)
        body += [f"  out[flat] = a0[{src_idx}];", "}"]
        kernels.append("\n".join(body))
        return [
            f'  if ({size}) {{ {kname}<<<cuda_grid({size}), 256, 0, stream>>>({call_inputs}{out_ptr}, {size}, {dim_args}); check_cuda_call(cudaGetLastError(), "AOT CUDA slice"); }}'
        ]
    if op == "scatter_add":
        src = node.inputs[0]
        axis = node.attrs["axis"]
        start = _contiguous_scatter_start(node)
        if start is None:
            raise ValueError("non-contiguous scatter_add not supported in CUDA AOT")
        offset_fn = shape_spec.offset_for_slice
        if start == 0:
            offset = "0"
        else:
            if offset_fn is None:
                raise ValueError(
                    "nonzero scatter_add offset requires shape_spec.offset_for_slice"
                )
            offset = offset_fn(
                node.spec.indices[axis], start, start + len(node.attrs["positions"])
            )
        src_size = _spec_size(src.spec, shape_spec, checked=True)
        rank = len(src.spec.indices)
        body = [
            f"static __global__ void {kname}(const {st}* a0, {st}* out, std::size_t n, {dim_params}) {{",
            "  const std::size_t flat = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;",
            "  if (flat >= n) return;",
            "  std::size_t rem = flat;",
        ]
        dst_coords = [""] * rank
        for ax in reversed(range(rank)):
            dim = shape_spec.dimension_for_index(src.spec.indices[ax])
            body += [
                f"  const std::size_t c{ax} = rem % ({dim});",
                f"  rem /= ({dim});",
            ]
            dst_coords[ax] = (
                f"(({offset}) + c{ax})" if (ax == axis and offset != "0") else f"c{ax}"
            )
        dst_idx = _flat_coords_expr(dst_coords, node.spec, shape_spec)
        body += [f"  out[{dst_idx}] = a0[flat];", "}"]
        kernels.append("\n".join(body))
        return [
            f'  if ({size}) {{ fill_value_kernel<<<cuda_grid({size}), 256, 0, stream>>>({out_ptr}, {size}, {zero_lit}); check_cuda_call(cudaGetLastError(), "AOT CUDA scatter zero"); }}',
            f'  if ({src_size}) {{ {kname}<<<cuda_grid({src_size}), 256, 0, stream>>>({call_inputs}{out_ptr}, {src_size}, {dim_args}); check_cuda_call(cudaGetLastError(), "AOT CUDA scatter_add"); }}',
        ]
    if op == "indexed_gather":
        src = node.inputs[0]
        axis = node.attrs["axis"]
        start = _contiguous_scatter_start(node)
        if start is None:
            raise ValueError("non-contiguous indexed_gather not supported in CUDA AOT")
        offset_fn = shape_spec.offset_for_slice
        if start == 0:
            offset = "0"
        else:
            if offset_fn is None:
                raise ValueError(
                    "nonzero indexed_gather offset requires shape_spec.offset_for_slice"
                )
            offset = offset_fn(
                src.spec.indices[axis], start, start + len(node.attrs["positions"])
            )
        rank = len(node.spec.indices)
        body = [
            f"static __global__ void {kname}(const {st}* a0, {st}* out, std::size_t n, {dim_params}) {{",
            "  const std::size_t flat = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;",
            "  if (flat >= n) return;",
            "  std::size_t rem = flat;",
        ]
        src_coords = [""] * rank
        for ax in reversed(range(rank)):
            dim = shape_spec.dimension_for_index(node.spec.indices[ax])
            body += [
                f"  const std::size_t c{ax} = rem % ({dim});",
                f"  rem /= ({dim});",
            ]
            src_coords[ax] = (
                f"(({offset}) + c{ax})" if (ax == axis and offset != "0") else f"c{ax}"
            )
        src_idx = _flat_coords_expr(src_coords, src.spec, shape_spec)
        body += [f"  out[flat] = a0[{src_idx}];", "}"]
        kernels.append("\n".join(body))
        return [
            f'  if ({size}) {{ {kname}<<<cuda_grid({size}), 256, 0, stream>>>({call_inputs}{out_ptr}, {size}, {dim_args}); check_cuda_call(cudaGetLastError(), "AOT CUDA indexed_gather"); }}'
        ]
    if op == "concat":
        axis = node.attrs["axis"]
        rank = len(node.spec.indices)
        launches = []
        for idx_src, src in enumerate(node.inputs):
            sub_kname = f"{kname}_s{idx_src}"
            src_size = _spec_size(src.spec, shape_spec, checked=True)
            body = [
                f"static __global__ void {sub_kname}(const {st}* a0, {st}* out, std::size_t n, std::size_t axis_offset, {dim_params}) {{",
                "  const std::size_t flat = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;",
                "  if (flat >= n) return;",
                "  std::size_t rem = flat;",
            ]
            dst_coords = [""] * rank
            for ax in reversed(range(rank)):
                dim = shape_spec.dimension_for_index(src.spec.indices[ax])
                body += [
                    f"  const std::size_t c{ax} = rem % ({dim});",
                    f"  rem /= ({dim});",
                ]
                dst_coords[ax] = f"(axis_offset + c{ax})" if ax == axis else f"c{ax}"
            dst_idx = _flat_coords_expr(dst_coords, node.spec, shape_spec)
            body += [f"  out[{dst_idx}] = a0[flat];", "}"]
            kernels.append("\n".join(body))
            launches.append(
                (
                    sub_kname,
                    names[src],
                    src_size,
                    shape_spec.dimension_for_index(src.spec.indices[axis]),
                )
            )
        out_lines = ["  {", "    std::size_t axis_offset = 0;"]
        for sub_kname, src_name, src_size, src_axis_dim in launches:
            out_lines.append(
                f'    if ({src_size}) {{ {sub_kname}<<<cuda_grid({src_size}), 256, 0, stream>>>({src_name}, {out_ptr}, {src_size}, axis_offset, {dim_args}); check_cuda_call(cudaGetLastError(), "AOT CUDA concat"); }}'
            )
            out_lines.append(
                f"    axis_offset = checked_add(axis_offset, {src_axis_dim});"
            )
        out_lines.append("  }")
        return out_lines
    if op == "einsum":
        labels = node.attrs["labels"]
        output = tuple(node.attrs["output"])
        dims = _label_dims(node, shape_spec)
        reduced = [lbl for lbl in sorted(dims) if lbl not in output]
        if not output and reduced:
            red_dims = [dims[lbl] for lbl in reduced]
            red_total = (
                red_dims[0]
                if len(red_dims) == 1
                else "checked_product({" + ", ".join(red_dims) + "})"
            )
            alpha_hex = _lit(_fraction_hex(node.attrs["coefficient"]))
            all_flat_match = all(
                tuple(src_labels) == tuple(reduced) for src_labels in labels
            )
            if all_flat_match:
                factors = [f"a{i}[aot_idx]" for i in range(len(node.inputs))]
                body = [
                    f"static __global__ void {kname}({sig_inputs}{st}* out, std::size_t aot_total) {{",
                    f"  {st} aot_sum = {zero_lit};",
                    "  const std::size_t aot_tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;",
                    "  const std::size_t aot_stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;",
                    "  for (std::size_t aot_idx = aot_tid; aot_idx < aot_total; aot_idx += aot_stride) {",
                    f"    aot_sum += {' * '.join(factors)};",
                    "  }",
                    f"  const {st} block_sum = block_reduce_sum_256(aot_sum);",
                    f"  if (threadIdx.x == 0U) atomicAdd(out, {alpha_hex} * block_sum);",
                    "}",
                ]
                kernels.append("\n".join(body))
                return [
                    f'  check_cuda_call(cudaMemsetAsync({out_ptr}, 0, sizeof({st}), stream), "AOT CUDA einsum zero");',
                    f'  if ({red_total}) {{ {kname}<<<cuda_reduce_grid({red_total}), 256, 0, stream>>>({call_inputs}{out_ptr}, {red_total}); check_cuda_call(cudaGetLastError(), "AOT CUDA einsum"); }}',
                ]

            body = [
                f"static __global__ void {kname}({sig_inputs}{st}* out, std::size_t aot_total, {dim_params}) {{",
                f"  {st} aot_sum = {zero_lit};",
                "  const std::size_t aot_tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;",
                "  const std::size_t aot_stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;",
                "  for (std::size_t aot_idx = aot_tid; aot_idx < aot_total; aot_idx += aot_stride) {",
            ]
            if len(reduced) == 1:
                body.append(f"    const std::size_t l{reduced[0]} = aot_idx;")
            else:
                body.append("    std::size_t aot_rem = aot_idx;")
                for pos in range(len(reduced) - 1, -1, -1):
                    lbl = reduced[pos]
                    dim = dims[lbl]
                    if pos == 0:
                        body.append(f"    const std::size_t l{lbl} = aot_rem;")
                    else:
                        body.append(
                            f"    const std::size_t l{lbl} = aot_rem % ({dim});"
                        )
                        body.append(f"    aot_rem /= ({dim});")
            factors = []
            for idx_src, (src, src_labels) in enumerate(
                zip(node.inputs, labels, strict=True)
            ):
                idx = _flat_coords_expr(
                    [f"l{lbl}" for lbl in src_labels], src.spec, shape_spec
                )
                factors.append(f"a{idx_src}[{idx}]")
            body += [
                f"    aot_sum += {' * '.join(factors)};",
                "  }",
                f"  const {st} block_sum = block_reduce_sum_256(aot_sum);",
                f"  if (threadIdx.x == 0U) atomicAdd(out, {alpha_hex} * block_sum);",
                "}",
            ]
            kernels.append("\n".join(body))
            return [
                f'  check_cuda_call(cudaMemsetAsync({out_ptr}, 0, sizeof({st}), stream), "AOT CUDA einsum zero");',
                f'  if ({red_total}) {{ {kname}<<<cuda_reduce_grid({red_total}), 256, 0, stream>>>({call_inputs}{out_ptr}, {red_total}, {dim_args}); check_cuda_call(cudaGetLastError(), "AOT CUDA einsum"); }}',
            ]
        body = [
            f"static __global__ void {kname}({sig_inputs}{st}* out, std::size_t n, {dim_params}) {{",
            "  const std::size_t flat = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;",
            "  if (flat >= n) return;",
        ]
        if output:
            body.append("  std::size_t rem = flat;")
        for lbl in reversed(output):
            dim = dims[lbl]
            body += [
                f"  const std::size_t l{lbl} = rem % ({dim});",
                f"  rem /= ({dim});",
            ]
        body.append(f"  {st} sum = {zero_lit};")
        indent = "  "
        for lbl in reduced:
            dim = dims[lbl]
            body.append(
                f"{indent}for (std::size_t l{lbl} = 0; l{lbl} < ({dim}); ++l{lbl}) {{"
            )
            indent += "  "
        factors = []
        for idx_src, (src, src_labels) in enumerate(
            zip(node.inputs, labels, strict=True)
        ):
            idx = _flat_coords_expr(
                [f"l{lbl}" for lbl in src_labels], src.spec, shape_spec
            )
            factors.append(f"a{idx_src}[{idx}]")
        body.append(f"{indent}sum += {' * '.join(factors)};")
        for _ in reduced:
            indent = indent[:-2]
            body.append(f"{indent}}}")
        body += [
            f"  out[flat] = {_lit(_fraction_hex(node.attrs['coefficient']))} * sum;",
            "}",
        ]
        kernels.append("\n".join(body))
        return [
            f'  if ({size}) {{ {kname}<<<cuda_grid({size}), 256, 0, stream>>>({call_inputs}{out_ptr}, {size}, {dim_args}); check_cuda_call(cudaGetLastError(), "AOT CUDA einsum"); }}'
        ]
    if op == "grouped_einsum":
        lhs, _rhs, _off = node.inputs
        labels = node.attrs["labels"]
        output = tuple(node.attrs["output"])
        dims = _grouped_label_dims(node, shape_spec)
        reduced = [lbl for lbl in sorted(dims) if lbl not in output]
        num_groups = shape_spec.dimension_for_index(node.spec.indices[0])
        elem_dim = shape_spec.dimension_for_index(lhs.spec.indices[0])
        grecipe = _grouped_gemm_recipe(node, shape_spec)
        if grecipe is not None:
            a_load_lines = (
                [
                    "      const std::size_t ak = kt + ty;",
                    "      const std::size_t am = tile_row + tx;",
                    f"      As[tx][ty] = (ak < aot_k && am < aot_m) ? a_e[ak * aot_m + am] : {zero_lit};",
                ]
                if grecipe.a_trans
                else [
                    "      const std::size_t ak = kt + tx;",
                    f"      As[ty][tx] = (row < aot_m && ak < aot_k) ? a_e[row * aot_k + ak] : {zero_lit};",
                ]
            )
            b_load_lines = (
                [
                    "      const std::size_t bn = tile_col + ty;",
                    "      const std::size_t bk = kt + tx;",
                    f"      Bs[tx][ty] = (bn < aot_n && bk < aot_k) ? b_e[bn * aot_k + bk] : {zero_lit};",
                ]
                if grecipe.b_trans
                else [
                    "      const std::size_t bk = kt + ty;",
                    f"      Bs[ty][tx] = (bk < aot_k && col < aot_n) ? b_e[bk * aot_n + col] : {zero_lit};",
                ]
            )
            body = [
                f"static __global__ void {kname}(const {st}* a0, const {st}* a1, const std::int64_t* a2, {st}* out,",
                "                               std::size_t aot_elems, std::size_t aot_m, std::size_t aot_k, std::size_t aot_n) {",
                f"  __shared__ {st} As[16][17];",
                f"  __shared__ {st} Bs[16][17];",
                "  const std::size_t g = static_cast<std::size_t>(blockIdx.x);",
                "  const unsigned tx = threadIdx.x;",
                "  const unsigned ty = threadIdx.y;",
                "  const std::size_t tile_row = static_cast<std::size_t>(blockIdx.y) * 16U;",
                "  const std::size_t tile_col = static_cast<std::size_t>(blockIdx.z) * 16U;",
                "  const std::size_t row = tile_row + ty;",
                "  const std::size_t col = tile_col + tx;",
                "  const std::int64_t s0 = a2[g];",
                "  const std::int64_t s1 = a2[g + 1];",
                "  if (s0 < 0 || s1 < s0 || static_cast<std::size_t>(s1) > aot_elems) {",
                "    if (row < aot_m && col < aot_n) out[(g * aot_m + row) * aot_n + col] = NAN;",
                "    return;",
                "  }",
                f"  {st} acc = {zero_lit};",
                "  const std::size_t a_stride = aot_m * aot_k;",
                "  const std::size_t b_stride = aot_k * aot_n;",
                "  for (std::size_t e = static_cast<std::size_t>(s0); e < static_cast<std::size_t>(s1); ++e) {",
                f"    const {st}* const a_e = a0 + e * a_stride;",
                f"    const {st}* const b_e = a1 + e * b_stride;",
                "    for (std::size_t kt = 0; kt < aot_k; kt += 16U) {",
                *a_load_lines,
                *b_load_lines,
                "      __syncthreads();",
                "      #pragma unroll",
                "      for (unsigned p = 0; p < 16U; ++p) acc += As[ty][p] * Bs[p][tx];",
                "      __syncthreads();",
                "    }",
                "  }",
                f"  if (row < aot_m && col < aot_n) out[(g * aot_m + row) * aot_n + col] = {_lit(grecipe.alpha_hex)} * acc;",
                "}",
            ]
            kernels.append("\n".join(body))
            return [
                f"  if ({size}) {{",
                f"    const std::size_t aot_groups = {num_groups};",
                f"    const std::size_t aot_m = {grecipe.m_expr};",
                f"    const std::size_t aot_k = {grecipe.k_expr};",
                f"    const std::size_t aot_n = {grecipe.n_expr};",
                "    const dim3 aot_grid(static_cast<unsigned>(aot_groups), static_cast<unsigned>((aot_m + 15U) / 16U), static_cast<unsigned>((aot_n + 15U) / 16U));",
                "    const dim3 aot_block(16U, 16U, 1U);",
                f"    {kname}<<<aot_grid, aot_block, 0, stream>>>({call_inputs}{out_ptr}, {elem_dim}, aot_m, aot_k, aot_n);",
                '    check_cuda_call(cudaGetLastError(), "AOT CUDA grouped_einsum tiled");',
                "  }",
            ]
    raise ValueError(f"unsupported TensorIR op for F12 runtime-shape AOT CUDA: {op!r}")


def _emit_f12_cuda_program_body(
    program: Program,
    plan: _PreparedProgramPlan,
    kernel_prefix: str,
    out_struct: str,
    all_outputs: tuple[str, ...],
    shape_spec: RuntimeShapeSpec,
    kernels: list[str],
    *,
    indent: str = "",
    scalar_type: str = "double",
    fuse_ordered_outer_sums: bool = False,
) -> list[str]:
    nodes, fusion, arena = plan.nodes, plan.fusion, plan.arena
    absorbed = frozenset() if fusion is None else fusion.absorbed
    groups = {} if fusion is None else fusion.groups
    view_aliases = plan.view_aliases
    gemm_overrides = plan.gemm_overrides
    residual_adds = plan.residual_adds
    body_lines: list[str] = []
    inputs = _ordered_inputs(program)
    input_nodes = {n.attrs["name"]: n for n in program.live_nodes if n.op == "input"}
    for name in inputs:
        sz = _spec_size(input_nodes[name].spec, shape_spec, checked=True)
        body_lines.append(
            f'{indent}  if ({sz} && !inputs.{name}) throw std::invalid_argument("null AOT CUDA input {name}");'
        )
    if arena.slots:
        body_lines.append(f"{indent}  std::size_t arena_cursor = 0;")
    for slot, size_expr in enumerate(arena.sizes):
        body_lines += [
            f"{indent}  {scalar_type}* const s{slot} = arena + arena_cursor;",
            f"{indent}  arena_cursor = checked_add(arena_cursor, {size_expr});",
        ]
    fused_outer: dict[int, Node] = {}
    skipped_outer: set[int] = set()
    if fuse_ordered_outer_sums:
        raw_fused = _ordered_outer_products(program, nodes, arena)
        node_index = {n: idx for idx, n in enumerate(nodes)}
        for total_idx, product in raw_fused.items():
            prod_idx = node_index[product]
            chain = nodes[prod_idx : total_idx + 1]
            if any(
                n in absorbed
                or n in groups
                or n in view_aliases
                or n in gemm_overrides
                or n in residual_adds
                for n in chain
            ):
                continue
            fused_outer[total_idx] = product
            skipped_outer.update(range(prod_idx, total_idx))

    names: dict[Node, str] = {}
    for idx, node in enumerate(nodes):
        if node.op == "input":
            names[node] = f"inputs.{node.attrs['name']}"
        elif idx in skipped_outer or node in absorbed:
            continue
        elif node in view_aliases:
            if node.op == "reshape":
                src = node.inputs[0]
                src_size = _spec_size(src.spec, shape_spec, checked=True)
                size = _spec_size(node.spec, shape_spec, checked=True)
                body_lines.append(
                    f'{indent}  if ({src_size} != {size}) throw std::invalid_argument("AOT CUDA reshape mismatch");'
                )
            names[node] = names[view_aliases[node]]
        else:
            slot = arena.node_slots[idx]
            out_ptr = f"s{slot}"
            names[node] = out_ptr
            if idx in fused_outer:
                body_lines.append(
                    indent
                    + _emit_ordered_outer_sum(
                        fused_outer[idx],
                        node,
                        f"{kernel_prefix}_outer_sum{idx}",
                        names,
                        shape_spec,
                        kernels,
                        scalar_type,
                    )
                )
                continue
            stmts = (
                _emit_cuda_fused_group(
                    groups[node],
                    idx,
                    kernel_prefix,
                    out_ptr,
                    names,
                    shape_spec,
                    kernels,
                    residual_add=residual_adds.get(node),
                )
                if (scalar_type == "double" and node in groups)
                else _emit_f12_cuda_node(
                    node,
                    idx,
                    kernel_prefix,
                    out_ptr,
                    names,
                    shape_spec,
                    kernels,
                    scalar_type=scalar_type,
                    gemm_override=gemm_overrides.get(node),
                    residual_add=residual_adds.get(node),
                )
            )
            for stmt in stmts:
                body_lines.append(indent + stmt)
    body_lines.append(f"{indent}  if (device_nonfinite_flag) {{")
    for out_node in program.outputs.values():
        out_sz = _spec_size(out_node.spec, shape_spec, checked=True)
        body_lines.append(
            f'{indent}    if ({out_sz}) {{ audit_finite_kernel<<<cuda_grid({out_sz}), 256, 0, stream>>>({names[out_node]}, {out_sz}, device_nonfinite_flag); check_cuda_call(cudaGetLastError(), "AOT CUDA audit"); }}'
        )
    body_lines.append(f"{indent}  }}")
    ret_fields = ", ".join(
        names[program.outputs[name]] if name in program.outputs else "nullptr"
        for name in all_outputs
    )
    body_lines.append(f"{indent}  return {out_struct}{{{ret_fields}}};")
    return body_lines


def _f12_input_field_decls(program: Program, scalar_type: str) -> list[str]:
    if scalar_type == "double":
        return list(_input_field_decls(program))
    input_nodes = {n.attrs["name"]: n for n in program.live_nodes if n.op == "input"}
    return [
        f"  {'const std::int64_t*' if input_nodes[name].spec.dtype == 'int64' else f'const {scalar_type}*'} {name}{{}};"
        for name in _ordered_inputs(program)
    ]


def emit_f12_runtime_aot_cuda(
    functions: Iterable[RuntimeAotFunction],
    shape_spec: RuntimeShapeSpec,
    *,
    namespace: str,
    banner: str = "Generated by generativeqc_compiler.cc.f12_runtime_aot; do not edit.",
    scalar_type: str = "double",
    include_header_preamble: bool = True,
    fuse_elementwise: bool | None = None,
    cross_size_reuse: bool = True,
) -> str:
    """Emit a dynamic-dimension FP64 or FP32 CUDA/cuBLAS AOT header or namespace block."""
    if scalar_type not in ("double", "float"):
        raise ValueError(f"unsupported CUDA AOT scalar_type: {scalar_type!r}")
    fn_list = tuple(functions)
    if not fn_list:
        raise ValueError("at least one RuntimeAotFunction is required")
    _validate_aot_bundle(fn_list, shape_spec)
    # Elementwise group fusion in generative_compiler emits FP64 temporaries, so
    # disable it for strict FP32 codegen unless explicitly requested for FP64.
    use_elem_fusion = (
        (scalar_type == "double") if fuse_elementwise is None else fuse_elementwise
    )
    if scalar_type == "float" and use_elem_fusion:
        use_elem_fusion = False
    has_scaled = any(
        node.op == "scaled_bilinear"
        for fn in fn_list
        for prog in fn.all_programs()
        for node in _execution_nodes(prog)
    )
    kernels: list[str] = []
    body_lines: list[str] = []
    emitted_structs: set[str] = set()
    for fn in fn_list:
        in_struct = fn.inputs_struct or f"{fn.name}_Inputs"
        out_struct = fn.outputs_struct or f"{fn.name}_Outputs"
        outputs = tuple(fn.program.outputs)
        if in_struct not in emitted_structs:
            emitted_structs.add(in_struct)
            body_lines += [
                f"struct {in_struct} {{",
                *_f12_input_field_decls(fn.program, scalar_type),
                "};",
            ]
        if out_struct not in emitted_structs:
            emitted_structs.add(out_struct)
            body_lines += [
                f"struct {out_struct} {{",
                *(f"  const {scalar_type}* {name}{{}};" for name in outputs),
                "};",
            ]
        main_plan = _plan_runtime_program(
            fn.program,
            shape_spec,
            fuse_elementwise=use_elem_fusion,
            cross_size_reuse=cross_size_reuse,
        )
        arena = main_plan.arena
        spec_plans: dict[str, _PreparedProgramPlan] = {}
        spec_arenas: dict[str, SymbolicArenaPlan] = {}
        for spec in fn.specializations:
            s_plan = _plan_runtime_program(
                spec.program,
                shape_spec,
                fuse_elementwise=use_elem_fusion,
                cross_size_reuse=cross_size_reuse,
            )
            spec_plans[spec.suffix] = s_plan
            spec_arenas[spec.suffix] = s_plan.arena
        body_lines.append(
            f'inline constexpr char k_{fn.name}_equation_hash[] = "{fn.program.logical_hash}";'
        )
        body_lines.append(
            f'inline constexpr char k_{fn.name}_arena_identity[] = "{arena.identity}";'
        )
        for spec in fn.specializations:
            s_arena = spec_arenas[spec.suffix]
            body_lines.append(
                f'inline constexpr char k_{fn.name}_{spec.suffix}_equation_hash[] = "{spec.program.logical_hash}";'
            )
            body_lines.append(
                f'inline constexpr char k_{fn.name}_{spec.suffix}_arena_identity[] = "{s_arena.identity}";'
            )
        body_lines += _emit_work_query(fn, shape_spec)
        body_lines += _emit_arena_query(fn, arena, spec_arenas, shape_spec)
        body_lines += [
            f"inline {out_struct} run_{fn.name}_cuda({shape_spec.dim_params()},",
            f"    const {in_struct}& inputs, {scalar_type}* arena, std::size_t arena_elements,",
            "    cublasHandle_t handle, cudaStream_t stream = nullptr, int* device_nonfinite_flag = nullptr) {",
            *shape_spec.runtime_check_stmts(),
            *fn.runtime_check_stmts(),
            *shape_spec.derived_decls(),
            f"  const std::size_t required = {fn.name}_arena_elements({', '.join(shape_spec.dimensions)});",
            '  if (required && !arena) throw std::invalid_argument("null AOT CUDA arena");',
            '  if (arena_elements < required) throw std::length_error("AOT CUDA arena too small");',
            '  if (!handle) throw std::invalid_argument("null cuBLAS handle");',
            "  generativeqc::tensor::detail::CublasExecutionScope cublas_scope;",
            "  (void)cublas_scope;",
        ]
        fuse_outer = bool(getattr(fn, "fuse_ordered_outer_sums", False))
        for spec in fn.specializations:
            s_plan = spec_plans[spec.suffix]
            body_lines.append(f"  if ({spec.condition}) {{")
            body_lines += _emit_f12_cuda_program_body(
                spec.program,
                s_plan,
                f"{fn.name}_{spec.suffix}",
                out_struct,
                outputs,
                shape_spec,
                kernels,
                indent="  ",
                scalar_type=scalar_type,
                fuse_ordered_outer_sums=fuse_outer,
            )
            body_lines.append("  }")
        body_lines += _emit_f12_cuda_program_body(
            fn.program,
            main_plan,
            fn.name,
            out_struct,
            outputs,
            shape_spec,
            kernels,
            scalar_type=scalar_type,
            fuse_ordered_outer_sums=fuse_outer,
        )
        body_lines.append("}")
    lines: list[str] = []
    if include_header_preamble:
        lines += [
            f"// {banner}",
            "#pragma once",
            "#include <algorithm>",
            "#include <cmath>",
            "#include <cstddef>",
            "#include <cstdint>",
            "#include <cublas_v2.h>",
            "#include <cuda_runtime.h>",
            "#include <initializer_list>",
            "#include <limits>",
            "#include <mutex>",
            "#include <stdexcept>",
            "#include <string>",
            *_emit_cublas_scope_decls(),
        ]
    lines += [
        *_common_preamble(namespace, include_scaled_bilinear=False),
        *_emit_f12_cuda_helpers(
            include_scaled_bilinear=has_scaled, scalar_type=scalar_type
        ),
        *kernels,
        *body_lines,
        f"}}  // namespace {namespace}",
    ]
    return "\n".join(lines) + "\n"
