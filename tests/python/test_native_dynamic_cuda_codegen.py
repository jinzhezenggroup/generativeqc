"""Compiled host and 256-thread block-shim verification for native_dynamic_cuda.

Verifies that dynamic CUDA kernels emitted by ``native_dynamic_cuda`` compile
cleanly with ``-Wall -Wextra -Werror -Wshadow`` and reproduce exact TensorIR
semantics across tiled transposes, tiled contractions (all four orientations,
swapped outputs, batched and non-contiguous contractions), 4x-unrolled parallel
scalar reductions, hoisted-stride/LICM 1D loops, FP32 lowering, zero extents,
and non-finite error propagation.
"""

from __future__ import annotations

import subprocess
from typing import TYPE_CHECKING

import numpy as np
from generativeqc_compiler.tensor import (
    Index,
    IndexSpace,
    Program,
    TensorSpec,
    add,
    broadcast,
    cast,
    einsum,
    execute,
    input_tensor,
    reduce_sum,
    runtime_indexed_scatter_add,
    runtime_indexed_select,
    scatter_add,
    slice_tensor,
    transpose,
)
from generativeqc_compiler.tensor import native_dynamic as dynamic

if TYPE_CHECKING:
    from pathlib import Path

    from conftest import NativeCxx


def _array_literal(values: np.ndarray) -> str:
    flat = np.asarray(values, dtype=np.float64).ravel()
    return "{" + ",".join(float(x).hex() for x in flat) + "}"


def test_tiled_transpose_and_contraction_cuda_arch_paths_match_oracle(
    tmp_path: Path, required_native_cxx: NativeCxx
) -> None:
    """Execute the real `#ifdef __CUDA_ARCH__` 256-thread tiled paths under a CPU block shim."""
    o_val, v_val, q_val = 5, 7, 3
    o_sp = IndexSpace("occ", "occupied", o_val)
    v_sp = IndexSpace("vir", "virtual", v_val)
    q_sp = IndexSpace("bat", "batch", q_val)
    o0, o1 = Index("i", o_sp), Index("j", o_sp)
    v0, v1 = Index("a", v_sp), Index("b", v_sp)
    q0 = Index("q", q_sp)

    a_ov = input_tensor("a_ov", TensorSpec((o0, v0), role="input"))
    b_ov = input_tensor("b_ov", TensorSpec((o0, v0), role="input"))
    a_vo = input_tensor("a_vo", TensorSpec((v0, o0), role="input"))
    t4 = input_tensor("t4", TensorSpec((o0, v0, o1, v1), role="input"))
    bq = input_tensor("bq", TensorSpec((q0, o0, v0), role="input"))
    bq2 = input_tensor("bq2", TensorSpec((q0, v0, v1), role="input"))

    cases = [
        ("tr_2d", transpose(a_ov, (1, 0)), False),
        ("tr_4d_collapse", transpose(t4, (2, 3, 0, 1)), False),
        ("tr_4d_uncoal", transpose(t4, (3, 1, 2, 0)), False),
        ("tr_3d_uncoal", transpose(bq, (2, 0, 1)), True),
        ("unary_perm_scaled", einsum("iajb->baji", t4, coefficient="-5/4"), False),
        ("gemm_nt", einsum("ia,ja->ij", a_ov, b_ov), False),
        ("gemm_nn", einsum("ia,aj->ij", a_ov, a_vo), False),
        ("gemm_tn", einsum("ai,aj->ij", a_vo, a_vo), False),
        ("gemm_tt", einsum("ai,ja->ij", a_vo, a_ov), False),
        ("gemm_swap_rat", einsum("ia,ja->ji", a_ov, b_ov, coefficient="-3/7"), False),
        ("gemm_4d_noncontig", einsum("iajb,kcjb->ikac", t4, t4), False),
        (
            "gemm_4d_swap_noncontig",
            einsum("iajb,kcjb->kcia", t4, t4, coefficient=-1),
            False,
        ),
        ("bgemm_nn", einsum("qia,qab->qib", bq, bq2), True),
        ("bgemm_swap", einsum("qia,qab->qbi", bq, bq2, coefficient="2/3"), True),
    ]

    rng = np.random.default_rng(7019)
    feeds = {
        "a_ov": rng.normal(size=(o_val, v_val)),
        "b_ov": rng.normal(size=(o_val, v_val)),
        "a_vo": rng.normal(size=(v_val, o_val)),
        "t4": rng.normal(size=(o_val, v_val, o_val, v_val)),
        "bq": rng.normal(size=(q_val, o_val, v_val)),
        "bq2": rng.normal(size=(q_val, v_val, v_val)),
    }

    kernel_defs: list[str] = []
    test_blocks: list[str] = []
    for idx, (label, node, bdim) in enumerate(cases):
        expected = execute(Program({"out": node}), feeds).outputs["out"]
        kernel_src = dynamic.emit_cuda_kernel(
            node, idx, f"k_{label}", {}, batch_dim=bdim
        )
        # Replace `__shared__` with static thread-group storage inside each block
        # helper so a real 16x16=256-thread block executes the `#ifdef __CUDA_ARCH__`
        # tiled fast path with true barrier synchronization.
        kernel_defs.append(kernel_src)
        in_args = [f"in_{src.attrs['name']}.data()" for src in node.inputs]
        dim_args = ["o", "v", *(["q"] if bdim else [])]
        call_args = ",".join([*in_args, "actual.data()", *dim_args, "&error"])
        count = int(expected.size)
        # Launch with 2 blocks so multi-tile block-stride loops are exercised too.
        test_blocks.append(
            f"""  {{
    const std::vector<double> expected={_array_literal(expected)};
    std::vector<double> actual({count}, -999.0);
    int error=0;
    launch_blocks(2, 256, [&](unsigned bx, unsigned gx, unsigned tx) {{
      blockIdx={{bx}}; gridDim={{gx}}; blockDim={{256}}; threadIdx={{tx}};
      k_{label}_node_{idx}({call_args});
    }});
    assert(error==0);
    for(std::size_t i=0;i<{count};++i){{
      assert(std::abs(actual[i]-expected[i])<=1e-12*(1.0+std::abs(expected[i])));
    }}
  }}"""
        )

    # Also test zero-extent safety, >16 multi-tile boundaries (m/n/k > 16), and
    # non-finite (NaN/Inf) error propagation on tiled transpose & contraction.
    test_blocks.append(
        """  {
    std::vector<double> dummy(1, 7.0);
    std::vector<double> out_k0(25, -1.0);
    int error=0;
    launch_blocks(1, 256, [&](unsigned bx, unsigned gx, unsigned tx) {
      blockIdx={bx}; gridDim={gx}; blockDim={256}; threadIdx={tx};
      k_tr_2d_node_0(dummy.data(), dummy.data(), 0, 5, &error);
      k_gemm_nt_node_5(dummy.data(), dummy.data(), dummy.data(), 0, 5, &error);
      k_gemm_nt_node_5(dummy.data(), dummy.data(), out_k0.data(), 5, 0, &error);
    });
    assert(error==0 && dummy[0]==7.0);
    for (double val : out_k0) assert(val==0.0);

    // Multi-tile > 16 boundary checks for 2D transpose, 2D contraction, and
    // batched contraction (o=17, v=19, q=2 -> m_tiles=2, n_tiles=2, k_tiles=2).
    const std::size_t bo=17, bv=19, bq=2;
    std::vector<double> big_a(bo*bv), big_b(bo*bv), big_tr(bv*bo, -999.0), big_c(bo*bo, -999.0);
    for (std::size_t idx = 0; idx < bo*bv; ++idx) {
      big_a[idx] = std::sin(double(idx) * 0.13) * 0.5;
      big_b[idx] = std::cos(double(idx) * 0.19) * 0.5;
    }
    int err_tr = 0, err_gemm = 0;
    launch_blocks(2, 256, [&](unsigned bx, unsigned gx, unsigned tx) {
      blockIdx={bx}; gridDim={gx}; blockDim={256}; threadIdx={tx};
      k_tr_2d_node_0(big_a.data(), big_tr.data(), bo, bv, &err_tr);
      k_gemm_nt_node_5(big_a.data(), big_b.data(), big_c.data(), bo, bv, &err_gemm);
    });
    assert(err_tr == 0 && err_gemm == 0);
    for (std::size_t i = 0; i < bo; ++i)
      for (std::size_t j = 0; j < bv; ++j)
        assert(big_tr[j * bo + i] == big_a[i * bv + j]);
    for (std::size_t i = 0; i < bo; ++i) {
      for (std::size_t j = 0; j < bo; ++j) {
        double ref = 0.0;
        for (std::size_t k = 0; k < bv; ++k) ref += big_a[i * bv + k] * big_b[j * bv + k];
        assert(std::abs(big_c[i * bo + j] - ref) <= 1e-12 * (1.0 + std::abs(ref)));
      }
    }

    std::vector<double> bat_a(bq*bo*bv), bat_b(bq*bv*bv), bat_c(bq*bo*bv, -999.0);
    for (std::size_t idx = 0; idx < bat_a.size(); ++idx)
      bat_a[idx] = std::sin(double(idx) * 0.11) * 0.25;
    for (std::size_t idx = 0; idx < bat_b.size(); ++idx)
      bat_b[idx] = std::cos(double(idx) * 0.07) * 0.25;
    int err_bat = 0;
    launch_blocks(3, 256, [&](unsigned bx, unsigned gx, unsigned tx) {
      blockIdx={bx}; gridDim={gx}; blockDim={256}; threadIdx={tx};
      k_bgemm_nn_node_12(bat_a.data(), bat_b.data(), bat_c.data(), bo, bv, bq, &err_bat);
    });
    assert(err_bat == 0);
    for (std::size_t b = 0; b < bq; ++b) {
      for (std::size_t i = 0; i < bo; ++i) {
        for (std::size_t j = 0; j < bv; ++j) {
          double ref = 0.0;
          for (std::size_t k = 0; k < bv; ++k)
            ref += bat_a[(b * bo + i) * bv + k] * bat_b[(b * bv + k) * bv + j];
          assert(std::abs(bat_c[(b * bo + i) * bv + j] - ref) <= 1e-12 * (1.0 + std::abs(ref)));
        }
      }
    }

    // Non-finite error propagation on tiled transpose and tiled contraction.
    std::vector<double> nan_a = big_a;
    nan_a[bo * bv - 1] = std::numeric_limits<double>::quiet_NaN();
    std::vector<double> inf_b = big_b;
    inf_b[0] = std::numeric_limits<double>::infinity();
    int err_nan_tr = 0, err_inf_gemm = 0;
    launch_blocks(2, 256, [&](unsigned bx, unsigned gx, unsigned tx) {
      blockIdx={bx}; gridDim={gx}; blockDim={256}; threadIdx={tx};
      k_tr_2d_node_0(nan_a.data(), big_tr.data(), bo, bv, &err_nan_tr);
      k_gemm_nt_node_5(big_a.data(), inf_b.data(), big_c.data(), bo, bv, &err_inf_gemm);
    });
    assert(err_nan_tr == 1);
    assert(err_inf_gemm == 6);
  }"""
    )

    unit = tmp_path / "tiled_cuda_arch_shim.cpp"
    unit.write_text(
        r"""
#include <atomic>
#include <cassert>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <mutex>
#include <thread>
#include <vector>

#define __CUDA_ARCH__ 1200
#define __global__
#define __shared__ static

struct Dim { unsigned x; };
static thread_local Dim threadIdx{0}, blockIdx{0}, blockDim{1}, gridDim{1};

struct BlockBarrier {
  std::mutex mu;
  std::condition_variable cv;
  unsigned count{0}, waiting{0}, gen{0};
  explicit BlockBarrier(unsigned n) : count(n) {}
  void arrive_and_wait() {
    std::unique_lock<std::mutex> lock(mu);
    const unsigned g = gen;
    if (++waiting == count) {
      waiting = 0;
      ++gen;
      cv.notify_all();
    } else {
      cv.wait(lock, [&] { return gen != g; });
    }
  }
};
static BlockBarrier* g_barrier = nullptr;
static void __syncthreads() { g_barrier->arrive_and_wait(); }

static double __dadd_rn(double a, double b) { return a + b; }
static double __dmul_rn(double a, double b) { return a * b; }

namespace generativeqc_tensor {
static std::mutex err_mu;
static double finite(double value, int* error, int node) {
  if (!std::isfinite(value)) {
    std::lock_guard<std::mutex> lock(err_mu);
    if (!*error) *error = node + 1;
  }
  return value;
}
}  // namespace generativeqc_tensor

template <class Fn>
static void launch_blocks(unsigned grid, unsigned block, Fn&& fn) {
  for (unsigned bx = 0; bx < grid; ++bx) {
    BlockBarrier barrier(block);
    g_barrier = &barrier;
    std::vector<std::thread> workers;
    workers.reserve(block);
    for (unsigned tx = 0; tx < block; ++tx) {
      workers.emplace_back([&, bx, tx]() { fn(bx, grid, tx); });
    }
    for (auto& w : workers) w.join();
  }
}
"""
        + "\n".join(kernel_defs)
        + f"""
int main() {{
  const std::size_t o={o_val}, v={v_val}, q={q_val};
  const std::vector<double> in_a_ov={_array_literal(feeds["a_ov"])};
  const std::vector<double> in_b_ov={_array_literal(feeds["b_ov"])};
  const std::vector<double> in_a_vo={_array_literal(feeds["a_vo"])};
  const std::vector<double> in_t4={_array_literal(feeds["t4"])};
  const std::vector<double> in_bq={_array_literal(feeds["bq"])};
  const std::vector<double> in_bq2={_array_literal(feeds["bq2"])};
{chr(10).join(test_blocks)}
  return 0;
}}
"""
    )
    binary = required_native_cxx.build_executable(
        [unit],
        tmp_path / "tiled_cuda_arch_shim",
        compile_args=(
            "-std=c++17",
            "-O2",
            "-pthread",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-Wshadow",
            "-Wno-unknown-pragmas",
            "-ffp-contract=off",
        ),
    )
    subprocess.run([str(binary)], check=True, capture_output=True, timeout=60)


def test_host_fallback_ops_and_parallel_scalar_reduction_unroll_parity(
    tmp_path: Path, required_native_cxx: NativeCxx
) -> None:
    """Compile all kernel ops cleanly under strict host warnings and check exact parity."""
    o_val, v_val, q_val = 2, 3, 4
    o_sp = IndexSpace("occ", "occupied", o_val)
    v_sp = IndexSpace("vir", "virtual", v_val)
    q_sp = IndexSpace("bat", "batch", q_val)
    o0, o1 = Index("i", o_sp), Index("j", o_sp)
    v0, v1 = Index("a", v_sp), Index("b", v_sp)
    q0 = Index("q", q_sp)

    a_ov = input_tensor("a_ov", TensorSpec((o0, v0), role="input"))
    b_ov = input_tensor("b_ov", TensorSpec((o0, v0), role="input"))
    o1d = input_tensor("o1d", TensorSpec((o0,), role="input"))
    v1d = input_tensor("v1d", TensorSpec((v0,), role="input"))
    t4 = input_tensor("t4", TensorSpec((o0, v0, o1, v1), role="input"))
    idx_map = input_tensor("idx_map", TensorSpec((q0,), dtype="int64", role="input"))
    q_src = input_tensor("q_src", TensorSpec((q0, v0), role="input"))

    n_sp = IndexSpace("orb", "orbital", o_val + v_val)
    n0 = Index("p", n_sp)
    n_vec = input_tensor("n_vec", TensorSpec((n0,), role="input"))

    nodes = [
        ("add_unit_sub", add(a_ov, b_ov, coefficients=(1, -1)), False, False),
        ("add_multi", add(a_ov, b_ov, a_ov, coefficients=(-1, 1, "3/5")), False, False),
        ("bc_first", broadcast(o1d, t4.spec.indices, (0,)), False, False),
        ("bc_last", broadcast(v1d, t4.spec.indices, (3,)), False, False),
        ("bc_split", broadcast(a_ov, t4.spec.indices, (0, 3)), False, False),
        ("red_multi", reduce_sum(t4, (1, 3)), False, False),
        ("licm_3op", einsum("iajb,ib,ja->", t4, a_ov, b_ov), False, False),
        ("par_red_ein", einsum("iajb,ib,ja->", t4, a_ov, b_ov), False, True),
        ("par_red_sum", reduce_sum(t4, (0, 1, 2, 3)), False, True),
        ("sl_vec", slice_tensor(n_vec, ((0, o_val),)), False, False),
        ("sc_vec", scatter_add(o1d, 0, (0, 1), n0), False, False),
        ("idx_sel", runtime_indexed_select(a_ov, ((0, idx_map),), q0), True, False),
        (
            "idx_scat",
            runtime_indexed_scatter_add(q_src, ((0, idx_map),), (o0, v0)),
            True,
            False,
        ),
    ]

    rng = np.random.default_rng(8191)
    feeds: dict[str, np.ndarray] = {
        "a_ov": rng.normal(size=(o_val, v_val)),
        "b_ov": rng.normal(size=(o_val, v_val)),
        "o1d": rng.normal(size=(o_val,)),
        "v1d": rng.normal(size=(v_val,)),
        "t4": rng.normal(size=(o_val, v_val, o_val, v_val)),
        "idx_map": np.array([1, 0, 1, 0], dtype=np.int64),
        "q_src": rng.normal(size=(q_val, v_val)),
        "n_vec": rng.normal(size=(o_val + v_val,)),
    }

    defs: list[str] = []
    checks: list[str] = []
    for idx, (label, node, bdim, par_red) in enumerate(nodes):
        expected = execute(Program({"out": node}), feeds).outputs["out"]
        defs.append(
            dynamic.emit_cuda_kernel(
                node,
                idx,
                f"h_{label}",
                {},
                batch_dim=bdim,
                parallel_scalar_reductions=par_red,
            )
        )
        in_args = [f"in_{src.attrs['name']}.data()" for src in node.inputs]
        dim_args = ["o", "v", *(["q"] if bdim else [])]
        call_args = ",".join([*in_args, "actual.data()", *dim_args, "&error"])
        count = int(expected.size)
        checks.append(
            f"""  {{
    const std::vector<double> expected={_array_literal(expected)};
    std::vector<double> actual({count}, -999.0);
    int error=0;
    h_{label}_node_{idx}({call_args});
    assert(error==0);
    for(std::size_t i=0;i<{count};++i){{
      assert(std::abs(actual[i]-expected[i])<=1e-12*(1.0+std::abs(expected[i])));
    }}
  }}"""
        )

    # Also execute the 32-bit 4x-unrolled parallel scalar reduction path with a
    # mock StrictFp64BlockReduce across all 256 lanes, non-multiple sizes,
    # repeated-label traces (`ii->` at o=70000 and `iii->` at o=2000 proving
    # 64-bit stride promotion prevents 32-bit wraparound), and non-finite errors.
    par_ein_node = einsum("iajb,ib,ja->", t4, a_ov, b_ov)
    par_sum_node = reduce_sum(t4, (0, 1, 2, 3))
    o2 = Index("k", o_sp)
    a_oo = input_tensor("a_oo", TensorSpec((o0, o1), role="input"))
    a_ooo = input_tensor("a_ooo", TensorSpec((o0, o1, o2), role="input"))
    par_trace2_src = dynamic.emit_cuda_kernel(
        einsum("ii->", a_oo), 2, "par32_trace2", {}, parallel_scalar_reductions=True
    )
    par_trace3_src = dynamic.emit_cuda_kernel(
        einsum("iii->", a_ooo), 3, "par32_trace3", {}, parallel_scalar_reductions=True
    )
    par_defs = [
        dynamic.emit_cuda_kernel(
            par_ein_node, 0, "par32_ein", {}, parallel_scalar_reductions=True
        ),
        dynamic.emit_cuda_kernel(
            par_sum_node, 1, "par32_sum", {}, parallel_scalar_reductions=True
        ),
        par_trace2_src,
        par_trace2_src.replace("par32_trace2_node_2", "par32_trace2_probe").replace(
            "const double* a0", "const TraceIndexProbe& a0"
        ),
        par_trace3_src.replace("par32_trace3_node_3", "par32_trace3_probe").replace(
            "const double* a0", "const TraceIndexProbe& a0"
        ),
    ]

    unit = tmp_path / "host_fallback_and_par32.cpp"
    unit.write_text(
        r"""
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#define __global__
#define __shared__
struct Dim { unsigned x; };
static Dim threadIdx{0}, blockIdx{0}, blockDim{1}, gridDim{1};

static double __dadd_rn(double a, double b) { return a + b; }
static double __dmul_rn(double a, double b) { return a * b; }
static int atomicCAS(int* target, int expected, int desired) {
  const int prev = *target;
  if (prev == expected) *target = desired;
  return prev;
}

namespace generativeqc_tensor {
static double finite(double value, int* error, int node) {
  if (!std::isfinite(value)) atomicCAS(error, 0, node + 1);
  return value;
}
}  // namespace generativeqc_tensor

#define GENERATIVEQC_TENSOR_HAS_STRICT_FP64_BLOCK_REDUCE 0
"""
        + "\n".join(defs)
        + r"""
#undef GENERATIVEQC_TENSOR_HAS_STRICT_FP64_BLOCK_REDUCE
#define GENERATIVEQC_TENSOR_HAS_STRICT_FP64_BLOCK_REDUCE 1
static double g_last_lane_partial = 0.0;
struct TraceIndexProbe {
  std::size_t expected_stride{1};
  mutable std::size_t max_seen_index{0};
  double operator[](std::size_t idx) const {
    assert(idx % expected_stride == 0);
    if (idx > max_seen_index) max_seen_index = idx;
    return 1.0;
  }
};
namespace generativeqc::tensor {
template <int Threads>
struct StrictFp64BlockReduce {
  struct TempStorage {};
  static double sum(double value, TempStorage&) {
    g_last_lane_partial = value;
    return value;
  }
};
}  // namespace generativeqc::tensor
"""
        + "\n".join(par_defs)
        + f"""
int main() {{
  const std::size_t o={o_val}, v={v_val}, q={q_val};
  const std::vector<double> in_a_ov={_array_literal(feeds["a_ov"])};
  const std::vector<double> in_b_ov={_array_literal(feeds["b_ov"])};
  const std::vector<double> in_o1d={_array_literal(feeds["o1d"])};
  const std::vector<double> in_v1d={_array_literal(feeds["v1d"])};
  const std::vector<double> in_t4={_array_literal(feeds["t4"])};
  const std::vector<std::int64_t> in_idx_map={{1,0,1,0}};
  const std::vector<double> in_q_src={_array_literal(feeds["q_src"])};
  const std::vector<double> in_n_vec={_array_literal(feeds["n_vec"])};
{chr(10).join(checks)}

  // Exercise 32-bit 4x-unrolled + tail parallel reduction path across ALL 256
  // lanes and multiple non-aligned sizes (o=3,v=5 -> 225 covering inactive tail
  // lanes 225..255; o=5,v=7 -> 1225 > 4*256 covering the limit4=457 unroll-to-
  // tail boundary lanes 200/201).
  blockDim={{256}};
  for (std::pair<std::size_t, std::size_t> shape : std::vector<std::pair<std::size_t, std::size_t>>{{{{3, 5}}, {{5, 7}}}}) {{
    const auto bo = shape.first, bv = shape.second;
    const auto n4 = bo * bv * bo * bv;
    std::vector<double> xt4(n4), xa(bo * bv), xb(bo * bv);
    for (std::size_t k = 0; k < n4; ++k) xt4[k] = std::sin(double(k) * 0.17) * 0.25;
    for (std::size_t k = 0; k < bo * bv; ++k) {{
      xa[k] = std::cos(double(k) * 0.23) * 0.5;
      xb[k] = std::sin(double(k) * 0.31) * 0.5;
    }}
    for (unsigned lane = 0; lane < 256; ++lane) {{
      threadIdx={{lane}};
      double out_e = -999.0, out_s = -999.0;
      int err = 0;
      g_last_lane_partial = -999.0;
      par32_ein_node_0(xt4.data(), xa.data(), xb.data(), &out_e, bo, bv, &err);
      assert(err == 0);
      const double lane_e = g_last_lane_partial;
      g_last_lane_partial = -999.0;
      par32_sum_node_1(xt4.data(), &out_s, bo, bv, &err);
      assert(err == 0);
      const double lane_s = g_last_lane_partial;

      double ref_e = 0.0, ref_s = 0.0;
      for (std::size_t r = lane; r < n4; r += 256) {{
        std::size_t rem = r;
        const std::size_t l3 = rem % bv; rem /= bv;
        const std::size_t l2 = rem % bo; rem /= bo;
        const std::size_t l1 = rem % bv; rem /= bv;
        const std::size_t l0 = rem;
        ref_e = __dadd_rn(ref_e, __dmul_rn(__dmul_rn(xt4[r], xa[l0 * bv + l3]), xb[l2 * bv + l1]));
        ref_s = __dadd_rn(ref_s, xt4[r]);
      }}
      assert(lane_e == ref_e);
      assert(lane_s == ref_s);
      if (lane == 0) {{
        assert(out_e == ref_e);
        assert(out_s == ref_s);
      }} else {{
        assert(out_e == -999.0);
        assert(out_s == -999.0);
      }}
    }}
  }}

  // Repeated-label trace `ii->` with o=40 across all 256 lanes + non-finite
  // error propagation + 64-bit index overflow probes at o=70000 (`ii->`) and
  // o=2000 (`iii->`) exceeding 2^32 in total storage extent.
  {{
    const std::size_t bo = 40;
    std::vector<double> mat(bo * bo);
    for (std::size_t idx = 0; idx < bo * bo; ++idx) mat[idx] = std::sin(double(idx) * 0.09);
    for (unsigned lane = 0; lane < 256; ++lane) {{
      threadIdx = {{lane}};
      double out_t = -999.0;
      int err = 0;
      g_last_lane_partial = -999.0;
      par32_trace2_node_2(mat.data(), &out_t, bo, 1, &err);
      assert(err == 0);
      double ref_t = 0.0;
      for (std::size_t r = lane; r < bo; r += 256) ref_t = __dadd_rn(ref_t, mat[r * bo + r]);
      assert(g_last_lane_partial == ref_t);
    }}
    mat[0] = std::numeric_limits<double>::quiet_NaN();
    threadIdx = {{0}};
    double out_bad = 0.0;
    int err_bad = 0;
    par32_trace2_node_2(mat.data(), &out_bad, bo, 1, &err_bad);
    assert(err_bad == 3);

    // 64-bit stride promotion probes: every diagonal index r*(o+1) or
    // r*(o*o+o+1) must be exact in 64-bit size_t without 32-bit wraparound.
    {{
      const std::size_t big_o2 = 70000;
      TraceIndexProbe probe2{{big_o2 + 1, 0}};
      threadIdx = {{static_cast<unsigned>((big_o2 - 1) % 256)}};
      double out_p2 = 0.0;
      int err_p2 = 0;
      par32_trace2_probe(probe2, &out_p2, big_o2, 1, &err_p2);
      assert(err_p2 == 0);
      assert(probe2.max_seen_index == (big_o2 - 1) * (big_o2 + 1));
      assert(probe2.max_seen_index > 0xffffffffULL);
    }}
    {{
      const std::size_t big_o3 = 2000;
      TraceIndexProbe probe3{{big_o3 * big_o3 + big_o3 + 1, 0}};
      threadIdx = {{static_cast<unsigned>((big_o3 - 1) % 256)}};
      double out_p3 = 0.0;
      int err_p3 = 0;
      par32_trace3_probe(probe3, &out_p3, big_o3, 1, &err_p3);
      assert(err_p3 == 0);
      assert(probe3.max_seen_index == (big_o3 - 1) * (big_o3 * big_o3 + big_o3 + 1));
      assert(probe3.max_seen_index > 0xffffffffULL);
    }}
  }}
  return 0;
}}
"""
    )
    binary = required_native_cxx.build_executable(
        [unit],
        tmp_path / "host_fallback_and_par32",
        compile_args=(
            "-std=c++17",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-Wshadow",
            "-Wno-unused-parameter",
            "-ffp-contract=off",
        ),
    )
    subprocess.run([str(binary)], check=True, capture_output=True, timeout=60)


def test_fp32_tiled_transpose_contraction_and_add_stay_pure_float() -> None:
    """Uniform FP32 lowering must rewrite every tiled shared buffer and intrinsic to float."""
    o_sp = IndexSpace("occ", "occupied", 2)
    v_sp = IndexSpace("vir", "virtual", 3)
    o0, v0 = Index("i", o_sp), Index("a", v_sp)
    a = cast(input_tensor("a", TensorSpec((o0, v0), role="input")), "float32")
    b = cast(input_tensor("b", TensorSpec((o0, v0), role="input")), "float32")
    fp32_nodes = (
        transpose(a, (1, 0)),
        einsum("ia,ja->ji", a, b, coefficient="-3/7"),
        add(a, b, coefficients=(1, -1)),
        add(a, coefficients=("2/3",)),
    )
    for idx, node in enumerate(fp32_nodes):
        src = dynamic.emit_cuda_kernel(node, idx, "fp32_probe", {})
        assert "double" not in src
        assert "__dmul_rn" not in src
        assert "__dadd_rn" not in src
        assert "float" in src


def test_emit_coord_decode_compound_flat_expr_precedence(
    tmp_path: Path, required_native_cxx: NativeCxx
) -> None:
    """Compound flat index expressions must parenthesize cleanly in single-axis decode."""
    from generativeqc_compiler.tensor import native_dynamic_cuda

    blocks: list[str] = []
    for axis in range(3):
        hoisted, lines = native_dynamic_cuda._emit_coord_decode(
            "r32+step",
            ["d0", "d1", "d2"],
            ["c0", "c1", "c2"],
            [axis],
            indent="    ",
            tag=f"a{axis}_",
            hoist_indent="  ",
            index_type="unsigned int",
        )
        expected = [
            "(r32 + step) / (d1 * d2)",
            "((r32 + step) / d2) % d1",
            "(r32 + step) % d2",
        ][axis]
        blocks.append(
            "  {\n"
            + "\n".join(hoisted)
            + ("\n" if hoisted else "")
            + "    for (unsigned int r32 = 0; r32 < 60; ++r32) {\n"
            + "\n".join(lines)
            + f"\n      assert(c{axis} == ({expected}));\n"
            + "    }\n"
            + "  }"
        )
    unit = tmp_path / "coord_decode_precedence.cpp"
    unit.write_text(
        "#include <cassert>\n"
        "int main() {\n"
        "  const unsigned int d0 = 3, d1 = 4, d2 = 5, step = 17;\n"
        "  (void)d0;\n" + "\n".join(blocks) + "\n  return 0;\n}\n"
    )
    binary = required_native_cxx.build_executable(
        [unit],
        tmp_path / "coord_decode_precedence",
        compile_args=("-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", "-Wshadow"),
    )
    subprocess.run([str(binary)], check=True, capture_output=True, timeout=60)
