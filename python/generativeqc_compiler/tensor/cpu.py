"""Explicit bounded FP64/Boolean CPU lowering of ordinary TensorIR primitives.

This materializing correctness backend accepts the ordinary FP64 primitives
needed by generated stationary/response programs, including indexing/reordering,
ragged accumulation, division and the range-safe bilinear quotient. It never
dispatches on method or source names. Unsupported semantics fail at generation,
before any allocation or compilation.

Universal lowering optimizations applied across all TensorIR workloads:
- Direct input and constant reads plus zero-copy ``reshape``/``stop_gradient``
  aliasing eliminate redundant arena storage and copy loops.
- Liveness-based first-fit interval packing reuses dead arena slots across both
  untyped FP64 and typed byte-layout programs while preserving strict
  non-aliasing between live inputs and outputs.
- Single-consumer elementwise fusion (via :mod:`.fusion`) computes chains of
  elementwise ops, broadcasts, uniform constants, and canonical full reductions
  in registers without materializing intermediate arena tensors.
- Zero-heap cache-blocked SIMD DGEMM (supporting direct-swap and all four
  NN/NT/TN/TT orientations) and 32x32x32 stack-tiled micro-panels accelerate
  contiguous and permuted binary ``einsum`` contractions while preserving
  strict ascending reduction order.
- Division-free nested coordinate loops with coalesced contiguous axes and
  32x32 tiled transposes replace per-element 64-bit integer divisions across
  ``transpose``, ``broadcast``, ``slice``, ``reduce``, ``gather``, and general
  ``einsum`` fallbacks.
- Vectorizable hoisted non-finite flags allow AVX2/SIMD auto-vectorization of
  pure arithmetic loops while preserving transactional fail-closed semantics.
"""

import ctypes as ct
import re
import typing
from collections.abc import Mapping, Sequence
from fractions import Fraction
from math import isfinite, prod
from pathlib import Path

import numpy as np

from generativeqc_compiler.common import cpp_adapter
from generativeqc_compiler.common.arrays import immutable
from generativeqc_compiler.common.native_runtime import compile_runtime
from generativeqc_compiler.common.paths import asset_path
from generativeqc_compiler.common.provenance import canonical_hash
from generativeqc_compiler.common.source_cache import cache_source

from .batch_schedule import scatter_add_inverted_table
from .cuda_emit import _coordinate, _flat
from .fusion import (
    FUSIBLE_ELEMENTWISE_OPS,
    ElementwiseFusionPlan,
    plan_elementwise_fusion,
)
from .ir import (
    BINARY_TRANSCENDENTALS,
    BOOLEAN_VIEWS,
    COMPARISONS,
    LOGICAL_OPS,
    TRANSCENDENTALS,
)
from .optimize import prepare_for_backend
from .program import Program
from .types import checked_size


def _literal(pair: typing.Any) -> str:
    value = float(Fraction(*pair))
    if not isfinite(value):
        raise ValueError("CPU coefficient is not finite FP64")
    return value.hex()


def _is_uniform_constant(node: typing.Any) -> bool:
    if node.op != "constant":
        return False
    values = node.attrs.get("values", ())
    if not values:
        return False
    first = values[0]
    return all(item == first for item in values)


def _shape_strides(shape: Sequence[int]) -> tuple[int, ...]:
    strides = [1] * len(shape)
    running = 1
    for axis in range(len(shape) - 1, -1, -1):
        strides[axis] = running
        running *= shape[axis]
    return tuple(strides)


CPU_PRIMITIVES = (
    frozenset(
        {
            "input",
            "constant",
            "where",
            "stop_gradient",
            "add",
            "multiply",
            "divide",
            "scaled_bilinear",
            "einsum",
            "transpose",
            "reshape",
            "slice",
            "concat",
            "gather",
            "indexed_gather",
            "scatter_add",
            "segment_sum",
            "runtime_indexed_select",
            "runtime_indexed_scatter_add",
            "runtime_indexed_max",
            "reduce",
            "broadcast",
        }
    )
    | TRANSCENDENTALS
    | BINARY_TRANSCENDENTALS
    | COMPARISONS
    | LOGICAL_OPS
)

# Elementwise ops whose domain predicates require immediate per-element early
# return before downstream consumers can inspect their result.
_DOMAIN_CHECKED_OPS = frozenset({"divide", "log", "sqrt", "power", "scaled_bilinear"})

# Pure data-movement ops whose outputs are guaranteed finite whenever their
# already-validated inputs are finite.
_FINITE_PRESERVING_OPS = frozenset(
    {"transpose", "broadcast", "slice", "gather", "indexed_gather", "where"}
)


def _byte_layout(nodes: typing.Iterable[typing.Any]) -> tuple[list[int], int]:
    """Align FP64 fields and retain one byte per Boolean, including empty fields."""
    offsets, cursor = [], 0
    for node in nodes:
        alignment = node.spec.itemsize
        cursor = (cursor + alignment - 1) // alignment * alignment
        offsets.append(cursor)
        cursor += node.spec.size * alignment
        checked_size(cursor, "CPU typed storage extent")
    return offsets, cursor


def _cpu_codegen_policy(program: Program) -> str:
    """Fingerprint executable controls, not user-supplied descriptive provenance.

    Diagnostic pass bisection and explicit precision provenance must remain
    distinct even if two resulting CPU programs emit identical arithmetic.
    Ordinary custom source notes must not force redundant CPU JIT compilation.
    """
    provenance = program.provenance
    diagnostics = provenance.get("optimizer_diagnostics", {})
    preparation = provenance.get("production_preparation", {})
    if not isinstance(diagnostics, Mapping) or not isinstance(preparation, Mapping):
        raise TypeError("invalid TensorIR compiler policy provenance")
    return canonical_hash(
        {
            "schema": "generativeqc.tensor.cpu-codegen-policy.v1",
            "disabled_passes": diagnostics.get("disabled_passes", []),
            "stopped_after": diagnostics.get("stopped_after"),
            "preserve_reduction_order": preparation.get(
                "preserve_reduction_order", False
            ),
            "precision": {
                key: value
                for key, value in sorted(provenance.items())
                if key.startswith("precision_")
            },
        }
    )


def _cpu_compilation_identity(program: Program, source: str) -> str:
    """Bind a prepared logical DAG to its exact emitted CPU source."""
    return canonical_hash(
        {
            "schema": "generativeqc.tensor.cpu-compilation.v2",
            "logical_hash": program.logical_hash,
            "source": source,
        }
    )


def _scaled_bilinear_helper() -> str:
    """Emit the FP64 fused quotient used by TensorIR division VJPs."""

    return r"""
static inline bool tensor_scaled_bilinear(
    double a, double b, double c, double d, double e, double f, double& out) {
  if (e == 0.0 || f == 0.0) return false;
  int ea, eb, ec, ed, ee, ef;
  const double ma = std::frexp(a, &ea), mb = std::frexp(b, &eb);
  const double mc = std::frexp(c, &ec), md = std::frexp(d, &ed);
  const double me = std::frexp(e, &ee), mf = std::frexp(f, &ef);
  double p = ma * mb, q = mc * md;
  double pe = std::fma(ma, mb, -p), qe = std::fma(mc, md, -q);
  const int ep = ea + eb, eq = ec + ed;
  const int exponent = p == 0.0 ? eq : (q == 0.0 ? ep : std::max(ep, eq));
  constexpr int limit = 110;
  const int dp = ep - exponent, dq = eq - exponent;
  if (dp < -limit) {
    p = 0.0;
    pe = 0.0;
  } else {
    p = std::scalbn(p, dp);
    pe = std::scalbn(pe, dp);
  }
  if (dq < -limit) {
    q = 0.0;
    qe = 0.0;
  } else {
    q = std::scalbn(q, dq);
    qe = std::scalbn(qe, dq);
  }
  const double difference = p - q;
  const double tail = difference - p;
  const double residual = (p - (difference - tail)) - (q + tail);
  const double numerator = difference + ((pe - qe) + residual);
  out = std::scalbn(numerator / (me * mf), exponent - ee - ef);
  return std::isfinite(out);
}
"""


def _gemm_helper() -> str:
    """Emit zero-heap L1-tiled 4-row SIMD DGEMM preserving ascending k order.

    Every output entry accumulates ``a[i, k] * b[k, j]`` strictly for
    ``k = 0, 1, ..., K - 1`` before finite validation and ``alpha`` scaling,
    guaranteeing exact FP64 parity with the scalar reference under
    ``-ffp-contract=off`` and zero dynamic heap allocations.
    """
    return r"""
static inline bool tensor_cpu_gemm_f64(
    const double* a, const double* b, double* __restrict c,
    I batch, I M, I N, I K,
    I a_batch_stride, I b_batch_stride, I c_batch_stride,
    bool trans_a, bool trans_b, double alpha) noexcept {
  if (batch <= 0 || M <= 0 || N <= 0) return true;
  if (K <= 0) {
    const double zval = 0.0 * alpha;
    if (!std::isfinite(zval)) return false;
    for (I bi = 0; bi < batch; ++bi) {
      std::fill_n(c + bi * c_batch_stride, M * N, zval);
    }
    return true;
  }
    for (I bi = 0; bi < batch; ++bi) {
      const double* ab = a + bi * a_batch_stride;
      const double* bb = b + bi * b_batch_stride;
      double* __restrict cb = c + bi * c_batch_stride;
    if (M == 1 && N == 1) {
      double acc = 0.0;
      for (I k = 0; k < K; ++k) acc += ab[k] * bb[k];
      if (!std::isfinite(acc)) return false;
      const double scaled = acc * alpha;
      if (!std::isfinite(scaled)) return false;
      cb[0] = scaled;
      continue;
    }
    if (N == 1) {
      int bad = 0;
      if (!trans_a) {
        I i = 0;
        for (; i + 3 < M; i += 4) {
          const double* __restrict a0 = ab + (i + 0) * K;
          const double* __restrict a1 = ab + (i + 1) * K;
          const double* __restrict a2 = ab + (i + 2) * K;
          const double* __restrict a3 = ab + (i + 3) * K;
          double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
          for (I k = 0; k < K; ++k) {
            const double bv = bb[k];
            s0 += a0[k] * bv;
            s1 += a1[k] * bv;
            s2 += a2[k] * bv;
            s3 += a3[k] * bv;
          }
          const double vals[4] = {s0, s1, s2, s3};
          for (I r = 0; r < 4; ++r) {
            bad |= !std::isfinite(vals[r]);
            const double sc = vals[r] * alpha;
            bad |= !std::isfinite(sc);
            cb[i + r] = sc;
          }
        }
        for (; i < M; ++i) {
          const double* __restrict ai = ab + i * K;
          double s = 0.0;
          for (I k = 0; k < K; ++k) s += ai[k] * bb[k];
          bad |= !std::isfinite(s);
          const double sc = s * alpha;
          bad |= !std::isfinite(sc);
          cb[i] = sc;
        }
      } else {
        std::fill_n(cb, M, 0.0);
        for (I k = 0; k < K; ++k) {
          const double bv = bb[k];
          const double* __restrict ak = ab + k * M;
          for (I i = 0; i < M; ++i) cb[i] += ak[i] * bv;
        }
        for (I i = 0; i < M; ++i) {
          const double s = cb[i];
          bad |= !std::isfinite(s);
          const double sc = s * alpha;
          bad |= !std::isfinite(sc);
          cb[i] = sc;
        }
      }
      if (bad) return false;
      continue;
    }
    if (M == 1) {
      int bad = 0;
      if (!trans_b) {
        std::fill_n(cb, N, 0.0);
        for (I k = 0; k < K; ++k) {
          const double av = ab[k];
          const double* __restrict bk = bb + k * N;
          for (I j = 0; j < N; ++j) cb[j] += av * bk[j];
        }
        for (I j = 0; j < N; ++j) {
          const double s = cb[j];
          bad |= !std::isfinite(s);
          const double sc = s * alpha;
          bad |= !std::isfinite(sc);
          cb[j] = sc;
        }
      } else {
        I j = 0;
        for (; j + 3 < N; j += 4) {
          const double* __restrict b0 = bb + (j + 0) * K;
          const double* __restrict b1 = bb + (j + 1) * K;
          const double* __restrict b2 = bb + (j + 2) * K;
          const double* __restrict b3 = bb + (j + 3) * K;
          double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
          for (I k = 0; k < K; ++k) {
            const double av = ab[k];
            s0 += av * b0[k];
            s1 += av * b1[k];
            s2 += av * b2[k];
            s3 += av * b3[k];
          }
          const double vals[4] = {s0, s1, s2, s3};
          for (I r = 0; r < 4; ++r) {
            bad |= !std::isfinite(vals[r]);
            const double sc = vals[r] * alpha;
            bad |= !std::isfinite(sc);
            cb[j + r] = sc;
          }
        }
        for (; j < N; ++j) {
          const double* __restrict bj = bb + j * K;
          double s = 0.0;
          for (I k = 0; k < K; ++k) s += ab[k] * bj[k];
          bad |= !std::isfinite(s);
          const double sc = s * alpha;
          bad |= !std::isfinite(sc);
          cb[j] = sc;
        }
      }
      if (bad) return false;
      continue;
    }
    constexpr I MB = 64, NB = 64, KB = 32;
    double a_panel[MB][KB];
    double b_panel[KB][NB];
    for (I i0 = 0; i0 < M; i0 += MB) {
      const I ib = (i0 + MB < M) ? MB : (M - i0);
      for (I j0 = 0; j0 < N; j0 += NB) {
        const I jb = (j0 + NB < N) ? NB : (N - j0);
        for (I ii = 0; ii < ib; ++ii) {
          std::fill_n(cb + (i0 + ii) * N + j0, jb, 0.0);
        }
        for (I k0 = 0; k0 < K; k0 += KB) {
          const I kb = (k0 + KB < K) ? KB : (K - k0);
          if (trans_b) {
            for (I jj = 0; jj < jb; ++jj) {
              const double* __restrict src = bb + (j0 + jj) * K + k0;
              for (I kk = 0; kk < kb; ++kk) b_panel[kk][jj] = src[kk];
            }
          }
          if (trans_a) {
            for (I kk = 0; kk < kb; ++kk) {
              const double* __restrict src = ab + (k0 + kk) * M + i0;
              for (I ii = 0; ii < ib; ++ii) a_panel[ii][kk] = src[ii];
            }
          }
          I ii = 0;
          for (; ii + 3 < ib; ii += 4) {
            double* __restrict c0 = cb + (i0 + ii + 0) * N + j0;
            double* __restrict c1 = cb + (i0 + ii + 1) * N + j0;
            double* __restrict c2 = cb + (i0 + ii + 2) * N + j0;
            double* __restrict c3 = cb + (i0 + ii + 3) * N + j0;
            const double* __restrict ap0 = trans_a ? a_panel[ii + 0] : (ab + (i0 + ii + 0) * K + k0);
            const double* __restrict ap1 = trans_a ? a_panel[ii + 1] : (ab + (i0 + ii + 1) * K + k0);
            const double* __restrict ap2 = trans_a ? a_panel[ii + 2] : (ab + (i0 + ii + 2) * K + k0);
            const double* __restrict ap3 = trans_a ? a_panel[ii + 3] : (ab + (i0 + ii + 3) * K + k0);
            for (I kk = 0; kk < kb; ++kk) {
              const double a0 = ap0[kk];
              const double a1 = ap1[kk];
              const double a2 = ap2[kk];
              const double a3 = ap3[kk];
              const double* __restrict bp = trans_b ? b_panel[kk] : (bb + (k0 + kk) * N + j0);
              for (I jj = 0; jj < jb; ++jj) {
                const double bv = bp[jj];
                c0[jj] += a0 * bv;
                c1[jj] += a1 * bv;
                c2[jj] += a2 * bv;
                c3[jj] += a3 * bv;
              }
            }
          }
          for (; ii < ib; ++ii) {
            double* __restrict ci = cb + (i0 + ii) * N + j0;
            const double* __restrict api = trans_a ? a_panel[ii] : (ab + (i0 + ii) * K + k0);
            for (I kk = 0; kk < kb; ++kk) {
              const double av = api[kk];
              const double* __restrict bp = trans_b ? b_panel[kk] : (bb + (k0 + kk) * N + j0);
              for (I jj = 0; jj < jb; ++jj) ci[jj] += av * bp[jj];
            }
          }
        }
        int bad = 0;
        for (I ii = 0; ii < ib; ++ii) {
          double* __restrict ci = cb + (i0 + ii) * N + j0;
          for (I jj = 0; jj < jb; ++jj) {
            const double acc = ci[jj];
            bad |= !std::isfinite(acc);
            const double scaled = acc * alpha;
            bad |= !std::isfinite(scaled);
            ci[jj] = scaled;
          }
        }
        if (bad) return false;
      }
    }
  }
  return true;
}
"""


def _micro_gemm_32_helper() -> str:
    """Emit zero-heap 32x32x32 stack-tiled permuted contraction helper."""
    return r"""
struct TensorCpuAxisGroup {
  int rank;
  I dims[8];
  I s0[8];
  I s1[8];
};

struct TensorCpuBatchGroup {
  int rank;
  I dims[8];
  I sa[8];
  I sb[8];
  I sc[8];
};

static inline void tensor_cpu_fill_offsets(
    const TensorCpuAxisGroup& g, I base, I count, I* off0, I* off1) noexcept {
  if (g.rank == 0) {
    for (I t = 0; t < count; ++t) {
      off0[t] = 0;
      off1[t] = 0;
    }
    return;
  }
  if (g.rank == 1) {
    const I st0 = g.s0[0], st1 = g.s1[0];
    for (I t = 0; t < count; ++t) {
      const I idx = base + t;
      off0[t] = idx * st0;
      off1[t] = idx * st1;
    }
    return;
  }
  for (I t = 0; t < count; ++t) {
    I rem = base + t;
    I o0 = 0, o1 = 0;
    for (int d = g.rank - 1; d > 0; --d) {
      const I dim = g.dims[d];
      const I q = rem / dim;
      const I c = rem - q * dim;
      o0 += c * g.s0[d];
      o1 += c * g.s1[d];
      rem = q;
    }
    o0 += rem * g.s0[0];
    o1 += rem * g.s1[0];
    off0[t] = o0;
    off1[t] = o1;
  }
}

static inline void tensor_cpu_micro_gemm_32(
    const double (&a)[32][32], const double (&b)[32][32],
    double (&c)[32][32], I ib, I jb, I kb) noexcept {
  I ii = 0;
  for (; ii + 3 < ib; ii += 4) {
    double* __restrict c0 = c[ii + 0];
    double* __restrict c1 = c[ii + 1];
    double* __restrict c2 = c[ii + 2];
    double* __restrict c3 = c[ii + 3];
    for (I kk = 0; kk < kb; ++kk) {
      const double a0 = a[ii + 0][kk];
      const double a1 = a[ii + 1][kk];
      const double a2 = a[ii + 2][kk];
      const double a3 = a[ii + 3][kk];
      const double* __restrict bp = b[kk];
      for (I jj = 0; jj < jb; ++jj) {
        const double bv = bp[jj];
        c0[jj] += a0 * bv;
        c1[jj] += a1 * bv;
        c2[jj] += a2 * bv;
        c3[jj] += a3 * bv;
      }
    }
  }
  for (; ii < ib; ++ii) {
    double* __restrict ci = c[ii];
    for (I kk = 0; kk < kb; ++kk) {
      const double av = a[ii][kk];
      const double* __restrict bp = b[kk];
      for (I jj = 0; jj < jb; ++jj) ci[jj] += av * bp[jj];
    }
  }
}

static inline bool tensor_cpu_tiled_perm_f64(
    const double* a, const double* b, double* __restrict c,
    I batch_tot, const TensorCpuBatchGroup& bg,
    I m_tot, const TensorCpuAxisGroup& mg,
    I n_tot, const TensorCpuAxisGroup& ng,
    I k_tot, const TensorCpuAxisGroup& kg,
    double alpha) noexcept {
  I ma_off[32], mc_off[32], nb_off[32], nc_off[32], ka_off[32], kb_off[32];
  double a_tile[32][32], b_tile[32][32], c_tile[32][32];
  for (I bi = 0; bi < batch_tot; ++bi) {
    I ba = 0, bb_o = 0, bc = 0;
    if (bg.rank > 0) {
      I rem = bi;
      for (int d = bg.rank - 1; d > 0; --d) {
        const I dim = bg.dims[d];
        const I q = rem / dim;
        const I coord = rem - q * dim;
        ba += coord * bg.sa[d];
        bb_o += coord * bg.sb[d];
        bc += coord * bg.sc[d];
        rem = q;
      }
      ba += rem * bg.sa[0];
      bb_o += rem * bg.sb[0];
      bc += rem * bg.sc[0];
    }
    const double* ab = a + ba;
    const double* bb = b + bb_o;
    double* __restrict cb = c + bc;
    for (I i0 = 0; i0 < m_tot; i0 += 32) {
      const I ib = (i0 + 32 < m_tot) ? 32 : (m_tot - i0);
      tensor_cpu_fill_offsets(mg, i0, ib, ma_off, mc_off);
      for (I j0 = 0; j0 < n_tot; j0 += 32) {
        const I jb = (j0 + 32 < n_tot) ? 32 : (n_tot - j0);
        tensor_cpu_fill_offsets(ng, j0, jb, nb_off, nc_off);
        for (I ii = 0; ii < ib; ++ii) std::fill_n(c_tile[ii], jb, 0.0);
        for (I k0 = 0; k0 < k_tot; k0 += 32) {
          const I kb = (k0 + 32 < k_tot) ? 32 : (k_tot - k0);
          tensor_cpu_fill_offsets(kg, k0, kb, ka_off, kb_off);
          for (I ii = 0; ii < ib; ++ii) {
            const I ma = ma_off[ii];
            for (I kk = 0; kk < kb; ++kk) a_tile[ii][kk] = ab[ma + ka_off[kk]];
          }
          for (I kk = 0; kk < kb; ++kk) {
            const I kbo = kb_off[kk];
            for (I jj = 0; jj < jb; ++jj) b_tile[kk][jj] = bb[kbo + nb_off[jj]];
          }
          tensor_cpu_micro_gemm_32(a_tile, b_tile, c_tile, ib, jb, kb);
        }
        int bad = 0;
        for (I ii = 0; ii < ib; ++ii) {
          const I mc = mc_off[ii];
          for (I jj = 0; jj < jb; ++jj) {
            const double acc = c_tile[ii][jj];
            bad |= !std::isfinite(acc);
            const double scaled = acc * alpha;
            bad |= !std::isfinite(scaled);
            cb[mc + nc_off[jj]] = scaled;
          }
        }
        if (bad) return false;
      }
    }
  }
  return true;
}
"""


def _classify_binary_einsum(
    node: typing.Any, *, preserve_reduction_order: bool
) -> tuple[typing.Any, ...] | None:
    """Classify a binary FP64 einsum into contiguous GEMM or stack-tiled contraction."""
    if node.op != "einsum" or len(node.inputs) != 2:
        return None
    a_lbl = tuple(node.attrs["labels"][0])
    b_lbl = tuple(node.attrs["labels"][1])
    out_lbl = tuple(node.attrs["output"])
    if (
        len(set(a_lbl)) != len(a_lbl)
        or len(set(b_lbl)) != len(b_lbl)
        or len(set(out_lbl)) != len(out_lbl)
    ):
        return None
    domains: dict[str, int] = {}
    for child, labels in zip(node.inputs, node.attrs["labels"], strict=True):
        domains.update(zip(labels, child.spec.shape, strict=True))
    a_set, b_set, out_set = set(a_lbl), set(b_lbl), set(out_lbl)
    batch_set = a_set & b_set & out_set
    m_set = (a_set & out_set) - b_set
    n_set = (b_set & out_set) - a_set
    k_set = (a_set & b_set) - out_set
    if (a_set | b_set | out_set) != (batch_set | m_set | n_set | k_set):
        return None
    if not k_set:
        return None

    batch_size = prod(domains[l] for l in batch_set)
    m_size = prod(domains[l] for l in m_set)
    n_size = prod(domains[l] for l in n_set)
    k_size = prod(domains[l] for l in k_set)

    # Check leading-batch contiguous GEMM (normal or direct-swapped).
    nb = len(batch_set)
    if a_lbl[:nb] == b_lbl[:nb] == out_lbl[:nb] and set(out_lbl[:nb]) == batch_set:
        out_tail = out_lbl[nb:]
        a_tail = a_lbl[nb:]
        b_tail = b_lbl[nb:]
        sorted_k = tuple(sorted(k_set))
        for swap in (False, True):
            if not swap:
                first_set, second_set = m_set, n_set
                first_tail, second_tail = a_tail, b_tail
                mm, nn = m_size, n_size
            else:
                first_set, second_set = n_set, m_set
                first_tail, second_tail = b_tail, a_tail
                mm, nn = n_size, m_size
            f_len = len(first_set)
            if (
                set(out_tail[:f_len]) != first_set
                or set(out_tail[f_len:]) != second_set
            ):
                continue
            f_ord = out_tail[:f_len]
            s_ord = out_tail[f_len:]
            # Match first_tail == f_ord + k_ord (N) or k_ord + f_ord (T).
            k_len = len(k_set)
            if first_tail[:f_len] == f_ord and set(first_tail[f_len:]) == k_set:
                trans_a = False
                k_ord = first_tail[f_len:]
            elif first_tail[k_len:] == f_ord and set(first_tail[:k_len]) == k_set:
                trans_a = True
                k_ord = first_tail[:k_len]
            else:
                continue
            if preserve_reduction_order and k_ord != sorted_k:
                continue
            # Match second_tail == k_ord + s_ord (N) or s_ord + k_ord (T).
            if second_tail == k_ord + s_ord:
                trans_b = False
            elif second_tail == s_ord + k_ord:
                trans_b = True
            else:
                continue
            return ("gemm", swap, batch_size, mm, nn, k_size, trans_a, trans_b)

    # General permuted/strided binary contraction -> zero-heap 32x32x32 stack tile.
    if (
        batch_size > 0
        and m_size >= 2
        and n_size >= 2
        and k_size > 0
        and len(batch_set) <= 8
        and len(m_set) <= 8
        and len(n_set) <= 8
        and len(k_set) <= 8
        and (
            (m_size * n_size >= 16 and k_size >= 4) or (m_size * n_size * k_size >= 256)
        )
    ):
        batch_ord = tuple(l for l in out_lbl if l in batch_set)
        m_ord = tuple(l for l in out_lbl if l in m_set)
        n_ord = tuple(l for l in out_lbl if l in n_set)
        k_ord = tuple(sorted(k_set))
        return ("tiled_perm", batch_ord, m_ord, n_ord, k_ord, domains)
    return None


def _coalesce_transpose(
    shape: tuple[int, ...], axes: tuple[int, ...]
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Coalesce adjacent output axes whose source axes are also contiguous."""
    if not shape:
        return (), ()
    groups: list[list[int]] = [[axes[0]]]
    for axis in axes[1:]:
        if axis == groups[-1][-1] + 1:
            groups[-1].append(axis)
        else:
            groups.append([axis])
    # Map each group to its rank in source order.
    src_order = sorted(range(len(groups)), key=lambda idx: groups[idx][0])
    rank_of = {g_idx: src_pos for src_pos, g_idx in enumerate(src_order)}
    out_dims: list[int] = []
    pos = 0
    for g in groups:
        out_dims.append(prod(shape[pos : pos + len(g)]))
        pos += len(g)
    new_axes = tuple(rank_of[g_idx] for g_idx in range(len(groups)))
    return tuple(out_dims), new_axes


def _plan_arena_slots(
    nodes: Sequence[typing.Any],
    outputs: Sequence[typing.Any],
    *,
    alias_of: Mapping[typing.Any, typing.Any],
    fused_groups: Mapping[typing.Any, typing.Any],
    absorbed: frozenset[typing.Any],
    typed: bool,
) -> tuple[dict[typing.Any, int], int]:
    """Liveness-based first-fit interval packer for CPU arena workspace.

    Inputs, constants, zero-copy aliases (``reshape``, ``stop_gradient``),
    absorbed fusion intermediates, and zero-size nodes occupy zero arena bytes.
    An allocated slot for step ``idx`` is never freed until after step ``idx``
    completes, guaranteeing zero aliasing between live inputs and outputs.
    """
    materialized: set[typing.Any] = set()
    for node in nodes:
        if (
            node.op in ("input", "constant")
            or node in alias_of
            or node in absorbed
            or node.spec.size == 0
        ):
            continue
        materialized.add(node)

    last_use: dict[typing.Any, int] = {}
    for idx, node in enumerate(nodes):
        if node in absorbed or node in alias_of or node.op in ("input", "constant"):
            continue
        if node in fused_groups:
            deps = fused_groups[node].external_inputs
        else:
            deps = node.inputs
        for child in deps:
            root = alias_of.get(child, child)
            if root in materialized:
                last_use[root] = max(last_use.get(root, -1), idx)
    sentinel = len(nodes)
    for out_node in outputs:
        root = alias_of.get(out_node, out_node)
        if root in materialized:
            last_use[root] = sentinel

    # Map each step index to the materialized roots whose last use is that step.
    deaths: dict[int, list[typing.Any]] = {}
    for root, death in last_use.items():
        if death < sentinel:
            deaths.setdefault(death, []).append(root)

    free_list: list[tuple[int, int]] = []
    slots: dict[typing.Any, tuple[int, int]] = {}
    offsets: dict[typing.Any, int] = {}
    peak = 0

    def _release(interval: tuple[int, int]) -> None:
        start, end = interval
        inserted = False
        new_free: list[tuple[int, int]] = []
        for fs, fe in free_list:
            if not inserted and end <= fs:
                new_free.append((start, end))
                inserted = True
            new_free.append((fs, fe))
        if not inserted:
            new_free.append((start, end))
        merged: list[tuple[int, int]] = []
        for fs, fe in new_free:
            if merged and merged[-1][1] == fs:
                merged[-1] = (merged[-1][0], fe)
            else:
                merged.append((fs, fe))
        free_list[:] = merged

    for idx, node in enumerate(nodes):
        if node in materialized:
            size = node.spec.size
            if typed:
                # Align every arena slot to 8 bytes so reused slots are always
                # FP64-aligned regardless of prior Boolean occupancy.
                alloc = (size * node.spec.itemsize + 7) // 8 * 8
            else:
                alloc = size
            chosen: int | None = None
            for fi, (fs, fe) in enumerate(free_list):
                if fe - fs >= alloc:
                    chosen = fs
                    if fe - fs == alloc:
                        free_list.pop(fi)
                    else:
                        free_list[fi] = (fs + alloc, fe)
                    break
            if chosen is None:
                chosen = peak
                peak += alloc
                checked_size(peak, "CPU arena extent")
            offsets[node] = chosen
            slots[node] = (chosen, chosen + alloc)
            # If this node is never read by any subsequent step or output,
            # release its slot right after step idx completes.
            if node not in last_use:
                _release((chosen, chosen + alloc))
        for dead in deaths.get(idx, ()):
            interval = slots.get(dead)
            if interval is not None:
                _release(interval)

    return offsets, peak


def _offset_add_expr(base: str, var: str, stride: int) -> str:
    term = var if stride == 1 else f"{var} * {stride}LL"
    if base == "0":
        return term
    return f"{base} + {term}"


def _emit_strided_loops(
    dims: Sequence[int],
    tracked: Sequence[tuple[str, str, Sequence[int]]],
    body_fn: typing.Callable[[dict[str, str], Sequence[str], str], list[str]],
    *,
    var_prefix: str = "c",
    indent: str = "  ",
) -> list[str]:
    """Emit division-free nested loops with hoisted linear offsets per level.

    ``tracked`` contains ``(name, base_expr, strides_per_level)`` entries.
    For each level ``d``, any tracked offset with a non-zero stride emits a
    hoisted ``const I`` variable before entering level ``d + 1``.
    """
    depth = len(dims)
    cur_offsets = {name: base for name, base, _ in tracked}
    coord_vars: list[str] = []

    def _recurse(level: int, cur_indent: str) -> list[str]:
        if level == depth:
            return body_fn(cur_offsets, coord_vars, cur_indent)
        var = f"{var_prefix}{level}"
        coord_vars.append(var)
        out: list[str] = [
            f"{cur_indent}for (I {var} = 0; {var} < {dims[level]}LL; ++{var}) {{"
        ]
        saved: dict[str, str] = {}
        inner_indent = cur_indent + "  "
        for name, _, strides in tracked:
            st = strides[level]
            if st != 0:
                saved[name] = cur_offsets[name]
                expr = _offset_add_expr(cur_offsets[name], var, st)
                if level + 1 < depth:
                    off_var = f"{name}_{var_prefix}{level}"
                    out.append(f"{inner_indent}const I {off_var} = {expr};")
                    cur_offsets[name] = off_var
                else:
                    cur_offsets[name] = expr
        out.extend(_recurse(level + 1, inner_indent))
        cur_offsets.update(saved)
        coord_vars.pop()
        out.append(f"{cur_indent}}}")
        return out

    return _recurse(0, indent)


def _pad8_ll(values: Sequence[int]) -> str:
    padded = list(values) + [0] * (8 - len(values))
    return "{" + ", ".join(f"{v}LL" for v in padded) + "}"


def emit_cpu(
    program: typing.Any,
    *,
    max_bytes: typing.Any = 8 * 1024 * 1024,
    max_work: typing.Any = 100_000_000,
    max_nodes: typing.Any = 4096,
    symbol: str = "tensor_cpu",
) -> typing.Any:
    """Prepare and emit one bounded CPU program without discovering a compiler."""
    _, source, resources, _ = describe_cpu_compilation(
        program,
        max_bytes=max_bytes,
        max_work=max_work,
        max_nodes=max_nodes,
        symbol=symbol,
    )
    return source, resources


def describe_cpu_compilation(
    program: Program,
    *,
    max_bytes: int = 8 * 1024 * 1024,
    max_work: int = 100_000_000,
    max_nodes: int = 4096,
    symbol: str = "tensor_cpu",
) -> tuple[Program, str, dict[str, int], str]:
    """Lower once and return the exact source, resources, and shared JIT identity.

    This is a toolchain-free compiler query used by the public capability report
    and the native CPU JIT owner. A caller's descriptive provenance is retained
    on its Program but does not invalidate otherwise identical compiled code.
    """
    if not isinstance(program, Program):
        raise TypeError("CPU lowering requires a TensorIR Program")
    if any(node.spec.dtype == "bool" for node in program.live_nodes):
        prepared = prepare_for_backend(
            program, "cpu", allow_cpu_boolean=True, allow_cpu_where=True
        )
    else:
        prepared = prepare_for_backend(program, "cpu")
    source, resources = _emit_prepared_cpu(
        prepared,
        max_bytes=max_bytes,
        max_work=max_work,
        max_nodes=max_nodes,
        symbol=symbol,
    )
    return prepared, source, resources, _cpu_compilation_identity(prepared, source)


def _emit_prepared_cpu(
    program: typing.Any,
    *,
    max_bytes: typing.Any = 8 * 1024 * 1024,
    max_work: typing.Any = 100_000_000,
    max_nodes: typing.Any = 4096,
    symbol: str = "tensor_cpu",
) -> typing.Any:
    """Emit the supplied graph unchanged, preserving its input/output ABI.

    No scientific packed representation or implicit dtype conversion is admitted.
    Boolean programs use a distinct byte-count ABI with aligned typed fields.
    """
    if not isinstance(program, Program):
        raise TypeError("CPU lowering requires a TensorIR Program")
    if (
        not isinstance(symbol, str)
        or re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", symbol) is None
    ):
        raise ValueError("CPU entry symbol must be a C identifier")
    checked_size(max_bytes, "CPU byte budget")
    checked_size(max_work, "CPU work budget")
    checked_size(max_nodes, "CPU node budget")
    if max_nodes == 0:
        raise ValueError("CPU node budget must be positive")
    nodes = program.live_nodes
    if len(nodes) > max_nodes:
        raise ValueError("CPU program exceeds node budget")
    typed = any(node.spec.dtype in ("bool", "int64") for node in nodes)
    inputs: list[typing.Any] = []
    work = 0
    for node in nodes:
        if node.op not in CPU_PRIMITIVES:
            raise ValueError(f"unsupported CPU primitive: {node.op}")
        if node.spec.dtype not in ("float64", "bool", "int64"):
            raise ValueError(
                "CPU lowering requires float64 or typed bool (with optional int64 control) semantics"
            )
        if node.spec.dtype == "int64" and node.op != "input":
            raise ValueError(f"unsupported CPU int64 primitive: {node.op}")
        if node.spec.dtype == "bool" and node.op not in (
            {"input", "constant", "concat"} | BOOLEAN_VIEWS | COMPARISONS | LOGICAL_OPS
        ):
            raise ValueError(f"unsupported CPU Boolean primitive: {node.op}")
        if node.op == "input":
            inputs.append(node)
        reduction = 1
        if node.op == "reduce":
            reduction = prod(node.inputs[0].spec.shape[i] for i in node.attrs["axes"])
        if node.op == "einsum":
            domains: dict[str, int] = {}
            for child, labels in zip(node.inputs, node.attrs["labels"], strict=True):
                domains.update(zip(labels, child.spec.shape, strict=True))
            reduction = prod(
                v for k, v in domains.items() if k not in node.attrs["output"]
            )
        if node.op == "concat":
            work += node.spec.size
        elif node.op in {"scatter_add", "segment_sum", "runtime_indexed_scatter_add"}:
            work += node.spec.size + node.inputs[0].spec.size
        elif node.op == "runtime_indexed_max":
            work += node.spec.size + node.inputs[1].spec.size
        else:
            work += node.spec.size * reduction * max(1, len(node.inputs))

    # Zero-copy aliasing for reshape and stop_gradient across both ABI modes.
    alias_of: dict[typing.Any, typing.Any] = {}
    for node in nodes:
        if node.op in ("reshape", "stop_gradient"):
            src = node.inputs[0]
            alias_of[node] = alias_of.get(src, src)

    # Plan single-consumer elementwise fusion for untyped FP64 programs.
    fused_groups: dict[typing.Any, typing.Any] = {}
    absorbed: frozenset[typing.Any] = frozenset()
    if not typed:
        fusion_plan: ElementwiseFusionPlan = plan_elementwise_fusion(
            program,
            nodes,
            allowed_ops=FUSIBLE_ELEMENTWISE_OPS - {"stop_gradient"},
            storage_dtype="float64",
        )
        kept_groups: dict[typing.Any, typing.Any] = {}
        kept_absorbed: set[typing.Any] = set()
        for root, group in fusion_plan.groups.items():
            # Only fuse full scalar reductions when axes are canonical ascending
            # and non-empty so flat iteration preserves exact summation order.
            if group.is_full_reduce:
                src_shape = root.inputs[0].spec.shape
                if (
                    tuple(root.attrs["axes"]) != tuple(range(len(src_shape)))
                    or root.inputs[0].spec.size == 0
                ):
                    continue
            kept_groups[root] = group
            kept_absorbed.update(group.absorbed)
        fused_groups = kept_groups
        absorbed = frozenset(kept_absorbed)

    # Plan liveness-reused arena slots.
    arena_offsets, workspace_extent = _plan_arena_slots(
        nodes,
        tuple(program.outputs.values()),
        alias_of=alias_of,
        fused_groups=fused_groups,
        absorbed=absorbed,
        typed=typed,
    )

    if typed:
        input_offsets, ni = _byte_layout(inputs)
        output_offsets, no = _byte_layout(program.outputs.values())
        # Ensure workspace_extent is 8-byte aligned before the detached output tail.
        tail_offset = (workspace_extent + 7) // 8 * 8
        checked_size(tail_offset + no, "CPU typed arena extent")
        arena = tail_offset + no
        required = arena + 2 * ni + 3 * no
    else:
        input_offsets = []
        in_cur = 0
        for node in inputs:
            input_offsets.append(in_cur)
            in_cur += node.spec.size
        ni = in_cur
        output_offsets = []
        out_cur = 0
        for node in program.outputs.values():
            output_offsets.append(out_cur)
            out_cur += node.spec.size
        no = out_cur
        tail_offset = workspace_extent
        checked_size(tail_offset + no, "CPU arena extent")
        arena = tail_offset + no
        required = 8 * (arena + 2 * ni + 3 * no)

    if required > min(max_bytes, (1 << 63) - 1) or work > max_work:
        raise ValueError("CPU program exceeds byte/work budget")

    input_offset_of = dict(zip(inputs, input_offsets, strict=True))
    node_ids = {node: idx for idx, node in enumerate(nodes)}

    # Classify binary einsums upfront (untyped FP64 only) to decide which
    # helpers and constant pointer tables are needed.
    preparation = program.provenance.get("production_preparation", {})
    preserve_order = bool(
        isinstance(preparation, Mapping)
        and preparation.get("preserve_reduction_order", False)
    )
    einsum_plans: dict[typing.Any, tuple[typing.Any, ...]] = {}
    need_gemm = False
    need_micro32 = False
    if not typed:
        for node in nodes:
            if node.op == "einsum" and node.spec.size > 0:
                plan = _classify_binary_einsum(
                    node, preserve_reduction_order=preserve_order
                )
                if plan is not None:
                    einsum_plans[node] = plan
                    if plan[0] == "gemm":
                        need_gemm = True
                    elif plan[0] == "tiled_perm":
                        need_micro32 = True

    # Determine which non-absorbed constant nodes require a static C++ array
    # (non-uniform constants, or uniform constants consumed via pointer ops).
    pointer_constants: set[typing.Any] = set()
    for node in nodes:
        if (
            node.op == "constant"
            and node not in absorbed
            and node.spec.size > 0
            and not _is_uniform_constant(node)
        ):
            pointer_constants.add(node)
    for node in nodes:
        if node in absorbed or node in alias_of:
            continue
        if (
            node.op in ("concat", "runtime_indexed_max", "slice", "transpose")
            or node in einsum_plans
        ):
            for child in node.inputs:
                root = alias_of.get(child, child)
                if root.op == "constant" and root.spec.size > 0:
                    pointer_constants.add(root)
    for out_node in program.outputs.values():
        root = alias_of.get(out_node, out_node)
        if root.op == "constant" and root.spec.size > 0 and typed:
            pointer_constants.add(root)

    # Pre-validate all constant literals (even uniform or empty ones).
    constant_literals: dict[typing.Any, str] = {}
    for node in nodes:
        if node.op == "constant":
            if node.spec.dtype == "float64":
                for pair in node.attrs["values"]:
                    _literal(pair)
                if _is_uniform_constant(node):
                    constant_literals[node] = _literal(node.attrs["values"][0])
            else:
                if _is_uniform_constant(node):
                    constant_literals[node] = (
                        f"static_cast<unsigned char>({int(node.attrs['values'][0])})"
                    )

    lines: list[str] = [
        '#include "cpu_runtime.hpp"',
        "using I = long long;",
        *(
            [_scaled_bilinear_helper()]
            if any(n.op == "scaled_bilinear" for n in nodes)
            else []
        ),
        *([_gemm_helper()] if need_gemm else []),
        *([_micro_gemm_32_helper()] if need_micro32 else []),
        f"// TensorIR {program.logical_hash}; codegen-policy {_cpu_codegen_policy(program)}",
    ]
    if typed:
        lines += [
            f'extern "C" int {symbol}(const unsigned char* in_buf, size_t ni, unsigned char* output, size_t no, size_t budget) noexcept {{',
            f"return generativeqc_tensor_cpu::run_typed(in_buf, ni, output, no, budget, {ni}ULL, {no}ULL, {arena}ULL, {required}ULL,",
            "[](const unsigned char* input, unsigned char* p) {",
            "  (void)input; (void)p;",
        ]
    else:
        lines += [
            f'extern "C" int {symbol}(const double* in_buf, size_t ni, double* output, size_t no, size_t budget) noexcept {{',
            f"return generativeqc_tensor_cpu::run(in_buf, ni, output, no, budget, {ni}ULL, {no}ULL, {arena}ULL, {required}ULL,",
            "[](const double* input, double* p) {",
            "  (void)input; (void)p;",
        ]

    # Emit static constant arrays for constants that need addressable storage.
    for node in nodes:
        if node in pointer_constants:
            idx = node_ids[node]
            boolean = node.spec.dtype == "bool"
            values = ", ".join(
                str(int(v)) if boolean else _literal(v) for v in node.attrs["values"]
            ) or ("0" if boolean else "0.0")
            dtype = "unsigned char" if boolean else "double"
            lines.append(f"  static const {dtype} constant_{idx}[] = {{{values}}};")

    def _ctype(spec: typing.Any) -> str:
        if spec.dtype == "bool":
            return "unsigned char"
        if spec.dtype == "int64":
            return "I"
        return "double"

    def ptr_of(node: typing.Any) -> str:
        """Return base pointer expression for a materialized/input/constant node."""
        root = alias_of.get(node, node)
        if root.op == "input":
            return f"(input + {input_offset_of[root]}ULL)"
        if root.op == "constant":
            if typed:
                return (
                    f"reinterpret_cast<const unsigned char*>(constant_{node_ids[root]})"
                )
            return f"constant_{node_ids[root]}"
        return f"(p + {arena_offsets[root]}ULL)"

    def _is_inline_const(node: typing.Any) -> bool:
        """Return True when ``read(node, idx)`` inlines a scalar literal ignoring ``idx``."""
        root = alias_of.get(node, node)
        return (
            root.op == "constant"
            and root in constant_literals
            and root not in pointer_constants
        )

    def read(child: typing.Any, index: str = "z") -> str:
        """Return scalar read expression for ``child`` at flat element ``index``."""
        root = alias_of.get(child, child)
        if root.op == "constant":
            if root in constant_literals and root not in pointer_constants:
                return constant_literals[root]
            return f"constant_{node_ids[root]}[{index}]"
        if root.op == "input":
            if typed:
                dtype = _ctype(root.spec)
                idx_part = (
                    ""
                    if index == "0"
                    else f" + static_cast<size_t>({index}) * {root.spec.itemsize}ULL"
                )
                return f"generativeqc_tensor_cpu::load<{dtype}>(input + {input_offset_of[root]}ULL{idx_part})"
            return (
                f"input[{input_offset_of[root]}ULL]"
                if index == "0"
                else f"input[{input_offset_of[root]}ULL + ({index})]"
            )
        if typed:
            dtype = _ctype(root.spec)
            idx_part = (
                ""
                if index == "0"
                else f" + static_cast<size_t>({index}) * {root.spec.itemsize}ULL"
            )
            return f"generativeqc_tensor_cpu::load<{dtype}>(p + {arena_offsets[root]}ULL{idx_part})"
        return (
            f"p[{arena_offsets[root]}ULL]"
            if index == "0"
            else f"p[{arena_offsets[root]}ULL + ({index})]"
        )

    def write(target: typing.Any, expr: str, index: str = "z") -> str:
        """Return scalar write statement for an arena-allocated node."""
        if typed:
            dtype = _ctype(target.spec)
            idx_part = (
                ""
                if index == "0"
                else f" + static_cast<size_t>({index}) * {target.spec.itemsize}ULL"
            )
            return f"generativeqc_tensor_cpu::store<{dtype}>(p + {arena_offsets[target]}ULL{idx_part}, {expr});"
        if index == "0":
            return f"p[{arena_offsets[target]}ULL] = {expr};"
        return f"p[{arena_offsets[target]}ULL + ({index})] = {expr};"

    def _add_terms_expr(node: typing.Any, operand_exprs: Sequence[str]) -> list[str]:
        terms: list[str] = []
        for op_expr, factor in zip(
            operand_exprs, node.attrs["coefficients"], strict=True
        ):
            num, den = factor
            if num == den:
                terms.append(op_expr)
            elif num == -den:
                terms.append(f"(-({op_expr}))")
            else:
                terms.append(f"({_literal(factor)} * ({op_expr}))")
        return terms

    # Validate typed inputs in place (no arena copy required).
    if typed:
        for node in inputs:
            if not node.spec.size:
                continue
            off = input_offset_of[node]
            if node.spec.dtype == "bool":
                lines += [
                    f"  for (I z = 0; z < {node.spec.size}LL; ++z) {{",
                    f"    if (input[{off}ULL + static_cast<size_t>(z)] > 1) return false;",
                    "  }",
                ]
            elif node.spec.dtype == "float64":
                lines += [
                    "  {",
                    "    int bad = 0;",
                    f"    for (I z = 0; z < {node.spec.size}LL; ++z) {{",
                    f"      bad |= !std::isfinite(generativeqc_tensor_cpu::load<double>(input + {off}ULL + static_cast<size_t>(z) * 8ULL));",
                    "    }",
                    "    if (bad) return false;",
                    "  }",
                ]

    # Emit computation for each live non-absorbed, non-aliased node.
    def _emit_node(i: int, node: typing.Any) -> None:
        nonlocal lines
        if node.op in ("input", "constant") or node in alias_of or node in absorbed:
            return

        # 1. Fused elementwise / full-reduce subgraph (untyped FP64 only).
        if node in fused_groups:
            group = fused_groups[node]
            has_domain = any(m.op in _DOMAIN_CHECKED_OPS for m in group.members)
            is_full_red = group.is_full_reduce
            iter_shape = node.inputs[0].spec.shape if is_full_red else node.spec.shape
            iter_size = prod(iter_shape) if iter_shape else 1
            if not is_full_red and node.spec.size == 0:
                return
            lines.append("  {")
            if not has_domain:
                lines.append("    int nonfinite = 0;")
            if is_full_red:
                lines.append("    double acc = 0.0;")

            def _emit_fused_body(
                var_map_offsets: dict[str, str],
                _coords: Sequence[str],
                indent: str,
            ) -> list[str]:
                body_lines: list[str] = []
                local_val: dict[typing.Any, str] = {}

                def _val(child: typing.Any) -> str:
                    if child in local_val:
                        return local_val[child]
                    if _is_inline_const(child):
                        return read(child, "0")
                    return read(child, var_map_offsets["z"])

                for m_idx, member in enumerate(group.members):
                    if member is node and is_full_red:
                        body_lines.append(f"{indent}acc += {_val(member.inputs[0])};")
                        continue
                    vname = f"fv_{m_idx}"
                    if member.op == "constant":
                        local_val[member] = _literal(member.attrs["values"][0])
                        continue
                    if member.op == "broadcast":
                        b_src = member.inputs[0]
                        if b_src in local_val:
                            local_val[member] = local_val[b_src]
                        else:
                            b_axes = member.attrs["axes"]
                            if not b_axes or _is_inline_const(b_src):
                                local_val[member] = read(b_src, "0")
                            else:
                                local_val[member] = read(
                                    b_src, var_map_offsets[f"b_{m_idx}"]
                                )
                        continue
                    if member.op == "add":
                        terms = _add_terms_expr(
                            member, [_val(c) for c in member.inputs]
                        )
                        # Accumulate from +0.0 to preserve IEEE-754 signed-zero parity
                        # with the reference (e.g. add(-0.0, -0.0) -> +0.0).
                        body_lines.append(f"{indent}double {vname} = 0.0;")
                        for t in terms:
                            body_lines.append(f"{indent}{vname} += {t};")
                    elif member.op == "multiply":
                        body_lines.append(
                            f"{indent}const double {vname} = {_val(member.inputs[0])} * {_val(member.inputs[1])};"
                        )
                    elif member.op == "divide":
                        den = f"fd_{m_idx}"
                        body_lines.append(
                            f"{indent}const double {den} = {_val(member.inputs[1])};"
                        )
                        body_lines.append(f"{indent}if ({den} == 0.0) return false;")
                        body_lines.append(
                            f"{indent}const double {vname} = {_val(member.inputs[0])} / {den};"
                        )
                    elif member.op in TRANSCENDENTALS:
                        arg = f"fa_{m_idx}"
                        body_lines.append(
                            f"{indent}const double {arg} = {_val(member.inputs[0])};"
                        )
                        if member.op in {"log", "sqrt", "power"}:
                            pred = (
                                f"{arg} >= 0.0"
                                if member.op == "sqrt"
                                else f"{arg} > 0.0"
                            )
                            body_lines.append(f"{indent}if (!({pred})) return false;")
                        fn = "pow" if member.op == "power" else member.op
                        args_s = (
                            f"{arg}, {_literal(member.attrs['exponent'])}"
                            if member.op == "power"
                            else arg
                        )
                        body_lines.append(
                            f"{indent}const double {vname} = std::{fn}({args_s});"
                        )
                    elif member.op == "scaled_bilinear":
                        args_s = ", ".join(_val(c) for c in member.inputs)
                        body_lines.append(f"{indent}double {vname} = 0.0;")
                        body_lines.append(
                            f"{indent}if (!tensor_scaled_bilinear({args_s}, {vname})) return false;"
                        )
                    else:
                        raise ValueError(
                            f"unsupported fused CPU primitive: {member.op}"
                        )
                    if has_domain:
                        body_lines.append(
                            f"{indent}if (!std::isfinite({vname})) return false;"
                        )
                    else:
                        body_lines.append(
                            f"{indent}nonfinite |= !std::isfinite({vname});"
                        )
                    local_val[member] = vname

                if not is_full_red:
                    body_lines.append(
                        f"{indent}{write(node, local_val[node], var_map_offsets['z'])}"
                    )
                return body_lines

            def _needs_b_track(member: typing.Any) -> bool:
                if member.op != "broadcast" or not member.attrs["axes"]:
                    return False
                b_src = member.inputs[0]
                return b_src not in group.absorbed and not _is_inline_const(b_src)

            tracked_broadcasts = [
                (m_idx, member)
                for m_idx, member in enumerate(group.members)
                if _needs_b_track(member)
            ]
            if tracked_broadcasts and iter_shape:
                out_strides = _shape_strides(iter_shape)
                need_z = not is_full_red or any(
                    member.op not in ("broadcast", "constant")
                    and any(
                        c not in group.absorbed and not _is_inline_const(c)
                        for c in member.inputs
                    )
                    for member in group.members
                )
                tracked: list[tuple[str, str, Sequence[int]]] = (
                    [("z", "0", out_strides)] if need_z else []
                )
                for m_idx, member in tracked_broadcasts:
                    b_src = member.inputs[0]
                    src_strides = _shape_strides(b_src.spec.shape)
                    lvl_strides = [0] * len(iter_shape)
                    for src_axis, out_axis in enumerate(member.attrs["axes"]):
                        lvl_strides[out_axis] += src_strides[src_axis]
                    tracked.append((f"b_{m_idx}", "0", lvl_strides))
                lines.extend(
                    _emit_strided_loops(
                        iter_shape, tracked, _emit_fused_body, indent="    "
                    )
                )
            else:
                lines.append(f"    for (I z = 0; z < {iter_size}LL; ++z) {{")
                lines.extend(_emit_fused_body({"z": "z"}, (), "      "))
                lines.append("    }")
            if not has_domain:
                lines.append("    if (nonfinite) return false;")
            if is_full_red:
                lines.append("    if (!std::isfinite(acc)) return false;")
                lines.append(f"    {write(node, 'acc', '0')}")
            lines.append("  }")
            return

        a, shape = node.attrs, node.spec.shape

        # 2. Contiguous concat (already validated inputs).
        if node.op == "concat":
            if node.spec.size:
                axis = a["axis"]
                outer = prod(shape[:axis])
                unit = node.spec.itemsize if typed else 1
                stride = prod(shape[axis + 1 :]) * unit
                destination = arena_offsets[node]
                for child in node.inputs:
                    width = child.spec.shape[axis] * stride
                    if width:
                        src_ptr = ptr_of(child)
                        if outer == 1:
                            lines.append(
                                f"  std::copy_n({src_ptr}, {width}LL, p + {destination}LL);"
                            )
                        else:
                            lines += [
                                f"  for (I block = 0; block < {outer}LL; ++block) {{",
                                (
                                    f"    std::copy_n({src_ptr} + block * {width}LL, {width}LL, "
                                    f"p + {destination}LL + block * {shape[axis] * stride}LL);"
                                ),
                                "  }",
                            ]
                    destination += width
            return

        # 3. Runtime-indexed scatter_add / max (preserve unconditional index checks).
        if node.op in ("runtime_indexed_scatter_add", "runtime_indexed_max"):
            is_max = node.op == "runtime_indexed_max"
            source_node = node.inputs[1] if is_max else node.inputs[0]
            maps = node.inputs[2:] if is_max else node.inputs[1:]
            source_shape = source_node.spec.shape
            for axis, mapping in zip(a["axes"], maps, strict=True):
                if not mapping.spec.size:
                    continue
                lines += [
                    f"  for (I idx_pos = 0; idx_pos < {mapping.spec.size}LL; ++idx_pos) {{",
                    f"    const I runtime_check = {read(mapping, 'idx_pos')};",
                    f"    if (runtime_check < 0 || runtime_check >= {shape[axis]}LL) return false;",
                    "  }",
                ]
            if not node.spec.size:
                return
            if is_max:
                init_node = node.inputs[0]
                lines.append(
                    f"  std::copy_n({ptr_of(init_node)}, {node.spec.size * node.spec.itemsize}ULL, p + {arena_offsets[node]}ULL);"
                )
            else:
                lines.append(
                    f"  std::fill_n(p + {arena_offsets[node]}ULL, {node.spec.size * node.spec.itemsize}ULL, static_cast<unsigned char>(0));"
                )
            if source_node.spec.size:
                c_src = [
                    _coordinate("z", source_shape, axis)
                    for axis in range(len(source_shape))
                ]
                selected: dict[int, str] = {}
                loop_body: list[str] = []
                for ordinal, (axis, mapping) in enumerate(
                    zip(a["axes"], maps, strict=True)
                ):
                    var = f"runtime_index_{ordinal}"
                    loop_body.append(f"    const I {var} = {read(mapping, c_src[0])};")
                    loop_body.append(
                        f"    if ({var} < 0 || {var} >= {shape[axis]}LL) return false;"
                    )
                    selected[axis] = var
                target_coords = []
                src_axis = 1
                for axis in range(len(shape)):
                    if axis in selected:
                        target_coords.append(selected[axis])
                    else:
                        target_coords.append(c_src[src_axis])
                        src_axis += 1
                dst_idx = _flat(target_coords, shape)
                loop_body.append(f"    const I dst_idx = {dst_idx};")
                loop_body.append(
                    f"    const double src_val = {read(source_node, 'z')};"
                )
                loop_body.append(f"    const double cur_val = {read(node, 'dst_idx')};")
                updated = (
                    "std::max(cur_val, src_val)" if is_max else "cur_val + src_val"
                )
                loop_body.append(
                    f"    generativeqc_tensor_cpu::store<double>(p + {arena_offsets[node]}ULL + static_cast<size_t>(dst_idx) * 8ULL, {updated});"
                )
                lines += [
                    "  {",
                    f"    for (I z = 0; z < {source_node.spec.size}LL; ++z) {{",
                    *loop_body,
                    "    }",
                    "    int bad = 0;",
                    f"    for (I z = 0; z < {node.spec.size}LL; ++z) {{",
                    f"      bad |= !std::isfinite({read(node, 'z')});",
                    "    }",
                    "    if (bad) return false;",
                    "  }",
                ]
            return

        # 4. Runtime-indexed select (unconditional index validation).
        if node.op == "runtime_indexed_select":
            source_node = node.inputs[0]
            maps = node.inputs[1:]
            source_shape = source_node.spec.shape
            for axis, mapping in zip(a["axes"], maps, strict=True):
                if not mapping.spec.size:
                    continue
                lines += [
                    f"  for (I idx_pos = 0; idx_pos < {mapping.spec.size}LL; ++idx_pos) {{",
                    f"    const I runtime_check = {read(mapping, 'idx_pos')};",
                    f"    if (runtime_check < 0 || runtime_check >= {source_shape[axis]}LL) return false;",
                    "  }",
                ]
            if not node.spec.size:
                return
            c = [_coordinate("z", shape, axis) for axis in range(len(shape))]
            body: list[str] = []
            selected_sel: dict[int, str] = {}
            for ordinal, (axis, mapping) in enumerate(
                zip(a["axes"], maps, strict=True)
            ):
                var = f"runtime_index_{ordinal}"
                body.append(f"    const I {var} = {read(mapping, c[0])};")
                body.append(
                    f"    if ({var} < 0 || {var} >= {source_shape[axis]}LL) return false;"
                )
                selected_sel[axis] = var
            coords_sel = []
            out_axis = 1
            for axis in range(len(source_shape)):
                if axis in selected_sel:
                    coords_sel.append(selected_sel[axis])
                else:
                    coords_sel.append(c[out_axis])
                    out_axis += 1
            expr = read(source_node, _flat(coords_sel, source_shape))
            lines += [
                f"  for (I z = 0; z < {node.spec.size}LL; ++z) {{",
                *body,
                f"    {write(node, expr)}",
                "  }",
            ]
            return

        # Remaining ops produce nothing when output size == 0.
        if node.spec.size == 0:
            return

        # 5. Fast binary einsum lowering (GEMM / direct-swap / 32x32x32 stack tile).
        if node in einsum_plans:
            plan = einsum_plans[node]
            alpha_lit = _literal(a["coefficient"])
            if plan[0] == "gemm":
                _, swap, bsz, mm, nn, kk, ta, tb = plan
                lhs, rhs = (
                    (node.inputs[1], node.inputs[0])
                    if swap
                    else (node.inputs[0], node.inputs[1])
                )
                a_bs = mm * kk
                b_bs = kk * nn
                c_bs = mm * nn
                lhs_ptr = "nullptr" if kk == 0 else ptr_of(lhs)
                rhs_ptr = "nullptr" if kk == 0 else ptr_of(rhs)
                lines.append(
                    f"  if (!tensor_cpu_gemm_f64({lhs_ptr}, {rhs_ptr}, p + {arena_offsets[node]}ULL, "
                    f"{bsz}LL, {mm}LL, {nn}LL, {kk}LL, {a_bs}LL, {b_bs}LL, {c_bs}LL, "
                    f"{'true' if ta else 'false'}, {'true' if tb else 'false'}, {alpha_lit})) return false;"
                )
                return
            # Permuted/strided 32x32x32 stack-tiled binary contraction via shared helper.
            _, batch_ord, m_ord, n_ord, k_ord, domains_p = plan
            lhs, rhs = node.inputs[0], node.inputs[1]
            a_lbls = tuple(a["labels"][0])
            b_lbls = tuple(a["labels"][1])
            c_lbls = tuple(a["output"])
            a_st_map = dict(zip(a_lbls, _shape_strides(lhs.spec.shape), strict=True))
            b_st_map = dict(zip(b_lbls, _shape_strides(rhs.spec.shape), strict=True))
            c_st_map = dict(zip(c_lbls, _shape_strides(shape), strict=True))
            b_dims = tuple(domains_p[l] for l in batch_ord)
            m_dims = tuple(domains_p[l] for l in m_ord)
            n_dims = tuple(domains_p[l] for l in n_ord)
            k_dims = tuple(domains_p[l] for l in k_ord)
            b_tot = prod(b_dims)
            m_tot = prod(m_dims)
            n_tot = prod(n_dims)
            k_tot = prod(k_dims)
            bg_init = (
                f"{{{len(b_dims)}, {_pad8_ll(b_dims)}, "
                f"{_pad8_ll([a_st_map[l] for l in batch_ord])}, "
                f"{_pad8_ll([b_st_map[l] for l in batch_ord])}, "
                f"{_pad8_ll([c_st_map[l] for l in batch_ord])}}}"
            )
            mg_init = (
                f"{{{len(m_dims)}, {_pad8_ll(m_dims)}, "
                f"{_pad8_ll([a_st_map[l] for l in m_ord])}, "
                f"{_pad8_ll([c_st_map[l] for l in m_ord])}}}"
            )
            ng_init = (
                f"{{{len(n_dims)}, {_pad8_ll(n_dims)}, "
                f"{_pad8_ll([b_st_map[l] for l in n_ord])}, "
                f"{_pad8_ll([c_st_map[l] for l in n_ord])}}}"
            )
            kg_init = (
                f"{{{len(k_dims)}, {_pad8_ll(k_dims)}, "
                f"{_pad8_ll([a_st_map[l] for l in k_ord])}, "
                f"{_pad8_ll([b_st_map[l] for l in k_ord])}}}"
            )
            lines += [
                "  {",
                f"    static const TensorCpuBatchGroup bg = {bg_init};",
                f"    static const TensorCpuAxisGroup mg = {mg_init};",
                f"    static const TensorCpuAxisGroup ng = {ng_init};",
                f"    static const TensorCpuAxisGroup kg = {kg_init};",
                (
                    f"    if (!tensor_cpu_tiled_perm_f64({ptr_of(lhs)}, {ptr_of(rhs)}, "
                    f"p + {arena_offsets[node]}ULL, {b_tot}LL, bg, {m_tot}LL, mg, "
                    f"{n_tot}LL, ng, {k_tot}LL, kg, {alpha_lit})) return false;"
                ),
                "  }",
            ]
            return

        # 6. Division-free nested loops for transpose (with coalescing & 32x32 tiling).
        if node.op == "transpose":
            child = node.inputs[0]
            c_shape, c_axes = _coalesce_transpose(shape, tuple(a["axes"]))
            if len(c_shape) <= 1 or c_axes == tuple(range(len(c_shape))):
                count = node.spec.size * (node.spec.itemsize if typed else 1)
                lines.append(
                    f"  std::copy_n({ptr_of(child)}, {count}ULL, p + {arena_offsets[node]}ULL);"
                )
                return
            # 32x32 cache-blocked tiled transpose for 2D / batched-2D untyped FP64.
            if (
                not typed
                and len(c_shape) in (2, 3)
                and (
                    (
                        len(c_shape) == 2
                        and c_axes == (1, 0)
                        and c_shape[0] >= 16
                        and c_shape[1] >= 16
                    )
                    or (
                        len(c_shape) == 3
                        and c_axes == (0, 2, 1)
                        and c_shape[1] >= 16
                        and c_shape[2] >= 16
                    )
                )
            ):
                b_dim = 1 if len(c_shape) == 2 else c_shape[0]
                m_dim, n_dim = c_shape[-2], c_shape[-1]
                # Output is (b, m_dim, n_dim); input is (b, n_dim, m_dim).
                lines += [
                    "  {",
                    f"    const double* __restrict src = {ptr_of(child)};",
                    f"    double* __restrict dst = p + {arena_offsets[node]}ULL;",
                    *(
                        [f"    for (I bi = 0; bi < {b_dim}LL; ++bi) {{"]
                        if b_dim > 1
                        else []
                    ),
                    f"      const double* __restrict sb = src{' + bi * ' + str(m_dim * n_dim) + 'LL' if b_dim > 1 else ''};",
                    f"      double* __restrict db = dst{' + bi * ' + str(m_dim * n_dim) + 'LL' if b_dim > 1 else ''};",
                    f"      for (I i0 = 0; i0 < {m_dim}LL; i0 += 32) {{",
                    f"        const I i1 = (i0 + 32 < {m_dim}LL) ? (i0 + 32) : {m_dim}LL;",
                    f"        for (I j0 = 0; j0 < {n_dim}LL; j0 += 32) {{",
                    f"          const I j1 = (j0 + 32 < {n_dim}LL) ? (j0 + 32) : {n_dim}LL;",
                    "          for (I i = i0; i < i1; ++i) {",
                    f"            double* __restrict di = db + i * {n_dim}LL;",
                    "            for (I j = j0; j < j1; ++j) {",
                    f"              di[j] = sb[j * {m_dim}LL + i];",
                    "            }",
                    "          }",
                    "        }",
                    "      }",
                    *(["    }"] if b_dim > 1 else []),
                    "  }",
                ]
                return

            # General coalesced division-free nested transpose.
            src_c_shape = [0] * len(c_shape)
            for out_ax, src_ax in enumerate(c_axes):
                src_c_shape[src_ax] = c_shape[out_ax]
            src_c_strides = _shape_strides(src_c_shape)
            dst_c_strides = _shape_strides(c_shape)
            src_lvl = [src_c_strides[src_ax] for src_ax in c_axes]
            # If innermost output axis maps to innermost source axis, copy whole blocks!
            if src_lvl[-1] == 1 and dst_c_strides[-1] == 1:
                block_len = c_shape[-1] * (node.spec.itemsize if typed else 1)
                outer_dims = c_shape[:-1]
                unit = node.spec.itemsize if typed else 1
                lines.append("  {")
                lines.extend(
                    _emit_strided_loops(
                        outer_dims,
                        [
                            ("so", "0", [s * unit for s in src_lvl[:-1]]),
                            ("do", "0", [s * unit for s in dst_c_strides[:-1]]),
                        ],
                        lambda om, _c, ind: [
                            f"{ind}std::copy_n({ptr_of(child)} + ({om['so']}), {block_len}ULL, p + {arena_offsets[node]}ULL + ({om['do']}));"
                        ],
                        indent="    ",
                    )
                )
                lines.append("  }")
            else:
                lines.append("  {")
                lines.extend(
                    _emit_strided_loops(
                        c_shape,
                        [("so", "0", src_lvl), ("do", "0", dst_c_strides)],
                        lambda om, _c, ind: [
                            f"{ind}{write(node, read(child, om['so']), om['do'])}"
                        ],
                        indent="    ",
                    )
                )
                lines.append("  }")
            return

        # 7. Division-free nested broadcast (with contiguous trailing block copy).
        if node.op == "broadcast":
            child = node.inputs[0]
            b_axes = tuple(a["axes"])
            if not b_axes or _is_inline_const(child):
                val_expr = read(child, "0")
                if not typed:
                    lines.append(
                        f"  std::fill_n(p + {arena_offsets[node]}ULL, {node.spec.size}ULL, {val_expr});"
                    )
                else:
                    lines += [
                        "  {",
                        f"    const {_ctype(node.spec)} bv = {val_expr};",
                        f"    for (I z = 0; z < {node.spec.size}LL; ++z) {write(node, 'bv')}",
                        "  }",
                    ]
                return
            src_strides = _shape_strides(child.spec.shape)
            dst_strides = _shape_strides(shape)
            src_lvl = [0] * len(shape)
            for s_ax, o_ax in enumerate(b_axes):
                src_lvl[o_ax] += src_strides[s_ax]
            lines.append("  {")
            lines.extend(
                _emit_strided_loops(
                    shape,
                    [("so", "0", src_lvl), ("do", "0", dst_strides)],
                    lambda om, _c, ind: [
                        f"{ind}{write(node, read(child, om['so']), om['do'])}"
                    ],
                    indent="    ",
                )
            )
            lines.append("  }")
            return

        # 8. Division-free nested slice (with contiguous trailing block copy).
        if node.op == "slice":
            child = node.inputs[0]
            ranges = tuple(a["ranges"])
            src_strides = _shape_strides(child.spec.shape)
            dst_strides = _shape_strides(shape)
            base_src = sum(
                start * st for (start, _), st in zip(ranges, src_strides, strict=True)
            )
            # Coalesce full-width trailing axes plus one outermost partial axis
            # into a single contiguous std::copy_n block.
            contig_tail = 0
            for ax in range(len(shape) - 1, -1, -1):
                if ranges[ax][0] == 0 and ranges[ax][1] == child.spec.shape[ax]:
                    contig_tail += 1
                else:
                    break
            if contig_tail < len(shape):
                contig_tail += 1
            unit = node.spec.itemsize if typed else 1
            block_elems = prod(shape[len(shape) - contig_tail :])
            outer_dims = shape[: len(shape) - contig_tail]
            lines.append("  {")
            if not outer_dims:
                lines.append(
                    f"    std::copy_n({ptr_of(child)} + {base_src * unit}ULL, {block_elems * unit}ULL, p + {arena_offsets[node]}ULL);"
                )
            else:
                lines.extend(
                    _emit_strided_loops(
                        outer_dims,
                        [
                            (
                                "so",
                                str(base_src * unit) + "LL" if base_src else "0",
                                [s * unit for s in src_strides[: len(outer_dims)]],
                            ),
                            (
                                "do",
                                "0",
                                [s * unit for s in dst_strides[: len(outer_dims)]],
                            ),
                        ],
                        lambda om, _c, ind: [
                            f"{ind}std::copy_n({ptr_of(child)} + ({om['so']}), {block_elems * unit}ULL, p + {arena_offsets[node]}ULL + ({om['do']}));"
                        ],
                        indent="    ",
                    )
                )
            lines.append("  }")
            return

        # 9. Division-free nested gather / indexed_gather.
        if node.op in {"gather", "indexed_gather"}:
            child = node.inputs[0]
            if _is_inline_const(child):
                val_expr = read(child, "0")
                if not typed:
                    lines.append(
                        f"  std::fill_n(p + {arena_offsets[node]}ULL, {node.spec.size}ULL, {val_expr});"
                    )
                else:
                    lines += [
                        "  {",
                        f"    const {_ctype(node.spec)} gv = {val_expr};",
                        f"    for (I z = 0; z < {node.spec.size}LL; ++z) {write(node, 'gv')}",
                        "  }",
                    ]
                return
            axis = a["axis"]
            values = ", ".join(f"{value}LL" for value in a["positions"]) or "0LL"
            lines.append(f"  static const I index_{i}[] = {{{values}}};")
            src_strides = _shape_strides(child.spec.shape)
            dst_strides = _shape_strides(shape)
            src_lvl = [0 if ax == axis else src_strides[ax] for ax in range(len(shape))]
            g_stride = src_strides[axis]
            lines.append("  {")

            def _gather_body(
                om: dict[str, str], coords: Sequence[str], ind: str
            ) -> list[str]:
                g_term = (
                    f"index_{i}[{coords[axis]}]"
                    if g_stride == 1
                    else f"index_{i}[{coords[axis]}] * {g_stride}LL"
                )
                s_idx = g_term if om["so"] == "0" else f"{om['so']} + {g_term}"
                return [f"{ind}{write(node, read(child, s_idx), om['do'])}"]

            lines.extend(
                _emit_strided_loops(
                    shape,
                    [("so", "0", src_lvl), ("do", "0", dst_strides)],
                    _gather_body,
                    indent="    ",
                )
            )
            lines.append("  }")
            return

        # 10. Division-free nested reduce (exact a["axes"] order).
        if node.op == "reduce":
            child = node.inputs[0]
            red_axes = tuple(a["axes"])
            red_set = set(red_axes)
            kept_axes = tuple(
                ax for ax in range(len(child.spec.shape)) if ax not in red_set
            )
            red_dims = [child.spec.shape[ax] for ax in red_axes]
            red_count = prod(red_dims)
            if red_count == 0:
                lines += [
                    f"  for (I z = 0; z < {node.spec.size}LL; ++z) {{",
                    f"    {write(node, '0.0')}",
                    "  }",
                ]
                return
            if _is_inline_const(child):
                lit_expr = read(child, "0")
                lines += [
                    "  {",
                    "    double value = 0.0;",
                    f"    for (I r = 0; r < {red_count}LL; ++r) value += {lit_expr};",
                    "    if (!std::isfinite(value)) return false;",
                    f"    for (I z = 0; z < {node.spec.size}LL; ++z) {{",
                    f"      {write(node, 'value')}",
                    "    }",
                    "  }",
                ]
                return
            src_strides = _shape_strides(child.spec.shape)
            dst_strides = _shape_strides(shape)
            kept_src_strides = [src_strides[ax] for ax in kept_axes]
            red_src_strides = [src_strides[ax] for ax in red_axes]

            def _reduce_inner(
                om: dict[str, str], _coords: Sequence[str], ind: str
            ) -> list[str]:
                inner_lines: list[str] = [f"{ind}double value = 0.0;"]
                inner_lines.extend(
                    _emit_strided_loops(
                        red_dims,
                        [("ro", om["so"], red_src_strides)],
                        lambda rom, _rc, rind: [
                            f"{rind}value += {read(child, rom['ro'])};"
                        ],
                        var_prefix="r",
                        indent=ind,
                    )
                )
                inner_lines += [
                    f"{ind}if (!std::isfinite(value)) return false;",
                    f"{ind}{write(node, 'value', om['do'])}",
                ]
                return inner_lines

            lines.append("  {")
            if kept_axes:
                lines.extend(
                    _emit_strided_loops(
                        shape,
                        [("so", "0", kept_src_strides), ("do", "0", dst_strides)],
                        _reduce_inner,
                        indent="    ",
                    )
                )
            else:
                lines.extend(_reduce_inner({"so": "0", "do": "0"}, (), "    "))
            lines.append("  }")
            return

        # 11. General division-free nested einsum fallback (traces, diagonals,
        # outer products, 3+-operand contractions, or typed-mode einsums).
        if node.op == "einsum":
            domains_g: dict[str, int] = {}
            for child, labels in zip(node.inputs, a["labels"], strict=True):
                domains_g.update(zip(labels, child.spec.shape, strict=True))
            out_lbls_g = tuple(a["output"])
            reduced_g = tuple(k for k in sorted(domains_g) if k not in out_lbls_g)
            out_dims_g = [domains_g[k] for k in out_lbls_g]
            red_dims_g = [domains_g[k] for k in reduced_g]
            dst_strides_g = _shape_strides(shape)
            factor_lit = _literal(a["coefficient"])
            if prod(red_dims_g) == 0:
                lines += [
                    "  {",
                    f"    const double scaled = 0.0 * {factor_lit};",
                    "    if (!std::isfinite(scaled)) return false;",
                    f"    for (I z = 0; z < {node.spec.size}LL; ++z) {{",
                    f"      {write(node, 'scaled')}",
                    "    }",
                    "  }",
                ]
                return
            inline_ops = [_is_inline_const(child) for child in node.inputs]
            # Precompute per-label summed stride for every operand (handles
            # repeated labels like trace `ii->` automatically with zero divisions).
            op_label_strides: list[dict[str, int]] = []
            for child, labels in zip(node.inputs, a["labels"], strict=True):
                st = _shape_strides(child.spec.shape)
                lmap: dict[str, int] = {}
                for ax, lbl in enumerate(labels):
                    lmap[lbl] = lmap.get(lbl, 0) + st[ax]
                op_label_strides.append(lmap)

            def _einsum_inner(
                om: dict[str, str], _coords: Sequence[str], ind: str
            ) -> list[str]:
                inner_lines: list[str] = [f"{ind}double value = 0.0;"]
                if reduced_g:
                    r_tracked = [
                        (
                            f"op{idx}",
                            om[f"op{idx}"],
                            [op_label_strides[idx].get(k, 0) for k in reduced_g],
                        )
                        for idx in range(len(node.inputs))
                        if not inline_ops[idx]
                    ]
                    inner_lines.extend(
                        _emit_strided_loops(
                            red_dims_g,
                            r_tracked,
                            lambda rom, _rc, rind: [
                                f"{rind}value += "
                                + " * ".join(
                                    read(child, "0")
                                    if inline_ops[idx]
                                    else read(child, rom[f"op{idx}"])
                                    for idx, child in enumerate(node.inputs)
                                )
                                + ";"
                            ],
                            var_prefix="r",
                            indent=ind,
                        )
                    )
                else:
                    term = " * ".join(
                        read(child, "0")
                        if inline_ops[idx]
                        else read(child, om[f"op{idx}"])
                        for idx, child in enumerate(node.inputs)
                    )
                    inner_lines.append(f"{ind}value += {term};")
                inner_lines += [
                    f"{ind}if (!std::isfinite(value)) return false;",
                    f"{ind}const double scaled = value * {factor_lit};",
                    f"{ind}if (!std::isfinite(scaled)) return false;",
                    f"{ind}{write(node, 'scaled', om['do'])}",
                ]
                return inner_lines

            lines.append("  {")
            if out_lbls_g:
                o_tracked: list[tuple[str, str, Sequence[int]]] = [
                    (
                        f"op{idx}",
                        "0",
                        [op_label_strides[idx].get(k, 0) for k in out_lbls_g],
                    )
                    for idx in range(len(node.inputs))
                    if not inline_ops[idx]
                ]
                o_tracked.append(("do", "0", dst_strides_g))
                lines.extend(
                    _emit_strided_loops(
                        out_dims_g, o_tracked, _einsum_inner, indent="    "
                    )
                )
            else:
                init_om = {
                    f"op{idx}": "0"
                    for idx in range(len(node.inputs))
                    if not inline_ops[idx]
                }
                init_om["do"] = "0"
                lines.extend(_einsum_inner(init_om, (), "    "))
            lines.append("  }")
            return

        # 12. Division-free nested scatter_add / segment_sum.
        if node.op in {"scatter_add", "segment_sum"}:
            child = node.inputs[0]
            axis = a["axis"]
            if not child.spec.shape[axis]:
                lines += [
                    f"  for (I z = 0; z < {node.spec.size}LL; ++z) {{",
                    f"    {write(node, '0.0')}",
                    "  }",
                ]
                return
            if node.op == "scatter_add":
                table = scatter_add_inverted_table(node)
                values = ", ".join(f"{value}LL" for value in table)
            else:
                values = ", ".join(f"{value}LL" for value in a["offsets"])
            lines.append(f"  static const I index_{i}[] = {{{values}}};")
            src_inline = _is_inline_const(child)
            src_strides = _shape_strides(child.spec.shape)
            dst_strides = _shape_strides(shape)
            src_lvl = [0 if ax == axis else src_strides[ax] for ax in range(len(shape))]
            ax_stride = src_strides[axis]
            is_scatter = node.op == "scatter_add"

            def _ragged_body(
                om: dict[str, str], coords: Sequence[str], ind: str
            ) -> list[str]:
                seg = coords[axis]
                bl = [
                    f"{ind}double value = 0.0;",
                    f"{ind}const I begin = index_{i}[{seg}];",
                    f"{ind}const I end = index_{i}[{seg} + 1];",
                ]
                if src_inline:
                    lit_expr = read(child, "0")
                    bl.append(
                        f"{ind}for (I q = begin; q < end; ++q) value += {lit_expr};"
                    )
                else:
                    base_s = om["so"]
                    r_term = "r" if ax_stride == 1 else f"r * {ax_stride}LL"
                    s_expr = r_term if base_s == "0" else f"{base_s} + {r_term}"
                    if is_scatter:
                        bl += [
                            f"{ind}for (I q = begin; q < end; ++q) {{",
                            f"{ind}  const I r = index_{i}[{shape[axis] + 1}LL + q];",
                            f"{ind}  value += {read(child, s_expr)};",
                            f"{ind}}}",
                        ]
                    else:
                        bl.append(
                            f"{ind}for (I r = begin; r < end; ++r) value += {read(child, s_expr)};"
                        )
                bl += [
                    f"{ind}if (!std::isfinite(value)) return false;",
                    f"{ind}{write(node, 'value', om['do'])}",
                ]
                return bl

            lines.append("  {")
            ragged_tracked: list[tuple[str, str, Sequence[int]]] = (
                [("do", "0", dst_strides)]
                if src_inline
                else [("so", "0", src_lvl), ("do", "0", dst_strides)]
            )
            lines.extend(
                _emit_strided_loops(
                    shape,
                    ragged_tracked,
                    _ragged_body,
                    indent="    ",
                )
            )
            lines.append("  }")
            return

        # 13. Flat elementwise ops (comparisons, logical, where, arithmetic, transcendentals).
        body_ew: list[str] = []
        needs_finite_check = (
            node.spec.dtype == "float64" and node.op not in _FINITE_PRESERVING_OPS
        )
        has_early_domain = node.op in _DOMAIN_CHECKED_OPS
        if node.op in COMPARISONS:
            operator = {
                "equal": "==",
                "not_equal": "!=",
                "greater": ">",
                "greater_equal": ">=",
                "less": "<",
                "less_equal": "<=",
            }[node.op]
            expression = f"({read(node.inputs[0])} {operator} {read(node.inputs[1])})"
        elif node.op == "logical_and":
            expression = f"(static_cast<bool>({read(node.inputs[0])}) && static_cast<bool>({read(node.inputs[1])}))"
        elif node.op == "logical_or":
            expression = f"(static_cast<bool>({read(node.inputs[0])}) || static_cast<bool>({read(node.inputs[1])}))"
        elif node.op == "logical_not":
            expression = f"(!static_cast<bool>({read(node.inputs[0])}))"
        elif node.op == "where":
            condition, left, right = node.inputs
            expression = f"({read(condition)} ? {read(left)} : {read(right)})"
        elif node.op == "add":
            terms = _add_terms_expr(node, [read(c) for c in node.inputs])
            # Accumulate from +0.0 to preserve IEEE-754 signed-zero parity.
            body_ew.append("double value = 0.0;")
            for t in terms:
                body_ew.append(f"value += {t};")
            expression = "value"
        elif node.op == "multiply":
            expression = f"({read(node.inputs[0])} * {read(node.inputs[1])})"
        elif node.op == "divide":
            body_ew.append(f"const double denominator = {read(node.inputs[1])};")
            body_ew.append("if (denominator == 0.0) return false;")
            expression = f"({read(node.inputs[0])} / denominator)"
        elif node.op in TRANSCENDENTALS:
            body_ew.append(f"const double argument = {read(node.inputs[0])};")
            if node.op in {"log", "sqrt", "power"}:
                predicate = "argument >= 0.0" if node.op == "sqrt" else "argument > 0.0"
                body_ew.append(f"if (!({predicate})) return false;")
            function = "pow" if node.op == "power" else node.op
            arguments = "argument"
            if node.op == "power":
                arguments += ", " + _literal(a["exponent"])
            expression = f"std::{function}({arguments})"
        elif node.op == "atan2":
            expression = f"std::atan2({read(node.inputs[0])}, {read(node.inputs[1])})"
        elif node.op == "scaled_bilinear":
            body_ew.append("double value = 0.0;")
            arguments = ", ".join(read(child) for child in node.inputs)
            body_ew.append(
                f"if (!tensor_scaled_bilinear({arguments}, value)) return false;"
            )
            expression = "value"
        else:
            raise ValueError(f"unsupported CPU primitive: {node.op}")

        if needs_finite_check and not has_early_domain:
            # Hoist non-finite flag outside the loop for SIMD auto-vectorization.
            lines += [
                "  {",
                "    int nonfinite = 0;",
                f"    for (I z = 0; z < {node.spec.size}LL; ++z) {{",
                *(f"      {line}" for line in body_ew),
                f"      const double out_val = {expression};",
                f"      {write(node, 'out_val')}",
                "      nonfinite |= !std::isfinite(out_val);",
                "    }",
                "    if (nonfinite) return false;",
                "  }",
            ]
        elif needs_finite_check:
            lines += [
                f"  for (I z = 0; z < {node.spec.size}LL; ++z) {{",
                *(f"    {line}" for line in body_ew),
                f"    const double out_val = {expression};",
                "    if (!std::isfinite(out_val)) return false;",
                f"    {write(node, 'out_val')}",
                "  }",
            ]
        else:
            lines += [
                f"  for (I z = 0; z < {node.spec.size}LL; ++z) {{",
                *(f"    {line}" for line in body_ew),
                f"    {write(node, expression)}",
                "  }",
            ]

    for i, node in enumerate(nodes):
        _emit_node(i, node)

    # Publish detached outputs into the arena tail.
    for output_number, out_node in enumerate(program.outputs.values()):
        if not out_node.spec.size:
            continue
        root = alias_of.get(out_node, out_node)
        dst_off = tail_offset + output_offsets[output_number]
        if (
            root.op == "constant"
            and root in constant_literals
            and root not in pointer_constants
        ):
            lines.append(
                f"  std::fill_n(p + {dst_off}ULL, {out_node.spec.size}ULL, {constant_literals[root]});"
            )
        else:
            count = out_node.spec.size * (out_node.spec.itemsize if typed else 1)
            lines.append(
                f"  std::copy_n({ptr_of(root)}, {count}ULL, p + {dst_off}ULL);"
            )

    lines += ["  return true; });", "}"]
    source = "\n".join(lines) + "\n"
    return source, {
        "input_count": ni,
        "output_count": no,
        "required_bytes": required,
        "scalar_work": work,
        **({"typed_bytes": 1} if typed else {}),
    }


class NativeTensorProgram:
    """Compiled CPU-only program, with checked feeds and transactional outputs.

    ``compiler`` accepts an adapter or a zero-argument adapter factory. The
    factory runs only after bounded lowering succeeds, allowing public JIT
    callers to reject unsupported IR without discovering a local toolchain.
    Existing callers may continue supplying an already constructed adapter.
    """

    def __init__(
        self,
        program: typing.Any,
        *,
        compiler: typing.Any,
        cache: typing.Any,
        max_bytes: typing.Any = 8 * 1024 * 1024,
        max_work: typing.Any = 100_000_000,
        max_nodes: typing.Any = 4096,
        symbol: str = "tensor_cpu",
    ) -> None:
        program, source, self.resources, identity = describe_cpu_compilation(
            program,
            max_bytes=max_bytes,
            max_work=max_work,
            max_nodes=max_nodes,
            symbol=symbol,
        )
        if callable(compiler):
            compiler = compiler()
        if not isinstance(compiler, cpp_adapter.CppCompilerAdapter):
            raise TypeError("native TensorIR requires a CPU compiler adapter")
        self.program, self.max_bytes = program, max_bytes
        self.inputs = tuple(n for n in program.live_nodes if n.op == "input")
        self.identity = identity
        cache = Path(cache)
        cache.mkdir(parents=True, exist_ok=True)
        path = cache / (self.identity + ".cpp")
        cache_source(path, source)
        header = asset_path("src/tensor/cpu_runtime.hpp")
        self.artifact = compile_runtime(
            compiler,
            cache,
            path,
            headers=(header,),
            options=("-ffp-contract=off", f"-I{header.parent}"),
        )
        self.library = ct.CDLL(str(self.artifact.library))
        self.call = getattr(self.library, symbol)
        self.pointer_type = ct.POINTER(
            ct.c_ubyte if self.resources.get("typed_bytes") else ct.c_double
        )
        self.call.argtypes = [
            self.pointer_type,
            ct.c_size_t,
            self.pointer_type,
            ct.c_size_t,
            ct.c_size_t,
        ]
        self.call.restype = ct.c_int
        typed = bool(self.resources.get("typed_bytes", False))
        self._typed = typed
        in_offsets = _byte_layout(self.inputs)[0] if typed else []
        cursor = 0
        input_specs = []
        for idx, node in enumerate(self.inputs):
            off = in_offsets[idx] if typed else cursor
            input_specs.append(
                (
                    node.attrs["name"],
                    node.spec.shape,
                    node.spec.dtype,
                    np.dtype(node.spec.dtype),
                    node.spec.symmetries,
                    node.spec.size,
                    off,
                )
            )
            cursor += node.spec.size
        self._input_specs = tuple(input_specs)
        out_offsets = _byte_layout(self.program.outputs.values())[0] if typed else []
        out_cursor = 0
        output_specs = []
        for idx, (name, node) in enumerate(self.program.outputs.items()):
            off = out_offsets[idx] if typed else out_cursor
            output_specs.append(
                (
                    name,
                    node.spec.shape,
                    node.spec.dtype,
                    np.dtype(node.spec.dtype),
                    node.spec.size,
                    node.spec.itemsize,
                    off,
                )
            )
            out_cursor += node.spec.size
        self._output_specs = tuple(output_specs)

    def execute(self, feeds: typing.Any) -> typing.Any:
        """Reject wrong shapes/dtypes/NaNs before calling the checked native ABI."""
        if not isinstance(feeds, Mapping):
            raise TypeError("CPU tensor feeds must be a mapping")
        typed = self._typed
        if typed:
            packed = np.zeros(self.resources["input_count"], dtype=np.uint8)
        else:
            packed = np.empty(self.resources["input_count"], dtype=np.float64)
        for (
            name,
            shape,
            dtype_name,
            np_dtype,
            symmetries,
            size,
            offset,
        ) in self._input_specs:
            if name not in feeds:
                raise ValueError(f"missing tensor input: {name}")
            value = np.asarray(feeds[name])
            if (
                value.shape != shape
                or value.dtype != np_dtype
                or not np.isfinite(value).all()
            ):
                raise ValueError(f"invalid {dtype_name} tensor input: {name}")
            for symmetry in symmetries:
                transposed = value.transpose(symmetry.permutation)
                if symmetry.sign == 1:
                    delta = np.abs(value - transposed)
                    ref = np.abs(transposed)
                elif symmetry.sign == -1:
                    delta = np.abs(value + transposed)
                    ref = np.abs(transposed)
                else:
                    scaled = symmetry.sign * transposed
                    delta = np.abs(value - scaled)
                    ref = np.abs(scaled)
                if not bool(np.all(delta <= 1e-11 + 1e-10 * ref)):
                    raise ValueError(f"input {name} violates its declared symmetry")
            if size:
                flat = value.reshape(-1)
                if typed:
                    raw = np.ascontiguousarray(flat).view(np.uint8)
                    packed[offset : offset + raw.size] = raw
                else:
                    packed[offset : offset + size] = flat
        output = np.empty(
            self.resources["output_count"], dtype=np.uint8 if typed else np.float64
        )
        code = self.call(
            packed.ctypes.data_as(self.pointer_type),
            packed.size,
            output.ctypes.data_as(self.pointer_type),
            output.size,
            self.max_bytes,
        )
        if code:
            raise ValueError(f"native CPU tensor evaluation failed ({code})")
        result = {}
        for (
            name,
            shape,
            dtype_name,
            np_dtype,
            size,
            itemsize,
            offset,
        ) in self._output_specs:
            if typed:
                value = output[offset : offset + size * itemsize].view(np_dtype)
            else:
                value = output[offset : offset + size]
            if dtype_name == "bool":
                # The scientific immutable helper deliberately converts to FP64.
                # Boolean publication must retain its dtype on a bytes owner.
                result[name] = np.frombuffer(value.tobytes(), dtype=np.bool_).reshape(
                    shape
                )
            else:
                result[name] = immutable(value.reshape(shape))
        return result
