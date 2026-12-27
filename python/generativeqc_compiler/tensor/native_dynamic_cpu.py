"""Dynamic-shape native CPU code emission for TensorIR programs.

Lowers symbolic-extent TensorIR DAGs into checked C++ functions backed by a
compiler-planned symbolic arena without specializing concrete orbital extents.

Performance architecture (backend-neutral, universal across all TensorIR
programs):
- Binary contractions with a valid :class:`~generativeqc_compiler.tensor.cuda_gemm.GemmContract`
  lower to direct, direct-swap (``C^T = B^T A^T``), batched, or pack-on-the-fly
  DGEMM calls.  Inside ``libgenerativeqc`` (``GENERATIVEQC_BUILDING_LIBRARY``
  with ``tensor/cpu_linalg.hpp`` visible), DGEMM dispatches directly to
  ``::generativeqc::tensor::cpu_gemm`` (OpenBLAS / MKL / Eigen WASM SIMD128);
  standalone header builds use a self-contained cache-blocked, OpenMP-parallel,
  SIMD-auto-vectorizable DGEMM kernel with zero external link dependencies.
- Multi-axis operations (``transpose``, ``broadcast``, ``slice``, ``reduce``,
  ``scatter_add``, and general ``einsum``) emit division-free nested coordinate
  loops instead of per-element 64-bit ``rem % dim`` integer divisions.
- Finiteness and zero-denominator checks are hoisted out of inner loops via
  OpenMP-reducible integer flags so GCC/Clang can auto-vectorize and
  parallelize elementwise and tensor-movement kernels while preserving
  fail-closed exception contracts.
"""

from __future__ import annotations

import typing
from fractions import Fraction

from .cuda_gemm import gemm_contract
from .gemm_lowering import match_direct_gemm
from .native_dynamic_common import (
    arena_plan,
    canonical_d2_consumer,
    default_input_access,
    dim_expr,
    execution_nodes,
    flat_coords,
    flat_index,
    fraction_literal,
    label_dims,
    occupied_pair_declaration,
    prepare_program_indices,
    resolve_output_fields,
    runtime_bound,
    runtime_constant,
    size_expr,
    uses_occupied_pairs,
)
from .transpose_lowering import coalesce_symbolic_transpose

if typing.TYPE_CHECKING:
    from .cuda_gemm import GemmContract
    from .iteration_reuse import IterationReusePlan
    from .program import Program


def _shared_helper_definitions(indent: str = "") -> list[str]:
    """Return zero-heap DGEMM kernel definitions (header or local scope).

    Every scratch micro-panel is stack-allocated so generated CPU kernels perform
    zero dynamic heap allocations (`operator new` is never invoked), preserving
    strict endpoint memory caps (e.g., RCCSD(T) force budget tracing).
    """
    return [
        f"{indent}inline std::size_t dynamic_checked_mul(std::size_t lhs, std::size_t rhs) {{",
        f"{indent}  if (lhs && rhs > std::numeric_limits<std::size_t>::max() / lhs)",
        f'{indent}    throw std::length_error("CPU GEMM buffer extent overflow");',
        f"{indent}  return lhs * rhs;",
        f"{indent}}}",
        f"{indent}inline void dynamic_dgemm_tile(char ta, char tb, std::size_t rows, std::size_t cols,",
        f"{indent}                               std::size_t inner, double alpha, double beta,",
        f"{indent}                               const double* a, const double* b, double* c,",
        f"{indent}                               std::size_t i0, std::size_t i1) {{",
        f"{indent}  constexpr std::size_t kTile = 64;",
        f"{indent}  const std::size_t row_elems = (i1 - i0) * cols;",
        f"{indent}  double* c_base = c + i0 * cols;",
        f"{indent}  if (beta == 0.0) {{",
        f"{indent}    std::fill_n(c_base, row_elems, 0.0);",
        f"{indent}  }} else if (beta != 1.0) {{",
        f"{indent}    for (std::size_t idx = 0; idx < row_elems; ++idx) c_base[idx] *= beta;",
        f"{indent}  }}",
        f"{indent}  double acc[kTile];",
        f"{indent}  double b_panel[kTile * kTile];",
        f"{indent}  for (std::size_t kk = 0; kk < inner; kk += kTile) {{",
        f"{indent}    const std::size_t kmax = kk + kTile < inner ? kk + kTile : inner;",
        f"{indent}    const std::size_t kb = kmax - kk;",
        f"{indent}    for (std::size_t jj = 0; jj < cols; jj += kTile) {{",
        f"{indent}      const std::size_t jmax = jj + kTile < cols ? jj + kTile : cols;",
        f"{indent}      const std::size_t jb = jmax - jj;",
        f"{indent}      const double* b_tile = nullptr;",
        f"{indent}      std::size_t b_ld = cols;",
        f"{indent}      if (tb == 'T') {{",
        f"{indent}        for (std::size_t j = 0; j < jb; ++j) {{",
        f"{indent}          const double* bj = b + (jj + j) * inner + kk;",
        f"{indent}          for (std::size_t p = 0; p < kb; ++p) b_panel[p * jb + j] = bj[p];",
        f"{indent}        }}",
        f"{indent}        b_tile = b_panel;",
        f"{indent}        b_ld = jb;",
        f"{indent}      }} else {{",
        f"{indent}        b_tile = b + kk * cols + jj;",
        f"{indent}      }}",
        f"{indent}      for (std::size_t i = i0; i < i1; ++i) {{",
        f"{indent}        double* ci = c + i * cols + jj;",
        f"{indent}        for (std::size_t j = 0; j < jb; ++j) acc[j] = ci[j];",
        f"{indent}        if (ta == 'N') {{",
        f"{indent}          const double* ai = a + i * inner + kk;",
        f"{indent}          for (std::size_t p = 0; p < kb; ++p) {{",
        f"{indent}            const double av = (alpha == 1.0) ? ai[p] : (alpha * ai[p]);",
        f"{indent}            const double* bp = b_tile + p * b_ld;",
        f"{indent}            for (std::size_t j = 0; j < jb; ++j) acc[j] += av * bp[j];",
        f"{indent}          }}",
        f"{indent}        }} else {{",
        f"{indent}          for (std::size_t p = 0; p < kb; ++p) {{",
        f"{indent}            const double raw = a[(kk + p) * rows + i];",
        f"{indent}            const double av = (alpha == 1.0) ? raw : (alpha * raw);",
        f"{indent}            const double* bp = b_tile + p * b_ld;",
        f"{indent}            for (std::size_t j = 0; j < jb; ++j) acc[j] += av * bp[j];",
        f"{indent}          }}",
        f"{indent}        }}",
        f"{indent}        for (std::size_t j = 0; j < jb; ++j) ci[j] = acc[j];",
        f"{indent}      }}",
        f"{indent}    }}",
        f"{indent}  }}",
        f"{indent}}}",
        f"{indent}inline void dynamic_dgemm_seq(char ta, char tb, std::size_t rows, std::size_t cols,",
        f"{indent}                              std::size_t inner, double alpha, const double* a,",
        f"{indent}                              const double* b, double* c, double beta = 0.0) {{",
        f"{indent}  if (!rows || !cols) return;",
        f"{indent}  const std::size_t c_elems = dynamic_checked_mul(rows, cols);",
        f"{indent}  if (!inner) {{",
        f"{indent}    if (beta == 0.0) std::fill_n(c, c_elems, 0.0);",
        f"{indent}    else if (beta != 1.0) for (std::size_t idx = 0; idx < c_elems; ++idx) c[idx] *= beta;",
        f"{indent}    return;",
        f"{indent}  }}",
        f"{indent}  (void)dynamic_checked_mul(rows, inner);",
        f"{indent}  (void)dynamic_checked_mul(inner, cols);",
        "#if defined(GENERATIVEQC_BUILDING_LIBRARY) && defined(GENERATIVEQC_TENSOR_CPU_LINALG_HPP)",
        f"{indent}  ::generativeqc::tensor::cpu_gemm(ta, tb, rows, cols, inner, a, b, c, alpha, beta);",
        "#else",
        f"{indent}  constexpr std::size_t kRowTile = 64;",
        f"{indent}  for (std::size_t ii = 0; ii < rows; ii += kRowTile) {{",
        f"{indent}    const std::size_t imax = ii + kRowTile < rows ? ii + kRowTile : rows;",
        f"{indent}    dynamic_dgemm_tile(ta, tb, rows, cols, inner, alpha, beta, a, b, c, ii, imax);",
        f"{indent}  }}",
        "#endif",
        f"{indent}}}",
        f"{indent}inline void dynamic_dgemm(char ta, char tb, std::size_t rows, std::size_t cols,",
        f"{indent}                          std::size_t inner, double alpha, const double* a,",
        f"{indent}                          const double* b, double* c, double beta = 0.0) {{",
        f"{indent}  if (!rows || !cols) return;",
        f"{indent}  const std::size_t c_elems = dynamic_checked_mul(rows, cols);",
        f"{indent}  if (!inner) {{",
        f"{indent}    if (beta == 0.0) std::fill_n(c, c_elems, 0.0);",
        f"{indent}    else if (beta != 1.0) for (std::size_t idx = 0; idx < c_elems; ++idx) c[idx] *= beta;",
        f"{indent}    return;",
        f"{indent}  }}",
        f"{indent}  (void)dynamic_checked_mul(rows, inner);",
        f"{indent}  (void)dynamic_checked_mul(inner, cols);",
        "#if defined(GENERATIVEQC_BUILDING_LIBRARY) && defined(GENERATIVEQC_TENSOR_CPU_LINALG_HPP)",
        f"{indent}  ::generativeqc::tensor::cpu_gemm(ta, tb, rows, cols, inner, a, b, c, alpha, beta);",
        f"{indent}  return;",
        "#else",
        "#ifdef _OPENMP",
        f"{indent}  const double work = static_cast<double>(rows) * static_cast<double>(cols) * static_cast<double>(inner);",
        f"{indent}  if (rows >= 16 && work >= 262144.0) {{",
        f"{indent}    constexpr std::size_t kChunk = 16;",
        f"{indent}    const std::size_t blocks = (rows + kChunk - 1) / kChunk;",
        "#pragma omp parallel for schedule(static)",
        f"{indent}    for (std::size_t blk = 0; blk < blocks; ++blk) {{",
        f"{indent}      const std::size_t i0 = blk * kChunk;",
        f"{indent}      const std::size_t i1 = (i0 + kChunk < rows) ? (i0 + kChunk) : rows;",
        f"{indent}      dynamic_dgemm_tile(ta, tb, rows, cols, inner, alpha, beta, a, b, c, i0, i1);",
        f"{indent}    }}",
        f"{indent}    return;",
        f"{indent}  }}",
        "#endif",
        f"{indent}  dynamic_dgemm_seq(ta, tb, rows, cols, inner, alpha, a, b, c, beta);",
        "#endif",
        f"{indent}}}",
    ]


def cpu_linalg_include_guard() -> str:
    """Return header-scope prelude exposing ``cpu_gemm`` and shared DGEMM helpers once.

    Standalone compiler probes and owner tests compile generated headers
    without linking ``src/tensor/cpu_linalg.cpp`` (and without defining
    ``GENERATIVEQC_BUILDING_LIBRARY``), so the BLAS include stays inactive there
    while enabling OpenBLAS/MKL/Eigen dispatch across full ``libgenerativeqc``
    builds.  The shared ``generativeqc::tensor::dynamic_cpu_detail`` helpers are
    emitted once per translation unit (including when CUDA headers include a
    CPU header that exposes host functions under ``__CUDACC__``) so multi-function
    generated headers avoid duplicating the blocked DGEMM kernel.
    """
    return "\n".join(
        [
            "#include <algorithm>",
            "#include <cstddef>",
            "#include <limits>",
            "#include <stdexcept>",
            "#if defined(GENERATIVEQC_BUILDING_LIBRARY) && !defined(__CUDACC__)",
            '#include "tensor/cpu_linalg.hpp"',
            "#endif",
            "#ifndef GENERATIVEQC_NATIVE_DYNAMIC_CPU_HELPERS_DEFINED",
            "#define GENERATIVEQC_NATIVE_DYNAMIC_CPU_HELPERS_DEFINED 1",
            "namespace generativeqc::tensor::dynamic_cpu_detail {",
            *_shared_helper_definitions(""),
            "}  // namespace generativeqc::tensor::dynamic_cpu_detail",
            "#endif",
        ]
    )


def _group_extent(labels: tuple[int, ...], dims: dict[int, str]) -> str:
    """Return a checked symbolic product expression for a label group."""
    if not labels:
        return "1"
    if len(labels) == 1:
        return dims[labels[0]]
    return "checked_product({" + ",".join(dims[label] for label in labels) + "})"


def _classify_cpu_gemm(
    node: typing.Any,
) -> tuple[GemmContract, str, str, bool, bool, bool, bool] | None:
    """Classify a binary ``einsum`` for GEMM lowering.

    Returns ``(contract, ta, tb, pack_a, pack_b, swap_output, unpack_c)`` when
    ``node`` is a binary contraction with non-empty ``k_labels`` and at least
    one output/matrix axis (covering GEMM, batched GEMM, and GEMV).

    Uses :func:`match_direct_gemm` first so consistent intra-group label
    permutations and swapped outputs lower directly to zero-copy BLAS3 GEMMs
    without packing scratch buffers.
    """
    if node.op != "einsum" or len(node.inputs) != 2:
        return None
    g = gemm_contract(node)
    if g is None or not g.k_labels or (not g.m_labels and not g.n_labels):
        return None
    direct = match_direct_gemm(g, ignore_singletons=False, allow_swap=True)
    if direct is not None:
        if not direct.swapped:
            return g, direct.ta, direct.tb, False, False, False, False
        # _emit_cpu_einsum_gemm maps (ta, tb) -> eff_ta = flip(tb), eff_tb = flip(ta)
        # when swap_output=True; invert that mapping so eff_ta/eff_tb match direct.
        ta = "T" if direct.tb == "N" else "N"
        tb = "T" if direct.ta == "N" else "N"
        return g, ta, tb, False, False, True, False

    a_n = g.batch_labels + g.m_labels + g.k_labels
    a_t = g.batch_labels + g.k_labels + g.m_labels
    b_n = g.batch_labels + g.k_labels + g.n_labels
    b_t = g.batch_labels + g.n_labels + g.k_labels
    c_dir = g.batch_labels + g.m_labels + g.n_labels
    c_swap = g.batch_labels + g.n_labels + g.m_labels

    if g.a_labels == a_n:
        ta, pack_a = "N", False
    elif g.a_labels == a_t:
        ta, pack_a = "T", False
    else:
        ta, pack_a = "N", True

    if g.b_labels == b_n:
        tb, pack_b = "N", False
    elif g.b_labels == b_t:
        tb, pack_b = "T", False
    else:
        tb, pack_b = "N", True

    if g.output_labels == c_dir:
        swap_output, unpack_c = False, False
    elif g.output_labels == c_swap:
        swap_output, unpack_c = True, False
    else:
        swap_output, unpack_c = False, True

    return g, ta, tb, pack_a, pack_b, swap_output, unpack_c


def _local_helper_definitions(*, needs_gemm: bool) -> list[str]:
    """Derive local-scope zero-heap DGEMM lambdas from the single shared template."""
    lines: list[str] = []
    if not needs_gemm:
        return lines
    for line in _shared_helper_definitions("  "):
        if line.startswith("  inline std::size_t dynamic_checked_mul("):
            lines.append(
                line.replace(
                    "  inline std::size_t dynamic_checked_mul(",
                    "  auto dynamic_checked_mul = [](",
                    1,
                )
            )
        elif line.startswith("  inline void dynamic_dgemm_tile("):
            lines.append(
                line.replace(
                    "  inline void dynamic_dgemm_tile(",
                    "  auto dynamic_dgemm_tile = [](",
                    1,
                )
            )
        elif line.startswith("  inline void dynamic_dgemm_seq("):
            lines.append(
                line.replace(
                    "  inline void dynamic_dgemm_seq(",
                    "  auto dynamic_dgemm_seq = [&](",
                    1,
                )
            )
        elif line.startswith("  inline void dynamic_dgemm("):
            lines.append(
                line.replace(
                    "  inline void dynamic_dgemm(",
                    "  auto dynamic_dgemm = [&](",
                    1,
                )
            )
        elif line == "  }":
            lines.append("  };")
        else:
            lines.append(line)
    lines += [
        "  (void)dynamic_checked_mul;",
        "  (void)dynamic_dgemm_tile;",
        "  (void)dynamic_dgemm;",
        "  (void)dynamic_dgemm_seq;",
    ]
    return lines


def _emit_cpu_helpers(*, needs_gemm: bool) -> list[str]:
    """Bind header-shared DGEMM helpers or emit local fallbacks for standalone snippets."""
    if not needs_gemm:
        return []
    return [
        "#ifdef GENERATIVEQC_NATIVE_DYNAMIC_CPU_HELPERS_DEFINED",
        "  using ::generativeqc::tensor::dynamic_cpu_detail::dynamic_dgemm;",
        "  using ::generativeqc::tensor::dynamic_cpu_detail::dynamic_dgemm_seq;",
        "#else",
        *_local_helper_definitions(needs_gemm=True),
        "#endif",
    ]


def _label_stride_expr(
    target_labels: tuple[int, ...], label: int, dims: dict[int, str]
) -> str:
    """Return the row-major stride of ``label`` within ``target_labels``."""
    pos = target_labels.index(label)
    tail = target_labels[pos + 1 :]
    return "*".join(dims[lb] for lb in tail) if tail else "1"


def _emit_group_offset_expr(
    group_labels: tuple[int, ...],
    flat_var: str,
    targets: typing.Sequence[tuple[str, tuple[int, ...]]],
    dims: dict[int, str],
    indent: str,
    tag: str,
) -> list[str]:
    """Decode ``flat_var`` over ``group_labels`` into linear offsets for ``targets``."""
    if not group_labels:
        return [f"{indent}{dst}=0;" for dst, _ in targets]
    if len(group_labels) == 1:
        lb = group_labels[0]
        out_lines: list[str] = []
        for dst, target_labels in targets:
            s = _label_stride_expr(target_labels, lb, dims)
            out_lines.append(
                f"{indent}{dst}={flat_var};"
                if s == "1"
                else f"{indent}{dst}=({flat_var})*({s});"
            )
        return out_lines
    out_lines = [f"{indent}std::size_t {tag}rem={flat_var};"]
    for idx in reversed(range(len(group_labels))):
        lb = group_labels[idx]
        if idx == 0:
            out_lines.append(f"{indent}const std::size_t {tag}c{lb}={tag}rem;")
        else:
            d = dims[lb]
            out_lines.append(f"{indent}const std::size_t {tag}q{idx}={tag}rem/{d};")
            out_lines.append(
                f"{indent}const std::size_t {tag}c{lb}={tag}rem-{tag}q{idx}*{d};"
            )
            out_lines.append(f"{indent}{tag}rem={tag}q{idx};")
    for dst, target_labels in targets:
        terms = []
        for lb in group_labels:
            s = _label_stride_expr(target_labels, lb, dims)
            terms.append(f"{tag}c{lb}" if s == "1" else f"{tag}c{lb}*({s})")
        out_lines.append(f"{indent}{dst}={'+'.join(terms)};")
    return out_lines


def _emit_cpu_einsum_gemm(
    node: typing.Any,
    out: str,
    size: str,
    names: dict[int, str],
    classification: tuple[GemmContract, str, str, bool, bool, bool, bool],
    *,
    alpha_override: tuple[int, int] | None = None,
    beta: str = "0.0",
    check_finite: bool = True,
) -> list[str]:
    """Emit zero-heap direct, direct-swap, batched, or stack-tiled DGEMM for one einsum."""
    if beta not in ("0.0", "1.0"):
        raise ValueError(f"unsupported CPU einsum GEMM beta literal: {beta!r}")
    g, ta, tb, pack_a, pack_b, swap_output, unpack_c = classification
    if (pack_a or pack_b or unpack_c) and beta != "0.0":
        raise ValueError("stack-tiled CPU einsum GEMM only supports beta == '0.0'")
    dims = label_dims(node)
    a_name = names[node.inputs[0]._emit_index]
    b_name = names[node.inputs[1]._emit_index]
    alpha_pair = node.attrs["coefficient"] if alpha_override is None else alpha_override
    alpha = fraction_literal(alpha_pair)
    m_ext = _group_extent(g.m_labels, dims)
    n_ext = _group_extent(g.n_labels, dims)
    k_ext = _group_extent(g.k_labels, dims)
    batch_ext = _group_extent(g.batch_labels, dims) if g.batch_labels else "1"

    empty_k_lines = (
        [f"        std::fill_n({out},out_sz,0.0);"]
        if beta == "0.0"
        else ["        /* beta != 0 with dk == 0 preserves existing accumulator */"]
    )
    lines = [
        "  {",
        f"    const std::size_t out_sz={size};",
        "    if(out_sz){",
        f"      const std::size_t dm={m_ext};",
        f"      const std::size_t dn={n_ext};",
        f"      const std::size_t dk={k_ext};",
        *([f"      const std::size_t db={batch_ext};"] if g.batch_labels else []),
        "      if(!dk){",
        *empty_k_lines,
        "      }else{",
    ]

    if pack_a or pack_b or unpack_c:
        # Stack-tiled 32x32x32 micro-panel packing into DGEMM: ~24 KB on stack,
        # strictly zero dynamic heap allocations (`operator new` never called),
        # L1d-cache-resident panels, and OpenMP parallel across (batch, m_tile, n_tile).
        lines += [
            "        constexpr std::size_t kPT=32;",
            "        const std::size_t mt=(dm+kPT-1)/kPT;",
            "        const std::size_t nt=(dn+kPT-1)/kPT;",
            "        const std::size_t mnt=checked_product({mt,nt});",
            *(
                ["        const std::size_t total_tiles=checked_product({db,mnt});"]
                if g.batch_labels
                else ["        const std::size_t total_tiles=mnt;"]
            ),
            "        const double twork=static_cast<double>(dm)*static_cast<double>(dn)*static_cast<double>(dk)"
            + ("*static_cast<double>(db);" if g.batch_labels else ";"),
            "        int tile_err=0;",
            "        #ifdef _OPENMP",
            "        #pragma omp parallel for schedule(static) if (total_tiles>=2 && twork>=65536.0)",
            "        #endif",
            "        for(std::size_t tile=0;tile<total_tiles;++tile){",
            "          #ifdef _OPENMP",
            "          int failed=0;",
            "          #pragma omp atomic read",
            "          failed=tile_err;",
            "          if(failed) continue;",
            "          #endif",
            *(
                [
                    "          const std::size_t bi=tile/mnt;",
                    "          const std::size_t tile_mn=tile-bi*mnt;",
                ]
                if g.batch_labels
                else ["          const std::size_t tile_mn=tile;"]
            ),
            "          const std::size_t ti=tile_mn/nt;",
            "          const std::size_t tj=tile_mn-ti*nt;",
            "          const std::size_t tm0=ti*kPT;",
            "          const std::size_t tn0=tj*kPT;",
            "          const std::size_t bm=(tm0+kPT<dm)?kPT:(dm-tm0);",
            "          const std::size_t bn=(tn0+kPT<dn)?kPT:(dn-tn0);",
            "          std::size_t ab_off=0,bb_off=0,cb_off=0;",
            *(
                _emit_group_offset_expr(
                    g.batch_labels,
                    "bi",
                    [
                        ("ab_off", g.a_labels),
                        ("bb_off", g.b_labels),
                        ("cb_off", g.output_labels),
                    ],
                    dims,
                    "          ",
                    "pb_",
                )
                if g.batch_labels
                else []
            ),
            "          std::size_t am_off[kPT],cm_off[kPT],bn_off[kPT],cn_off[kPT];",
            "          for(std::size_t lm=0;lm<bm;++lm){",
            *_emit_group_offset_expr(
                g.m_labels,
                "tm0+lm",
                [("am_off[lm]", g.a_labels), ("cm_off[lm]", g.output_labels)],
                dims,
                "            ",
                "pm_",
            ),
            "          }",
            "          for(std::size_t ln=0;ln<bn;++ln){",
            *_emit_group_offset_expr(
                g.n_labels,
                "tn0+ln",
                [("bn_off[ln]", g.b_labels), ("cn_off[ln]", g.output_labels)],
                dims,
                "            ",
                "pn_",
            ),
            "          }",
            "          double a_tile[kPT*kPT],b_tile[kPT*kPT],c_tile[kPT*kPT];",
            "          try{",
            "            for(std::size_t tk0=0;tk0<dk;tk0+=kPT){",
            "              const std::size_t bk=(tk0+kPT<dk)?kPT:(dk-tk0);",
            "              std::size_t ak_off[kPT],bk_off[kPT];",
            "              for(std::size_t lk=0;lk<bk;++lk){",
            *_emit_group_offset_expr(
                g.k_labels,
                "tk0+lk",
                [("ak_off[lk]", g.a_labels), ("bk_off[lk]", g.b_labels)],
                dims,
                "                ",
                "pk_",
            ),
            "              }",
            "              for(std::size_t lm=0;lm<bm;++lm){",
            f"                const double* ap={a_name}+ab_off+am_off[lm];",
            "                double* dst=a_tile+lm*bk;",
            "                for(std::size_t lk=0;lk<bk;++lk) dst[lk]=ap[ak_off[lk]];",
            "              }",
            "              for(std::size_t lk=0;lk<bk;++lk){",
            f"                const double* bp={b_name}+bb_off+bk_off[lk];",
            "                double* dst=b_tile+lk*bn;",
            "                for(std::size_t ln=0;ln<bn;++ln) dst[ln]=bp[bn_off[ln]];",
            "              }",
            "              dynamic_dgemm_seq('N','N',bm,bn,bk,1.0,a_tile,b_tile,c_tile,tk0==0?0.0:1.0);",
            "            }",
            "          }catch(const std::length_error&){",
            "            #ifdef _OPENMP",
            "            #pragma omp atomic write",
            "            #endif",
            "            tile_err=1;",
            "            continue;",
            "          }catch(const std::invalid_argument&){",
            "            #ifdef _OPENMP",
            "            #pragma omp atomic write",
            "            #endif",
            "            tile_err=2;",
            "            continue;",
            "          }catch(...){",
            "            #ifdef _OPENMP",
            "            #pragma omp atomic write",
            "            #endif",
            "            tile_err=3;",
            "            continue;",
            "          }",
            "          for(std::size_t lm=0;lm<bm;++lm){",
            f"            double* cp={out}+cb_off+cm_off[lm];",
            "            const double* src=c_tile+lm*bn;",
            f"            for(std::size_t ln=0;ln<bn;++ln) cp[cn_off[ln]]=({alpha})*src[ln];",
            "          }",
            "        }",
            "        (void)twork;",
            '        if(tile_err==1) throw std::length_error("CPU tiled GEMM extent overflow");',
            '        if(tile_err==2) throw std::invalid_argument("CPU tiled GEMM invalid argument");',
            '        if(tile_err) throw std::runtime_error("CPU tiled GEMM failed");',
        ]
    else:
        if swap_output:
            eff_ta = "T" if tb == "N" else "N"
            eff_tb = "T" if ta == "N" else "N"
            eff_m, eff_n = "dn", "dm"
            eff_a, eff_b = b_name, a_name
            a_stride, b_stride = (
                "checked_product({dk,dn})",
                "checked_product({dm,dk})",
            )
        else:
            eff_ta, eff_tb = ta, tb
            eff_m, eff_n = "dm", "dn"
            eff_a, eff_b = a_name, b_name
            a_stride, b_stride = (
                "checked_product({dm,dk})",
                "checked_product({dk,dn})",
            )

        if g.batch_labels:
            lines += [
                f"        const std::size_t sa={a_stride};",
                f"        const std::size_t sb={b_stride};",
                "        const std::size_t sc=checked_product({dm,dn});",
                "        (void)checked_product({db,sa});",
                "        (void)checked_product({db,sb});",
                "        const double bwork=static_cast<double>(dm)*static_cast<double>(dn)*static_cast<double>(dk);",
                "        #ifdef _OPENMP",
                "        if(db>=2 && db*bwork>=65536.0){",
                "          int batch_err=0;",
                "          #pragma omp parallel for schedule(static)",
                "          for(std::size_t bi=0;bi<db;++bi){",
                "            int failed=0;",
                "            #pragma omp atomic read",
                "            failed=batch_err;",
                "            if(failed) continue;",
                "            try{",
                f"              dynamic_dgemm_seq('{eff_ta}','{eff_tb}',{eff_m},{eff_n},dk,{alpha},{eff_a}+bi*sa,{eff_b}+bi*sb,{out}+bi*sc,{beta});",
                "            }catch(const std::length_error&){",
                "              #pragma omp atomic write",
                "              batch_err=1;",
                "            }catch(const std::invalid_argument&){",
                "              #pragma omp atomic write",
                "              batch_err=2;",
                "            }catch(...){",
                "              #pragma omp atomic write",
                "              batch_err=3;",
                "            }",
                "          }",
                '          if(batch_err==1) throw std::length_error("CPU batched GEMM extent overflow");',
                '          if(batch_err==2) throw std::invalid_argument("CPU batched GEMM invalid argument");',
                '          if(batch_err) throw std::runtime_error("CPU batched GEMM failed");',
                "        }else{",
                "          for(std::size_t bi=0;bi<db;++bi){",
                f"            dynamic_dgemm_seq('{eff_ta}','{eff_tb}',{eff_m},{eff_n},dk,{alpha},{eff_a}+bi*sa,{eff_b}+bi*sb,{out}+bi*sc,{beta});",
                "          }",
                "        }",
                "        #else",
                "        (void)bwork;",
                "        for(std::size_t bi=0;bi<db;++bi){",
                f"          dynamic_dgemm_seq('{eff_ta}','{eff_tb}',{eff_m},{eff_n},dk,{alpha},{eff_a}+bi*sa,{eff_b}+bi*sb,{out}+bi*sc,{beta});",
                "        }",
                "        #endif",
            ]
        else:
            lines.append(
                f"        dynamic_dgemm('{eff_ta}','{eff_tb}',{eff_m},{eff_n},dk,{alpha},{eff_a},{eff_b},{out},{beta});"
            )

    lines.append("      }")
    if check_finite:
        lines += [
            "      int nonfinite=0;",
            "      #ifdef _OPENMP",
            "      #pragma omp parallel for schedule(static) reduction(|:nonfinite) if (out_sz>=32768)",
            "      #endif",
            "      for(std::size_t i=0;i<out_sz;++i){",
            f"        nonfinite|=!std::isfinite({out}[i])?1:0;",
            "      }",
            '      if(nonfinite) throw std::runtime_error("nonfinite RCCSD einsum");',
        ]
    lines += [
        "    }",
        "  }",
    ]
    return lines


def emit_cpu_node(
    node: typing.Any,
    number: int,
    names: dict[int, str],
    *,
    storage: str,
    use_gemm_helper: bool = False,
) -> list[str]:
    """Emit checked C++ loop/GEMM code for one dynamic-shape TensorIR node."""
    out = names[number]
    size = size_expr(node.spec)
    lines = [f"  double* {out}={storage};"]
    if node.op == "constant":
        val = runtime_constant(node)
        lines += [
            "  {",
            f"    const std::size_t n_elem={size};",
            "    #ifdef _OPENMP",
            "    #pragma omp parallel for schedule(static) if (n_elem>=16384)",
            "    #endif",
            f"    for(std::size_t flat=0;flat<n_elem;++flat){out}[flat]={val};",
            "  }",
        ]
    elif node.op == "add":
        terms = []
        for source, coefficient in zip(
            node.inputs, node.attrs["coefficients"], strict=True
        ):
            terms.append(
                f"{fraction_literal(coefficient)}*{names[source._emit_index]}[i]"
            )
        lines += [
            "  {",
            f"    const std::size_t n_elem={size};",
            "    int nonfinite=0;",
            "    #ifdef _OPENMP",
            "    #pragma omp parallel for schedule(static) reduction(|:nonfinite) if (n_elem>=32768)",
            "    #endif",
            "    for(std::size_t i=0;i<n_elem;++i){",
            f"      const double value={' + '.join(terms)};",
            f"      {out}[i]=value;",
            "      nonfinite|=!std::isfinite(value)?1:0;",
            "    }",
            '    if(nonfinite) throw std::runtime_error("nonfinite RCCSD add");',
            "  }",
        ]
    elif node.op == "reshape":
        source = node.inputs[0]
        lines += [
            f'  if({size_expr(source.spec)}!={size}) throw std::invalid_argument("runtime reshape size mismatch");',
            f"  if({size})std::copy_n({names[source._emit_index]},{size},{out});",
        ]
    elif node.op == "multiply":
        a, b = (names[x._emit_index] for x in node.inputs)
        lines += [
            "  {",
            f"    const std::size_t n_elem={size};",
            "    int nonfinite=0;",
            "    #ifdef _OPENMP",
            "    #pragma omp parallel for schedule(static) reduction(|:nonfinite) if (n_elem>=32768)",
            "    #endif",
            "    for(std::size_t i=0;i<n_elem;++i){",
            f"      const double value={a}[i]*{b}[i];",
            f"      {out}[i]=value;",
            "      nonfinite|=!std::isfinite(value)?1:0;",
            "    }",
            '    if(nonfinite) throw std::runtime_error("nonfinite RCCSD multiply");',
            "  }",
        ]
    elif node.op == "divide":
        a, b = (names[x._emit_index] for x in node.inputs)
        denominator = f"{b}[i]"
        if canonical_d2_consumer(node):
            denominator = (
                "(inputs.canonical_eps ? ::generativeqc::cc::generated::canonical_d2_at("
                f"i,o,v,inputs.canonical_eps,inputs.canonical_level_shift) : {denominator})"
            )
        lines += [
            "  {",
            f"    const std::size_t n_elem={size};",
            "    int zero_denom=0;",
            "    int nonfinite=0;",
            "    #ifdef _OPENMP",
            "    #pragma omp parallel for schedule(static) reduction(|:zero_denom,nonfinite) if (n_elem>=32768)",
            "    #endif",
            "    for(std::size_t i=0;i<n_elem;++i){",
            f"      const double denominator={denominator};",
            "      if(denominator==0.0){",
            "        zero_denom=1;",
            f"        {out}[i]=0.0;",
            "      }else{",
            f"        const double value={a}[i]/denominator;",
            f"        {out}[i]=value;",
            "        nonfinite|=!std::isfinite(value)?1:0;",
            "      }",
            "    }",
            '    if(zero_denom) throw std::runtime_error("zero RCCSD denominator");',
            '    if(nonfinite) throw std::runtime_error("nonfinite RCCSD divide");',
            "  }",
        ]
    elif node.op == "scaled_bilinear":
        args = [names[x._emit_index] for x in node.inputs]
        lines += [
            "  {",
            f"    const std::size_t n_elem={size};",
            "    int nonfinite=0;",
            "    #ifdef _OPENMP",
            "    #pragma omp parallel for schedule(static) reduction(|:nonfinite) if (n_elem>=32768)",
            "    #endif",
            "    for(std::size_t i=0;i<n_elem;++i){",
            "      double value=0.0;",
            f"      if(!generated_scaled_bilinear({','.join(f'{arg}[i]' for arg in args)},value)) nonfinite=1;",
            f"      {out}[i]=value;",
            "    }",
            '    if(nonfinite) throw std::runtime_error("nonfinite RCCSD scaled_bilinear");',
            "  }",
        ]
    elif node.op == "einsum":
        if use_gemm_helper:
            gemm_info = _classify_cpu_gemm(node)
            if gemm_info is not None:
                return lines + _emit_cpu_einsum_gemm(node, out, size, names, gemm_info)
        labels = node.attrs["labels"]
        output = tuple(node.attrs["output"])
        dims = label_dims(node)
        all_labels = sorted(dims)
        reduced = [label for label in all_labels if label not in output]
        # Fast vectorizable path for flat two-input scalar dot products.
        if (
            not output
            and len(node.inputs) == 2
            and tuple(labels[0]) == tuple(labels[1])
            and len(set(labels[0])) == len(labels[0])
        ):
            a_name = names[node.inputs[0]._emit_index]
            b_name = names[node.inputs[1]._emit_index]
            k_sz = size_expr(node.inputs[0].spec)
            lines += [
                "  {",
                f"    const std::size_t k_sz={k_sz};",
                "    double sum=0.0;",
                "    #ifdef _OPENMP",
                "    #pragma omp parallel for schedule(static) reduction(+:sum) if (k_sz>=32768)",
                "    #endif",
                f"    for(std::size_t i=0;i<k_sz;++i) sum+={a_name}[i]*{b_name}[i];",
                f"    const double value={fraction_literal(node.attrs['coefficient'])}*sum;",
                '    if(!std::isfinite(value)) throw std::runtime_error("nonfinite RCCSD einsum");',
                f"    {out}[0]=value;",
                "  }",
            ]
            return lines
        # General division-free nested loops over output axes, then reduced axes.
        factors = [
            f"{names[source._emit_index]}[{flat_index(tuple(source_labels), source.spec)}]"
            for source, source_labels in zip(node.inputs, labels, strict=True)
        ]
        if not output:
            lines += ["  {", "    double sum=0.0;"]
            indent = "    "
            for label in reduced:
                lines.append(
                    f"{indent}for(std::size_t l{label}=0;l{label}<{dims[label]};++l{label}){{"
                )
                indent += "  "
            lines.append(f"{indent}sum+={'*'.join(factors)};")
            for _ in reduced:
                indent = indent[:-2]
                lines.append(f"{indent}}}")
            lines += [
                f"    const double value={fraction_literal(node.attrs['coefficient'])}*sum;",
                '    if(!std::isfinite(value)) throw std::runtime_error("nonfinite RCCSD einsum");',
                f"    {out}[0]=value;",
                "  }",
            ]
        else:
            l0 = output[0]
            stride0 = (
                "*".join(dims[lb] for lb in output[1:]) if len(output) > 1 else "1"
            )
            lines += [
                "  {",
                f"    const std::size_t out_sz={size};",
                "    if(out_sz){",
                f"      const std::size_t stride0={stride0};",
                "      int nonfinite=0;",
                "      #ifdef _OPENMP",
                "      #pragma omp parallel for schedule(static) reduction(|:nonfinite) if (out_sz>=1024)",
                "      #endif",
                f"      for(std::size_t l{l0}=0;l{l0}<{dims[l0]};++l{l0}){{",
                f"        std::size_t flat=l{l0}*stride0;",
            ]
            indent = "        "
            for label in output[1:]:
                lines.append(
                    f"{indent}for(std::size_t l{label}=0;l{label}<{dims[label]};++l{label}){{"
                )
                indent += "  "
            if reduced:
                lines.append(f"{indent}double sum=0.0;")
                red_indent = indent
                for label in reduced:
                    lines.append(
                        f"{red_indent}for(std::size_t l{label}=0;l{label}<{dims[label]};++l{label}){{"
                    )
                    red_indent += "  "
                lines.append(f"{red_indent}sum+={'*'.join(factors)};")
                for _ in reduced:
                    red_indent = red_indent[:-2]
                    lines.append(f"{red_indent}}}")
                val_expr = f"{fraction_literal(node.attrs['coefficient'])}*sum"
            else:
                val_expr = f"{fraction_literal(node.attrs['coefficient'])}*({'*'.join(factors)})"
            lines += [
                f"{indent}const double value={val_expr};",
                f"{indent}{out}[flat++]=value;",
                f"{indent}nonfinite|=!std::isfinite(value)?1:0;",
            ]
            for _ in output[1:]:
                indent = indent[:-2]
                lines.append(f"{indent}}}")
            lines += [
                "      }",
                '      if(nonfinite) throw std::runtime_error("nonfinite RCCSD einsum");',
                "    }",
                "  }",
            ]
    elif node.op == "broadcast":
        source = node.inputs[0]
        src_name = names[source._emit_index]
        axes = tuple(node.attrs["axes"])
        rank = len(node.spec.indices)
        if rank == 0:
            lines.append(f"  {out}[0]={src_name}[0];")
        elif not axes:
            lines += [
                "  {",
                f"    const std::size_t out_sz={size};",
                "    if(out_sz){",
                f"      const double val={src_name}[0];",
                "      #ifdef _OPENMP",
                "      #pragma omp parallel for schedule(static) if (out_sz>=32768)",
                "      #endif",
                f"      for(std::size_t flat=0;flat<out_sz;++flat) {out}[flat]=val;",
                "    }",
                "  }",
            ]
        elif axes == tuple(range(rank - len(axes), rank)):
            # Trailing contiguous broadcast: repeat full source slab via std::copy_n.
            dims_list = [dim_expr(idx) for idx in node.spec.indices]
            outer_n = len(dims_list) - len(axes)
            outer_ext = (
                "1"
                if outer_n == 0
                else (
                    dims_list[0]
                    if outer_n == 1
                    else "checked_product({" + ",".join(dims_list[:outer_n]) + "})"
                )
            )
            inner_ext = size_expr(source.spec)
            lines += [
                "  {",
                f"    const std::size_t out_sz={size};",
                "    if(out_sz){",
                f"      const std::size_t b_outer={outer_ext};",
                f"      const std::size_t b_inner={inner_ext};",
                "      #ifdef _OPENMP",
                "      #pragma omp parallel for schedule(static) if (out_sz>=32768)",
                "      #endif",
                "      for(std::size_t bi=0;bi<b_outer;++bi){",
                f"        std::copy_n({src_name},b_inner,{out}+bi*b_inner);",
                "      }",
                "    }",
                "  }",
            ]
        elif axes == tuple(range(len(axes))):
            # Leading contiguous broadcast: fill contiguous inner block per source element.
            dims_list = [dim_expr(idx) for idx in node.spec.indices]
            tail_dims = dims_list[len(axes) :]
            inner_ext = (
                tail_dims[0]
                if len(tail_dims) == 1
                else "checked_product({" + ",".join(tail_dims) + "})"
            )
            outer_ext = size_expr(source.spec)
            lines += [
                "  {",
                f"    const std::size_t out_sz={size};",
                "    if(out_sz){",
                f"      const std::size_t b_outer={outer_ext};",
                f"      const std::size_t b_inner={inner_ext};",
                "      #ifdef _OPENMP",
                "      #pragma omp parallel for schedule(static) if (out_sz>=32768)",
                "      #endif",
                "      for(std::size_t bi=0;bi<b_outer;++bi){",
                f"        std::fill_n({out}+bi*b_inner,b_inner,{src_name}[bi]);",
                "      }",
                "    }",
                "  }",
            ]
        else:
            dims_list = [dim_expr(idx) for idx in node.spec.indices]
            stride0 = "*".join(dims_list[1:]) if rank > 1 else "1"
            coords = [f"c{axis}" for axis in range(rank)]
            source_index = flat_coords([coords[axis] for axis in axes], source.spec)
            lines += [
                "  {",
                f"    const std::size_t out_sz={size};",
                "    if(out_sz){",
                f"      const std::size_t stride0={stride0};",
                "      #ifdef _OPENMP",
                "      #pragma omp parallel for schedule(static) if (out_sz>=32768)",
                "      #endif",
                f"      for(std::size_t c0=0;c0<{dims_list[0]};++c0){{",
                "        std::size_t flat=c0*stride0;",
            ]
            indent = "        "
            for axis in range(1, rank):
                lines.append(
                    f"{indent}for(std::size_t c{axis}=0;c{axis}<{dims_list[axis]};++c{axis}){{"
                )
                indent += "  "
            lines.append(f"{indent}{out}[flat++]={src_name}[{source_index}];")
            for _ in range(1, rank):
                indent = indent[:-2]
                lines.append(f"{indent}}}")
            lines += [
                "      }",
                "    }",
                "  }",
            ]
    elif node.op == "reduce":
        source = node.inputs[0]
        src_name = names[source._emit_index]
        reduced_axes = tuple(sorted(set(node.attrs["axes"])))
        reduced = set(reduced_axes)
        rank = len(source.spec.indices)
        if rank == 0:
            lines.append(f"  {out}[0]={src_name}[0];")
        elif len(reduced) == rank:
            # Full reduction to scalar: OpenMP linear reduction sweep.
            src_sz_expr = size_expr(source.spec)
            lines += [
                "  {",
                f"    const std::size_t r_sz={src_sz_expr};",
                "    double sum=0.0;",
                "    #ifdef _OPENMP",
                "    #pragma omp parallel for schedule(static) reduction(+:sum) if (r_sz>=32768)",
                "    #endif",
                f"    for(std::size_t flat=0;flat<r_sz;++flat) sum+={src_name}[flat];",
                f"    {out}[0]=sum;",
                "  }",
            ]
        elif not reduced:
            lines += [
                "  {",
                f"    const std::size_t out_sz={size};",
                f"    if(out_sz) std::copy_n({src_name},out_sz,{out});",
                "  }",
            ]
        elif reduced_axes == tuple(range(rank - len(reduced_axes), rank)):
            # Trailing contiguous reduction: OpenMP over outer rows, register accumulator.
            dims_list = [dim_expr(idx) for idx in source.spec.indices]
            red_dims = dims_list[rank - len(reduced_axes) :]
            inner_ext = (
                red_dims[0]
                if len(red_dims) == 1
                else "checked_product({" + ",".join(red_dims) + "})"
            )
            lines += [
                "  {",
                f"    const std::size_t out_sz={size};",
                "    if(out_sz){",
                f"      const std::size_t r_inner={inner_ext};",
                "      if(!r_inner){",
                f"        std::fill_n({out},out_sz,0.0);",
                "      }else{",
                "        #ifdef _OPENMP",
                "        const std::size_t r_work=checked_product({out_sz,r_inner});",
                "        #pragma omp parallel for schedule(static) if (r_work>=32768)",
                "        #endif",
                "        for(std::size_t oi=0;oi<out_sz;++oi){",
                f"          const double* row={src_name}+oi*r_inner;",
                "          double sum=0.0;",
                "          for(std::size_t ri=0;ri<r_inner;++ri) sum+=row[ri];",
                f"          {out}[oi]=sum;",
                "        }",
                "      }",
                "    }",
                "  }",
            ]
        elif reduced_axes == tuple(range(len(reduced_axes))):
            # Leading contiguous reduction: 256-wide column-tiled accumulation.
            dims_list = [dim_expr(idx) for idx in source.spec.indices]
            red_dims = dims_list[: len(reduced_axes)]
            red_ext = (
                red_dims[0]
                if len(red_dims) == 1
                else "checked_product({" + ",".join(red_dims) + "})"
            )
            lines += [
                "  {",
                f"    const std::size_t out_sz={size};",
                "    if(out_sz){",
                f"      const std::size_t r_outer={red_ext};",
                "      if(!r_outer){",
                f"        std::fill_n({out},out_sz,0.0);",
                "      }else{",
                "        constexpr std::size_t kColTile=256;",
                "        const std::size_t col_tiles=(out_sz+kColTile-1)/kColTile;",
                "        #ifdef _OPENMP",
                "        const std::size_t r_work=checked_product({r_outer,out_sz});",
                "        #pragma omp parallel for schedule(static) if (col_tiles>=2 && r_work>=32768)",
                "        #endif",
                "        for(std::size_t ct=0;ct<col_tiles;++ct){",
                "          const std::size_t c0=ct*kColTile;",
                "          const std::size_t cn=(c0+kColTile<out_sz)?kColTile:(out_sz-c0);",
                "          double acc[kColTile];",
                "          for(std::size_t j=0;j<cn;++j) acc[j]=0.0;",
                "          for(std::size_t ri=0;ri<r_outer;++ri){",
                f"            const double* row={src_name}+ri*out_sz+c0;",
                "            for(std::size_t j=0;j<cn;++j) acc[j]+=row[j];",
                "          }",
                f"          for(std::size_t j=0;j<cn;++j) {out}[c0+j]=acc[j];",
                "        }",
                "      }",
                "    }",
                "  }",
            ]
        else:
            # General partial reduction: OpenMP over outermost kept axis,
            # register accumulation over reduced axes.
            dims_list = [dim_expr(idx) for idx in source.spec.indices]
            kept_axes = [ax for ax in range(rank) if ax not in reduced]
            out_dims = [dims_list[ax] for ax in kept_axes]
            stride0 = "*".join(out_dims[1:]) if len(out_dims) > 1 else "1"
            src_coords = [f"c{ax}" for ax in range(rank)]
            src_idx = flat_coords(src_coords, source.spec)
            src_sz_expr = size_expr(source.spec)
            lines += [
                "  {",
                f"    const std::size_t out_sz={size};",
                "    if(out_sz){",
                f"      const std::size_t src_sz={src_sz_expr};",
                "      if(!src_sz){",
                f"        std::fill_n({out},out_sz,0.0);",
                "      }else{",
                f"        const std::size_t stride0={stride0};",
                "        #ifdef _OPENMP",
                "        #pragma omp parallel for schedule(static) if (src_sz>=32768)",
                "        #endif",
                f"        for(std::size_t c{kept_axes[0]}=0;c{kept_axes[0]}<{dims_list[kept_axes[0]]};++c{kept_axes[0]}){{",
                f"          std::size_t flat=c{kept_axes[0]}*stride0;",
            ]
            indent = "          "
            for ax in kept_axes[1:]:
                lines.append(
                    f"{indent}for(std::size_t c{ax}=0;c{ax}<{dims_list[ax]};++c{ax}){{"
                )
                indent += "  "
            lines.append(f"{indent}double sum=0.0;")
            red_indent = indent
            for ax in reduced_axes:
                lines.append(
                    f"{red_indent}for(std::size_t c{ax}=0;c{ax}<{dims_list[ax]};++c{ax}){{"
                )
                red_indent += "  "
            lines.append(f"{red_indent}sum+={src_name}[{src_idx}];")
            for _ in reduced_axes:
                red_indent = red_indent[:-2]
                lines.append(f"{red_indent}}}")
            lines.append(f"{indent}{out}[flat++]=sum;")
            for _ in kept_axes[1:]:
                indent = indent[:-2]
                lines.append(f"{indent}}}")
            lines += [
                "        }",
                "      }",
                "    }",
                "  }",
            ]
    elif node.op == "runtime_indexed_select":
        source = node.inputs[0]
        src_name = names[source._emit_index]
        maps = node.inputs[1:]
        axes = tuple(node.attrs["axes"])
        selected = dict(zip(axes, maps, strict=True))
        out_dims = [dim_expr(idx) for idx in node.spec.indices]
        tail_dims = out_dims[1:]
        inner_ext = (
            "1"
            if not tail_dims
            else (
                tail_dims[0]
                if len(tail_dims) == 1
                else "checked_product({" + ",".join(tail_dims) + "})"
            )
        )
        unselected_src_axes = [
            ax for ax in range(len(source.spec.indices)) if ax not in selected
        ]
        tail_contiguous = unselected_src_axes == list(
            range(len(source.spec.indices) - len(tail_dims), len(source.spec.indices))
        )
        lines += [
            "  {",
            f"    const std::size_t out_sz={size};",
            "    if(out_sz){",
            f"      const std::size_t d0={out_dims[0]};",
            *([f"      const std::size_t inner_sz={inner_ext};"] if tail_dims else []),
            "      int oob=0;",
            "      #ifdef _OPENMP",
            "      #pragma omp parallel for schedule(static) reduction(|:oob) if (out_sz>=32768)",
            "      #endif",
            "      for(std::size_t c0=0;c0<d0;++c0){",
        ]
        for axis in sorted(selected):
            map_name = names[selected[axis]._emit_index]
            dim = dim_expr(source.spec.indices[axis])
            lines.append(f"        const auto m{axis}={map_name}[c0];")
            lines.append(
                f"        if(m{axis}<0||static_cast<std::size_t>(m{axis})>={dim}){{oob=1;continue;}}"
            )
        if not tail_dims:
            src_coords = [
                f"static_cast<std::size_t>(m{ax})"
                for ax in range(len(source.spec.indices))
            ]
            src_idx = flat_coords(src_coords, source.spec)
            lines.append(f"        {out}[c0]={src_name}[{src_idx}];")
        elif tail_contiguous:
            base_coords = [
                f"static_cast<std::size_t>(m{ax})" if ax in selected else "0"
                for ax in range(len(source.spec.indices))
            ]
            src_base = flat_coords(base_coords, source.spec)
            lines.append(
                f"        std::copy_n({src_name}+({src_base}),inner_sz,{out}+c0*inner_sz);"
            )
        else:
            lines.append("        std::size_t dst_off=c0*inner_sz;")
            ind = "        "
            for t_idx, t_dim in enumerate(tail_dims):
                lines.append(
                    f"{ind}for(std::size_t tc{t_idx}=0;tc{t_idx}<{t_dim};++tc{t_idx}){{"
                )
                ind += "  "
            tail_iter = iter(f"tc{t_idx}" for t_idx in range(len(tail_dims)))
            src_coords = [
                f"static_cast<std::size_t>(m{ax})"
                if ax in selected
                else next(tail_iter)
                for ax in range(len(source.spec.indices))
            ]
            src_idx = flat_coords(src_coords, source.spec)
            lines.append(f"{ind}{out}[dst_off++]={src_name}[{src_idx}];")
            for _ in tail_dims:
                ind = ind[:-2]
                lines.append(f"{ind}}}")
        lines += [
            "      }",
            '      if(oob) throw std::runtime_error("runtime triples index out of bounds");',
            "    }",
            "  }",
        ]
    elif node.op == "runtime_indexed_scatter_add":
        source = node.inputs[0]
        src_name = names[source._emit_index]
        maps = node.inputs[1:]
        axes = tuple(node.attrs["axes"])
        selected = dict(zip(axes, maps, strict=True))
        source_size = size_expr(source.spec)
        src_dims = [dim_expr(idx) for idx in source.spec.indices]
        tail_dims = src_dims[1:]
        inner_ext = (
            "1"
            if not tail_dims
            else (
                tail_dims[0]
                if len(tail_dims) == 1
                else "checked_product({" + ",".join(tail_dims) + "})"
            )
        )
        unselected_dst_axes = [
            ax for ax in range(len(node.spec.indices)) if ax not in selected
        ]
        tail_contiguous = unselected_dst_axes == list(
            range(len(node.spec.indices) - len(tail_dims), len(node.spec.indices))
        )
        lines += [
            "  {",
            f"    const std::size_t out_sz={size};",
            f"    if(out_sz) std::fill_n({out},out_sz,0.0);",
            f"    const std::size_t src_sz={source_size};",
            "    if(src_sz){",
            f"      const std::size_t d0={src_dims[0]};",
            *([f"      const std::size_t inner_sz={inner_ext};"] if tail_dims else []),
            "      for(std::size_t c0=0;c0<d0;++c0){",
        ]
        for axis in sorted(selected):
            map_name = names[selected[axis]._emit_index]
            dim = dim_expr(node.spec.indices[axis])
            lines.append(f"        const auto m{axis}={map_name}[c0];")
            lines.append(
                f'        if(m{axis}<0||static_cast<std::size_t>(m{axis})>={dim}) throw std::runtime_error("runtime triples scatter index out of bounds");'
            )
        if not tail_dims:
            dst_coords = [
                f"static_cast<std::size_t>(m{ax})"
                for ax in range(len(node.spec.indices))
            ]
            dst_idx = flat_coords(dst_coords, node.spec)
            lines.append(f"        {out}[{dst_idx}]+={src_name}[c0];")
        elif tail_contiguous:
            base_coords = [
                f"static_cast<std::size_t>(m{ax})" if ax in selected else "0"
                for ax in range(len(node.spec.indices))
            ]
            dst_base = flat_coords(base_coords, node.spec)
            lines += [
                f"        double* dst_row={out}+({dst_base});",
                f"        const double* src_row={src_name}+c0*inner_sz;",
                "        for(std::size_t k=0;k<inner_sz;++k) dst_row[k]+=src_row[k];",
            ]
        else:
            lines.append("        std::size_t src_off=c0*inner_sz;")
            ind = "        "
            for t_idx, t_dim in enumerate(tail_dims):
                lines.append(
                    f"{ind}for(std::size_t tc{t_idx}=0;tc{t_idx}<{t_dim};++tc{t_idx}){{"
                )
                ind += "  "
            tail_iter = iter(f"tc{t_idx}" for t_idx in range(len(tail_dims)))
            dst_coords = [
                f"static_cast<std::size_t>(m{ax})"
                if ax in selected
                else next(tail_iter)
                for ax in range(len(node.spec.indices))
            ]
            dst_idx = flat_coords(dst_coords, node.spec)
            lines.append(f"{ind}{out}[{dst_idx}]+={src_name}[src_off++];")
            for _ in tail_dims:
                ind = ind[:-2]
                lines.append(f"{ind}}}")
        lines += [
            "      }",
            "    }",
            "  }",
        ]
    elif node.op == "slice":
        source = node.inputs[0]
        src_name = names[source._emit_index]
        ranges = tuple(node.attrs["ranges"])
        rank = len(node.spec.indices)
        if rank == 0:
            lines += [
                f"  const double value={src_name}[0];",
                '  if(!std::isfinite(value)) throw std::runtime_error("nonfinite RCCSD slice");',
                f"  {out}[0]=value;",
            ]
        else:
            dims_list = [dim_expr(idx) for idx in node.spec.indices]
            src_dims_list = [dim_expr(idx) for idx in source.spec.indices]
            # Find maximal trailing contiguous suffix where output and source extents match
            # and start offset is 0 (full trailing slab copy).
            full_tail = 0
            for ax in reversed(range(rank)):
                if ranges[ax][0] == 0 and dims_list[ax] == src_dims_list[ax]:
                    full_tail += 1
                else:
                    break
            if full_tail == rank:
                lines += [
                    "  {",
                    f"    const std::size_t out_sz={size};",
                    "    if(out_sz){",
                    "      int nonfinite=0;",
                    "      #ifdef _OPENMP",
                    "      #pragma omp parallel for schedule(static) reduction(|:nonfinite) if (out_sz>=32768)",
                    "      #endif",
                    "      for(std::size_t i=0;i<out_sz;++i){",
                    f"        const double value={src_name}[i];",
                    f"        {out}[i]=value;",
                    "        nonfinite|=!std::isfinite(value)?1:0;",
                    "      }",
                    '      if(nonfinite) throw std::runtime_error("nonfinite RCCSD slice");',
                    "    }",
                    "  }",
                ]
            elif full_tail >= 1:
                outer_rank = rank - full_tail
                inner_dims = dims_list[outer_rank:]
                inner_ext = (
                    inner_dims[0]
                    if len(inner_dims) == 1
                    else "checked_product({" + ",".join(inner_dims) + "})"
                )
                outer_stride0 = (
                    "*".join(dims_list[1:outer_rank]) if outer_rank > 1 else "1"
                )
                coords = [
                    f"(c{ax}+{runtime_bound(ranges[ax][0], source.spec.indices[ax])})"
                    for ax in range(outer_rank)
                ] + ["0"] * full_tail
                src_base_expr = flat_coords(coords, source.spec)
                lines += [
                    "  {",
                    f"    const std::size_t out_sz={size};",
                    "    if(out_sz){",
                    f"      const std::size_t inner_sz={inner_ext};",
                    f"      const std::size_t ostride0=checked_product({{{outer_stride0},inner_sz}});",
                    "      int nonfinite=0;",
                    "      #ifdef _OPENMP",
                    "      #pragma omp parallel for schedule(static) reduction(|:nonfinite) if (out_sz>=32768)",
                    "      #endif",
                    f"      for(std::size_t c0=0;c0<{dims_list[0]};++c0){{",
                    "        std::size_t dst_off=c0*ostride0;",
                ]
                indent = "        "
                for ax in range(1, outer_rank):
                    lines.append(
                        f"{indent}for(std::size_t c{ax}=0;c{ax}<{dims_list[ax]};++c{ax}){{"
                    )
                    indent += "  "
                lines += [
                    f"{indent}const double* s_row={src_name}+({src_base_expr});",
                    f"{indent}double* d_row={out}+dst_off;",
                    f"{indent}for(std::size_t k=0;k<inner_sz;++k){{",
                    f"{indent}  const double value=s_row[k];",
                    f"{indent}  d_row[k]=value;",
                    f"{indent}  nonfinite|=!std::isfinite(value)?1:0;",
                    f"{indent}}}",
                    f"{indent}dst_off+=inner_sz;",
                ]
                for _ in range(1, outer_rank):
                    indent = indent[:-2]
                    lines.append(f"{indent}}}")
                lines += [
                    "      }",
                    '      if(nonfinite) throw std::runtime_error("nonfinite RCCSD slice");',
                    "    }",
                    "  }",
                ]
            else:
                stride0 = "*".join(dims_list[1:]) if rank > 1 else "1"
                coords = [
                    f"(c{axis}+{runtime_bound(ranges[axis][0], source.spec.indices[axis])})"
                    for axis in range(rank)
                ]
                source_index = flat_coords(coords, source.spec)
                lines += [
                    "  {",
                    f"    const std::size_t out_sz={size};",
                    "    if(out_sz){",
                    f"      const std::size_t stride0={stride0};",
                    "      int nonfinite=0;",
                    "      #ifdef _OPENMP",
                    "      #pragma omp parallel for schedule(static) reduction(|:nonfinite) if (out_sz>=32768)",
                    "      #endif",
                    f"      for(std::size_t c0=0;c0<{dims_list[0]};++c0){{",
                    "        std::size_t flat=c0*stride0;",
                ]
                indent = "        "
                for axis in range(1, rank):
                    lines.append(
                        f"{indent}for(std::size_t c{axis}=0;c{axis}<{dims_list[axis]};++c{axis}){{"
                    )
                    indent += "  "
                lines += [
                    f"{indent}const double value={src_name}[{source_index}];",
                    f"{indent}{out}[flat++]=value;",
                    f"{indent}nonfinite|=!std::isfinite(value)?1:0;",
                ]
                for _ in range(1, rank):
                    indent = indent[:-2]
                    lines.append(f"{indent}}}")
                lines += [
                    "      }",
                    '      if(nonfinite) throw std::runtime_error("nonfinite RCCSD slice");',
                    "    }",
                    "  }",
                ]
    elif node.op == "scatter_add":
        source = node.inputs[0]
        src_name = names[source._emit_index]
        axis = node.attrs["axis"]
        positions = tuple(node.attrs["positions"])
        if not positions or positions != tuple(range(positions[0], positions[-1] + 1)):
            raise ValueError("runtime RCCSD scatter requires contiguous positions")
        offset = runtime_bound(positions[0], node.spec.indices[axis])
        rank = len(source.spec.indices)
        lines += [
            "  {",
            f"    const std::size_t out_sz={size};",
            "    if(out_sz){",
            "      #ifdef _OPENMP",
            "      #pragma omp parallel for schedule(static) if (out_sz>=32768)",
            "      #endif",
            f"      for(std::size_t i=0;i<out_sz;++i) {out}[i]=0.0;",
            "    }",
            "  }",
        ]
        if rank == 0:
            lines.append(f"  {out}[0]+={src_name}[0];")
        else:
            # Contiguous positions along `axis` map disjoint source slabs onto
            # disjoint target slabs, enabling OpenMP + std::copy_n.
            src_dims = [dim_expr(idx) for idx in source.spec.indices]
            dst_dims = [dim_expr(idx) for idx in node.spec.indices]
            outer_dims = src_dims[:axis]
            slab_dims = src_dims[axis:]
            outer_ext = (
                "1"
                if not outer_dims
                else (
                    outer_dims[0]
                    if len(outer_dims) == 1
                    else "checked_product({" + ",".join(outer_dims) + "})"
                )
            )
            slab_ext = (
                slab_dims[0]
                if len(slab_dims) == 1
                else "checked_product({" + ",".join(slab_dims) + "})"
            )
            tail_dims = dst_dims[axis + 1 :]
            tail_ext = (
                "1"
                if not tail_dims
                else (
                    tail_dims[0]
                    if len(tail_dims) == 1
                    else "checked_product({" + ",".join(tail_dims) + "})"
                )
            )
            dst_stride_outer = (
                dst_dims[axis]
                if not tail_dims
                else f"checked_product({{{dst_dims[axis]},{tail_ext}}})"
            )
            src_sz_expr = size_expr(source.spec)
            lines += [
                "  {",
                f"    const std::size_t src_sz={src_sz_expr};",
                "    if(src_sz){",
                f"      const std::size_t s_outer={outer_ext};",
                f"      const std::size_t s_slab={slab_ext};",
                f"      const std::size_t d_stride={dst_stride_outer};",
                f"      const std::size_t d_off=checked_product({{{offset},{tail_ext}}});",
                "      #ifdef _OPENMP",
                "      #pragma omp parallel for schedule(static) if (src_sz>=32768)",
                "      #endif",
                "      for(std::size_t oi=0;oi<s_outer;++oi){",
                f"        std::copy_n({src_name}+oi*s_slab,s_slab,{out}+oi*d_stride+d_off);",
                "      }",
                "    }",
                "  }",
            ]
    elif node.op == "transpose":
        source = node.inputs[0]
        src_name = names[source._emit_index]
        rank = len(node.spec.indices)
        axes = tuple(node.attrs["axes"])
        if len(axes) != rank or sorted(axes) != list(range(rank)):
            raise ValueError("invalid native RCCSD transpose permutation")
        if rank == 0:
            lines += [
                f"  const double value={src_name}[0];",
                '  if(!std::isfinite(value)) throw std::runtime_error("nonfinite RCCSD transpose");',
                f"  {out}[0]=value;",
            ]
        else:
            dims_list = [dim_expr(idx) for idx in node.spec.indices]

            def _combine_sym(run: typing.Sequence[str]) -> str:
                return (
                    run[0]
                    if len(run) == 1
                    else "checked_product({" + ",".join(run) + "})"
                )

            c_dims, c_axes = coalesce_symbolic_transpose(
                dims_list, axes, combine=_combine_sym
            )
            c_rank = len(c_axes)
            if c_rank == 1:
                lines += [
                    "  {",
                    f"    const std::size_t out_sz={size};",
                    "    if(out_sz){",
                    "      int nonfinite=0;",
                    "      #ifdef _OPENMP",
                    "      #pragma omp parallel for schedule(static) reduction(|:nonfinite) if (out_sz>=32768)",
                    "      #endif",
                    "      for(std::size_t i=0;i<out_sz;++i){",
                    f"        const double value={src_name}[i];",
                    f"        {out}[i]=value;",
                    "        nonfinite|=!std::isfinite(value)?1:0;",
                    "      }",
                    '      if(nonfinite) throw std::runtime_error("nonfinite RCCSD transpose");',
                    "    }",
                    "  }",
                ]
            elif (c_rank == 2 and c_axes == [1, 0]) or (
                c_rank == 3 and c_axes == [0, 2, 1]
            ):
                # 16x16 cache-blocked tiled transpose (2D or batched 3D).
                is_batched = c_rank == 3
                b_expr = c_dims[0] if is_batched else "1"
                m_expr = c_dims[1] if is_batched else c_dims[0]
                n_expr = c_dims[2] if is_batched else c_dims[1]
                lines += [
                    "  {",
                    f"    const std::size_t out_sz={size};",
                    "    if(out_sz){",
                    f"      const std::size_t tb={b_expr};",
                    f"      const std::size_t tm={m_expr};",
                    f"      const std::size_t tn={n_expr};",
                    "      const std::size_t mat_sz=checked_product({tm,tn});",
                    "      constexpr std::size_t kTrTile=16;",
                    "      const std::size_t mt=(tm+kTrTile-1)/kTrTile;",
                    "      const std::size_t nt=(tn+kTrTile-1)/kTrTile;",
                    "      const std::size_t mnt=checked_product({mt,nt});",
                    "      const std::size_t total_tiles=checked_product({tb,mnt});",
                    "      int nonfinite=0;",
                    "      #ifdef _OPENMP",
                    "      #pragma omp parallel for schedule(static) reduction(|:nonfinite) if (out_sz>=32768)",
                    "      #endif",
                    "      for(std::size_t tile=0;tile<total_tiles;++tile){",
                    "        const std::size_t bi=tile/mnt;",
                    "        const std::size_t rem=tile-bi*mnt;",
                    "        const std::size_t ti=rem/nt;",
                    "        const std::size_t tj=rem-ti*nt;",
                    "        const std::size_t i0=ti*kTrTile;",
                    "        const std::size_t j0=tj*kTrTile;",
                    "        const std::size_t i1=(i0+kTrTile<tm)?(i0+kTrTile):tm;",
                    "        const std::size_t j1=(j0+kTrTile<tn)?(j0+kTrTile):tn;",
                    f"        const double* s_mat={src_name}+bi*mat_sz;",
                    f"        double* d_mat={out}+bi*mat_sz;",
                    "        for(std::size_t i=i0;i<i1;++i){",
                    "          double* d_row=d_mat+i*tn;",
                    "          for(std::size_t j=j0;j<j1;++j){",
                    "            const double value=s_mat[j*tm+i];",
                    "            d_row[j]=value;",
                    "            nonfinite|=!std::isfinite(value)?1:0;",
                    "          }",
                    "        }",
                    "      }",
                    '      if(nonfinite) throw std::runtime_error("nonfinite RCCSD transpose");',
                    "    }",
                    "  }",
                ]
            elif c_axes[-1] == c_rank - 1:
                # Innermost-contiguous coalesced slab transpose: stream contiguous slabs.
                outer_rank = c_rank - 1
                dim_decls = [
                    f"      const std::size_t cg{g}={c_dims[g]};" for g in range(c_rank)
                ]
                src_group_dims = [""] * c_rank
                for out_ax, src_ax in enumerate(c_axes):
                    src_group_dims[src_ax] = f"cg{out_ax}"
                src_coords = [""] * c_rank
                for out_ax, src_ax in enumerate(c_axes):
                    src_coords[src_ax] = "0" if out_ax == outer_rank else f"c{out_ax}"
                src_base_expr = src_coords[0]
                for coord, sdim in zip(src_coords[1:], src_group_dims[1:], strict=True):
                    src_base_expr = f"({src_base_expr}*{sdim}+{coord})"
                dst_stride0 = "*".join(f"cg{g}" for g in range(1, c_rank))
                lines += [
                    "  {",
                    f"    const std::size_t out_sz={size};",
                    "    if(out_sz){",
                    *dim_decls,
                    f"      const std::size_t inner_sz=cg{outer_rank};",
                    f"      const std::size_t stride0={dst_stride0};",
                    "      int nonfinite=0;",
                    "      #ifdef _OPENMP",
                    "      #pragma omp parallel for schedule(static) reduction(|:nonfinite) if (out_sz>=32768)",
                    "      #endif",
                    "      for(std::size_t c0=0;c0<cg0;++c0){",
                    "        std::size_t dst_off=c0*stride0;",
                ]
                indent = "        "
                for ax in range(1, outer_rank):
                    lines.append(
                        f"{indent}for(std::size_t c{ax}=0;c{ax}<cg{ax};++c{ax}){{"
                    )
                    indent += "  "
                lines += [
                    f"{indent}const double* s_row={src_name}+({src_base_expr});",
                    f"{indent}double* d_row={out}+dst_off;",
                    f"{indent}for(std::size_t k=0;k<inner_sz;++k){{",
                    f"{indent}  const double value=s_row[k];",
                    f"{indent}  d_row[k]=value;",
                    f"{indent}  nonfinite|=!std::isfinite(value)?1:0;",
                    f"{indent}}}",
                    f"{indent}dst_off+=inner_sz;",
                ]
                for _ in range(1, outer_rank):
                    indent = indent[:-2]
                    lines.append(f"{indent}}}")
                lines += [
                    "      }",
                    '      if(nonfinite) throw std::runtime_error("nonfinite RCCSD transpose");',
                    "    }",
                    "  }",
                ]
            else:
                # General coalesced N-D transpose: hoisted group extents + division-free loops.
                dim_decls = [
                    f"      const std::size_t cg{g}={c_dims[g]};" for g in range(c_rank)
                ]
                src_group_dims = [""] * c_rank
                src_coords = [""] * c_rank
                for out_ax, src_ax in enumerate(c_axes):
                    src_group_dims[src_ax] = f"cg{out_ax}"
                    src_coords[src_ax] = f"c{out_ax}"
                index = src_coords[0]
                for coord, sdim in zip(src_coords[1:], src_group_dims[1:], strict=True):
                    index = f"({index}*{sdim}+{coord})"
                stride0 = "*".join(f"cg{g}" for g in range(1, c_rank))
                lines += [
                    "  {",
                    f"    const std::size_t out_sz={size};",
                    "    if(out_sz){",
                    *dim_decls,
                    f"      const std::size_t stride0={stride0};",
                    "      int nonfinite=0;",
                    "      #ifdef _OPENMP",
                    "      #pragma omp parallel for schedule(static) reduction(|:nonfinite) if (out_sz>=32768)",
                    "      #endif",
                    "      for(std::size_t c0=0;c0<cg0;++c0){",
                    "        std::size_t flat=c0*stride0;",
                ]
                indent = "        "
                for ax in range(1, c_rank):
                    lines.append(
                        f"{indent}for(std::size_t c{ax}=0;c{ax}<cg{ax};++c{ax}){{"
                    )
                    indent += "  "
                lines += [
                    f"{indent}const double value={src_name}[{index}];",
                    f"{indent}{out}[flat++]=value;",
                    f"{indent}nonfinite|=!std::isfinite(value)?1:0;",
                ]
                for _ in range(1, c_rank):
                    indent = indent[:-2]
                    lines.append(f"{indent}}}")
                lines += [
                    "      }",
                    '      if(nonfinite) throw std::runtime_error("nonfinite RCCSD transpose");',
                    "    }",
                    "  }",
                ]
    else:
        raise ValueError(f"unsupported native RCCSD CPU op {node.op}")
    return lines


def emit_cpu_function(
    program: Program,
    function_name: str,
    output_type: str,
    *,
    signature: str = "const Inputs& inputs",
    input_overrides: dict[str, str] | None = None,
    batch_dim: bool = False,
    output_fields: tuple[str, ...] | None = None,
    reuse_plan: IterationReusePlan | None = None,
    reuse_phase: typing.Literal["prepare", "dynamic"] | None = None,
    dimension_names: tuple[str, ...] = ("o", "v"),
) -> str:
    """Emit a complete runtime-shaped native CPU evaluator function."""
    dtypes = {node.spec.dtype for node in program.live_nodes} - {"int64"}
    if not dtypes <= {"float64"}:
        raise ValueError("native CPU schedules require uniform float64 storage")
    names = prepare_program_indices(program)
    if (reuse_plan is None) != (reuse_phase is None):
        raise ValueError("reuse emission requires both a plan and phase")
    retained = () if reuse_plan is None else reuse_plan.invariant_nodes
    retained_ids = {id(node) for node in retained}
    plan = arena_plan(program, retained_nodes=retained)
    input_overrides = {} if input_overrides is None else dict(input_overrides)
    dimensions = ",".join(f"std::size_t {name}" for name in dimension_names)
    if batch_dim:
        dimensions += ",std::size_t q"
    signature_names = [
        part.strip().split()[-1].lstrip("*&")
        for part in signature.split(",")
        if part.strip()
    ]
    nodes = execution_nodes(program)
    needs_gemm = False
    for node in nodes:
        if node.op == "input":
            continue
        selected = reuse_phase is None or (
            (id(node) in retained_ids) == (reuse_phase == "prepare")
        )
        if not selected:
            continue
        if _classify_cpu_gemm(node) is not None:
            needs_gemm = True
            break

    # Plan in-place beta != 0 direct-GEMM accumulation into `add` nodes.
    # A direct-GEMM producer whose sole consumer in the program is a later `add`
    # in the same phase (and whose inputs' arena slots remain unoverwritten
    # through the `add`, and disjoint from the `add`'s output slot) accumulates
    # directly into the `add` buffer with `beta=1.0`, eliminating temporary
    # matrix write-then-read sweeps while preserving exact arena slot contracts.
    output_ids = {id(val) for val in program.outputs.values()}
    consumer_counts: dict[int, int] = {}
    node_last_use: dict[int, int] = {}
    for number, node in enumerate(nodes):
        if id(node) in output_ids or id(node) in retained_ids:
            node_last_use[number] = len(nodes)
        for inp in node.inputs:
            idx = inp._emit_index
            consumer_counts[idx] = consumer_counts.get(idx, 0) + 1
            if number > node_last_use.get(idx, -1):
                node_last_use[idx] = number
    selected_flags = [
        node.op != "input"
        and (
            reuse_phase is None
            or ((id(node) in retained_ids) == (reuse_phase == "prepare"))
        )
        for node in nodes
    ]
    absorbed_gemms: set[int] = set()
    add_absorbed_plan: dict[
        int,
        list[
            tuple[
                int,
                tuple[int, int],
                tuple[GemmContract, str, str, bool, bool, bool, bool],
            ]
        ],
    ] = {}
    for add_idx, node in enumerate(nodes):
        if not selected_flags[add_idx] or node.op != "add":
            continue
        candidates: list[
            tuple[
                int,
                tuple[int, int],
                tuple[GemmContract, str, str, bool, bool, bool, bool],
            ]
        ] = []
        for inp, add_coeff in zip(node.inputs, node.attrs["coefficients"], strict=True):
            g_idx = inp._emit_index
            if (
                g_idx >= add_idx
                or not selected_flags[g_idx]
                or id(inp) in output_ids
                or id(inp) in retained_ids
                or consumer_counts.get(g_idx, 0) != 1
                or add_coeff[0] == 0
                or g_idx in absorbed_gemms
            ):
                continue
            cls = _classify_cpu_gemm(inp)
            if cls is None:
                continue
            _, _, _, pack_a, pack_b, _, unpack_c = cls
            if pack_a or pack_b or unpack_c:
                continue
            # Prove storage-plan-independent non-aliasing: every non-input GEMM
            # operand must remain live through at least `add_idx` in the IR
            # lifetime order so no valid arena plan (baseline or cross-size
            # reuse) can overwrite it in (g_idx, add_idx) or alias it with
            # `add_idx`'s output slot.
            if any(
                child.op != "input"
                and node_last_use.get(child._emit_index, -1) < add_idx
                for child in inp.inputs
            ):
                continue
            comb = Fraction(*add_coeff) * Fraction(*inp.attrs["coefficient"])
            candidates.append((g_idx, (comb.numerator, comb.denominator), cls))
        if candidates:
            add_absorbed_plan[add_idx] = candidates
            for g_idx, _, _ in candidates:
                absorbed_gemms.add(g_idx)

    used_slots = {
        plan.node_slots[number]
        for number, node in enumerate(nodes)
        if selected_flags[number] and number not in absorbed_gemms
    }

    lines = [
        f"inline {output_type} {function_name}({dimensions},{signature},double* arena,std::size_t arena_elements){{",
        *(f"  (void){name};" for name in dimension_names),
        *(["  (void)q;"] if batch_dim else []),
        *(f"  (void){name};" for name in signature_names),
        *(
            ["  [[maybe_unused]] const std::size_t n=checked_add(o,v);"]
            if dimension_names == ("o", "v")
            else []
        ),
        *(
            [occupied_pair_declaration(checked=True)]
            if uses_occupied_pairs(program)
            else []
        ),
        *_emit_cpu_helpers(needs_gemm=needs_gemm),
        "  std::size_t cursor=0;",
        "  auto allocate=[&](std::size_t count)->double*{",
        "    const auto next=checked_add(cursor,count);",
        '    if(next>arena_elements) throw std::length_error("RCCSD generated CPU arena is too small");',
        "    double* result=arena+cursor; cursor=next; return result;",
        "  };",
        *[
            f"  double* slot{slot}=allocate({size});"
            + ("" if slot in used_slots else f" (void)slot{slot};")
            for slot, size in enumerate(plan.sizes)
        ],
    ]
    for number, node in enumerate(nodes):
        if node.op == "input":
            input_name = node.attrs["name"]
            access = input_overrides.get(input_name)
            if access is None:
                access = default_input_access(input_name)
            ctype = "std::int64_t" if node.spec.dtype == "int64" else "double"
            lines.append(f"  const {ctype}* {names[number]}={access};")
        else:
            selected = selected_flags[number]
            if selected:
                if number in absorbed_gemms:
                    continue
                if number in add_absorbed_plan:
                    absorbed_list = add_absorbed_plan[number]
                    absorbed_ids = {g_idx for g_idx, _, _ in absorbed_list}
                    out = names[number]
                    out_size = size_expr(node.spec)
                    lines.append(f"  double* {out}=slot{plan.node_slots[number]};")
                    other_terms = [
                        f"{fraction_literal(coeff)}*{names[src._emit_index]}[i]"
                        for src, coeff in zip(
                            node.inputs, node.attrs["coefficients"], strict=True
                        )
                        if src._emit_index not in absorbed_ids
                    ]
                    if other_terms:
                        lines += [
                            "  {",
                            f"    const std::size_t n_elem={out_size};",
                            "    int nonfinite=0;",
                            "    #ifdef _OPENMP",
                            "    #pragma omp parallel for schedule(static) reduction(|:nonfinite) if (n_elem>=32768)",
                            "    #endif",
                            "    for(std::size_t i=0;i<n_elem;++i){",
                            f"      const double value={' + '.join(other_terms)};",
                            f"      {out}[i]=value;",
                            "      nonfinite|=!std::isfinite(value)?1:0;",
                            "    }",
                            '    if(nonfinite) throw std::runtime_error("nonfinite RCCSD add");',
                            "  }",
                        ]
                        first_beta = "1.0"
                    else:
                        first_beta = "0.0"
                    for pos_idx, (g_idx, comb_coeff, cls) in enumerate(absorbed_list):
                        beta_val = first_beta if pos_idx == 0 else "1.0"
                        lines += _emit_cpu_einsum_gemm(
                            nodes[g_idx],
                            out,
                            out_size,
                            names,
                            cls,
                            alpha_override=comb_coeff,
                            beta=beta_val,
                            check_finite=False,
                        )
                    lines += [
                        "  {",
                        f"    const std::size_t n_elem={out_size};",
                        "    int nonfinite=0;",
                        "    #ifdef _OPENMP",
                        "    #pragma omp parallel for schedule(static) reduction(|:nonfinite) if (n_elem>=32768)",
                        "    #endif",
                        "    for(std::size_t i=0;i<n_elem;++i){",
                        f"      nonfinite|=!std::isfinite({out}[i])?1:0;",
                        "    }",
                        '    if(nonfinite) throw std::runtime_error("nonfinite RCCSD add");',
                        "  }",
                    ]
                else:
                    lines += emit_cpu_node(
                        node,
                        number,
                        names,
                        storage=f"slot{plan.node_slots[number]}",
                        use_gemm_helper=True,
                    )
            elif reuse_phase == "dynamic":
                lines.append(
                    f"  const double* {names[number]}=slot{plan.node_slots[number]};"
                )
    if output_type == "void":
        lines.append("}")
        return "\n".join(lines)
    outputs = {
        key: names[typing.cast("typing.Any", value)._emit_index]
        for key, value in program.outputs.items()
    }
    returned = resolve_output_fields(
        output_type, outputs, output_fields=output_fields, cuda=False
    )
    lines.append("  return {" + ",".join(returned) + "};")
    lines.append("}")
    return "\n".join(lines)


def emit_independent_cpu(
    strict: Program,
    fast: Program,
    name: str,
    output_type: str,
    *,
    seeds: tuple[str, ...] = (),
) -> str:
    """Emit paired strict/reassociated CPU functions gated by arena admission."""
    signature = "const Inputs& inputs" + "".join(
        f",const double* {seed}" for seed in seeds
    )
    arguments = (
        "o,v,inputs," + "".join(f"{seed}," for seed in seeds) + "arena,arena_elements"
    )
    return "\n".join(
        [
            *[
                emit_cpu_function(
                    program,
                    f"run_{name}_{variant}_cpu",
                    output_type,
                    signature=signature,
                    input_overrides={seed: seed for seed in seeds},
                )
                for variant, program in (("strict", strict), ("reassociated", fast))
            ],
            (
                f"inline {output_type} run_{name}_cpu(std::size_t o,std::size_t v,{signature},"
                "double* arena,std::size_t arena_elements){"
                f"return {name}_uses_reassociation(o,v)?run_{name}_reassociated_cpu({arguments}):"
                f"run_{name}_strict_cpu({arguments});}}"
            ),
        ]
    )
