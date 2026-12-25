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

from .cuda_gemm import gemm_contract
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

if typing.TYPE_CHECKING:
    from .cuda_gemm import GemmContract
    from .iteration_reuse import IterationReusePlan
    from .program import Program


def _shared_helper_definitions(indent: str = "") -> list[str]:
    """Return shared ``DynScratch`` + DGEMM kernel definitions (header or local scope)."""
    return [
        f"{indent}struct DynScratch {{",
        f"{indent}  double* p = nullptr;",
        f"{indent}  std::size_t cap = 0;",
        f"{indent}  double* get(std::size_t count) {{",
        f"{indent}    if (count > cap) {{",
        f"{indent}      double* next = new double[count];",
        f"{indent}      delete[] p;",
        f"{indent}      p = next;",
        f"{indent}      cap = count;",
        f"{indent}    }}",
        f"{indent}    return count ? p : nullptr;",
        f"{indent}  }}",
        f"{indent}  ~DynScratch() {{ delete[] p; }}",
        f"{indent}  DynScratch() = default;",
        f"{indent}  DynScratch(const DynScratch&) = delete;",
        f"{indent}  DynScratch& operator=(const DynScratch&) = delete;",
        f"{indent}}};",
        f"{indent}inline std::size_t dynamic_checked_mul(std::size_t lhs, std::size_t rhs) {{",
        f"{indent}  if (lhs && rhs > std::numeric_limits<std::size_t>::max() / lhs)",
        f'{indent}    throw std::length_error("CPU GEMM buffer extent overflow");',
        f"{indent}  return lhs * rhs;",
        f"{indent}}}",
        f"{indent}inline void dynamic_dgemm_tile(char ta, std::size_t rows, std::size_t cols,",
        f"{indent}                               std::size_t inner, double alpha, const double* a,",
        f"{indent}                               const double* b_rm, double* c,",
        f"{indent}                               std::size_t i0, std::size_t i1) {{",
        f"{indent}  constexpr std::size_t kTile = 64;",
        f"{indent}  std::fill_n(c + i0 * cols, (i1 - i0) * cols, 0.0);",
        f"{indent}  double acc[kTile];",
        f"{indent}  for (std::size_t kk = 0; kk < inner; kk += kTile) {{",
        f"{indent}    const std::size_t kmax = kk + kTile < inner ? kk + kTile : inner;",
        f"{indent}    const std::size_t kb = kmax - kk;",
        f"{indent}    for (std::size_t jj = 0; jj < cols; jj += kTile) {{",
        f"{indent}      const std::size_t jmax = jj + kTile < cols ? jj + kTile : cols;",
        f"{indent}      const std::size_t jb = jmax - jj;",
        f"{indent}      for (std::size_t i = i0; i < i1; ++i) {{",
        f"{indent}        double* ci = c + i * cols + jj;",
        f"{indent}        for (std::size_t j = 0; j < jb; ++j) acc[j] = ci[j];",
        f"{indent}        if (ta == 'N') {{",
        f"{indent}          const double* ai = a + i * inner + kk;",
        f"{indent}          for (std::size_t p = 0; p < kb; ++p) {{",
        f"{indent}            const double av = ai[p];",
        f"{indent}            const double* bp = b_rm + (kk + p) * cols + jj;",
        f"{indent}            for (std::size_t j = 0; j < jb; ++j) acc[j] += av * bp[j];",
        f"{indent}          }}",
        f"{indent}        }} else {{",
        f"{indent}          for (std::size_t p = 0; p < kb; ++p) {{",
        f"{indent}            const double av = a[(kk + p) * rows + i];",
        f"{indent}            const double* bp = b_rm + (kk + p) * cols + jj;",
        f"{indent}            for (std::size_t j = 0; j < jb; ++j) acc[j] += av * bp[j];",
        f"{indent}          }}",
        f"{indent}        }}",
        f"{indent}        for (std::size_t j = 0; j < jb; ++j) ci[j] = acc[j];",
        f"{indent}      }}",
        f"{indent}    }}",
        f"{indent}  }}",
        f"{indent}  if (alpha != 1.0) {{",
        f"{indent}    const std::size_t count = (i1 - i0) * cols;",
        f"{indent}    double* ci = c + i0 * cols;",
        f"{indent}    for (std::size_t idx = 0; idx < count; ++idx) ci[idx] *= alpha;",
        f"{indent}  }}",
        f"{indent}}}",
        f"{indent}inline void dynamic_dgemm_seq(char ta, char tb, std::size_t rows, std::size_t cols,",
        f"{indent}                              std::size_t inner, double alpha, const double* a,",
        f"{indent}                              const double* b, double* c, DynScratch* bt_scratch = nullptr) {{",
        f"{indent}  if (!rows || !cols) return;",
        f"{indent}  const std::size_t c_elems = dynamic_checked_mul(rows, cols);",
        f"{indent}  if (!inner) {{ std::fill_n(c, c_elems, 0.0); return; }}",
        f"{indent}  (void)dynamic_checked_mul(rows, inner);",
        f"{indent}  const std::size_t b_elems = dynamic_checked_mul(inner, cols);",
        "#if defined(GENERATIVEQC_BUILDING_LIBRARY) && defined(GENERATIVEQC_TENSOR_CPU_LINALG_HPP)",
        f"{indent}  (void)bt_scratch;",
        f"{indent}  (void)b_elems;",
        f"{indent}  ::generativeqc::tensor::cpu_gemm(ta, tb, rows, cols, inner, a, b, c, alpha, 0.0);",
        "#else",
        f"{indent}  DynScratch local_bt;",
        f"{indent}  const double* b_rm = b;",
        f"{indent}  if (tb == 'T') {{",
        f"{indent}    double* bt = (bt_scratch ? bt_scratch : &local_bt)->get(b_elems);",
        f"{indent}    constexpr std::size_t kT = 32;",
        f"{indent}    for (std::size_t jj = 0; jj < cols; jj += kT) {{",
        f"{indent}      const std::size_t jmax = jj + kT < cols ? jj + kT : cols;",
        f"{indent}      for (std::size_t kk = 0; kk < inner; kk += kT) {{",
        f"{indent}        const std::size_t kmax = kk + kT < inner ? kk + kT : inner;",
        f"{indent}        for (std::size_t j = jj; j < jmax; ++j) {{",
        f"{indent}          const double* bj = b + j * inner;",
        f"{indent}          for (std::size_t p = kk; p < kmax; ++p) bt[p * cols + j] = bj[p];",
        f"{indent}        }}",
        f"{indent}      }}",
        f"{indent}    }}",
        f"{indent}    b_rm = bt;",
        f"{indent}  }}",
        f"{indent}  constexpr std::size_t kRowTile = 64;",
        f"{indent}  for (std::size_t ii = 0; ii < rows; ii += kRowTile) {{",
        f"{indent}    const std::size_t imax = ii + kRowTile < rows ? ii + kRowTile : rows;",
        f"{indent}    dynamic_dgemm_tile(ta, rows, cols, inner, alpha, a, b_rm, c, ii, imax);",
        f"{indent}  }}",
        "#endif",
        f"{indent}}}",
        f"{indent}inline void dynamic_dgemm(char ta, char tb, std::size_t rows, std::size_t cols,",
        f"{indent}                          std::size_t inner, double alpha, const double* a,",
        f"{indent}                          const double* b, double* c, DynScratch& bt_scratch) {{",
        f"{indent}  if (!rows || !cols) return;",
        f"{indent}  const std::size_t c_elems = dynamic_checked_mul(rows, cols);",
        f"{indent}  if (!inner) {{ std::fill_n(c, c_elems, 0.0); return; }}",
        f"{indent}  (void)dynamic_checked_mul(rows, inner);",
        f"{indent}  const std::size_t b_elems = dynamic_checked_mul(inner, cols);",
        "#if defined(GENERATIVEQC_BUILDING_LIBRARY) && defined(GENERATIVEQC_TENSOR_CPU_LINALG_HPP)",
        f"{indent}  (void)bt_scratch;",
        f"{indent}  (void)b_elems;",
        f"{indent}  ::generativeqc::tensor::cpu_gemm(ta, tb, rows, cols, inner, a, b, c, alpha, 0.0);",
        f"{indent}  return;",
        "#else",
        "#ifdef _OPENMP",
        f"{indent}  const double work = static_cast<double>(rows) * static_cast<double>(cols) * static_cast<double>(inner);",
        f"{indent}  if (rows >= 16 && work >= 262144.0) {{",
        f"{indent}    const double* b_rm = b;",
        f"{indent}    if (tb == 'T') {{",
        f"{indent}      double* bt = bt_scratch.get(b_elems);",
        f"{indent}      constexpr std::size_t kT = 32;",
        f"{indent}      const std::size_t jblocks = (cols + kT - 1) / kT;",
        "#pragma omp parallel for schedule(static) if (b_elems >= 32768)",
        f"{indent}      for (std::size_t jb = 0; jb < jblocks; ++jb) {{",
        f"{indent}        const std::size_t jj = jb * kT;",
        f"{indent}        const std::size_t jmax = jj + kT < cols ? jj + kT : cols;",
        f"{indent}        for (std::size_t kk = 0; kk < inner; kk += kT) {{",
        f"{indent}          const std::size_t kmax = kk + kT < inner ? kk + kT : inner;",
        f"{indent}          for (std::size_t j = jj; j < jmax; ++j) {{",
        f"{indent}            const double* bj = b + j * inner;",
        f"{indent}            for (std::size_t p = kk; p < kmax; ++p) bt[p * cols + j] = bj[p];",
        f"{indent}          }}",
        f"{indent}        }}",
        f"{indent}      }}",
        f"{indent}      b_rm = bt;",
        f"{indent}    }}",
        f"{indent}    constexpr std::size_t kChunk = 16;",
        f"{indent}    const std::size_t blocks = (rows + kChunk - 1) / kChunk;",
        "#pragma omp parallel for schedule(static)",
        f"{indent}    for (std::size_t blk = 0; blk < blocks; ++blk) {{",
        f"{indent}      const std::size_t i0 = blk * kChunk;",
        f"{indent}      const std::size_t i1 = (i0 + kChunk < rows) ? (i0 + kChunk) : rows;",
        f"{indent}      dynamic_dgemm_tile(ta, rows, cols, inner, alpha, a, b_rm, c, i0, i1);",
        f"{indent}    }}",
        f"{indent}    return;",
        f"{indent}  }}",
        "#endif",
        f"{indent}  (void)b_elems;",
        f"{indent}  dynamic_dgemm_seq(ta, tb, rows, cols, inner, alpha, a, b, c, &bt_scratch);",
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


def _flat_index_for_order(order: tuple[int, ...], dims: dict[int, str]) -> str:
    """Return a row-major flat offset expression for ``order`` using ``l{label}`` vars."""
    if not order:
        return "0"
    index = f"l{order[0]}"
    for label in order[1:]:
        index = f"({index}*{dims[label]}+l{label})"
    return index


def _classify_cpu_gemm(
    node: typing.Any,
) -> tuple[GemmContract, str, str, bool, bool, bool, bool] | None:
    """Classify a binary ``einsum`` for GEMM lowering.

    Returns ``(contract, ta, tb, pack_a, pack_b, swap_output, unpack_c)`` when
    ``node`` is a binary contraction with non-empty ``k_labels`` and at least
    one output/matrix axis (covering GEMM, batched GEMM, and GEMV).
    """
    if node.op != "einsum" or len(node.inputs) != 2:
        return None
    g = gemm_contract(node)
    if g is None or not g.k_labels or (not g.m_labels and not g.n_labels):
        return None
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


def _emit_label_permute_loop(
    dst_ptr: str,
    src_ptr: str,
    dst_labels: tuple[int, ...],
    src_labels: tuple[int, ...],
    dims: dict[int, str],
    total_size_var: str,
    indent: str,
) -> list[str]:
    """Emit a division-free nested OpenMP loop copying ``src_labels`` into ``dst_labels``."""
    if not dst_labels:
        return [f"{indent}{dst_ptr}[0]={src_ptr}[0];"]
    l0 = dst_labels[0]
    d0 = dims[l0]
    stride0 = (
        "*".join(dims[lb] for lb in dst_labels[1:]) if len(dst_labels) > 1 else "1"
    )
    lines = [
        f"{indent}#ifdef _OPENMP",
        f"{indent}#pragma omp parallel for schedule(static) if ({total_size_var}>=32768)",
        f"{indent}#endif",
        f"{indent}for(std::size_t l{l0}=0;l{l0}<{d0};++l{l0}){{",
        f"{indent}  std::size_t flat=l{l0}*({stride0});",
    ]
    cur = indent + "  "
    for label in dst_labels[1:]:
        lines.append(
            f"{cur}for(std::size_t l{label}=0;l{label}<{dims[label]};++l{label}){{"
        )
        cur += "  "
    src_idx = _flat_index_for_order(src_labels, dims)
    lines.append(f"{cur}{dst_ptr}[flat++]={src_ptr}[{src_idx}];")
    for _ in dst_labels[1:]:
        cur = cur[:-2]
        lines.append(f"{cur}}}")
    lines.append(f"{indent}}}")
    return lines


def _local_helper_definitions(*, needs_gemm: bool, needs_buf: bool) -> list[str]:
    """Derive local-scope ``DynScratch``/DGEMM lambdas from the single shared template."""
    lines: list[str] = []
    shared = _shared_helper_definitions("  ")
    struct_end = shared.index("  };") + 1
    if needs_buf or needs_gemm:
        lines += shared[:struct_end]
    if needs_gemm:
        for line in shared[struct_end:]:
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


def _emit_cpu_helpers(*, needs_gemm: bool, needs_buf: bool) -> list[str]:
    """Bind header-shared DGEMM/scratch helpers or emit local fallbacks for standalone snippets."""
    if not needs_gemm and not needs_buf:
        return []
    return [
        "#ifdef GENERATIVEQC_NATIVE_DYNAMIC_CPU_HELPERS_DEFINED",
        "  using ::generativeqc::tensor::dynamic_cpu_detail::DynScratch;",
        *(
            [
                "  using ::generativeqc::tensor::dynamic_cpu_detail::dynamic_dgemm;",
                "  using ::generativeqc::tensor::dynamic_cpu_detail::dynamic_dgemm_seq;",
            ]
            if needs_gemm
            else []
        ),
        "#else",
        *_local_helper_definitions(needs_gemm=needs_gemm, needs_buf=needs_buf),
        "#endif",
        *(["  DynScratch dyn_a, dyn_b, dyn_c;"] if needs_buf else []),
        *(["  DynScratch dyn_bt;"] if needs_gemm else []),
        *(["  (void)dyn_a; (void)dyn_b; (void)dyn_c;"] if needs_buf else []),
        *(["  (void)dyn_bt;"] if needs_gemm else []),
    ]


def _emit_cpu_einsum_gemm(
    node: typing.Any,
    out: str,
    size: str,
    names: dict[int, str],
    classification: tuple[GemmContract, str, str, bool, bool, bool, bool],
) -> list[str]:
    """Emit direct, direct-swap, batched, or pack-on-the-fly DGEMM for one einsum."""
    g, ta, tb, pack_a, pack_b, swap_output, unpack_c = classification
    dims = label_dims(node)
    a_name = names[node.inputs[0]._emit_index]
    b_name = names[node.inputs[1]._emit_index]
    alpha = fraction_literal(node.attrs["coefficient"])
    m_ext = _group_extent(g.m_labels, dims)
    n_ext = _group_extent(g.n_labels, dims)
    k_ext = _group_extent(g.k_labels, dims)
    batch_ext = _group_extent(g.batch_labels, dims) if g.batch_labels else "1"
    a_order = g.batch_labels + g.m_labels + g.k_labels
    b_order = g.batch_labels + g.k_labels + g.n_labels
    c_order = g.batch_labels + g.m_labels + g.n_labels

    lines = [
        "  {",
        f"    const std::size_t out_sz={size};",
        "    if(out_sz){",
        f"      const std::size_t dm={m_ext};",
        f"      const std::size_t dn={n_ext};",
        f"      const std::size_t dk={k_ext};",
        *([f"      const std::size_t db={batch_ext};"] if g.batch_labels else []),
        "      if(!dk){",
        f"        std::fill_n({out},out_sz,0.0);",
        "      }else{",
    ]

    if pack_a:
        lines += [
            f"        const std::size_t a_sz={size_expr(node.inputs[0].spec)};",
            "        double* a_pack=dyn_a.get(a_sz);",
            *_emit_label_permute_loop(
                "a_pack", a_name, a_order, g.a_labels, dims, "a_sz", "        "
            ),
            "        const double* a_ptr=a_pack;",
        ]
    else:
        lines.append(f"        const double* a_ptr={a_name};")

    if pack_b:
        lines += [
            f"        const std::size_t b_sz={size_expr(node.inputs[1].spec)};",
            "        double* b_pack=dyn_b.get(b_sz);",
            *_emit_label_permute_loop(
                "b_pack", b_name, b_order, g.b_labels, dims, "b_sz", "        "
            ),
            "        const double* b_ptr=b_pack;",
        ]
    else:
        lines.append(f"        const double* b_ptr={b_name};")

    if unpack_c:
        lines += [
            "        double* c_ptr=dyn_c.get(out_sz);",
        ]
    else:
        lines.append(f"        double* c_ptr={out};")

    if swap_output:
        eff_ta = "T" if tb == "N" else "N"
        eff_tb = "T" if ta == "N" else "N"
        eff_m, eff_n = "dn", "dm"
        eff_a, eff_b = "b_ptr", "a_ptr"
        a_stride, b_stride = "checked_product({dk,dn})", "checked_product({dm,dk})"
    else:
        eff_ta, eff_tb = ta, tb
        eff_m, eff_n = "dm", "dn"
        eff_a, eff_b = "a_ptr", "b_ptr"
        a_stride, b_stride = "checked_product({dm,dk})", "checked_product({dk,dn})"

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
            "          #pragma omp parallel",
            "          {",
            "            DynScratch thread_bt;",
            "            #pragma omp for schedule(static)",
            "            for(std::size_t bi=0;bi<db;++bi){",
            "              int failed=0;",
            "              #pragma omp atomic read",
            "              failed=batch_err;",
            "              if(failed) continue;",
            "              try{",
            f"                dynamic_dgemm_seq('{eff_ta}','{eff_tb}',{eff_m},{eff_n},dk,{alpha},{eff_a}+bi*sa,{eff_b}+bi*sb,c_ptr+bi*sc,&thread_bt);",
            "              }catch(const std::length_error&){",
            "                #pragma omp atomic write",
            "                batch_err=1;",
            "              }catch(const std::invalid_argument&){",
            "                #pragma omp atomic write",
            "                batch_err=2;",
            "              }catch(...){",
            "                #pragma omp atomic write",
            "                batch_err=3;",
            "              }",
            "            }",
            "          }",
            '          if(batch_err==1) throw std::length_error("CPU batched GEMM extent overflow");',
            '          if(batch_err==2) throw std::invalid_argument("CPU batched GEMM invalid argument");',
            '          if(batch_err) throw std::runtime_error("CPU batched GEMM failed");',
            "        }else{",
            "          for(std::size_t bi=0;bi<db;++bi){",
            f"            dynamic_dgemm_seq('{eff_ta}','{eff_tb}',{eff_m},{eff_n},dk,{alpha},{eff_a}+bi*sa,{eff_b}+bi*sb,c_ptr+bi*sc,&dyn_bt);",
            "          }",
            "        }",
            "        #else",
            "        (void)bwork;",
            "        for(std::size_t bi=0;bi<db;++bi){",
            f"          dynamic_dgemm_seq('{eff_ta}','{eff_tb}',{eff_m},{eff_n},dk,{alpha},{eff_a}+bi*sa,{eff_b}+bi*sb,c_ptr+bi*sc,&dyn_bt);",
            "        }",
            "        #endif",
        ]
    else:
        lines.append(
            f"        dynamic_dgemm('{eff_ta}','{eff_tb}',{eff_m},{eff_n},dk,{alpha},{eff_a},{eff_b},c_ptr,dyn_bt);"
        )

    if unpack_c:
        lines += _emit_label_permute_loop(
            out, "c_ptr", g.output_labels, c_order, dims, "out_sz", "        "
        )

    lines += [
        "      }",
        "      int nonfinite=0;",
        "      #ifdef _OPENMP",
        "      #pragma omp parallel for schedule(static) reduction(|:nonfinite) if (out_sz>=32768)",
        "      #endif",
        "      for(std::size_t i=0;i<out_sz;++i){",
        f"        nonfinite|=!std::isfinite({out}[i])?1:0;",
        "      }",
        '      if(nonfinite) throw std::runtime_error("nonfinite RCCSD einsum");',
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
        axes = tuple(node.attrs["axes"])
        rank = len(node.spec.indices)
        if rank == 0:
            lines.append(f"  {out}[0]={names[source._emit_index]}[0];")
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
            lines.append(
                f"{indent}{out}[flat++]={names[source._emit_index]}[{source_index}];"
            )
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
        reduced = set(node.attrs["axes"])
        rank = len(source.spec.indices)
        lines.append(f"  std::fill_n({out},{size},0.0);")
        if rank == 0:
            lines.append(f"  {out}[0]+={names[source._emit_index]}[0];")
        else:
            dims_list = [dim_expr(idx) for idx in source.spec.indices]
            kept = [f"c{axis}" for axis in range(rank) if axis not in reduced]
            target_index = flat_coords(kept, node.spec)
            lines += ["  {", "    std::size_t flat=0;"]
            indent = "    "
            for axis in range(rank):
                lines.append(
                    f"{indent}for(std::size_t c{axis}=0;c{axis}<{dims_list[axis]};++c{axis}){{"
                )
                indent += "  "
            lines.append(
                f"{indent}{out}[{target_index}]+={names[source._emit_index]}[flat++];"
            )
            for _ in range(rank):
                indent = indent[:-2]
                lines.append(f"{indent}}}")
            lines.append("  }")
    elif node.op == "runtime_indexed_select":
        source = node.inputs[0]
        maps = node.inputs[1:]
        axes = tuple(node.attrs["axes"])
        selected = dict(zip(axes, maps, strict=True))
        lines += [
            f"  for(std::size_t flat=0;flat<{size};++flat){{",
            "    std::size_t rem=flat;",
        ]
        out_coords = [""] * len(node.spec.indices)
        for axis in reversed(range(len(node.spec.indices))):
            dim = dim_expr(node.spec.indices[axis])
            lines += [f"    const std::size_t c{axis}=rem%{dim};", f"    rem/={dim};"]
            out_coords[axis] = f"c{axis}"
        source_coords = []
        remaining = iter(out_coords[1:])
        for axis, index in enumerate(source.spec.indices):
            if axis in selected:
                map_name = names[selected[axis]._emit_index]
                dim = dim_expr(index)
                lines.append(f"    const auto m{axis}={map_name}[c0];")
                lines.append(
                    f'    if(m{axis}<0||static_cast<std::size_t>(m{axis})>={dim}) throw std::runtime_error("runtime triples index out of bounds");'
                )
                source_coords.append(f"static_cast<std::size_t>(m{axis})")
            else:
                source_coords.append(next(remaining))
        source_index = flat_coords(source_coords, source.spec)
        lines += [
            f"    {out}[flat]={names[source._emit_index]}[{source_index}];",
            "  }",
        ]
    elif node.op == "runtime_indexed_scatter_add":
        source = node.inputs[0]
        maps = node.inputs[1:]
        axes = tuple(node.attrs["axes"])
        selected = dict(zip(axes, maps, strict=True))
        source_size = size_expr(source.spec)
        lines.append(f"  std::fill_n({out},{size},0.0);")
        lines += [
            f"  for(std::size_t flat=0;flat<{source_size};++flat){{",
            "    std::size_t rem=flat;",
        ]
        source_coords = [""] * len(source.spec.indices)
        for axis in reversed(range(len(source.spec.indices))):
            dim = dim_expr(source.spec.indices[axis])
            lines += [f"    const std::size_t c{axis}=rem%{dim};", f"    rem/={dim};"]
            source_coords[axis] = f"c{axis}"
        target_coords = []
        remaining = iter(source_coords[1:])
        for axis, index in enumerate(node.spec.indices):
            if axis in selected:
                map_name = names[selected[axis]._emit_index]
                dim = dim_expr(index)
                lines.append(f"    const auto m{axis}={map_name}[c0];")
                lines.append(
                    f'    if(m{axis}<0||static_cast<std::size_t>(m{axis})>={dim}) throw std::runtime_error("runtime triples scatter index out of bounds");'
                )
                target_coords.append(f"static_cast<std::size_t>(m{axis})")
            else:
                target_coords.append(next(remaining))
        target_index = flat_coords(target_coords, node.spec)
        lines += [
            f"    {out}[{target_index}]+={names[source._emit_index]}[flat];",
            "  }",
        ]
    elif node.op == "slice":
        source = node.inputs[0]
        ranges = tuple(node.attrs["ranges"])
        rank = len(node.spec.indices)
        if rank == 0:
            lines += [
                f"  const double value={names[source._emit_index]}[0];",
                '  if(!std::isfinite(value)) throw std::runtime_error("nonfinite RCCSD slice");',
                f"  {out}[0]=value;",
            ]
        else:
            dims_list = [dim_expr(idx) for idx in node.spec.indices]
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
                f"{indent}const double value={names[source._emit_index]}[{source_index}];",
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
        axis = node.attrs["axis"]
        positions = tuple(node.attrs["positions"])
        if not positions or positions != tuple(range(positions[0], positions[-1] + 1)):
            raise ValueError("runtime RCCSD scatter requires contiguous positions")
        offset = runtime_bound(positions[0], node.spec.indices[axis])
        rank = len(source.spec.indices)
        lines.append(f"  std::fill_n({out},{size},0.0);")
        if rank == 0:
            lines.append(f"  {out}[0]+={names[source._emit_index]}[0];")
        else:
            dims_list = [dim_expr(idx) for idx in source.spec.indices]
            coords = [
                f"(c{sa}+{offset})" if sa == axis else f"c{sa}" for sa in range(rank)
            ]
            target_index = flat_coords(coords, node.spec)
            lines += ["  {", "    std::size_t flat=0;"]
            indent = "    "
            for sa in range(rank):
                lines.append(
                    f"{indent}for(std::size_t c{sa}=0;c{sa}<{dims_list[sa]};++c{sa}){{"
                )
                indent += "  "
            lines.append(
                f"{indent}{out}[{target_index}]+={names[source._emit_index]}[flat++];"
            )
            for _ in range(rank):
                indent = indent[:-2]
                lines.append(f"{indent}}}")
            lines.append("  }")
    elif node.op == "transpose":
        source = node.inputs[0]
        rank = len(node.spec.indices)
        axes = tuple(node.attrs["axes"])
        if len(axes) != rank or sorted(axes) != list(range(rank)):
            raise ValueError("invalid native RCCSD transpose permutation")
        if rank == 0:
            lines += [
                f"  const double value={names[source._emit_index]}[0];",
                '  if(!std::isfinite(value)) throw std::runtime_error("nonfinite RCCSD transpose");',
                f"  {out}[0]=value;",
            ]
        else:
            dims_list = [dim_expr(idx) for idx in node.spec.indices]
            stride0 = "*".join(dims_list[1:]) if rank > 1 else "1"
            source_coords: list[str | None] = [None] * rank
            for out_axis, source_axis in enumerate(axes):
                source_coords[source_axis] = f"c{out_axis}"
            if any(coord is None for coord in source_coords):
                raise ValueError("invalid native RCCSD transpose coordinate map")
            index = typing.cast("list[str]", source_coords)[0]
            for coord, spec_index in zip(
                source_coords[1:], source.spec.indices[1:], strict=True
            ):
                index = f"({index}*{dim_expr(spec_index)}+{coord})"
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
                f"{indent}const double value={names[source._emit_index]}[{index}];",
                f"{indent}{out}[flat++]=value;",
                f"{indent}nonfinite|=!std::isfinite(value)?1:0;",
            ]
            for _ in range(1, rank):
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
    needs_buf = False
    for node in nodes:
        if node.op == "input":
            continue
        selected = reuse_phase is None or (
            (id(node) in retained_ids) == (reuse_phase == "prepare")
        )
        if not selected:
            continue
        gemm_info = _classify_cpu_gemm(node)
        if gemm_info is not None:
            needs_gemm = True
            _, _, _, pack_a, pack_b, _, unpack_c = gemm_info
            if pack_a or pack_b or unpack_c:
                needs_buf = True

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
        *_emit_cpu_helpers(needs_gemm=needs_gemm, needs_buf=needs_buf),
        "  std::size_t cursor=0;",
        "  auto allocate=[&](std::size_t count)->double*{",
        "    const auto next=checked_add(cursor,count);",
        '    if(next>arena_elements) throw std::length_error("RCCSD generated CPU arena is too small");',
        "    double* result=arena+cursor; cursor=next; return result;",
        "  };",
        *[
            f"  double* slot{slot}=allocate({size});"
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
            selected = reuse_phase is None or (
                (id(node) in retained_ids) == (reuse_phase == "prepare")
            )
            if selected:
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
