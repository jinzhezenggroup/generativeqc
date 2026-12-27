"""Compile Array-API traced MLIPs to standalone zero-LibTorch CUDA shared libraries.

Bridges :mod:`generativeqc.mlip.spec` (model-agnostic Array API -> TensorIR
tracing and pluggable frontends) and
:mod:`generativeqc_compiler.tensor.cuda_resident_dynamic_emit` (generic dynamic
CUDA AOT emission) into a self-contained ``<model_id>.so`` +
``<model_id>.weights.bin`` exporting the public model-agnostic C ABI declared in
``include/generativeqc/c_api/mlip_cuda.h``.
"""

from __future__ import annotations

import argparse
import importlib.resources
import json
import shutil
import subprocess
import typing
from dataclasses import dataclass
from pathlib import Path

from generativeqc_compiler.common.cuda_adapter import CudaCompilerAdapter
from generativeqc_compiler.common.cuda_target import (
    cuda_target_info,
    normalize_cuda_architecture,
    normalize_cuda_compile_architecture,
)
from generativeqc_compiler.common.provenance import atomic_json, file_hash
from generativeqc_compiler.tensor.cuda_resident_dynamic_emit import (
    CudaResidentDynamicBundle,
)
from generativeqc_compiler.tensor.dynamic_compile import (
    DEFAULT_DYNAMIC_SCHEDULE,
    compile_dynamic_program,
)

from .spec import MlipModelSpec, load_and_trace_mlip

if typing.TYPE_CHECKING:
    from .array_api_trace import TracedMlipProgram

_DEFAULT_CUDA_SCHEDULE = DEFAULT_DYNAMIC_SCHEDULE


def _resolve_mlip_cuda_include_dir() -> Path:
    """Resolve the directory containing ``generativeqc/c_api/mlip_cuda.h``.

    Checks installed wheel assets (``generativeqc_compiler/assets/include``) first,
    then falls back to the repository source checkout (``<repo>/include``).
    """
    candidates: list[Path] = []
    try:
        assets_inc = Path(
            str(
                importlib.resources.files("generativeqc_compiler").joinpath(
                    "assets/include"
                )
            )
        )
        candidates.append(assets_inc)
    except (ImportError, ModuleNotFoundError, OSError, TypeError):
        pass
    # Also check sibling checkout layout (<repo>/include).
    here = Path(__file__).resolve()
    for parent_idx in (3, 4):
        if parent_idx < len(here.parents):
            candidates.append(here.parents[parent_idx] / "include")
    for cand in candidates:
        if (cand / "generativeqc" / "c_api" / "mlip_cuda.h").is_file():
            return cand
    raise FileNotFoundError(
        "Could not locate generativeqc/c_api/mlip_cuda.h in installed package assets "
        f"or repository checkout (searched: {[str(c) for c in candidates]})"
    )


@dataclass(frozen=True)
class MlipCudaArtifact:
    """Exported standalone CUDA MLIP library, external weights, and manifest."""

    out_dir: Path
    so_path: Path
    weights_path: Path
    cu_path: Path
    manifest_path: Path
    manifest: dict[str, typing.Any]


def _escape_c_str(s: str) -> str:
    return s.replace("\\", "\\\\").replace('"', '\\"')


def _build_mlip_cuda_bridge(
    spec: MlipModelSpec,
    core_manifest: dict[str, typing.Any],
    *,
    model_id: str,
    precision_mode: str,
    species: tuple[str, ...],
    prefix: str = "gqc_",
) -> str:
    """Emit the model-agnostic C ABI (include/generativeqc/c_api/mlip_cuda.h) bridge."""
    dyn_in = core_manifest["dynamic_inputs"]
    outs = core_manifest["outputs"]
    sym_order = core_manifest["symbol_order"]
    is_dense_nlist = "extended_coord" in dyn_in and "coord_grad" in outs
    n_sid = sym_order.index("N") if "N" in sym_order else -1
    e_sid = sym_order.index("E") if "E" in sym_order else -1
    m_sid = sym_order.index("M") if "M" in sym_order else -1
    p_sid = sym_order.index("P") if "P" in sym_order else -1

    dst_type_slot = int(dyn_in["dst_type"]["slot"]) if "dst_type" in dyn_in else -1
    edge_vec_slot = int(dyn_in["edge_vec"]["slot"]) if "edge_vec" in dyn_in else -1
    dst_idx_slot = int(dyn_in["dst_idx"]["slot"]) if "dst_idx" in dyn_in else -1
    src_idx_slot = int(dyn_in["src_idx"]["slot"]) if "src_idx" in dyn_in else -1
    dst_type_e_slot = (
        int(dyn_in["dst_type_e"]["slot"]) if "dst_type_e" in dyn_in else -1
    )
    src_type_e_slot = (
        int(dyn_in["src_type_e"]["slot"]) if "src_type_e" in dyn_in else -1
    )
    edge_mask_slot = int(dyn_in["edge_mask"]["slot"]) if "edge_mask" in dyn_in else -1
    pair_q_slot = int(dyn_in["pair_q"]["slot"]) if "pair_q" in dyn_in else -1
    pair_k_slot = int(dyn_in["pair_k"]["slot"]) if "pair_k" in dyn_in else -1
    pair_dst_slot = int(dyn_in["pair_dst"]["slot"]) if "pair_dst" in dyn_in else -1
    ext_coord_slot = (
        int(dyn_in["extended_coord"]["slot"]) if "extended_coord" in dyn_in else -1
    )
    ext_atype_slot = (
        int(dyn_in["extended_atype"]["slot"]) if "extended_atype" in dyn_in else -1
    )
    local_atype_slot = (
        int(dyn_in["local_atype"]["slot"]) if "local_atype" in dyn_in else -1
    )
    nlist_slot = int(dyn_in["nlist"]["slot"]) if "nlist" in dyn_in else -1
    nlist_mask_slot = (
        int(dyn_in["nlist_mask"]["slot"]) if "nlist_mask" in dyn_in else -1
    )
    mapping_slot = int(dyn_in["mapping"]["slot"]) if "mapping" in dyn_in else -1
    local_idx_slot = int(dyn_in["local_idx"]["slot"]) if "local_idx" in dyn_in else -1
    energy_slot = int(outs["energy"]["slot"])
    atom_energy_slot = int(outs["atom_energy"]["slot"]) if "atom_energy" in outs else -1
    edge_grad_slot = int(outs["edge_grad"]["slot"]) if "edge_grad" in outs else -1
    coord_grad_slot = int(outs["coord_grad"]["slot"]) if "coord_grad" in outs else -1

    edge_vec_ctype = (
        "double"
        if ("edge_vec" in dyn_in and dyn_in["edge_vec"]["dtype"] == "float64")
        else "float"
    )
    edge_grad_ctype = (
        "double"
        if ("edge_grad" in outs and outs["edge_grad"]["dtype"] == "float64")
        else "float"
    )
    ext_coord_ctype = (
        "double"
        if (
            "extended_coord" in dyn_in
            and dyn_in["extended_coord"]["dtype"] == "float64"
        )
        else "float"
    )
    coord_grad_ctype = (
        "double"
        if ("coord_grad" in outs and outs["coord_grad"]["dtype"] == "float64")
        else "float"
    )
    energy_ctype = "double" if outs["energy"]["dtype"] == "float64" else "float"
    atom_energy_ctype = (
        "double"
        if ("atom_energy" in outs and outs["atom_energy"]["dtype"] == "float64")
        else "float"
    )

    nlist_sel = (
        [int(s) for s in spec.extra_metadata.get("nlist_sel", ())]
        if is_dense_nlist
        else []
    )
    nlist_mixed_types = (
        bool(spec.extra_metadata.get("nlist_mixed_types", False))
        if is_dense_nlist
        else False
    )
    nlist_sel_total = int(sum(nlist_sel))
    nlist_sel_offsets = [0]
    for s_val in nlist_sel:
        nlist_sel_offsets.append(nlist_sel_offsets[-1] + s_val)
    nlist_sel_offsets_c = ", ".join(str(v) for v in nlist_sel_offsets)

    rcut = float(spec.rcut)
    n_types = len(species)
    type_list_c = ", ".join(f'"{_escape_c_str(sym)}"' for sym in species)
    weights_bytes = int(core_manifest["weights_bin"]["nbytes"])
    weights_sha = str(core_manifest["weights_bin"].get("sha256", ""))
    caps = (
        "(GQC_MLIP_CUDA_CAP_DEVICE_EVAL | GQC_MLIP_CUDA_CAP_HOST_EVAL | "
        "GQC_MLIP_CUDA_CAP_VIRIAL | GQC_MLIP_CUDA_CAP_CUDA_GRAPH | "
        "GQC_MLIP_CUDA_CAP_CELL_AUTO"
        + (" | GQC_MLIP_CUDA_CAP_ATOM_ENERGY" if atom_energy_slot >= 0 else "")
        + ")"
    )

    return f"""
// === GenerativeQC Model-Agnostic MLIP CUDA C ABI Bridge ===
#include <generativeqc/c_api/mlip_cuda.h>
#include <cub/cub.cuh>
#include <dlfcn.h>
#include <cstdio>
#include <fstream>
#include <string>

namespace {prefix}bridge {{

static constexpr double kRcut = {rcut:.17e};
static constexpr double kRcutSq = {rcut * rcut:.17e};
static constexpr float kRcutF = {rcut:.9e}f;
static constexpr int32_t kNTypes = {n_types};
static constexpr int kDstTypeSlot = {dst_type_slot};
static constexpr int kEdgeVecSlot = {edge_vec_slot};
static constexpr int kDstIdxSlot = {dst_idx_slot};
static constexpr int kSrcIdxSlot = {src_idx_slot};
static constexpr int kDstTypeESlot = {dst_type_e_slot};
static constexpr int kSrcTypeESlot = {src_type_e_slot};
static constexpr int kEdgeMaskSlot = {edge_mask_slot};
static constexpr int kPairQSlot = {pair_q_slot};
static constexpr int kPairKSlot = {pair_k_slot};
static constexpr int kPairDstSlot = {pair_dst_slot};
static constexpr int kIsDenseNlist = {1 if is_dense_nlist else 0};
static constexpr int kExtCoordSlot = {ext_coord_slot};
static constexpr int kExtAtypeSlot = {ext_atype_slot};
static constexpr int kLocalAtypeSlot = {local_atype_slot};
static constexpr int kNlistSlot = {nlist_slot};
static constexpr int kNlistMaskSlot = {nlist_mask_slot};
static constexpr int kMappingSlot = {mapping_slot};
static constexpr int kLocalIdxSlot = {local_idx_slot};
static constexpr int kCoordGradSlot = {coord_grad_slot};
static constexpr int32_t kNlistSelTotal = {nlist_sel_total};
static constexpr int kNlistMixedTypes = {1 if nlist_mixed_types else 0};
static constexpr int32_t kNlistSelCount = {max(1, len(nlist_sel))};
__device__ __constant__ int32_t kNlistSelOffsets[{len(nlist_sel_offsets)}] = {{ {nlist_sel_offsets_c} }};
static constexpr int kEnergySlot = {energy_slot};
static constexpr int kAtomEnergySlot = {atom_energy_slot};
static constexpr int kEdgeGradSlot = {edge_grad_slot};
static constexpr int kNSymId = {n_sid};
static constexpr int kESymId = {e_sid};
static constexpr int kMSymId = {m_sid};
static constexpr int kPSymId = {p_sid};
static constexpr int kCsrFused = {1 if core_manifest.get("csr_edge_fused") else 0};
static constexpr int kEdgeVecIsF64 = {1 if (edge_vec_ctype == "double" or (is_dense_nlist and ext_coord_ctype == "double")) else 0};
static constexpr double kInvForceScale = 1.0 / 268435456.0; // 2^-28

static const char* const kTypeNames[{max(1, n_types)}] = {{ {type_list_c or '""'} }};

static const gqc_mlip_cuda_info_t kModelInfo = {{
  GQC_MLIP_CUDA_ABI_VERSION,
  {caps},
  kRcut,
  kNTypes,
  kTypeNames,
  "{_escape_c_str(model_id)}",
  "{_escape_c_str(spec.architecture)}",
  "{_escape_c_str(precision_mode)}",
  {weights_bytes}ULL,
  "{_escape_c_str(weights_sha)}"
}};

__device__ __forceinline__ int32_t map_type(
    int32_t raw_t, const int32_t* __restrict__ remap, int32_t remap_len) {{
  if (!remap) return raw_t;
  return (raw_t >= 0 && raw_t < remap_len) ? remap[raw_t] : -1;
}}

__device__ __forceinline__ void load_pos_angstrom(
    const void* __restrict__ d_x, int32_t x_is_f32, int32_t idx, double scale,
    double& x, double& y, double& z) {{
  if (x_is_f32) {{
    const float* p = reinterpret_cast<const float*>(d_x) + static_cast<size_t>(idx) * 3ULL;
    x = static_cast<double>(p[0]) * scale;
    y = static_cast<double>(p[1]) * scale;
    z = static_cast<double>(p[2]) * scale;
  }} else {{
    const double* p = reinterpret_cast<const double*>(d_x) + static_cast<size_t>(idx) * 3ULL;
    x = p[0] * scale;
    y = p[1] * scale;
    z = p[2] * scale;
  }}
}}

// Pack origin-shifted Angstrom positions + mapped species type into aligned float4 (16B LDG.E.128)
// once per step (O(nall) ~4 us), eliminating ALL FP64 instructions from edge loops!
// Also populates d_dst_type_i32/i64 for every local atom [0, nlocal) so atoms absent from
// d_ilist (e.g. inum == 0 isolated atoms or pair_style hybrid with inum < nlocal) never leave
// uninitialized species indices for downstream runtime_indexed_select kernels.
__global__ void __launch_bounds__(256) pack_x4_kernel(
    int32_t nall,
    int32_t nlocal,
    const void* __restrict__ d_x,
    int32_t x_is_f32,
    double coord_scale,
    const int32_t* __restrict__ d_type,
    const int32_t* __restrict__ d_type_remap,
    int32_t remap_len,
    float4* __restrict__ d_x4,
    int32_t* __restrict__ d_dst_type_i32,
    int64_t* __restrict__ d_dst_type_i64,
    uint32_t* __restrict__ d_species_mask = nullptr) {{
  const int32_t idx = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= nall) return;
  double x0, y0, z0, xi, yi, zi;
  if (x_is_f32) {{
    const float* px = reinterpret_cast<const float*>(d_x);
    x0 = static_cast<double>(__ldg(px + 0));
    y0 = static_cast<double>(__ldg(px + 1));
    z0 = static_cast<double>(__ldg(px + 2));
    xi = static_cast<double>(__ldg(px + static_cast<size_t>(idx) * 3ULL + 0ULL));
    yi = static_cast<double>(__ldg(px + static_cast<size_t>(idx) * 3ULL + 1ULL));
    zi = static_cast<double>(__ldg(px + static_cast<size_t>(idx) * 3ULL + 2ULL));
  }} else {{
    const double* px = reinterpret_cast<const double*>(d_x);
    x0 = __ldg(px + 0);
    y0 = __ldg(px + 1);
    z0 = __ldg(px + 2);
    xi = __ldg(px + static_cast<size_t>(idx) * 3ULL + 0ULL);
    yi = __ldg(px + static_cast<size_t>(idx) * 3ULL + 1ULL);
    zi = __ldg(px + static_cast<size_t>(idx) * 3ULL + 2ULL);
  }}
  const int32_t ti = map_type(d_type[idx], d_type_remap, remap_len);
  const int32_t ti_c = (ti >= 0) ? ti : 0;
  float4 v;
  v.x = static_cast<float>((xi - x0) * coord_scale);
  v.y = static_cast<float>((yi - y0) * coord_scale);
  v.z = static_cast<float>((zi - z0) * coord_scale);
  v.w = __int_as_float(ti_c);
  d_x4[idx] = v;
  if (idx < nlocal) {{
    if (d_dst_type_i32) d_dst_type_i32[idx] = ti_c;
    if (d_dst_type_i64) d_dst_type_i64[idx] = static_cast<int64_t>(ti_c);
  }}
  if (d_species_mask) {{
    if (ti_c >= 0 && ti_c < 256) {{
      const uint32_t bit = 1u << (ti_c & 31);
      if ((d_species_mask[ti_c >> 5] & bit) == 0u) {{
        atomicOr(d_species_mask + (ti_c >> 5), bit);
      }}
    }} else {{
      atomicOr(d_species_mask + 8, 1u);
    }}
  }}
}}

// Pass 1 of 8-bucket radial-binned GPU CSR builder (+ bucket 8 for skin shell when kIncludeSkin).
// 8 radial buckets keep each bucket's spline working set (<83 KB for DPA4C-Air) 100% L1-resident!
template <bool kIncludeSkin>
__global__ void __launch_bounds__(256) count_edges_binned_kernel(
    int32_t inum,
    int32_t nlocal,
    const int32_t* __restrict__ d_ilist,
    const int32_t* __restrict__ d_numneigh,
    const int32_t* __restrict__ d_neighbors,
    const int32_t* __restrict__ d_in_row_ptr,
    int32_t neigh_stride,
    int32_t neigh_layout,
    int32_t neigh_mask,
    const void* __restrict__ d_x,
    int32_t x_is_f32,
    double coord_scale,
    const float4* __restrict__ d_x4,
    int32_t* __restrict__ d_counts,
    int32_t* __restrict__ d_bcounts,
    int32_t* __restrict__ d_dst_type_i32,
    int64_t* __restrict__ d_dst_type_i64) {{
  const int32_t ii = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (ii >= inum) return;
  const int32_t i = d_ilist ? d_ilist[ii] : ii;
  if (i < 0 || i >= nlocal) return;

  const float4 xi4 = __ldg(d_x4 + i);
  const int32_t ti = __float_as_int(xi4.w);
  d_dst_type_i32[i] = ti;
  if (d_dst_type_i64) d_dst_type_i64[i] = static_cast<int64_t>(ti);
  double xi_d = 0.0, yi_d = 0.0, zi_d = 0.0;
  if constexpr (!kIncludeSkin && kEdgeVecIsF64 != 0) {{
    load_pos_angstrom(d_x, x_is_f32, i, coord_scale, xi_d, yi_d, zi_d);
  }}

  int32_t bc[33] = {{0}};
  const int32_t j_beg = (neigh_layout == GQC_MLIP_NLIST_LAYOUT_CSR) ? d_in_row_ptr[ii] : 0;
  const int32_t j_end = (neigh_layout == GQC_MLIP_NLIST_LAYOUT_CSR) ? d_in_row_ptr[ii + 1] : d_numneigh[i];

  // 32 uniform-r^2 radial buckets keep outer-shell spline working sets (~11-18 KB)
  // 100% L1-cache resident even across 8 concurrent warps/SM!
  constexpr float kRcutSqF = kRcutF * kRcutF;
  constexpr float kInvRcutSq32 = 32.0f / kRcutSqF;

  for (int32_t jj = j_beg; jj < j_end; ++jj) {{
    int32_t raw_j;
    if (neigh_layout == GQC_MLIP_NLIST_LAYOUT_COL_MAJOR) {{
      raw_j = d_neighbors[static_cast<size_t>(jj) * neigh_stride + i];
    }} else if (neigh_layout == GQC_MLIP_NLIST_LAYOUT_ROW_MAJOR) {{
      raw_j = d_neighbors[static_cast<size_t>(i) * neigh_stride + jj];
    }} else {{
      raw_j = d_neighbors[jj];
    }}
    const int32_t j = neigh_mask ? (raw_j & neigh_mask) : raw_j;
    if constexpr (!kIncludeSkin && kEdgeVecIsF64 != 0) {{
      double xj_d, yj_d, zj_d;
      load_pos_angstrom(d_x, x_is_f32, j, coord_scale, xj_d, yj_d, zj_d);
      const double dx = xj_d - xi_d, dy = yj_d - yi_d, dz = zj_d - zi_d;
      const double r2 = dx * dx + dy * dy + dz * dz;
      if (r2 > 0.0 && r2 < kRcutSq) {{
        int b = static_cast<int>(static_cast<float>(r2) * kInvRcutSq32);
        if (b < 0) b = 0;
        if (b > 31) b = 31;
        bc[b]++;
      }}
    }} else {{
      const float4 xj4 = __ldg(d_x4 + j);
      const float dx = xj4.x - xi4.x, dy = xj4.y - xi4.y, dz = xj4.z - xi4.z;
      const float r2 = fmaf(dx, dx, fmaf(dy, dy, dz * dz));
      if (r2 > 0.0f) {{
        if (r2 < kRcutSqF) {{
          int b = static_cast<int>(r2 * kInvRcutSq32);
          if (b < 0) b = 0;
          if (b > 31) b = 31;
          bc[b]++;
        }} else if constexpr (kIncludeSkin) {{
          bc[32]++;
        }}
      }}
    }}
  }}
  int32_t tot = 0;
#pragma unroll
  for (int b = 0; b < 32; ++b) {{
    d_bcounts[static_cast<size_t>(i) * 32 + b] = bc[b];
    tot += bc[b];
  }}
  d_counts[i] = kIncludeSkin ? (tot + bc[32]) : tot;
}}

// Warp-parallel (1 warp per atom) Pass 1 of 32-bucket radial-binned GPU CSR builder.
// Eliminates SM under-utilization for small/medium systems (N <= 16384) and achieves
// coalesced neighbor reads for row-major / CSR neighbor lists using warp ballot + popc.
template <bool kIncludeSkin, int kWarpsPerBlk>
__global__ void __launch_bounds__(kWarpsPerBlk * 32) count_edges_binned_warp_kernel(
    int32_t inum,
    int32_t nlocal,
    const int32_t* __restrict__ d_ilist,
    const int32_t* __restrict__ d_numneigh,
    const int32_t* __restrict__ d_neighbors,
    const int32_t* __restrict__ d_in_row_ptr,
    int32_t neigh_stride,
    int32_t neigh_layout,
    int32_t neigh_mask,
    const void* __restrict__ d_x,
    int32_t x_is_f32,
    double coord_scale,
    const float4* __restrict__ d_x4,
    int32_t* __restrict__ d_counts,
    int32_t* __restrict__ d_bcounts,
    int32_t* __restrict__ d_dst_type_i32,
    int64_t* __restrict__ d_dst_type_i64) {{
  const int lane = threadIdx.x & 31;
  const int warp_in_blk = (kWarpsPerBlk == 1) ? 0 : (threadIdx.x >> 5);
  const int32_t ii = static_cast<int32_t>(blockIdx.x) * kWarpsPerBlk + warp_in_blk;
  if (ii >= inum) return;
  const int32_t i = d_ilist ? d_ilist[ii] : ii;
  if (i < 0 || i >= nlocal) return;

  const float4 xi4 = __ldg(d_x4 + i);
  if (lane == 0) {{
    const int32_t ti = __float_as_int(xi4.w);
    d_dst_type_i32[i] = ti;
    if (d_dst_type_i64) d_dst_type_i64[i] = static_cast<int64_t>(ti);
  }}
  double xi_d = 0.0, yi_d = 0.0, zi_d = 0.0;
  if constexpr (!kIncludeSkin && kEdgeVecIsF64 != 0) {{
    load_pos_angstrom(d_x, x_is_f32, i, coord_scale, xi_d, yi_d, zi_d);
  }}

  int32_t bc[33] = {{0}};
  const int32_t j_beg = (neigh_layout == GQC_MLIP_NLIST_LAYOUT_CSR) ? d_in_row_ptr[ii] : 0;
  const int32_t j_end = (neigh_layout == GQC_MLIP_NLIST_LAYOUT_CSR) ? d_in_row_ptr[ii + 1] : d_numneigh[i];

  constexpr float kRcutSqF = kRcutF * kRcutF;
  constexpr float kInvRcutSq32 = 32.0f / kRcutSqF;

  for (int32_t jj0 = j_beg; jj0 < j_end; jj0 += 32) {{
    const int32_t jj = jj0 + lane;
    int b = -1;
    if (jj < j_end) {{
      int32_t raw_j;
      if (neigh_layout == GQC_MLIP_NLIST_LAYOUT_COL_MAJOR) {{
        raw_j = d_neighbors[static_cast<size_t>(jj) * neigh_stride + i];
      }} else if (neigh_layout == GQC_MLIP_NLIST_LAYOUT_ROW_MAJOR) {{
        raw_j = d_neighbors[static_cast<size_t>(i) * neigh_stride + jj];
      }} else {{
        raw_j = d_neighbors[jj];
      }}
      const int32_t j = neigh_mask ? (raw_j & neigh_mask) : raw_j;
      if constexpr (!kIncludeSkin && kEdgeVecIsF64 != 0) {{
        double xj_d, yj_d, zj_d;
        load_pos_angstrom(d_x, x_is_f32, j, coord_scale, xj_d, yj_d, zj_d);
        const double dx = xj_d - xi_d, dy = yj_d - yi_d, dz = zj_d - zi_d;
        const double r2 = dx * dx + dy * dy + dz * dz;
        if (r2 > 0.0 && r2 < kRcutSq) {{
          b = static_cast<int>(static_cast<float>(r2) * kInvRcutSq32);
          if (b < 0) b = 0;
          if (b > 31) b = 31;
        }}
      }} else {{
        const float4 xj4 = __ldg(d_x4 + j);
        const float dx = xj4.x - xi4.x, dy = xj4.y - xi4.y, dz = xj4.z - xi4.z;
        const float r2 = fmaf(dx, dx, fmaf(dy, dy, dz * dz));
        if (r2 > 0.0f) {{
          if (r2 < kRcutSqF) {{
            b = static_cast<int>(r2 * kInvRcutSq32);
            if (b < 0) b = 0;
            if (b > 31) b = 31;
          }} else if constexpr (kIncludeSkin) {{
            b = 32;
          }}
        }}
      }}
    }}
#pragma unroll
    for (int k = 0; k < (kIncludeSkin ? 33 : 32); ++k) {{
      bc[k] += __popc(__ballot_sync(0xffffffffu, b == k));
    }}
  }}
  d_bcounts[static_cast<size_t>(i) * 32 + lane] = bc[lane];
  if (lane == 0) {{
    int32_t tot = 0;
#pragma unroll
    for (int b = 0; b < 32; ++b) tot += bc[b];
    d_counts[i] = kIncludeSkin ? (tot + bc[32]) : tot;
  }}
}}

// Warp-parallel (1 warp per atom) Pass 3 of 32-bucket radial-binned GPU CSR builder.
// Uses warp ballot + popc prefix sums to write contiguous coalesced d_col_idx buckets
// with zero shared memory and zero atomics.
template <bool kIncludeSkin, int kWarpsPerBlk>
__global__ void __launch_bounds__(kWarpsPerBlk * 32) fill_edges_binned_warp_kernel(
    int32_t inum,
    int32_t nlocal,
    const int32_t* __restrict__ d_ilist,
    const int32_t* __restrict__ d_numneigh,
    const int32_t* __restrict__ d_neighbors,
    const int32_t* __restrict__ d_in_row_ptr,
    int32_t neigh_stride,
    int32_t neigh_layout,
    int32_t neigh_mask,
    const void* __restrict__ d_x,
    int32_t x_is_f32,
    double coord_scale,
    const float4* __restrict__ d_x4,
    const int32_t* __restrict__ d_row_ptr,
    const int32_t* __restrict__ d_bcounts,
    int32_t* __restrict__ d_col_idx) {{
  const int lane = threadIdx.x & 31;
  const int warp_in_blk = (kWarpsPerBlk == 1) ? 0 : (threadIdx.x >> 5);
  const int32_t ii = static_cast<int32_t>(blockIdx.x) * kWarpsPerBlk + warp_in_blk;
  if (ii >= inum) return;
  const int32_t i = d_ilist ? d_ilist[ii] : ii;
  if (i < 0 || i >= nlocal) return;

  const float4 xi4 = __ldg(d_x4 + i);
  double xi_d = 0.0, yi_d = 0.0, zi_d = 0.0;
  if constexpr (!kIncludeSkin && kEdgeVecIsF64 != 0) {{
    load_pos_angstrom(d_x, x_is_f32, i, coord_scale, xi_d, yi_d, zi_d);
  }}

  int32_t p[33];
  p[0] = d_row_ptr[i];
#pragma unroll
  for (int b = 0; b < 32; ++b) {{
    p[b + 1] = p[b] + d_bcounts[static_cast<size_t>(i) * 32 + b];
  }}

  const int32_t j_beg = (neigh_layout == GQC_MLIP_NLIST_LAYOUT_CSR) ? d_in_row_ptr[ii] : 0;
  const int32_t j_end = (neigh_layout == GQC_MLIP_NLIST_LAYOUT_CSR) ? d_in_row_ptr[ii + 1] : d_numneigh[i];

  constexpr float kRcutSqF = kRcutF * kRcutF;
  constexpr float kInvRcutSq32 = 32.0f / kRcutSqF;
  const unsigned lanemask_lt = (1u << lane) - 1u;

  for (int32_t jj0 = j_beg; jj0 < j_end; jj0 += 32) {{
    const int32_t jj = jj0 + lane;
    int b = -1;
    int32_t j = 0;
    if (jj < j_end) {{
      int32_t raw_j;
      if (neigh_layout == GQC_MLIP_NLIST_LAYOUT_COL_MAJOR) {{
        raw_j = d_neighbors[static_cast<size_t>(jj) * neigh_stride + i];
      }} else if (neigh_layout == GQC_MLIP_NLIST_LAYOUT_ROW_MAJOR) {{
        raw_j = d_neighbors[static_cast<size_t>(i) * neigh_stride + jj];
      }} else {{
        raw_j = d_neighbors[jj];
      }}
      j = neigh_mask ? (raw_j & neigh_mask) : raw_j;
      if constexpr (!kIncludeSkin && kEdgeVecIsF64 != 0) {{
        double xj_d, yj_d, zj_d;
        load_pos_angstrom(d_x, x_is_f32, j, coord_scale, xj_d, yj_d, zj_d);
        const double dx = xj_d - xi_d, dy = yj_d - yi_d, dz = zj_d - zi_d;
        const double r2 = dx * dx + dy * dy + dz * dz;
        if (r2 > 0.0 && r2 < kRcutSq) {{
          b = static_cast<int>(static_cast<float>(r2) * kInvRcutSq32);
          if (b < 0) b = 0;
          if (b > 31) b = 31;
        }}
      }} else {{
        const float4 xj4 = __ldg(d_x4 + j);
        const float dx = xj4.x - xi4.x, dy = xj4.y - xi4.y, dz = xj4.z - xi4.z;
        const float r2 = fmaf(dx, dx, fmaf(dy, dy, dz * dz));
        if (r2 > 0.0f) {{
          if (r2 < kRcutSqF) {{
            b = static_cast<int>(r2 * kInvRcutSq32);
            if (b < 0) b = 0;
            if (b > 31) b = 31;
          }} else if constexpr (kIncludeSkin) {{
            b = 32;
          }}
        }}
      }}
    }}
    int32_t write_pos = -1;
#pragma unroll
    for (int k = 0; k < (kIncludeSkin ? 33 : 32); ++k) {{
      const unsigned m = __ballot_sync(0xffffffffu, b == k);
      if (b == k) {{
        write_pos = p[k] + __popc(m & lanemask_lt);
      }}
      p[k] += __popc(m);
    }}
    if (write_pos >= 0) {{
      d_col_idx[write_pos] = j;
    }}
  }}
}}

// --- One-shot GPU 3D Cell-List -> 32-bucket radial CSR (GQC_MLIP_NLIST_LAYOUT_CELL_AUTO) ---
// Operates directly on origin-shifted Angstrom float4 d_x4[0..nall) produced by pack_x4_kernel,
// eliminating the redundant external neighbor-list build + secondary scan on ago == 0 steps.
__device__ __forceinline__ int32_t cell_float_to_ordered_i32(float f) {{
  const int32_t i = __float_as_int(f);
  return (i >= 0) ? i : (i ^ 0x7FFFFFFF);
}}

__device__ __forceinline__ float cell_ordered_i32_to_float(int32_t i) {{
  return __int_as_float((i >= 0) ? i : (i ^ 0x7FFFFFFF));
}}

__global__ void __launch_bounds__(32) cell_init_bbox_kernel(int32_t* d_bbox_i) {{
  if (threadIdx.x == 0) {{
    d_bbox_i[0] = cell_float_to_ordered_i32(1e30f);
    d_bbox_i[1] = cell_float_to_ordered_i32(1e30f);
    d_bbox_i[2] = cell_float_to_ordered_i32(1e30f);
    d_bbox_i[3] = cell_float_to_ordered_i32(-1e30f);
    d_bbox_i[4] = cell_float_to_ordered_i32(-1e30f);
    d_bbox_i[5] = cell_float_to_ordered_i32(-1e30f);
  }}
}}

__global__ void __launch_bounds__(256) cell_compute_bbox_kernel(
    int32_t nall, const float4* __restrict__ d_x4, int32_t* __restrict__ d_bbox_i) {{
  float lo_x = 1e30f, lo_y = 1e30f, lo_z = 1e30f;
  float hi_x = -1e30f, hi_y = -1e30f, hi_z = -1e30f;
  const int32_t stride = static_cast<int32_t>(gridDim.x) * blockDim.x;
  for (int32_t a = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x; a < nall; a += stride) {{
    const float4 p = __ldg(d_x4 + a);
    lo_x = fminf(lo_x, p.x); lo_y = fminf(lo_y, p.y); lo_z = fminf(lo_z, p.z);
    hi_x = fmaxf(hi_x, p.x); hi_y = fmaxf(hi_y, p.y); hi_z = fmaxf(hi_z, p.z);
  }}
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {{
    lo_x = fminf(lo_x, __shfl_down_sync(0xffffffffu, lo_x, off));
    lo_y = fminf(lo_y, __shfl_down_sync(0xffffffffu, lo_y, off));
    lo_z = fminf(lo_z, __shfl_down_sync(0xffffffffu, lo_z, off));
    hi_x = fmaxf(hi_x, __shfl_down_sync(0xffffffffu, hi_x, off));
    hi_y = fmaxf(hi_y, __shfl_down_sync(0xffffffffu, hi_y, off));
    hi_z = fmaxf(hi_z, __shfl_down_sync(0xffffffffu, hi_z, off));
  }}
  if ((threadIdx.x & 31) == 0) {{
    atomicMin(d_bbox_i + 0, cell_float_to_ordered_i32(lo_x));
    atomicMin(d_bbox_i + 1, cell_float_to_ordered_i32(lo_y));
    atomicMin(d_bbox_i + 2, cell_float_to_ordered_i32(lo_z));
    atomicMax(d_bbox_i + 3, cell_float_to_ordered_i32(hi_x));
    atomicMax(d_bbox_i + 4, cell_float_to_ordered_i32(hi_y));
    atomicMax(d_bbox_i + 5, cell_float_to_ordered_i32(hi_z));
  }}
}}

__global__ void __launch_bounds__(32) cell_finalize_bbox_kernel(
    const int32_t* __restrict__ d_bbox_i, float* __restrict__ d_bbox_f) {{
  if (threadIdx.x < 6) d_bbox_f[threadIdx.x] = cell_ordered_i32_to_float(d_bbox_i[threadIdx.x]);
}}

__global__ void __launch_bounds__(256) cell_count_atoms_kernel(
    int32_t nall, float ox, float oy, float oz, float inv_hx, float inv_hy, float inv_hz,
    int32_t ncx, int32_t ncy, int32_t ncz, const float4* __restrict__ d_x4,
    int32_t* __restrict__ d_atom_cell, int32_t* __restrict__ d_cell_counts) {{
  const int32_t a = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (a >= nall) return;
  const float4 p = __ldg(d_x4 + a);
  int32_t cx = max(0, min(ncx - 1, static_cast<int32_t>(floorf((p.x - ox) * inv_hx))));
  int32_t cy = max(0, min(ncy - 1, static_cast<int32_t>(floorf((p.y - oy) * inv_hy))));
  int32_t cz = max(0, min(ncz - 1, static_cast<int32_t>(floorf((p.z - oz) * inv_hz))));
  const int32_t cid = (cz * ncy + cy) * ncx + cx;
  d_atom_cell[a] = cid;
  atomicAdd(d_cell_counts + cid, 1);
}}

__global__ void __launch_bounds__(256) cell_scatter_x4_kernel(
    int32_t nall, const float4* __restrict__ d_x4, const int32_t* __restrict__ d_atom_cell,
    int32_t* __restrict__ d_cell_write, float4* __restrict__ d_cell_x4) {{
  const int32_t a = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (a >= nall) return;
  const int32_t cid = d_atom_cell[a];
  const int32_t pos = atomicAdd(d_cell_write + cid, 1);
  const float4 p = __ldg(d_x4 + a);
  d_cell_x4[pos] = make_float4(p.x, p.y, p.z, __int_as_float(a));
}}

template <bool kIncludeSkin, int kWarpsPerBlk>
__global__ void __launch_bounds__(kWarpsPerBlk * 32) count_edges_cell_binned_warp_kernel(
    int32_t nlocal, int32_t ncx, int32_t ncy, int32_t ncz, float r_search_sq_f,
    const void* __restrict__ d_x, int32_t x_is_f32, double coord_scale,
    const float4* __restrict__ d_x4, const int32_t* __restrict__ d_atom_cell,
    const int32_t* __restrict__ d_cell_start, const float4* __restrict__ d_cell_x4,
    int32_t* __restrict__ d_counts, int32_t* __restrict__ d_bcounts,
    int32_t* __restrict__ d_dst_type_i32, int64_t* __restrict__ d_dst_type_i64) {{
  const int lane = threadIdx.x & 31;
  const int warp_in_blk = (kWarpsPerBlk == 1) ? 0 : (threadIdx.x >> 5);
  const int32_t i = static_cast<int32_t>(blockIdx.x) * kWarpsPerBlk + warp_in_blk;
  if (i >= nlocal) return;

  const float4 xi4 = __ldg(d_x4 + i);
  if (lane == 0) {{
    const int32_t ti = __float_as_int(xi4.w);
    d_dst_type_i32[i] = ti;
    if (d_dst_type_i64) d_dst_type_i64[i] = static_cast<int64_t>(ti);
  }}
  double xi_d = 0.0, yi_d = 0.0, zi_d = 0.0;
  if constexpr (!kIncludeSkin && kEdgeVecIsF64 != 0) {{
    load_pos_angstrom(d_x, x_is_f32, i, coord_scale, xi_d, yi_d, zi_d);
  }}

  const int32_t cid = d_atom_cell[i];
  const int32_t cx0 = cid % ncx;
  const int32_t tmp = cid / ncx;
  const int32_t cy0 = tmp % ncy;
  const int32_t cz0 = tmp / ncy;
  const int32_t xlo = max(0, cx0 - 1), xhi = min(ncx - 1, cx0 + 1);
  const int32_t ylo = max(0, cy0 - 1), yhi = min(ncy - 1, cy0 + 1);
  const int32_t zlo = max(0, cz0 - 1), zhi = min(ncz - 1, cz0 + 1);

  // Warp-distributed bucket counts: lane `b` owns bucket `b` (0..31), lane 0 owns skin bucket 32.
  // Eliminates the 33-register array AND skips empty/inactive buckets via active-bitmask peeling!
  int32_t my_bc = 0;
  int32_t bc32 = 0;
  constexpr float kRcutSqF = kRcutF * kRcutF;
  constexpr float kInvRcutSq32 = 32.0f / kRcutSqF;

  for (int32_t cz = zlo; cz <= zhi; ++cz) {{
    for (int32_t cy = ylo; cy <= yhi; ++cy) {{
      const int32_t base = (cz * ncy + cy) * ncx;
      const int32_t beg = d_cell_start[base + xlo];
      const int32_t end = d_cell_start[base + xhi + 1];
      for (int32_t k0 = beg; k0 < end; k0 += 32) {{
        const int32_t k = k0 + lane;
        int b = -1;
        if (k < end) {{
          const float4 p = __ldg(d_cell_x4 + k);
          const int32_t j = __float_as_int(p.w);
          const float dx = p.x - xi4.x, dy = p.y - xi4.y, dz = p.z - xi4.z;
          const float r2 = fmaf(dx, dx, fmaf(dy, dy, dz * dz));
          if (j != i && r2 > 0.0f && r2 < r_search_sq_f) {{
            if constexpr (!kIncludeSkin && kEdgeVecIsF64 != 0) {{
              double xj_d, yj_d, zj_d;
              load_pos_angstrom(d_x, x_is_f32, j, coord_scale, xj_d, yj_d, zj_d);
              const double dxd = xj_d - xi_d, dyd = yj_d - yi_d, dzd = zj_d - zi_d;
              const double r2d = dxd * dxd + dyd * dyd + dzd * dzd;
              if (r2d > 0.0 && r2d < kRcutSq) {{
                b = min(31, max(0, static_cast<int>(static_cast<float>(r2d) * kInvRcutSq32)));
              }}
            }} else if (r2 < kRcutSqF) {{
              b = min(31, max(0, static_cast<int>(r2 * kInvRcutSq32)));
            }} else if constexpr (kIncludeSkin) {{
              b = 32;
            }}
          }}
        }}
        uint32_t rem = __ballot_sync(0xffffffffu, b >= 0);
        while (rem != 0u) {{
          const int lead = __ffs(static_cast<int>(rem)) - 1;
          const int bk = __shfl_sync(0xffffffffu, b, lead);
          const uint32_t m = __ballot_sync(0xffffffffu, b == bk);
          const int cnt = __popc(m);
          if (lane == bk) my_bc += cnt;
          if constexpr (kIncludeSkin) {{
            if (bk == 32 && lane == 0) bc32 += cnt;
          }}
          rem &= ~m;
        }}
      }}
    }}
  }}
  d_bcounts[static_cast<size_t>(i) * 32 + lane] = my_bc;
  int32_t tot = my_bc;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {{
    tot += __shfl_down_sync(0xffffffffu, tot, off);
  }}
  if (lane == 0) {{
    d_counts[i] = kIncludeSkin ? (tot + bc32) : tot;
  }}
}}

template <bool kIncludeSkin, int kWarpsPerBlk>
__global__ void __launch_bounds__(kWarpsPerBlk * 32) fill_edges_cell_binned_warp_kernel(
    int32_t nlocal, int32_t ncx, int32_t ncy, int32_t ncz, float r_search_sq_f,
    const void* __restrict__ d_x, int32_t x_is_f32, double coord_scale,
    const float4* __restrict__ d_x4, const int32_t* __restrict__ d_atom_cell,
    const int32_t* __restrict__ d_cell_start, const float4* __restrict__ d_cell_x4,
    const int32_t* __restrict__ d_row_ptr, const int32_t* __restrict__ d_bcounts,
    int32_t* __restrict__ d_col_idx) {{
  const int lane = threadIdx.x & 31;
  const int warp_in_blk = (kWarpsPerBlk == 1) ? 0 : (threadIdx.x >> 5);
  const int32_t i = static_cast<int32_t>(blockIdx.x) * kWarpsPerBlk + warp_in_blk;
  if (i >= nlocal) return;

  const float4 xi4 = __ldg(d_x4 + i);
  double xi_d = 0.0, yi_d = 0.0, zi_d = 0.0;
  if constexpr (!kIncludeSkin && kEdgeVecIsF64 != 0) {{
    load_pos_angstrom(d_x, x_is_f32, i, coord_scale, xi_d, yi_d, zi_d);
  }}

  // Warp-distributed exclusive prefix sum of the 32 bucket offsets (1 register per lane!).
  const int32_t row_start = d_row_ptr[i];
  const int32_t bc_lane = d_bcounts[static_cast<size_t>(i) * 32 + lane];
  int32_t incl = bc_lane;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {{
    const int32_t nval = __shfl_up_sync(0xffffffffu, incl, off);
    if (lane >= off) incl += nval;
  }}
  int32_t my_p = row_start + (incl - bc_lane);
  int32_t p32 = row_start + __shfl_sync(0xffffffffu, incl, 31);

  const int32_t cid = d_atom_cell[i];
  const int32_t cx0 = cid % ncx;
  const int32_t tmp = cid / ncx;
  const int32_t cy0 = tmp % ncy;
  const int32_t cz0 = tmp / ncy;
  const int32_t xlo = max(0, cx0 - 1), xhi = min(ncx - 1, cx0 + 1);
  const int32_t ylo = max(0, cy0 - 1), yhi = min(ncy - 1, cy0 + 1);
  const int32_t zlo = max(0, cz0 - 1), zhi = min(ncz - 1, cz0 + 1);

  constexpr float kRcutSqF = kRcutF * kRcutF;
  constexpr float kInvRcutSq32 = 32.0f / kRcutSqF;
  const unsigned lanemask_lt = (1u << lane) - 1u;

  for (int32_t cz = zlo; cz <= zhi; ++cz) {{
    for (int32_t cy = ylo; cy <= yhi; ++cy) {{
      const int32_t base = (cz * ncy + cy) * ncx;
      const int32_t beg = d_cell_start[base + xlo];
      const int32_t end = d_cell_start[base + xhi + 1];
      for (int32_t k0 = beg; k0 < end; k0 += 32) {{
        const int32_t k = k0 + lane;
        int b = -1;
        int32_t j = 0;
        if (k < end) {{
          const float4 q = __ldg(d_cell_x4 + k);
          j = __float_as_int(q.w);
          const float dx = q.x - xi4.x, dy = q.y - xi4.y, dz = q.z - xi4.z;
          const float r2 = fmaf(dx, dx, fmaf(dy, dy, dz * dz));
          if (j != i && r2 > 0.0f && r2 < r_search_sq_f) {{
            if constexpr (!kIncludeSkin && kEdgeVecIsF64 != 0) {{
              double xj_d, yj_d, zj_d;
              load_pos_angstrom(d_x, x_is_f32, j, coord_scale, xj_d, yj_d, zj_d);
              const double dxd = xj_d - xi_d, dyd = yj_d - yi_d, dzd = zj_d - zi_d;
              const double r2d = dxd * dxd + dyd * dyd + dzd * dzd;
              if (r2d > 0.0 && r2d < kRcutSq) {{
                b = min(31, max(0, static_cast<int>(static_cast<float>(r2d) * kInvRcutSq32)));
              }}
            }} else if (r2 < kRcutSqF) {{
              b = min(31, max(0, static_cast<int>(r2 * kInvRcutSq32)));
            }} else if constexpr (kIncludeSkin) {{
              b = 32;
            }}
          }}
        }}
        int32_t write_pos = -1;
        uint32_t rem = __ballot_sync(0xffffffffu, b >= 0);
        while (rem != 0u) {{
          const int lead = __ffs(static_cast<int>(rem)) - 1;
          const int bk = __shfl_sync(0xffffffffu, b, lead);
          const uint32_t m = __ballot_sync(0xffffffffu, b == bk);
          const int32_t base_p =
              (bk < 32) ? __shfl_sync(0xffffffffu, my_p, bk) : __shfl_sync(0xffffffffu, p32, 0);
          if (b == bk) write_pos = base_p + __popc(m & lanemask_lt);
          const int cnt = __popc(m);
          if (lane == bk) my_p += cnt;
          if constexpr (kIncludeSkin) {{
            if (bk == 32 && lane == 0) p32 += cnt;
          }}
          rem &= ~m;
        }}
        if (write_pos >= 0) d_col_idx[write_pos] = j;
      }}
    }}
  }}
}}

// Pass 3 of 32-bucket radial-binned GPU CSR builder: pure 4B int32 col_idx write.
template <bool kIncludeSkin>
__global__ void __launch_bounds__(256) fill_edges_binned_kernel(
    int32_t inum,
    int32_t nlocal,
    const int32_t* __restrict__ d_ilist,
    const int32_t* __restrict__ d_numneigh,
    const int32_t* __restrict__ d_neighbors,
    const int32_t* __restrict__ d_in_row_ptr,
    int32_t neigh_stride,
    int32_t neigh_layout,
    int32_t neigh_mask,
    const void* __restrict__ d_x,
    int32_t x_is_f32,
    double coord_scale,
    const float4* __restrict__ d_x4,
    const int32_t* __restrict__ d_row_ptr,
    const int32_t* __restrict__ d_bcounts,
    int32_t* __restrict__ d_col_idx) {{
  const int32_t ii = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (ii >= inum) return;
  const int32_t i = d_ilist ? d_ilist[ii] : ii;
  if (i < 0 || i >= nlocal) return;

  const float4 xi4 = __ldg(d_x4 + i);
  double xi_d = 0.0, yi_d = 0.0, zi_d = 0.0;
  if constexpr (!kIncludeSkin && kEdgeVecIsF64 != 0) {{
    load_pos_angstrom(d_x, x_is_f32, i, coord_scale, xi_d, yi_d, zi_d);
  }}

  int32_t p[33];
  p[0] = d_row_ptr[i];
#pragma unroll
  for (int b = 0; b < 32; ++b) {{
    p[b + 1] = p[b] + d_bcounts[static_cast<size_t>(i) * 32 + b];
  }}

  const int32_t j_beg = (neigh_layout == GQC_MLIP_NLIST_LAYOUT_CSR) ? d_in_row_ptr[ii] : 0;
  const int32_t j_end = (neigh_layout == GQC_MLIP_NLIST_LAYOUT_CSR) ? d_in_row_ptr[ii + 1] : d_numneigh[i];

  constexpr float kRcutSqF = kRcutF * kRcutF;
  constexpr float kInvRcutSq32 = 32.0f / kRcutSqF;

  for (int32_t jj = j_beg; jj < j_end; ++jj) {{
    int32_t raw_j;
    if (neigh_layout == GQC_MLIP_NLIST_LAYOUT_COL_MAJOR) {{
      raw_j = d_neighbors[static_cast<size_t>(jj) * neigh_stride + i];
    }} else if (neigh_layout == GQC_MLIP_NLIST_LAYOUT_ROW_MAJOR) {{
      raw_j = d_neighbors[static_cast<size_t>(i) * neigh_stride + jj];
    }} else {{
      raw_j = d_neighbors[jj];
    }}
    const int32_t j = neigh_mask ? (raw_j & neigh_mask) : raw_j;
    if constexpr (!kIncludeSkin && kEdgeVecIsF64 != 0) {{
      double xj_d, yj_d, zj_d;
      load_pos_angstrom(d_x, x_is_f32, j, coord_scale, xj_d, yj_d, zj_d);
      const double dx = xj_d - xi_d, dy = yj_d - yi_d, dz = zj_d - zi_d;
      const double r2 = dx * dx + dy * dy + dz * dz;
      if (r2 > 0.0 && r2 < kRcutSq) {{
        int b = static_cast<int>(static_cast<float>(r2) * kInvRcutSq32);
        if (b < 0) b = 0;
        if (b > 31) b = 31;
        d_col_idx[p[b]++] = j;
      }}
    }} else {{
      const float4 xj4 = __ldg(d_x4 + j);
      const float dx = xj4.x - xi4.x, dy = xj4.y - xi4.y, dz = xj4.z - xi4.z;
      const float r2 = fmaf(dx, dx, fmaf(dy, dy, dz * dz));
      if (r2 > 0.0f) {{
        if (r2 < kRcutSqF) {{
          int b = static_cast<int>(r2 * kInvRcutSq32);
          if (b < 0) b = 0;
          if (b > 31) b = 31;
          d_col_idx[p[b]++] = j;
        }} else if constexpr (kIncludeSkin) {{
          d_col_idx[p[32]++] = j;
        }}
      }}
    }}
  }}
}}

// Lightweight copy when dynamic_arena moves during cuda_prepare (avoids re-running count_edges).
__global__ void __launch_bounds__(256) copy_i32_to_i64_kernel(
    int32_t nlocal, const int32_t* __restrict__ src, int64_t* __restrict__ dst) {{
  const int32_t i = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < nlocal) dst[i] = static_cast<int64_t>(src[i]);
}}

// Validate that every ghost atom index in [nlocal, nall) maps to a valid local owner in [0, nlocal).
__global__ void __launch_bounds__(256) validate_all_ghosts_kernel(
    int32_t nlocal,
    int32_t nall,
    const void* __restrict__ d_tag,
    const int32_t* __restrict__ d_map_array,
    int32_t tag_size,
    int32_t map_tag_max,
    int32_t* __restrict__ d_bad_ghost) {{
  const int32_t j = nlocal + static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (j >= nall) return;
  bool ok = false;
  if (d_map_array && d_tag) {{
    const int64_t t = (tag_size == 8)
                          ? reinterpret_cast<const int64_t*>(d_tag)[j]
                          : static_cast<int64_t>(reinterpret_cast<const int32_t*>(d_tag)[j]);
    if (t >= 0 && t <= map_tag_max) {{
      const int32_t owner = d_map_array[t];
      if (owner >= 0 && owner < nlocal) ok = true;
    }}
  }}
  if (!ok) atomicExch(d_bad_ghost, 1);
}}

// Validate that every ghost edge endpoint in d_col_idx maps to a valid local owner in [0, nlocal).
__global__ void __launch_bounds__(256) validate_ghost_owners_kernel(
    int32_t n_edges,
    int32_t nlocal,
    const int32_t* __restrict__ d_col_idx,
    const void* __restrict__ d_tag,
    const int32_t* __restrict__ d_map_array,
    int32_t tag_size,
    int32_t map_tag_max,
    int32_t* __restrict__ d_bad_ghost) {{
  const int32_t e = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (e >= n_edges) return;
  const int32_t j = d_col_idx[e];
  if (j < nlocal) return;
  bool ok = false;
  if (d_map_array && d_tag) {{
    const int64_t t = (tag_size == 8)
                          ? reinterpret_cast<const int64_t*>(d_tag)[j]
                          : static_cast<int64_t>(reinterpret_cast<const int32_t*>(d_tag)[j]);
    if (t >= 0 && t <= map_tag_max) {{
      const int32_t owner = d_map_array[t];
      if (owner >= 0 && owner < nlocal) ok = true;
    }}
  }}
  if (!ok) atomicExch(d_bad_ghost, 1);
}}

// Fold accumulated forces (FP32 or FP64) into double* d_f (+=), optionally folding periodic ghosts.
template <typename TForce>
__global__ void __launch_bounds__(256) finalize_forces_kernel(
    int32_t nlocal,
    int32_t nall,
    const TForce* __restrict__ d_f_buf,
    const void* __restrict__ d_tag,
    const int32_t* __restrict__ d_map_array,
    int32_t tag_size,
    int32_t map_tag_max,
    double force_scale,
    double* __restrict__ d_f) {{
  const int32_t idx = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= nall) return;
  double fx, fy, fz;
  if constexpr (sizeof(TForce) == 4) {{
    const float4 fv = reinterpret_cast<const float4*>(d_f_buf)[idx];
    fx = static_cast<double>(fv.x) * force_scale;
    fy = static_cast<double>(fv.y) * force_scale;
    fz = static_cast<double>(fv.z) * force_scale;
  }} else {{
    const size_t base = static_cast<size_t>(idx) * 4ULL;
    fx = static_cast<double>(d_f_buf[base + 0ULL]) * force_scale;
    fy = static_cast<double>(d_f_buf[base + 1ULL]) * force_scale;
    fz = static_cast<double>(d_f_buf[base + 2ULL]) * force_scale;
  }}
  if (idx < nlocal) {{
    atomicAdd(d_f + static_cast<size_t>(idx) * 3 + 0, fx);
    atomicAdd(d_f + static_cast<size_t>(idx) * 3 + 1, fy);
    atomicAdd(d_f + static_cast<size_t>(idx) * 3 + 2, fz);
  }} else {{
    // Honor local-only d_f[nlocal, 3] buffers when unused ghosts carry zero force.
    if (fx == 0.0 && fy == 0.0 && fz == 0.0) return;
    if (d_map_array && d_tag) {{
      int64_t t = (tag_size == 8)
                      ? reinterpret_cast<const int64_t*>(d_tag)[idx]
                      : static_cast<int64_t>(reinterpret_cast<const int32_t*>(d_tag)[idx]);
      int32_t owner = -1;
      if (t >= 0 && t <= map_tag_max) {{
        owner = d_map_array[t];
      }}
      if (owner >= 0 && owner < nlocal) {{
        atomicAdd(d_f + static_cast<size_t>(owner) * 3 + 0, fx);
        atomicAdd(d_f + static_cast<size_t>(owner) * 3 + 1, fy);
        atomicAdd(d_f + static_cast<size_t>(owner) * 3 + 2, fz);
      }} else {{
        d_f[static_cast<size_t>(idx) * 3 + 0] += fx;
        d_f[static_cast<size_t>(idx) * 3 + 1] += fy;
        d_f[static_cast<size_t>(idx) * 3 + 2] += fz;
      }}
    }} else {{
      d_f[static_cast<size_t>(idx) * 3 + 0] += fx;
      d_f[static_cast<size_t>(idx) * 3 + 1] += fy;
      d_f[static_cast<size_t>(idx) * 3 + 2] += fz;
    }}
  }}
}}

// Generic non-CSR-fused edge input upload kernel: materializes (E, 3) edge_vec
// (in full FP64 when TEdge=double), dst_idx, optional owner-mapped src_idx in [0, N),
// dst_type_e, src_type_e, and edge_mask from the active r < rcut CSR topology.
template <typename TEdge>
__global__ void __launch_bounds__(256) fill_generic_edges_kernel(
    int32_t nlocal,
    const int32_t* __restrict__ d_row_ptr,
    const int32_t* __restrict__ d_col_idx,
    const void* __restrict__ d_x,
    int32_t x_is_f32,
    double coord_scale,
    const float4* __restrict__ d_x4,
    const void* __restrict__ d_tag,
    const int32_t* __restrict__ d_map_array,
    int32_t tag_size,
    int32_t map_tag_max,
    TEdge* __restrict__ d_edge_vec,
    int64_t* __restrict__ d_dst_idx,
    int64_t* __restrict__ d_src_idx,
    int64_t* __restrict__ d_dst_type_e,
    int64_t* __restrict__ d_src_type_e,
    uint8_t* __restrict__ d_edge_mask) {{
  const int32_t i = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= nlocal) return;
  const int32_t e_beg = d_row_ptr[i];
  const int32_t e_end = d_row_ptr[i + 1];
  const float4 xi4 = __ldg(d_x4 + i);
  const int64_t ti = static_cast<int64_t>(__float_as_int(xi4.w));
  double xi_d = 0.0, yi_d = 0.0, zi_d = 0.0;
  if constexpr (sizeof(TEdge) == 8) {{
    load_pos_angstrom(d_x, x_is_f32, i, coord_scale, xi_d, yi_d, zi_d);
  }}
  for (int32_t e = e_beg; e < e_end; ++e) {{
    const int32_t j = d_col_idx[e];
    const float4 xj4 = __ldg(d_x4 + j);
    if (d_edge_vec) {{
      if constexpr (sizeof(TEdge) == 8) {{
        double xj_d, yj_d, zj_d;
        load_pos_angstrom(d_x, x_is_f32, j, coord_scale, xj_d, yj_d, zj_d);
        d_edge_vec[static_cast<size_t>(e) * 3ULL + 0ULL] = static_cast<TEdge>(xj_d - xi_d);
        d_edge_vec[static_cast<size_t>(e) * 3ULL + 1ULL] = static_cast<TEdge>(yj_d - yi_d);
        d_edge_vec[static_cast<size_t>(e) * 3ULL + 2ULL] = static_cast<TEdge>(zj_d - zi_d);
      }} else {{
        d_edge_vec[static_cast<size_t>(e) * 3ULL + 0ULL] = static_cast<TEdge>(xj4.x - xi4.x);
        d_edge_vec[static_cast<size_t>(e) * 3ULL + 1ULL] = static_cast<TEdge>(xj4.y - xi4.y);
        d_edge_vec[static_cast<size_t>(e) * 3ULL + 2ULL] = static_cast<TEdge>(xj4.z - xi4.z);
      }}
    }}
    if (d_dst_idx) d_dst_idx[e] = static_cast<int64_t>(i);
    if (d_src_idx) {{
      int32_t owner = j;
      if (j >= nlocal && d_map_array && d_tag) {{
        const int64_t t = (tag_size == 8)
                              ? reinterpret_cast<const int64_t*>(d_tag)[j]
                              : static_cast<int64_t>(reinterpret_cast<const int32_t*>(d_tag)[j]);
        if (t >= 0 && t <= map_tag_max) {{
          const int32_t mapped = d_map_array[t];
          if (mapped >= 0 && mapped < nlocal) owner = mapped;
        }}
      }}
      d_src_idx[e] = static_cast<int64_t>((owner >= 0 && owner < nlocal) ? owner : 0);
    }}
    if (d_dst_type_e) d_dst_type_e[e] = ti;
    if (d_src_type_e) d_src_type_e[e] = static_cast<int64_t>(__float_as_int(xj4.w));
    if (d_edge_mask) d_edge_mask[e] = 1u;
  }}
}}

// Model-agnostic same-center edge-pair counts and index builder (P = sum_i deg(i)^2)
// used by angular 3-body and edge-pair attention models (e.g. SE-E3, DPA1, DPA2, DPA3).
__global__ void __launch_bounds__(256) count_edge_pairs_kernel(
    int32_t nlocal,
    const int32_t* __restrict__ d_row_ptr,
    int64_t* __restrict__ d_pair_counts) {{
  const int32_t i = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) +
                    static_cast<int32_t>(threadIdx.x);
  if (i >= nlocal) {{
    if (i == nlocal) d_pair_counts[nlocal] = 0;
    return;
  }}
  const int64_t deg = static_cast<int64_t>(d_row_ptr[i + 1] - d_row_ptr[i]);
  d_pair_counts[i] = deg * deg;
}}

__global__ void __launch_bounds__(256) fill_edge_pairs_kernel(
    int32_t nlocal,
    const int32_t* __restrict__ d_row_ptr,
    const int64_t* __restrict__ d_pair_ptr,
    int64_t* __restrict__ d_pair_q,
    int64_t* __restrict__ d_pair_k,
    int64_t* __restrict__ d_pair_dst) {{
  const int32_t i = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) +
                    static_cast<int32_t>(threadIdx.x);
  if (i >= nlocal) return;
  const int32_t e_beg = d_row_ptr[i];
  const int32_t deg = d_row_ptr[i + 1] - e_beg;
  int64_t p = d_pair_ptr[i];
  for (int32_t a = 0; a < deg; ++a) {{
    const int64_t eq = static_cast<int64_t>(e_beg + a);
    for (int32_t b = 0; b < deg; ++b) {{
      if (d_pair_q) d_pair_q[p] = eq;
      if (d_pair_k) d_pair_k[p] = static_cast<int64_t>(e_beg + b);
      if (d_pair_dst) d_pair_dst[p] = static_cast<int64_t>(i);
      ++p;
    }}
  }}
}}

// Model-agnostic dense-nlist input packers & coordinate-gradient force/virial scatter.
// Populates extended_coord[0..nall), extended_atype[0..nall), local_atype[0..nlocal),
// and periodic-ghost owner mapping[0..nall) directly on GPU.
template <typename TCoord>
__global__ void __launch_bounds__(256) fill_dense_atoms_kernel(
    int32_t nlocal,
    int32_t nall,
    const void* __restrict__ d_x,
    int32_t x_is_f32,
    double coord_scale,
    const float4* __restrict__ d_x4,
    const void* __restrict__ d_tag,
    const int32_t* __restrict__ d_map_array,
    int32_t tag_size,
    int32_t map_tag_max,
    TCoord* __restrict__ d_ext_coord,
    int64_t* __restrict__ d_ext_atype,
    int64_t* __restrict__ d_local_atype,
    int64_t* __restrict__ d_mapping,
    int64_t* __restrict__ d_local_idx) {{
  const int32_t k = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (k >= nall) return;
  if (d_ext_coord) {{
    double xk, yk, zk;
    load_pos_angstrom(d_x, x_is_f32, k, coord_scale, xk, yk, zk);
    d_ext_coord[static_cast<size_t>(k) * 3ULL + 0ULL] = static_cast<TCoord>(xk);
    d_ext_coord[static_cast<size_t>(k) * 3ULL + 1ULL] = static_cast<TCoord>(yk);
    d_ext_coord[static_cast<size_t>(k) * 3ULL + 2ULL] = static_cast<TCoord>(zk);
  }}
  const int64_t tk = static_cast<int64_t>(__float_as_int(__ldg(d_x4 + k).w));
  if (d_ext_atype) d_ext_atype[k] = tk;
  if (k < nlocal && d_local_atype) d_local_atype[k] = tk;
  if (k < nlocal && d_local_idx) d_local_idx[k] = static_cast<int64_t>(k);
  if (d_mapping) {{
    int32_t owner = k;
    if (k >= nlocal && d_map_array && d_tag) {{
      const int64_t t = (tag_size == 8)
                            ? reinterpret_cast<const int64_t*>(d_tag)[k]
                            : static_cast<int64_t>(reinterpret_cast<const int32_t*>(d_tag)[k]);
      if (t >= 0 && t <= map_tag_max) {{
        const int32_t mapped = d_map_array[t];
        if (mapped >= 0 && mapped < nlocal) owner = mapped;
      }}
    }}
    d_mapping[k] = static_cast<int64_t>((owner >= 0 && owner < nlocal) ? owner : 0);
  }}
}}

// Pack active r < rcut CSR neighbors into fixed-width dense nlist[nlocal, kNlistSelTotal]
// and nlist_mask[nlocal, kNlistSelTotal]. Because d_col_idx is radially binned, overflow
// beyond sel retains the closest neighbors; padded slots receive index 0 with mask 0.
__global__ void __launch_bounds__(256) fill_dense_nlist_kernel(
    int32_t nlocal,
    const int32_t* __restrict__ d_row_ptr,
    const int32_t* __restrict__ d_col_idx,
    const float4* __restrict__ d_x4,
    int64_t* __restrict__ d_nlist,
    uint8_t* __restrict__ d_nlist_mask) {{
  const int32_t i = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= nlocal) return;
  const size_t base = static_cast<size_t>(i) * static_cast<size_t>(kNlistSelTotal);
  for (int32_t s = 0; s < kNlistSelTotal; ++s) {{
    if (d_nlist) d_nlist[base + s] = 0;
    if (d_nlist_mask) d_nlist_mask[base + s] = 0u;
  }}
  const int32_t e_beg = d_row_ptr[i];
  const int32_t e_end = d_row_ptr[i + 1];
  if constexpr (kNlistMixedTypes != 0) {{
    int32_t cnt = 0;
    for (int32_t e = e_beg; e < e_end && cnt < kNlistSelTotal; ++e) {{
      if (d_nlist) d_nlist[base + cnt] = static_cast<int64_t>(d_col_idx[e]);
      if (d_nlist_mask) d_nlist_mask[base + cnt] = 1u;
      ++cnt;
    }}
  }} else if constexpr (kNlistSelCount <= 16) {{
    int32_t cnt[kNlistSelCount] = {{0}};
    for (int32_t e = e_beg; e < e_end; ++e) {{
      const int32_t j = d_col_idx[e];
      const int32_t tj = __float_as_int(__ldg(d_x4 + j).w);
      if (tj >= 0 && tj < kNlistSelCount) {{
        const int32_t pos = kNlistSelOffsets[tj] + cnt[tj];
        if (pos < kNlistSelOffsets[tj + 1]) {{
          if (d_nlist) d_nlist[base + pos] = static_cast<int64_t>(j);
          if (d_nlist_mask) d_nlist_mask[base + pos] = 1u;
          ++cnt[tj];
        }}
      }}
    }}
  }} else {{
    for (int32_t t = 0; t < kNlistSelCount; ++t) {{
      int32_t pos = kNlistSelOffsets[t];
      const int32_t lim = kNlistSelOffsets[t + 1];
      for (int32_t e = e_beg; e < e_end && pos < lim; ++e) {{
        const int32_t j = d_col_idx[e];
        if (__float_as_int(__ldg(d_x4 + j).w) == t) {{
          if (d_nlist) d_nlist[base + pos] = static_cast<int64_t>(j);
          if (d_nlist_mask) d_nlist_mask[base + pos] = 1u;
          ++pos;
        }}
      }}
    }}
  }}
}}

// Dense-nlist coordinate-gradient -> conservative forces F_k = -dE/dx_k and
// exact periodic virial W_ab = sum_(k<nall) x_(k,a) * F_(k,b) (translation-invariant).
template <typename TGrad>
__global__ void __launch_bounds__(256) scatter_coord_grad_kernel(
    int32_t nall,
    const void* __restrict__ d_x,
    int32_t x_is_f32,
    double coord_scale,
    const TGrad* __restrict__ d_coord_grad,
    TGrad* __restrict__ d_f_buf,
    double* __restrict__ d_virial6,
    int32_t compute_virial) {{
  const int32_t k = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  double v0 = 0.0, v1 = 0.0, v2 = 0.0, v3 = 0.0, v4 = 0.0, v5 = 0.0;
  if (k < nall) {{
    const TGrad fx = -d_coord_grad[static_cast<size_t>(k) * 3ULL + 0ULL];
    const TGrad fy = -d_coord_grad[static_cast<size_t>(k) * 3ULL + 1ULL];
    const TGrad fz = -d_coord_grad[static_cast<size_t>(k) * 3ULL + 2ULL];
    d_f_buf[static_cast<size_t>(k) * 4ULL + 0ULL] = fx;
    d_f_buf[static_cast<size_t>(k) * 4ULL + 1ULL] = fy;
    d_f_buf[static_cast<size_t>(k) * 4ULL + 2ULL] = fz;
    if (compute_virial) {{
      double xk, yk, zk;
      load_pos_angstrom(d_x, x_is_f32, k, coord_scale, xk, yk, zk);
      const double fxd = static_cast<double>(fx);
      const double fyd = static_cast<double>(fy);
      const double fzd = static_cast<double>(fz);
      v0 = xk * fxd;
      v1 = yk * fyd;
      v2 = zk * fzd;
      v3 = 0.5 * (xk * fyd + yk * fxd);
      v4 = 0.5 * (xk * fzd + zk * fxd);
      v5 = 0.5 * (yk * fzd + zk * fyd);
    }}
  }}
  if (compute_virial) {{
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {{
      v0 += __shfl_down_sync(0xffffffffu, v0, off);
      v1 += __shfl_down_sync(0xffffffffu, v1, off);
      v2 += __shfl_down_sync(0xffffffffu, v2, off);
      v3 += __shfl_down_sync(0xffffffffu, v3, off);
      v4 += __shfl_down_sync(0xffffffffu, v4, off);
      v5 += __shfl_down_sync(0xffffffffu, v5, off);
    }}
    if ((threadIdx.x & 31) == 0) {{
      atomicAdd(d_virial6 + 0, v0);
      atomicAdd(d_virial6 + 1, v1);
      atomicAdd(d_virial6 + 2, v2);
      atomicAdd(d_virial6 + 3, v3);
      atomicAdd(d_virial6 + 4, v4);
      atomicAdd(d_virial6 + 5, v5);
    }}
  }}
}}

// Generic non-CSR-fused edge gradient -> force & virial scatter kernel.
// edge_vec_e = x_j - x_i and edge_grad_e = dE/d(x_j - x_i), so F_i += +g and F_j += -g.
// Preserves full FP64 force precision when TGrad is double.
template <typename TGrad>
__global__ void __launch_bounds__(256) scatter_edge_grad_kernel(
    int32_t nlocal,
    const int32_t* __restrict__ d_row_ptr,
    const int32_t* __restrict__ d_col_idx,
    const void* __restrict__ d_x,
    int32_t x_is_f32,
    double coord_scale,
    const float4* __restrict__ d_x4,
    const TGrad* __restrict__ d_edge_grad,
    TGrad* __restrict__ d_f_buf,
    double* __restrict__ d_virial6,
    int32_t compute_virial) {{
  const int32_t i = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= nlocal) return;
  const int32_t e_beg = d_row_ptr[i];
  const int32_t e_end = d_row_ptr[i + 1];
  const float4 xi4 = __ldg(d_x4 + i);
  double xi_d = 0.0, yi_d = 0.0, zi_d = 0.0;
  if (compute_virial && kEdgeVecIsF64 != 0) {{
    load_pos_angstrom(d_x, x_is_f32, i, coord_scale, xi_d, yi_d, zi_d);
  }}
  TGrad fx_i = static_cast<TGrad>(0), fy_i = static_cast<TGrad>(0), fz_i = static_cast<TGrad>(0);
  double v0 = 0.0, v1 = 0.0, v2 = 0.0, v3 = 0.0, v4 = 0.0, v5 = 0.0;
  for (int32_t e = e_beg; e < e_end; ++e) {{
    const int32_t j = d_col_idx[e];
    const TGrad gx = d_edge_grad[static_cast<size_t>(e) * 3ULL + 0ULL];
    const TGrad gy = d_edge_grad[static_cast<size_t>(e) * 3ULL + 1ULL];
    const TGrad gz = d_edge_grad[static_cast<size_t>(e) * 3ULL + 2ULL];
    const double gxd = static_cast<double>(gx);
    const double gyd = static_cast<double>(gy);
    const double gzd = static_cast<double>(gz);
    fx_i += gx;
    fy_i += gy;
    fz_i += gz;
    atomicAdd(d_f_buf + static_cast<size_t>(j) * 4ULL + 0ULL, -gx);
    atomicAdd(d_f_buf + static_cast<size_t>(j) * 4ULL + 1ULL, -gy);
    atomicAdd(d_f_buf + static_cast<size_t>(j) * 4ULL + 2ULL, -gz);
    if (compute_virial) {{
      double dx, dy, dz;
      if constexpr (kEdgeVecIsF64 != 0) {{
        double xj_d, yj_d, zj_d;
        load_pos_angstrom(d_x, x_is_f32, j, coord_scale, xj_d, yj_d, zj_d);
        dx = xj_d - xi_d; dy = yj_d - yi_d; dz = zj_d - zi_d;
      }} else {{
        const float4 xj4 = __ldg(d_x4 + j);
        dx = static_cast<double>(xj4.x - xi4.x);
        dy = static_cast<double>(xj4.y - xi4.y);
        dz = static_cast<double>(xj4.z - xi4.z);
      }}
      v0 -= dx * gxd;
      v1 -= dy * gyd;
      v2 -= dz * gzd;
      v3 -= 0.5 * (dx * gyd + dy * gxd);
      v4 -= 0.5 * (dx * gzd + dz * gxd);
      v5 -= 0.5 * (dy * gzd + dz * gyd);
    }}
  }}
  if (e_end > e_beg) {{
    atomicAdd(d_f_buf + static_cast<size_t>(i) * 4ULL + 0ULL, fx_i);
    atomicAdd(d_f_buf + static_cast<size_t>(i) * 4ULL + 1ULL, fy_i);
    atomicAdd(d_f_buf + static_cast<size_t>(i) * 4ULL + 2ULL, fz_i);
    if (compute_virial) {{
      atomicAdd(d_virial6 + 0, v0);
      atomicAdd(d_virial6 + 1, v1);
      atomicAdd(d_virial6 + 2, v2);
      atomicAdd(d_virial6 + 3, v3);
      atomicAdd(d_virial6 + 4, v4);
      atomicAdd(d_virial6 + 5, v5);
    }}
  }}
}}

template <typename T>
__global__ void __launch_bounds__(256) copy_scaled_eatom_kernel(
    int32_t nlocal, const T* __restrict__ src, double scale, double* __restrict__ dst) {{
  const int32_t i = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < nlocal) dst[i] = static_cast<double>(src[i]) * scale;
}}

template <typename T>
__global__ void __launch_bounds__(32) pack_ev_out_kernel(
    const T* __restrict__ d_energy,
    const double* __restrict__ d_virial6,
    double ener_scale,
    double vir_scale,
    int32_t compute_virial,
    double* __restrict__ d_ev7) {{
  if (threadIdx.x == 0) {{
    d_ev7[0] = static_cast<double>(*d_energy) * ener_scale;
    if (compute_virial) {{
      for (int k = 0; k < 6; ++k) d_ev7[1 + k] = d_virial6[k] * vir_scale;
    }} else {{
      for (int k = 0; k < 6; ++k) d_ev7[1 + k] = 0.0;
    }}
  }}
}}

// Minimal self-contained FIPS 180-4 SHA-256 used at load time to verify that
// the loaded sidecar weights file matches kModelInfo.weights_sha256.
static std::string sha256_hex(const uint8_t* data, size_t len) {{
  static constexpr uint32_t kK[64] = {{
      0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
      0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
      0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
      0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
      0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
      0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
      0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
      0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
  }};
  uint32_t h[8] = {{
      0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
      0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u,
  }};
  auto rotr = [](uint32_t x, uint32_t n) -> uint32_t {{ return (x >> n) | (x << (32u - n)); }};
  auto process_block = [&](const uint8_t blk[64]) {{
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {{
      w[i] = (static_cast<uint32_t>(blk[i * 4 + 0]) << 24) |
             (static_cast<uint32_t>(blk[i * 4 + 1]) << 16) |
             (static_cast<uint32_t>(blk[i * 4 + 2]) << 8) |
             static_cast<uint32_t>(blk[i * 4 + 3]);
    }}
    for (int i = 16; i < 64; ++i) {{
      const uint32_t s0 = rotr(w[i - 15], 7u) ^ rotr(w[i - 15], 18u) ^ (w[i - 15] >> 3);
      const uint32_t s1 = rotr(w[i - 2], 17u) ^ rotr(w[i - 2], 19u) ^ (w[i - 2] >> 10);
      w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }}
    uint32_t a = h[0], b = h[1], c = h[2], d = h[3];
    uint32_t e = h[4], f = h[5], g = h[6], hh = h[7];
    for (int i = 0; i < 64; ++i) {{
      const uint32_t S1 = rotr(e, 6u) ^ rotr(e, 11u) ^ rotr(e, 25u);
      const uint32_t ch = (e & f) ^ ((~e) & g);
      const uint32_t t1 = hh + S1 + ch + kK[i] + w[i];
      const uint32_t S0 = rotr(a, 2u) ^ rotr(a, 13u) ^ rotr(a, 22u);
      const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
      const uint32_t t2 = S0 + maj;
      hh = g; g = f; f = e; e = d + t1;
      d = c; c = b; b = a; a = t1 + t2;
    }}
    h[0] += a; h[1] += b; h[2] += c; h[3] += d;
    h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
  }};
  size_t off = 0;
  while (off + 64 <= len) {{
    process_block(data + off);
    off += 64;
  }}
  uint8_t tail[128] = {{}};
  const size_t rem = len - off;
  for (size_t i = 0; i < rem; ++i) tail[i] = data[off + i];
  tail[rem] = 0x80u;
  const size_t pad_len = (rem < 56) ? 64 : 128;
  const uint64_t bit_len = static_cast<uint64_t>(len) * 8ULL;
  for (int i = 0; i < 8; ++i) {{
    tail[pad_len - 1 - i] = static_cast<uint8_t>((bit_len >> (i * 8)) & 0xffu);
  }}
  process_block(tail);
  if (pad_len == 128) process_block(tail + 64);
  static constexpr char kHex[] = "0123456789abcdef";
  std::string out(64, '0');
  for (int i = 0; i < 8; ++i) {{
    for (int j = 0; j < 8; ++j) {{
      out[static_cast<size_t>(i * 8 + j)] = kHex[(h[i] >> ((7 - j) * 4)) & 0xfu];
    }}
  }}
  return out;
}}

static std::string default_weights_path() {{
  Dl_info info;
  if (dladdr(reinterpret_cast<const void*>(&kModelInfo), &info) != 0 && info.dli_fname) {{
    std::string p(info.dli_fname);
    if (p.size() > 3 && p.compare(p.size() - 3, 3, ".so") == 0) {{
      return p.substr(0, p.size() - 3) + ".weights.bin";
    }}
    return p + ".weights.bin";
  }}
  return "{_escape_c_str(model_id)}.weights.bin";
}}

}} // namespace {prefix}bridge

struct gqc_mlip_cuda_context_t {{
  {prefix}CudaContext* core = nullptr;
  std::string last_error;

  // Persistent GPU CSR & reduction scratch (grown lazily).
  int32_t cap_nlocal = 0;
  int32_t cap_nall = 0;
  int32_t cap_edges = 0;
  int32_t cached_nlocal = 0;
  int32_t cached_edges = 0;
  int64_t cached_pairs = 0;

  int32_t* d_counts = nullptr;
  int32_t* d_bcounts = nullptr;
  int32_t* d_row_ptr = nullptr;
  int64_t* d_pair_counts = nullptr;
  int64_t* d_pair_ptr = nullptr;
  int32_t* d_dst_type_i32 = nullptr;
  int32_t* d_col_idx = nullptr;
  float4* d_x4 = nullptr;
  float* d_f_f32 = nullptr;
  double* d_f_f64 = nullptr;
  int32_t* d_bad_ghost = nullptr;
  uint32_t* d_species_mask = nullptr;
  int32_t cached_act_p = 0;
  int32_t cached_act_types[4] = {{0, 0, 0, 0}};
  double* d_virial6 = nullptr;
  double* d_ev7 = nullptr;
  double* h_ev7_pinned = nullptr;
  void* d_cub_tmp = nullptr;
  size_t cub_tmp_bytes = 0;

  // Optional one-shot GPU 3D cell-list scratch (allocated lazily only for CELL_AUTO).
  int32_t cap_cell_nall = 0;
  int32_t cap_cell_cells = 0;
  int32_t* d_cell_atom = nullptr;
  float4* d_cell_x4 = nullptr;
  int32_t* d_cell_counts = nullptr;
  int32_t* d_cell_start = nullptr;
  int32_t* d_cell_write = nullptr;
  float* d_cell_bbox = nullptr;
  float* h_cell_bbox_pinned = nullptr;

  // Host eval staging buffers (used only by eval_host).
  double* d_host_x = nullptr;
  int32_t* d_host_type = nullptr;
  int32_t* d_host_tag = nullptr;
  int32_t* d_host_map = nullptr;
  double* d_host_f = nullptr;
  double* d_host_eatom = nullptr;
  int32_t* d_host_row_ptr = nullptr;
  int32_t* d_host_col_idx = nullptr;
  int32_t cap_host_nall = 0;
  int32_t cap_host_edges = 0;
  cudaStream_t l2_pinned_stream = nullptr;

  // Whole-step CUDA Graph LRU cache (reused across BOTH kCsrFused and general
  // non-fused MLIP models whenever buffer pointers, offsets version, and edge
  // counts match!).
  static constexpr int kMaxGraphCache = 16;
  struct GraphCacheEntry {{
    cudaGraphExec_t exec = nullptr;
    uint64_t lru_tick = 0;
    int32_t nlocal = 0;
    int32_t nall = 0;
    int32_t n_edges = -1;
    int64_t n_pairs = -1;
    const void* dx = nullptr;
    const int32_t* dtype = nullptr;
    const int32_t* dremap = nullptr;
    double* df = nullptr;
    double* deatom = nullptr;
    const void* dtag = nullptr;
    const int32_t* dmap = nullptr;
    const void* dyn_arena = nullptr;
    uint64_t dyn_ver = 0;
    int32_t x_is_f32 = 0;
    int32_t compute_energy = 0;
    int32_t compute_virial = 0;
    int32_t type_remap_len = 0;
    int32_t tag_size = 0;
    int32_t map_tag_max = 0;
    double coord_scale = 0.0;
    double ener_scale = 0.0;
    double force_scale = 0.0;
    double vir_scale = 0.0;
    bool pack_x4_now = false;
    int32_t act_p = 0;
    int32_t act_types[4] = {{0, 0, 0, 0}};
  }};
  GraphCacheEntry graph_cache[kMaxGraphCache];
  uint64_t graph_lru_clock = 0;
  int32_t last_seen_edges = -1;

  // Cached [nlocal, nall) ghost-owner validation so ago > 0 skips sync entirely.
  bool ghosts_validated = false;
  int32_t gv_nlocal = 0;
  int32_t gv_nall = 0;
  const void* gv_dtag = nullptr;
  const int32_t* gv_dmap = nullptr;
  int32_t gv_tag_size = 0;
  int32_t gv_map_tag_max = 0;

  void invalidate_graph() {{
    for (int k = 0; k < kMaxGraphCache; ++k) {{
      if (graph_cache[k].exec) {{
        cudaGraphExecDestroy(graph_cache[k].exec);
        graph_cache[k].exec = nullptr;
      }}
    }}
  }}

  bool ensure_node_caps(int32_t nlocal, int32_t nall) {{
    if (nlocal > cap_nlocal) {{
      const int32_t cap = nlocal + (nlocal >> 3) + 64;
      int32_t* new_counts = nullptr;
      int32_t* new_bcounts = nullptr;
      int32_t* new_row_ptr = nullptr;
      int64_t* new_pair_counts = nullptr;
      int64_t* new_pair_ptr = nullptr;
      int32_t* new_dst_type = nullptr;
      void* new_cub_tmp = nullptr;
      size_t req_cub = 0;
      bool ok =
          cudaMalloc(&new_counts, static_cast<size_t>(cap + 1) * sizeof(int32_t)) == cudaSuccess &&
          cudaMalloc(&new_bcounts, static_cast<size_t>(cap) * 32 * sizeof(int32_t)) == cudaSuccess &&
          cudaMalloc(&new_row_ptr, static_cast<size_t>(cap + 1) * sizeof(int32_t)) == cudaSuccess &&
          cudaMalloc(&new_dst_type, static_cast<size_t>(cap) * sizeof(int32_t)) == cudaSuccess;
      if (ok && {prefix}bridge::kPSymId >= 0) {{
        ok =
            cudaMalloc(&new_pair_counts, static_cast<size_t>(cap + 1) * sizeof(int64_t)) == cudaSuccess &&
            cudaMalloc(&new_pair_ptr, static_cast<size_t>(cap + 1) * sizeof(int64_t)) == cudaSuccess;
      }}
      if (ok) {{
        size_t req_cub_pair = 0;
        if (cub::DeviceScan::ExclusiveSum(nullptr, req_cub, new_counts, new_row_ptr, cap + 1) != cudaSuccess) {{
          ok = false;
        }} else if ({prefix}bridge::kPSymId >= 0 &&
                   cub::DeviceScan::ExclusiveSum(nullptr, req_cub_pair, new_pair_counts, new_pair_ptr, cap + 1) != cudaSuccess) {{
          ok = false;
        }} else {{
          if (req_cub_pair > req_cub) req_cub = req_cub_pair;
          if (req_cub > cub_tmp_bytes) {{
            ok = (cudaMalloc(&new_cub_tmp, req_cub) == cudaSuccess);
          }}
        }}
      }}
      if (!ok) {{
        if (new_cub_tmp) cudaFree(new_cub_tmp);
        if (new_dst_type) cudaFree(new_dst_type);
        if (new_pair_ptr) cudaFree(new_pair_ptr);
        if (new_pair_counts) cudaFree(new_pair_counts);
        if (new_row_ptr) cudaFree(new_row_ptr);
        if (new_bcounts) cudaFree(new_bcounts);
        if (new_counts) cudaFree(new_counts);
        return false;
      }}
      invalidate_graph();
      if (d_counts) cudaFree(d_counts);
      if (d_bcounts) cudaFree(d_bcounts);
      if (d_row_ptr) cudaFree(d_row_ptr);
      if (d_pair_counts) cudaFree(d_pair_counts);
      if (d_pair_ptr) cudaFree(d_pair_ptr);
      if (d_dst_type_i32) cudaFree(d_dst_type_i32);
      d_counts = new_counts;
      d_bcounts = new_bcounts;
      d_row_ptr = new_row_ptr;
      d_pair_counts = new_pair_counts;
      d_pair_ptr = new_pair_ptr;
      d_dst_type_i32 = new_dst_type;
      if (new_cub_tmp) {{
        if (d_cub_tmp) cudaFree(d_cub_tmp);
        d_cub_tmp = new_cub_tmp;
        cub_tmp_bytes = req_cub;
      }}
      cap_nlocal = cap;
    }}
    if (nall > cap_nall) {{
      const int32_t cap = nall + (nall >> 3) + 64;
      float4* new_x4 = nullptr;
      float* new_f = nullptr;
      double* new_f64 = nullptr;
      constexpr bool kNeedF64Force =
          (!{prefix}bridge::kCsrFused &&
           (({prefix}bridge::kIsDenseNlist && sizeof({coord_grad_ctype}) == 8) ||
            (!{prefix}bridge::kIsDenseNlist && sizeof({edge_grad_ctype}) == 8)));
      bool ok =
          cudaMalloc(&new_x4, static_cast<size_t>(cap) * sizeof(float4)) == cudaSuccess &&
          cudaMalloc(&new_f, static_cast<size_t>(cap) * 4 * sizeof(float)) == cudaSuccess;
      if (ok && kNeedF64Force) {{
        ok = (cudaMalloc(&new_f64, static_cast<size_t>(cap) * 4 * sizeof(double)) == cudaSuccess);
      }}
      if (!ok) {{
        if (new_f64) cudaFree(new_f64);
        if (new_f) cudaFree(new_f);
        if (new_x4) cudaFree(new_x4);
        return false;
      }}
      invalidate_graph();
      if (d_x4) cudaFree(d_x4);
      if (d_f_f32) cudaFree(d_f_f32);
      if (d_f_f64) cudaFree(d_f_f64);
      d_x4 = new_x4;
      d_f_f32 = new_f;
      d_f_f64 = new_f64;
      cap_nall = cap;
    }}
    return true;
  }}

  bool ensure_cell_caps(int32_t nall, int32_t ncells, int32_t nlocal) {{
    if (!d_cell_bbox) {{
      if (cudaMalloc(&d_cell_bbox, 12 * sizeof(float)) != cudaSuccess) {{
        d_cell_bbox = nullptr;
        return false;
      }}
    }}
    if (!h_cell_bbox_pinned) {{
      if (cudaHostAlloc(&h_cell_bbox_pinned, 6 * sizeof(float), cudaHostAllocDefault) != cudaSuccess) {{
        h_cell_bbox_pinned = nullptr;
        return false;
      }}
    }}
    if (nall > cap_cell_nall) {{
      const int32_t cap = nall + (nall >> 2) + 256;
      int32_t* na = nullptr;
      float4* nx4 = nullptr;
      if (cudaMalloc(&na, static_cast<size_t>(cap) * sizeof(int32_t)) != cudaSuccess ||
          cudaMalloc(&nx4, static_cast<size_t>(cap) * sizeof(float4)) != cudaSuccess) {{
        if (na) cudaFree(na);
        if (nx4) cudaFree(nx4);
        return false;
      }}
      if (d_cell_atom) cudaFree(d_cell_atom);
      if (d_cell_x4) cudaFree(d_cell_x4);
      d_cell_atom = na;
      d_cell_x4 = nx4;
      cap_cell_nall = cap;
    }}
    if (ncells > cap_cell_cells) {{
      const int32_t cap = ncells + 64;
      int32_t* ncc = nullptr;
      int32_t* ncs = nullptr;
      int32_t* ncw = nullptr;
      if (cudaMalloc(&ncc, static_cast<size_t>(cap + 1) * sizeof(int32_t)) != cudaSuccess ||
          cudaMalloc(&ncs, static_cast<size_t>(cap + 1) * sizeof(int32_t)) != cudaSuccess ||
          cudaMalloc(&ncw, static_cast<size_t>(cap + 1) * sizeof(int32_t)) != cudaSuccess) {{
        if (ncc) cudaFree(ncc);
        if (ncs) cudaFree(ncs);
        if (ncw) cudaFree(ncw);
        return false;
      }}
      if (d_cell_counts) cudaFree(d_cell_counts);
      if (d_cell_start) cudaFree(d_cell_start);
      if (d_cell_write) cudaFree(d_cell_write);
      d_cell_counts = ncc;
      d_cell_start = ncs;
      d_cell_write = ncw;
      cap_cell_cells = cap;
    }}
    const int32_t max_scan = (ncells > nlocal ? ncells : nlocal) + 1;
    size_t req_cub = 0;
    if (cub::DeviceScan::ExclusiveSum(nullptr, req_cub, static_cast<int32_t*>(nullptr),
                                      static_cast<int32_t*>(nullptr), max_scan) != cudaSuccess) {{
      return false;
    }}
    if (req_cub > cub_tmp_bytes) {{
      void* new_tmp = nullptr;
      if (cudaMalloc(&new_tmp, req_cub) != cudaSuccess) return false;
      if (d_cub_tmp) cudaFree(d_cub_tmp);
      d_cub_tmp = new_tmp;
      cub_tmp_bytes = req_cub;
    }}
    return true;
  }}

  bool ensure_edge_caps(int32_t n_edges) {{
    if (n_edges > cap_edges) {{
      const int32_t cap = n_edges + (n_edges >> 3) + 256;
      int32_t* new_col = nullptr;
      if (cudaMalloc(&new_col, static_cast<size_t>(cap) * sizeof(int32_t)) != cudaSuccess) {{
        return false;
      }}
      invalidate_graph();
      if (d_col_idx) cudaFree(d_col_idx);
      d_col_idx = new_col;
      cap_edges = cap;
    }}
    return true;
  }}
}};

static std::string g_{prefix}last_error;

extern "C" {{

const gqc_mlip_cuda_info_t* gqc_mlip_cuda_get_info(void) {{
  return &{prefix}bridge::kModelInfo;
}}

int32_t gqc_mlip_cuda_create(
    const char* weights_path,
    gqc_mlip_cuda_handle_t* out_handle) {{
  if (!out_handle) {{
    g_{prefix}last_error = "out_handle is null";
    return -1;
  }}
  *out_handle = nullptr;
  std::string wpath = (weights_path && weights_path[0])
                          ? std::string(weights_path)
                          : {prefix}bridge::default_weights_path();
  std::ifstream ifs(wpath, std::ios::binary | std::ios::ate);
  if (!ifs.is_open()) {{
    g_{prefix}last_error = "failed to open weights file: " + wpath;
    return -2;
  }}
  const std::streamsize fsize = ifs.tellg();
  if (fsize < 0 || static_cast<size_t>(fsize) != {prefix}cuda_weights_bytes()) {{
    g_{prefix}last_error = "weights file size mismatch: " + wpath;
    return -3;
  }}
  ifs.seekg(0, std::ios::beg);
  std::vector<uint8_t> buf(static_cast<size_t>(fsize));
  if (!ifs.read(reinterpret_cast<char*>(buf.data()), fsize)) {{
    g_{prefix}last_error = "failed to read weights file: " + wpath;
    return -4;
  }}
  if ({prefix}bridge::kModelInfo.weights_sha256 &&
      {prefix}bridge::kModelInfo.weights_sha256[0] &&
      {prefix}bridge::sha256_hex(buf.data(), buf.size()) !=
          {prefix}bridge::kModelInfo.weights_sha256) {{
    g_{prefix}last_error = "weights file SHA-256 mismatch: " + wpath;
    return -4;
  }}
  auto* h = new gqc_mlip_cuda_context_t();
  h->core = {prefix}cuda_create();
  if (!h->core) {{
    delete h;
    g_{prefix}last_error = "failed to initialize CUDA/cuBLAS context";
    return -5;
  }}
  if ({prefix}cuda_load_weights(h->core, buf.data(), buf.size()) != 0) {{
    {prefix}cuda_destroy(h->core);
    delete h;
    g_{prefix}last_error = "failed to upload model weights to GPU";
    return -6;
  }}
  if (cudaMalloc(&h->d_virial6, 6 * sizeof(double)) != cudaSuccess ||
      cudaMalloc(&h->d_ev7, 7 * sizeof(double)) != cudaSuccess ||
      cudaMalloc(&h->d_bad_ghost, sizeof(int32_t)) != cudaSuccess ||
      cudaMalloc(&h->d_species_mask, 9 * sizeof(uint32_t)) != cudaSuccess ||
      cudaHostAlloc(&h->h_ev7_pinned, 7 * sizeof(double), cudaHostAllocDefault) != cudaSuccess) {{
    gqc_mlip_cuda_destroy(h);
    g_{prefix}last_error = "failed to allocate scalar output buffers";
    return -7;
  }}
  *out_handle = h;
  return 0;
}}

void gqc_mlip_cuda_destroy(gqc_mlip_cuda_handle_t h) {{
  if (!h) return;
  h->invalidate_graph();
  if (h->d_counts) cudaFree(h->d_counts);
  if (h->d_bcounts) cudaFree(h->d_bcounts);
  if (h->d_row_ptr) cudaFree(h->d_row_ptr);
  if (h->d_pair_counts) cudaFree(h->d_pair_counts);
  if (h->d_pair_ptr) cudaFree(h->d_pair_ptr);
  if (h->d_dst_type_i32) cudaFree(h->d_dst_type_i32);
  if (h->d_col_idx) cudaFree(h->d_col_idx);
  if (h->d_x4) cudaFree(h->d_x4);
  if (h->d_f_f32) cudaFree(h->d_f_f32);
  if (h->d_f_f64) cudaFree(h->d_f_f64);
  if (h->d_species_mask) cudaFree(h->d_species_mask);
  if (h->d_bad_ghost) cudaFree(h->d_bad_ghost);
  if (h->d_virial6) cudaFree(h->d_virial6);
  if (h->d_ev7) cudaFree(h->d_ev7);
  if (h->h_ev7_pinned) cudaFreeHost(h->h_ev7_pinned);
  if (h->d_cub_tmp) cudaFree(h->d_cub_tmp);
  if (h->d_cell_atom) cudaFree(h->d_cell_atom);
  if (h->d_cell_x4) cudaFree(h->d_cell_x4);
  if (h->d_cell_counts) cudaFree(h->d_cell_counts);
  if (h->d_cell_start) cudaFree(h->d_cell_start);
  if (h->d_cell_write) cudaFree(h->d_cell_write);
  if (h->d_cell_bbox) cudaFree(h->d_cell_bbox);
  if (h->h_cell_bbox_pinned) cudaFreeHost(h->h_cell_bbox_pinned);
  if (h->d_host_x) cudaFree(h->d_host_x);
  if (h->d_host_type) cudaFree(h->d_host_type);
  if (h->d_host_tag) cudaFree(h->d_host_tag);
  if (h->d_host_map) cudaFree(h->d_host_map);
  if (h->d_host_f) cudaFree(h->d_host_f);
  if (h->d_host_eatom) cudaFree(h->d_host_eatom);
  if (h->d_host_row_ptr) cudaFree(h->d_host_row_ptr);
  if (h->d_host_col_idx) cudaFree(h->d_host_col_idx);
  if (h->core) {prefix}cuda_destroy(h->core);
  delete h;
}}

static void {prefix}run_core_pipeline(
    gqc_mlip_cuda_context_t* h,
    const gqc_mlip_cuda_nlist_view_t* view,
    double* d_f,
    double* d_e_atom,
    double coord_scale,
    double ener_scale,
    double force_scale,
    double vir_scale,
    bool pack_x4_now,
    cudaStream_t stream) {{
  const int32_t nlocal = view->nlocal;
  const int32_t nall = view->nall;
  if (pack_x4_now && nall > 0) {{
    const int blk_all = (nall + 255) / 256;
    {prefix}bridge::pack_x4_kernel<<<blk_all, 256, 0, stream>>>(
        nall, nlocal, view->d_x, view->x_is_f32, coord_scale,
        view->d_type, view->d_type_remap, view->type_remap_len, h->d_x4,
        h->d_dst_type_i32, nullptr);
  }}
  constexpr bool kUseF64Force =
      (!{prefix}bridge::kCsrFused &&
       (({prefix}bridge::kIsDenseNlist && sizeof({coord_grad_ctype}) == 8) ||
        (!{prefix}bridge::kIsDenseNlist && sizeof({edge_grad_ctype}) == 8)));
  if constexpr (kUseF64Force) {{
    cudaMemsetAsync(h->d_f_f64, 0, static_cast<size_t>(nall) * 4 * sizeof(double), stream);
  }} else {{
    cudaMemsetAsync(h->d_f_f32, 0, static_cast<size_t>(nall) * 4 * sizeof(float), stream);
  }}
  if (view->compute_virial) {{
    cudaMemsetAsync(h->d_virial6, 0, 6 * sizeof(double), stream);
  }}
  if constexpr ({prefix}bridge::kCsrFused) {{
    {prefix}CsrBinding bind;
    bind.d_row_ptr = h->d_row_ptr;
    bind.d_col_idx = h->d_col_idx;
    bind.d_x4 = h->d_x4;
    bind.d_edge_vec = nullptr;
    bind.d_dst_type = h->d_dst_type_i32;
    bind.d_src_type_e = nullptr;
    bind.n_nodes = nlocal;
    bind.n_edges = h->cached_edges;
    bind.d_f_f32 = h->d_f_f32;
    bind.d_virial6 = h->d_virial6;
    bind.compute_virial = view->compute_virial;
    bind.act_p = h->cached_act_p;
    for (int _k = 0; _k < 4; ++_k) bind.act_types[_k] = h->cached_act_types[_k];
    {prefix}cuda_set_csr_binding(h->core, bind);

    {prefix}cuda_eval(h->core, stream, false);
  }} else if constexpr ({prefix}bridge::kIsDenseNlist) {{
    if (nall > 0) {{
      const int blk_all = (nall + 255) / 256;
      {ext_coord_ctype}* p_ec = ({prefix}bridge::kExtCoordSlot >= 0)
          ? reinterpret_cast<{ext_coord_ctype}*>({prefix}cuda_slot_ptr(h->core, {prefix}bridge::kExtCoordSlot))
          : nullptr;
      int64_t* p_ea = ({prefix}bridge::kExtAtypeSlot >= 0)
          ? reinterpret_cast<int64_t*>({prefix}cuda_slot_ptr(h->core, {prefix}bridge::kExtAtypeSlot))
          : nullptr;
      int64_t* p_la = ({prefix}bridge::kLocalAtypeSlot >= 0)
          ? reinterpret_cast<int64_t*>({prefix}cuda_slot_ptr(h->core, {prefix}bridge::kLocalAtypeSlot))
          : nullptr;
      int64_t* p_map = ({prefix}bridge::kMappingSlot >= 0)
          ? reinterpret_cast<int64_t*>({prefix}cuda_slot_ptr(h->core, {prefix}bridge::kMappingSlot))
          : nullptr;
      int64_t* p_lidx = ({prefix}bridge::kLocalIdxSlot >= 0)
          ? reinterpret_cast<int64_t*>({prefix}cuda_slot_ptr(h->core, {prefix}bridge::kLocalIdxSlot))
          : nullptr;
      {prefix}bridge::fill_dense_atoms_kernel<{ext_coord_ctype}><<<blk_all, 256, 0, stream>>>(
          nlocal, nall, view->d_x, view->x_is_f32, coord_scale, h->d_x4,
          view->d_tag, view->d_map_array, view->tag_size, view->map_tag_max,
          p_ec, p_ea, p_la, p_map, p_lidx);
    }}
    if (nlocal > 0 && ({prefix}bridge::kNlistSlot >= 0 || {prefix}bridge::kNlistMaskSlot >= 0)) {{
      const int blk_n = (nlocal + 255) / 256;
      int64_t* p_nl = ({prefix}bridge::kNlistSlot >= 0)
          ? reinterpret_cast<int64_t*>({prefix}cuda_slot_ptr(h->core, {prefix}bridge::kNlistSlot))
          : nullptr;
      uint8_t* p_nlm = ({prefix}bridge::kNlistMaskSlot >= 0)
          ? reinterpret_cast<uint8_t*>({prefix}cuda_slot_ptr(h->core, {prefix}bridge::kNlistMaskSlot))
          : nullptr;
      {prefix}bridge::fill_dense_nlist_kernel<<<blk_n, 256, 0, stream>>>(
          nlocal, h->d_row_ptr, h->d_col_idx, h->d_x4, p_nl, p_nlm);
    }}
    {prefix}cuda_eval(h->core, stream, false);
    if (nall > 0 && {prefix}bridge::kCoordGradSlot >= 0) {{
      const int blk_all = (nall + 255) / 256;
      const {coord_grad_ctype}* p_cgrad = reinterpret_cast<const {coord_grad_ctype}*>(
          {prefix}cuda_slot_ptr(h->core, {prefix}bridge::kCoordGradSlot));
      if constexpr (kUseF64Force) {{
        {prefix}bridge::scatter_coord_grad_kernel<double><<<blk_all, 256, 0, stream>>>(
            nall, view->d_x, view->x_is_f32, coord_scale,
            reinterpret_cast<const double*>(p_cgrad), h->d_f_f64, h->d_virial6, view->compute_virial);
      }} else {{
        {prefix}bridge::scatter_coord_grad_kernel<float><<<blk_all, 256, 0, stream>>>(
            nall, view->d_x, view->x_is_f32, coord_scale,
            reinterpret_cast<const float*>(p_cgrad), h->d_f_f32, h->d_virial6, view->compute_virial);
      }}
    }}
  }} else {{
    if (nlocal > 0 && h->cached_edges > 0) {{
      const int blk_n = (nlocal + 255) / 256;
      {edge_vec_ctype}* p_evec = ({prefix}bridge::kEdgeVecSlot >= 0)
          ? reinterpret_cast<{edge_vec_ctype}*>({prefix}cuda_slot_ptr(h->core, {prefix}bridge::kEdgeVecSlot))
          : nullptr;
      int64_t* p_dst = ({prefix}bridge::kDstIdxSlot >= 0)
          ? reinterpret_cast<int64_t*>({prefix}cuda_slot_ptr(h->core, {prefix}bridge::kDstIdxSlot))
          : nullptr;
      int64_t* p_src = ({prefix}bridge::kSrcIdxSlot >= 0)
          ? reinterpret_cast<int64_t*>({prefix}cuda_slot_ptr(h->core, {prefix}bridge::kSrcIdxSlot))
          : nullptr;
      int64_t* p_dte = ({prefix}bridge::kDstTypeESlot >= 0)
          ? reinterpret_cast<int64_t*>({prefix}cuda_slot_ptr(h->core, {prefix}bridge::kDstTypeESlot))
          : nullptr;
      int64_t* p_ste = ({prefix}bridge::kSrcTypeESlot >= 0)
          ? reinterpret_cast<int64_t*>({prefix}cuda_slot_ptr(h->core, {prefix}bridge::kSrcTypeESlot))
          : nullptr;
      uint8_t* p_msk = ({prefix}bridge::kEdgeMaskSlot >= 0)
          ? reinterpret_cast<uint8_t*>({prefix}cuda_slot_ptr(h->core, {prefix}bridge::kEdgeMaskSlot))
          : nullptr;
      {prefix}bridge::fill_generic_edges_kernel<{edge_vec_ctype}><<<blk_n, 256, 0, stream>>>(
          nlocal, h->d_row_ptr, h->d_col_idx,
          view->d_x, view->x_is_f32, coord_scale, h->d_x4,
          view->d_tag, view->d_map_array, view->tag_size, view->map_tag_max,
          p_evec, p_dst, p_src, p_dte, p_ste, p_msk);
    }}
    {{
      {prefix}CsrBinding bind;
      bind.d_row_ptr = h->d_row_ptr;
      bind.d_col_idx = h->d_col_idx;
      bind.n_nodes = nlocal;
      bind.n_edges = h->cached_edges;
      {prefix}cuda_set_csr_binding(h->core, bind);
    }}
    {prefix}cuda_eval(h->core, stream, false);
    if (nlocal > 0 && h->cached_edges > 0 && {prefix}bridge::kEdgeGradSlot >= 0) {{
      const int blk_n = (nlocal + 255) / 256;
      const {edge_grad_ctype}* p_egrad = reinterpret_cast<const {edge_grad_ctype}*>(
          {prefix}cuda_slot_ptr(h->core, {prefix}bridge::kEdgeGradSlot));
      if constexpr (kUseF64Force) {{
        {prefix}bridge::scatter_edge_grad_kernel<double><<<blk_n, 256, 0, stream>>>(
            nlocal, h->d_row_ptr, h->d_col_idx,
            view->d_x, view->x_is_f32, coord_scale, h->d_x4,
            reinterpret_cast<const double*>(p_egrad), h->d_f_f64, h->d_virial6, view->compute_virial);
      }} else {{
        {prefix}bridge::scatter_edge_grad_kernel<float><<<blk_n, 256, 0, stream>>>(
            nlocal, h->d_row_ptr, h->d_col_idx,
            view->d_x, view->x_is_f32, coord_scale, h->d_x4,
            reinterpret_cast<const float*>(p_egrad), h->d_f_f32, h->d_virial6, view->compute_virial);
      }}
    }}
  }}

  if (d_f && nall > 0) {{
    const int blk = (nall + 255) / 256;
    if constexpr (kUseF64Force) {{
      {prefix}bridge::finalize_forces_kernel<double><<<blk, 256, 0, stream>>>(
          nlocal, nall, h->d_f_f64, view->d_tag, view->d_map_array,
          view->tag_size, view->map_tag_max, force_scale, d_f);
    }} else {{
      {prefix}bridge::finalize_forces_kernel<float><<<blk, 256, 0, stream>>>(
          nlocal, nall, h->d_f_f32, view->d_tag, view->d_map_array,
          view->tag_size, view->map_tag_max, force_scale, d_f);
    }}
  }}
  if (d_e_atom && {prefix}bridge::kAtomEnergySlot >= 0 && nlocal > 0) {{
    const {atom_energy_ctype}* src_ea = reinterpret_cast<const {atom_energy_ctype}*>(
        {prefix}cuda_slot_ptr(h->core, {prefix}bridge::kAtomEnergySlot));
    const int blk = (nlocal + 255) / 256;
    {prefix}bridge::copy_scaled_eatom_kernel<{atom_energy_ctype}><<<blk, 256, 0, stream>>>(
        nlocal, src_ea, ener_scale, d_e_atom);
  }}
  if (view->compute_energy || view->compute_virial) {{
    const {energy_ctype}* src_e = reinterpret_cast<const {energy_ctype}*>(
        {prefix}cuda_slot_ptr(h->core, {prefix}bridge::kEnergySlot));
    {prefix}bridge::pack_ev_out_kernel<{energy_ctype}><<<1, 32, 0, stream>>>(
        src_e, h->d_virial6, ener_scale, vir_scale, view->compute_virial, h->d_ev7);
  }}
}}

int32_t gqc_mlip_cuda_eval_device(
    gqc_mlip_cuda_handle_t h,
    const gqc_mlip_cuda_nlist_view_t* view,
    double* d_f,
    double* d_e_atom,
    double* h_etotal,
    double* h_virial6,
    void* cuda_stream) {{
  if (!h || !view) return -1;
  const int32_t nlocal = view->nlocal;
  const int32_t nall = view->nall;
  if (nlocal <= 0) {{
    if (h_etotal) *h_etotal = 0.0;
    if (h_virial6) for (int k = 0; k < 6; ++k) h_virial6[k] = 0.0;
    return 0;
  }}
  if (nall < nlocal) {{
    h->last_error = "nall must be >= nlocal";
    return -1;
  }}
  cudaStream_t stream = reinterpret_cast<cudaStream_t>(cuda_stream);
  if (h->l2_pinned_stream != stream) {{
    {prefix}cuda_pin_l2_cache(h->core, stream);
    h->l2_pinned_stream = stream;
  }}
  const double coord_scale = (view->coord_to_angstrom > 0.0) ? view->coord_to_angstrom : 1.0;
  const double ener_scale  = (view->energy_from_ev > 0.0) ? view->energy_from_ev : 1.0;
  const double force_scale = (view->force_from_ev_ang > 0.0) ? view->force_from_ev_ang : 1.0;
  const double vir_scale   = (view->virial_from_ev > 0.0) ? view->virial_from_ev : 1.0;

  if (!h->ensure_node_caps(nlocal, nall)) {{
    h->last_error = "failed to allocate GPU node buffers";
    return -2;
  }}

  if constexpr ({prefix}bridge::kSrcIdxSlot >= 0 || {prefix}bridge::kMappingSlot >= 0) {{
    if (nall > nlocal && (!view->d_map_array || !view->d_tag)) {{
      h->last_error = "generic model using src_idx/mapping requires d_tag and d_map_array to map periodic ghosts into [0, nlocal)";
      return -8;
    }}
  }}

  // Non-CSR-fused generic models filter pairs strictly by r < rcut on every step
  // so skin-shell candidates never enter edge_vec while pairs moving inside rcut
  // during ago > 0 steps are always captured.
  const bool can_reuse_topo =
      ({prefix}bridge::kCsrFused != 0 && view->ago > 0 &&
       h->cached_nlocal == nlocal && h->cached_edges >= 0);

  if (!can_reuse_topo) {{
    // Invalidate cached topology before rebuilding; publish only after every
    // preparation and CSR fill step succeeds.
    h->cached_nlocal = 0;
    h->cached_edges = -1;

    // Prepare dynamic arena with current N first for CSR-fused models (where
    // zero E-axis slots exist, so offsets are invariant across total_edges).
    // Non-CSR-fused models prepare once after counting total_edges and then
    // always populate d_dst_type_i64 unconditionally from h->d_dst_type_i32,
    // avoiding both a redundant prepare and CUDA allocator ABA pointer reuse.
    const void* prev_arena = h->core->dynamic_arena;
    const uint64_t prev_ver = h->core->dyn_offsets_ver;
    if constexpr ({prefix}bridge::kCsrFused) {{
      int64_t sym_pre[{prefix}kNumSyms] = {{}};
      if constexpr ({prefix}bridge::kNSymId >= 0) {{
        sym_pre[{prefix}bridge::kNSymId] = nlocal;
      }}
      if constexpr ({prefix}bridge::kESymId >= 0) {{
        sym_pre[{prefix}bridge::kESymId] = 0;
      }}
      if ({prefix}cuda_prepare(h->core, sym_pre, {prefix}kNumSyms) != 0) {{
        h->invalidate_graph();
        h->last_error = "cuda_prepare failed";
        return -3;
      }}
      if (h->core->dynamic_arena != prev_arena || h->core->dyn_offsets_ver != prev_ver) {{
        h->invalidate_graph();
      }}
    }}

    int64_t* d_dst_type_i64 = ({prefix}bridge::kCsrFused && {prefix}bridge::kDstTypeSlot >= 0)
        ? reinterpret_cast<int64_t*>({prefix}cuda_slot_ptr(h->core, {prefix}bridge::kDstTypeSlot))
        : nullptr;
    if (nall > 0) {{
      if constexpr ({prefix}bridge::kCsrFused) {{
        cudaMemsetAsync(h->d_species_mask, 0, 9 * sizeof(uint32_t), stream);
      }}
      const int blk_all = (nall + 255) / 256;
      {prefix}bridge::pack_x4_kernel<<<blk_all, 256, 0, stream>>>(
          nall, nlocal, view->d_x, view->x_is_f32, coord_scale,
          view->d_type, view->d_type_remap, view->type_remap_len, h->d_x4,
          h->d_dst_type_i32, d_dst_type_i64,
          {prefix}bridge::kCsrFused ? h->d_species_mask : nullptr);
    }}
    cudaMemsetAsync(h->d_counts, 0, static_cast<size_t>(nlocal + 1) * sizeof(int32_t), stream);
    const bool is_cell_auto = (view->neigh_layout == GQC_MLIP_NLIST_LAYOUT_CELL_AUTO);
    int32_t cell_nc[3] = {{1, 1, 1}};
    float cell_r_search_sq_f = {prefix}bridge::kRcutF * {prefix}bridge::kRcutF;
    const bool use_warp_nlist =
        (view->inum <= 16384 || view->neigh_layout != GQC_MLIP_NLIST_LAYOUT_COL_MAJOR);
    const int blk_in = (view->inum + 255) / 256;
    if (is_cell_auto && nlocal > 0 && nall > 0) {{
      if (!h->ensure_cell_caps(nall, 1, nlocal)) {{
        h->invalidate_graph();
        h->last_error = "failed to allocate GPU cell-list buffers";
        return -2;
      }}
      int32_t* d_bbox_i = reinterpret_cast<int32_t*>(h->d_cell_bbox + 6);
      {prefix}bridge::cell_init_bbox_kernel<<<1, 32, 0, stream>>>(d_bbox_i);
      const int blk_bb = (nall + 255) / 256 < 256 ? (nall + 255) / 256 : 256;
      {prefix}bridge::cell_compute_bbox_kernel<<<blk_bb, 256, 0, stream>>>(nall, h->d_x4, d_bbox_i);
      {prefix}bridge::cell_finalize_bbox_kernel<<<1, 32, 0, stream>>>(d_bbox_i, h->d_cell_bbox);
      if (cudaMemcpyAsync(h->h_cell_bbox_pinned, h->d_cell_bbox, 6 * sizeof(float),
                          cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
          cudaStreamSynchronize(stream) != cudaSuccess) {{
        h->invalidate_graph();
        h->last_error = "GPU cell-list bbox reduction failed";
        return -10;
      }}
      const float skin_f = (view->neigh_stride > 0) ? (static_cast<float>(view->neigh_stride) * 1e-3f) : 0.0f;
      const float r_search_f = ({prefix}bridge::kCsrFused ? ({prefix}bridge::kRcutF + skin_f) : {prefix}bridge::kRcutF) + 2e-3f;
      cell_r_search_sq_f = r_search_f * r_search_f;
      const float pad_f = 1e-2f;
      float cell_origin[3], cell_inv_h[3];
      for (int a = 0; a < 3; ++a) {{
        cell_origin[a] = h->h_cell_bbox_pinned[a] - pad_f;
        const float span = fmaxf(h->h_cell_bbox_pinned[3 + a] - h->h_cell_bbox_pinned[a] + 2.0f * pad_f, r_search_f);
        int32_t nca = static_cast<int32_t>(floorf(span / fmaxf(r_search_f, 1e-3f)));
        if (nca < 1) nca = 1;
        if (nca > 64) nca = 64;
        cell_nc[a] = nca;
        cell_inv_h[a] = static_cast<float>(nca) / span;
      }}
      const int32_t ncells = cell_nc[0] * cell_nc[1] * cell_nc[2];
      if (!h->ensure_cell_caps(nall, ncells, nlocal)) {{
        h->invalidate_graph();
        h->last_error = "failed to allocate GPU cell-list grid";
        return -2;
      }}
      const int blk_all = (nall + 255) / 256;
      cudaMemsetAsync(h->d_cell_counts, 0, static_cast<size_t>(ncells + 1) * sizeof(int32_t), stream);
      {prefix}bridge::cell_count_atoms_kernel<<<blk_all, 256, 0, stream>>>(
          nall, cell_origin[0], cell_origin[1], cell_origin[2],
          cell_inv_h[0], cell_inv_h[1], cell_inv_h[2],
          cell_nc[0], cell_nc[1], cell_nc[2], h->d_x4, h->d_cell_atom, h->d_cell_counts);
      size_t cb = h->cub_tmp_bytes;
      cub::DeviceScan::ExclusiveSum(h->d_cub_tmp, cb, h->d_cell_counts, h->d_cell_start, ncells + 1, stream);
      cudaMemcpyAsync(h->d_cell_write, h->d_cell_start, static_cast<size_t>(ncells) * sizeof(int32_t),
                      cudaMemcpyDeviceToDevice, stream);
      {prefix}bridge::cell_scatter_x4_kernel<<<blk_all, 256, 0, stream>>>(
          nall, h->d_x4, h->d_cell_atom, h->d_cell_write, h->d_cell_x4);
      if (nlocal <= 512) {{
        {prefix}bridge::count_edges_cell_binned_warp_kernel<{prefix}bridge::kCsrFused != 0, 1><<<nlocal, 32, 0, stream>>>(
            nlocal, cell_nc[0], cell_nc[1], cell_nc[2], cell_r_search_sq_f,
            view->d_x, view->x_is_f32, coord_scale,
            h->d_x4, h->d_cell_atom, h->d_cell_start, h->d_cell_x4,
            h->d_counts, h->d_bcounts, h->d_dst_type_i32, d_dst_type_i64);
      }} else {{
        const int blk_w = (nlocal + 3) / 4;
        {prefix}bridge::count_edges_cell_binned_warp_kernel<{prefix}bridge::kCsrFused != 0, 4><<<blk_w, 128, 0, stream>>>(
            nlocal, cell_nc[0], cell_nc[1], cell_nc[2], cell_r_search_sq_f,
            view->d_x, view->x_is_f32, coord_scale,
            h->d_x4, h->d_cell_atom, h->d_cell_start, h->d_cell_x4,
            h->d_counts, h->d_bcounts, h->d_dst_type_i32, d_dst_type_i64);
      }}
    }} else if (view->inum > 0) {{
      if (use_warp_nlist) {{
        if (view->inum <= 512) {{
          {prefix}bridge::count_edges_binned_warp_kernel<{prefix}bridge::kCsrFused != 0, 1><<<view->inum, 32, 0, stream>>>(
              view->inum, nlocal, view->d_ilist, view->d_numneigh, view->d_neighbors,
              view->d_row_ptr, view->neigh_stride, view->neigh_layout, view->neigh_mask,
              view->d_x, view->x_is_f32, coord_scale,
              h->d_x4, h->d_counts, h->d_bcounts, h->d_dst_type_i32, d_dst_type_i64);
        }} else {{
          const int blk_w = (view->inum + 3) / 4;
          {prefix}bridge::count_edges_binned_warp_kernel<{prefix}bridge::kCsrFused != 0, 4><<<blk_w, 128, 0, stream>>>(
              view->inum, nlocal, view->d_ilist, view->d_numneigh, view->d_neighbors,
              view->d_row_ptr, view->neigh_stride, view->neigh_layout, view->neigh_mask,
              view->d_x, view->x_is_f32, coord_scale,
              h->d_x4, h->d_counts, h->d_bcounts, h->d_dst_type_i32, d_dst_type_i64);
        }}
      }} else {{
        {prefix}bridge::count_edges_binned_kernel<{prefix}bridge::kCsrFused != 0><<<blk_in, 256, 0, stream>>>(
            view->inum, nlocal, view->d_ilist, view->d_numneigh, view->d_neighbors,
            view->d_row_ptr, view->neigh_stride, view->neigh_layout, view->neigh_mask,
            view->d_x, view->x_is_f32, coord_scale,
            h->d_x4, h->d_counts, h->d_bcounts, h->d_dst_type_i32, d_dst_type_i64);
      }}
    }}
    size_t cub_bytes = h->cub_tmp_bytes;
    int32_t total_edges = 0;
    uint32_t h_sp_mask[9] = {{0}};
    if constexpr ({prefix}bridge::kCsrFused) {{
      cudaMemcpyAsync(h_sp_mask, h->d_species_mask, 9 * sizeof(uint32_t), cudaMemcpyDeviceToHost, stream);
    }}
    if (cub::DeviceScan::ExclusiveSum(h->d_cub_tmp, cub_bytes, h->d_counts, h->d_row_ptr, nlocal + 1, stream) != cudaSuccess ||
        cudaMemcpyAsync(&total_edges, h->d_row_ptr + nlocal, sizeof(int32_t), cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
        cudaStreamSynchronize(stream) != cudaSuccess) {{
      h->invalidate_graph();
      h->last_error = "GPU topology build failed";
      return -10;
    }}
    if constexpr ({prefix}bridge::kCsrFused) {{
      int32_t act_cnt = 0;
      int32_t act_ids[4] = {{0, 0, 0, 0}};
      bool overflow = (h_sp_mask[8] != 0u);
      for (int w = 0; w < 8 && !overflow; ++w) {{
        uint32_t m = h_sp_mask[w];
        while (m) {{
          const int b = __builtin_ctz(m);
          const int tid_s = (w << 5) + b;
          if (tid_s >= {prefix}bridge::kNTypes || act_cnt >= 4) {{
            overflow = true;
            break;
          }}
          act_ids[act_cnt++] = tid_s;
          m &= (m - 1u);
        }}
      }}
      if (!overflow && act_cnt >= 1 && act_cnt <= 4) {{
        h->cached_act_p = act_cnt;
        for (int k = 0; k < 4; ++k) h->cached_act_types[k] = act_ids[(k < act_cnt) ? k : 0];
      }} else {{
        h->cached_act_p = 0;
        for (int k = 0; k < 4; ++k) h->cached_act_types[k] = 0;
      }}
    }}

    if (!h->ensure_edge_caps(total_edges)) {{
      h->invalidate_graph();
      h->last_error = "failed to allocate GPU edge buffers";
      return -4;
    }}

    // Prepare dynamic arena with (N, E[, P]) for non-CSR-fused models and populate dst_type & edge pairs.
    int64_t total_pairs = 0;
    if constexpr (!{prefix}bridge::kCsrFused) {{
      if constexpr ({prefix}bridge::kPSymId >= 0) {{
        if (nlocal > 0) {{
          const int blk_p = (nlocal + 1 + 255) / 256;
          {prefix}bridge::count_edge_pairs_kernel<<<blk_p, 256, 0, stream>>>(
              nlocal, h->d_row_ptr, h->d_pair_counts);
          size_t cub_p_bytes = h->cub_tmp_bytes;
          if (cub::DeviceScan::ExclusiveSum(h->d_cub_tmp, cub_p_bytes, h->d_pair_counts, h->d_pair_ptr, nlocal + 1, stream) != cudaSuccess ||
              cudaMemcpyAsync(&total_pairs, h->d_pair_ptr + nlocal, sizeof(int64_t), cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
              cudaStreamSynchronize(stream) != cudaSuccess) {{
            h->invalidate_graph();
            h->last_error = "GPU edge-pair topology build failed";
            return -10;
          }}
        }}
      }}
      int64_t sym_full[{prefix}kNumSyms] = {{}};
      if constexpr ({prefix}bridge::kNSymId >= 0) {{
        sym_full[{prefix}bridge::kNSymId] = nlocal;
      }}
      if constexpr ({prefix}bridge::kESymId >= 0) {{
        sym_full[{prefix}bridge::kESymId] = total_edges;
      }}
      if constexpr ({prefix}bridge::kMSymId >= 0) {{
        sym_full[{prefix}bridge::kMSymId] = nall;
      }}
      if constexpr ({prefix}bridge::kPSymId >= 0) {{
        sym_full[{prefix}bridge::kPSymId] = total_pairs;
      }}
      if ({prefix}cuda_prepare(h->core, sym_full, {prefix}kNumSyms) != 0) {{
        h->invalidate_graph();
        h->last_error = "cuda_prepare(full) failed";
        return -5;
      }}
      if (h->core->dynamic_arena != prev_arena) {{
        h->invalidate_graph();
      }}
      if ({prefix}bridge::kDstTypeSlot >= 0 && nlocal > 0) {{
        int64_t* new_dst_i64 = reinterpret_cast<int64_t*>({prefix}cuda_slot_ptr(h->core, {prefix}bridge::kDstTypeSlot));
        const int blk_n = (nlocal + 255) / 256;
        {prefix}bridge::copy_i32_to_i64_kernel<<<blk_n, 256, 0, stream>>>(nlocal, h->d_dst_type_i32, new_dst_i64);
      }}
      if constexpr ({prefix}bridge::kPSymId >= 0) {{
        if (nlocal > 0 && total_pairs > 0) {{
          int64_t* p_pq = ({prefix}bridge::kPairQSlot >= 0)
              ? reinterpret_cast<int64_t*>({prefix}cuda_slot_ptr(h->core, {prefix}bridge::kPairQSlot))
              : nullptr;
          int64_t* p_pk = ({prefix}bridge::kPairKSlot >= 0)
              ? reinterpret_cast<int64_t*>({prefix}cuda_slot_ptr(h->core, {prefix}bridge::kPairKSlot))
              : nullptr;
          int64_t* p_pd = ({prefix}bridge::kPairDstSlot >= 0)
              ? reinterpret_cast<int64_t*>({prefix}cuda_slot_ptr(h->core, {prefix}bridge::kPairDstSlot))
              : nullptr;
          const int blk_n = (nlocal + 255) / 256;
          {prefix}bridge::fill_edge_pairs_kernel<<<blk_n, 256, 0, stream>>>(
              nlocal, h->d_row_ptr, h->d_pair_ptr, p_pq, p_pk, p_pd);
        }}
      }}
    }}
    if ((is_cell_auto ? nlocal : view->inum) > 0 && total_edges > 0) {{
      if (is_cell_auto) {{
        if (nlocal <= 512) {{
          {prefix}bridge::fill_edges_cell_binned_warp_kernel<{prefix}bridge::kCsrFused != 0, 1><<<nlocal, 32, 0, stream>>>(
              nlocal, cell_nc[0], cell_nc[1], cell_nc[2], cell_r_search_sq_f,
              view->d_x, view->x_is_f32, coord_scale,
              h->d_x4, h->d_cell_atom, h->d_cell_start, h->d_cell_x4,
              h->d_row_ptr, h->d_bcounts, h->d_col_idx);
        }} else {{
          const int blk_w = (nlocal + 3) / 4;
          {prefix}bridge::fill_edges_cell_binned_warp_kernel<{prefix}bridge::kCsrFused != 0, 4><<<blk_w, 128, 0, stream>>>(
              nlocal, cell_nc[0], cell_nc[1], cell_nc[2], cell_r_search_sq_f,
              view->d_x, view->x_is_f32, coord_scale,
              h->d_x4, h->d_cell_atom, h->d_cell_start, h->d_cell_x4,
              h->d_row_ptr, h->d_bcounts, h->d_col_idx);
        }}
      }} else if (use_warp_nlist) {{
        if (view->inum <= 512) {{
          {prefix}bridge::fill_edges_binned_warp_kernel<{prefix}bridge::kCsrFused != 0, 1><<<view->inum, 32, 0, stream>>>(
              view->inum, nlocal, view->d_ilist, view->d_numneigh, view->d_neighbors,
              view->d_row_ptr, view->neigh_stride, view->neigh_layout, view->neigh_mask,
              view->d_x, view->x_is_f32, coord_scale,
              h->d_x4, h->d_row_ptr, h->d_bcounts, h->d_col_idx);
        }} else {{
          const int blk_w = (view->inum + 3) / 4;
          {prefix}bridge::fill_edges_binned_warp_kernel<{prefix}bridge::kCsrFused != 0, 4><<<blk_w, 128, 0, stream>>>(
              view->inum, nlocal, view->d_ilist, view->d_numneigh, view->d_neighbors,
              view->d_row_ptr, view->neigh_stride, view->neigh_layout, view->neigh_mask,
              view->d_x, view->x_is_f32, coord_scale,
              h->d_x4, h->d_row_ptr, h->d_bcounts, h->d_col_idx);
        }}
      }} else {{
        {prefix}bridge::fill_edges_binned_kernel<{prefix}bridge::kCsrFused != 0><<<blk_in, 256, 0, stream>>>(
            view->inum, nlocal, view->d_ilist, view->d_numneigh, view->d_neighbors,
            view->d_row_ptr, view->neigh_stride, view->neigh_layout, view->neigh_mask,
            view->d_x, view->x_is_f32, coord_scale,
            h->d_x4, h->d_row_ptr, h->d_bcounts, h->d_col_idx);
      }}
      if constexpr ({prefix}bridge::kSrcIdxSlot >= 0 || {prefix}bridge::kMappingSlot >= 0) {{
        if (nall > nlocal) {{
          const bool ghost_cache_hit =
              (view->ago > 0 && h->ghosts_validated &&
               h->gv_nlocal == nlocal && h->gv_nall == nall &&
               h->gv_dtag == view->d_tag && h->gv_dmap == view->d_map_array &&
               h->gv_tag_size == view->tag_size &&
               h->gv_map_tag_max == view->map_tag_max);
          if (!ghost_cache_hit) {{
            h->ghosts_validated = false;
            cudaError_t ghost_err = cudaMemsetAsync(h->d_bad_ghost, 0, sizeof(int32_t), stream);
            int32_t bad_all = 1;
            if (ghost_err == cudaSuccess) {{
              const int n_ghosts = nall - nlocal;
              const int blk_g = (n_ghosts + 255) / 256;
              {prefix}bridge::validate_all_ghosts_kernel<<<blk_g, 256, 0, stream>>>(
                  nlocal, nall, view->d_tag, view->d_map_array,
                  view->tag_size, view->map_tag_max, h->d_bad_ghost);
              ghost_err = cudaMemcpyAsync(&bad_all, h->d_bad_ghost, sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
              if (ghost_err == cudaSuccess) ghost_err = cudaStreamSynchronize(stream);
            }}
            if (ghost_err == cudaSuccess && bad_all == 0) {{
              h->ghosts_validated = true;
              h->gv_nlocal = nlocal;
              h->gv_nall = nall;
              h->gv_dtag = view->d_tag;
              h->gv_dmap = view->d_map_array;
              h->gv_tag_size = view->tag_size;
              h->gv_map_tag_max = view->map_tag_max;
            }} else if (ghost_err == cudaSuccess) {{
              // Some unused ghost outside rcut was unmapped; validate exact active edges.
              ghost_err = cudaMemsetAsync(h->d_bad_ghost, 0, sizeof(int32_t), stream);
              if (ghost_err == cudaSuccess) {{
                const int blk_e = (total_edges + 255) / 256;
                {prefix}bridge::validate_ghost_owners_kernel<<<blk_e, 256, 0, stream>>>(
                    total_edges, nlocal, h->d_col_idx, view->d_tag, view->d_map_array,
                    view->tag_size, view->map_tag_max, h->d_bad_ghost);
                int32_t bad_ghost = 0;
                ghost_err = cudaMemcpyAsync(&bad_ghost, h->d_bad_ghost, sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
                if (ghost_err == cudaSuccess) ghost_err = cudaStreamSynchronize(stream);
                if (ghost_err == cudaSuccess && bad_ghost != 0) {{
                  h->invalidate_graph();
                  h->last_error = "unmapped periodic ghost encountered for generic model src_idx";
                  return -8;
                }}
              }}
            }}
            if (ghost_err != cudaSuccess) {{
              h->invalidate_graph();
              h->last_error = std::string("CUDA error during ghost validation: ") + cudaGetErrorString(ghost_err);
              return -10;
            }}
          }}
        }}
      }}
    }}
    // Compute topology-invariant dst_type lookups ONCE per neighbor rebuild (skipped on ago>0!).
    if ({prefix}cuda_topo_eval(h->core, stream) != 0) {{
      h->invalidate_graph();
      h->last_error = "cuda_topo_eval failed";
      return -9;
    }}
    h->cached_nlocal = nlocal;
    h->cached_edges = total_edges;
    h->cached_pairs = total_pairs;
  }}

  // Execute core pipeline via persistent whole-step CUDA Graph LRU cache
  // (replayed on BOTH kCsrFused and general non-fused MLIP models whenever
  // buffer pointers, offsets version, and edge counts stay unchanged!).
  const bool pack_x4_flag = can_reuse_topo;
  int hit_idx = -1;
  for (int k = 0; k < gqc_mlip_cuda_context_t::kMaxGraphCache; ++k) {{
    const auto& ge = h->graph_cache[k];
    if (ge.exec != nullptr &&
        ge.nlocal == nlocal && ge.nall == nall &&
        ge.n_edges == h->cached_edges &&
        ge.n_pairs == h->cached_pairs &&
        ge.pack_x4_now == pack_x4_flag &&
        ge.dx == view->d_x && ge.dtype == view->d_type && ge.dremap == view->d_type_remap &&
        ge.df == d_f && ge.deatom == d_e_atom &&
        ge.dtag == view->d_tag && ge.dmap == view->d_map_array &&
        ge.dyn_arena == h->core->dynamic_arena &&
        ({prefix}bridge::kCsrFused == 0 || ge.dyn_ver == h->core->dyn_offsets_ver) &&
        ge.x_is_f32 == view->x_is_f32 &&
        ge.compute_energy == view->compute_energy &&
        ge.compute_virial == view->compute_virial &&
        ge.type_remap_len == view->type_remap_len &&
        ge.tag_size == view->tag_size &&
        ge.map_tag_max == view->map_tag_max &&
        ge.coord_scale == coord_scale && ge.ener_scale == ener_scale &&
        ge.force_scale == force_scale && ge.vir_scale == vir_scale &&
        ge.act_p == h->cached_act_p &&
        ge.act_types[0] == h->cached_act_types[0] &&
        ge.act_types[1] == h->cached_act_types[1] &&
        ge.act_types[2] == h->cached_act_types[2] &&
        ge.act_types[3] == h->cached_act_types[3]) {{
      hit_idx = k;
      break;
    }}
  }}
  const bool should_capture =
      (stream != nullptr) &&
      (can_reuse_topo ||
       (!{prefix}bridge::kCsrFused && view->ago > 0 && h->cached_edges > 0 &&
        h->cached_edges == h->last_seen_edges));
  h->last_seen_edges = h->cached_edges;
  cudaError_t exec_err = cudaSuccess;
  if (hit_idx >= 0) {{
    h->graph_cache[hit_idx].lru_tick = ++h->graph_lru_clock;
    exec_err = cudaGraphLaunch(h->graph_cache[hit_idx].exec, stream);
  }} else if (should_capture) {{
    int slot = 0;
    uint64_t best_tick = UINT64_MAX;
    for (int k = 0; k < gqc_mlip_cuda_context_t::kMaxGraphCache; ++k) {{
      if (h->graph_cache[k].exec == nullptr) {{
        slot = k;
        break;
      }}
      if (h->graph_cache[k].lru_tick < best_tick) {{
        best_tick = h->graph_cache[k].lru_tick;
        slot = k;
      }}
    }}
    if (h->graph_cache[slot].exec != nullptr) {{
      cudaGraphExecDestroy(h->graph_cache[slot].exec);
      h->graph_cache[slot].exec = nullptr;
    }}
    cudaGraph_t graph = nullptr;
    if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {{
      {prefix}run_core_pipeline(
          h, view, d_f, d_e_atom, coord_scale, ener_scale, force_scale, vir_scale, pack_x4_flag, stream);
      if (cudaStreamEndCapture(stream, &graph) == cudaSuccess && graph != nullptr) {{
        if (cudaGraphInstantiate(&h->graph_cache[slot].exec, graph, nullptr, nullptr, 0) == cudaSuccess) {{
          auto& ge = h->graph_cache[slot];
          ge.lru_tick = ++h->graph_lru_clock;
          ge.nlocal = nlocal;
          ge.nall = nall;
          ge.n_edges = h->cached_edges;
          ge.n_pairs = h->cached_pairs;
          ge.pack_x4_now = pack_x4_flag;
          ge.dx = view->d_x;
          ge.dtype = view->d_type;
          ge.dremap = view->d_type_remap;
          ge.df = d_f;
          ge.deatom = d_e_atom;
          ge.dtag = view->d_tag;
          ge.dmap = view->d_map_array;
          ge.dyn_arena = h->core->dynamic_arena;
          ge.dyn_ver = h->core->dyn_offsets_ver;
          ge.x_is_f32 = view->x_is_f32;
          ge.compute_energy = view->compute_energy;
          ge.compute_virial = view->compute_virial;
          ge.type_remap_len = view->type_remap_len;
          ge.tag_size = view->tag_size;
          ge.map_tag_max = view->map_tag_max;
          ge.coord_scale = coord_scale;
          ge.ener_scale = ener_scale;
          ge.force_scale = force_scale;
          ge.vir_scale = vir_scale;
          ge.act_p = h->cached_act_p;
          for (int _k = 0; _k < 4; ++_k) ge.act_types[_k] = h->cached_act_types[_k];
          exec_err = cudaGraphLaunch(ge.exec, stream);
        }} else {{
          {prefix}run_core_pipeline(
              h, view, d_f, d_e_atom, coord_scale, ener_scale, force_scale, vir_scale, pack_x4_flag, stream);
        }}
        cudaGraphDestroy(graph);
      }} else {{
        {prefix}run_core_pipeline(
            h, view, d_f, d_e_atom, coord_scale, ener_scale, force_scale, vir_scale, pack_x4_flag, stream);
      }}
    }} else {{
      {prefix}run_core_pipeline(
          h, view, d_f, d_e_atom, coord_scale, ener_scale, force_scale, vir_scale, pack_x4_flag, stream);
    }}
  }} else {{
    {prefix}run_core_pipeline(
        h, view, d_f, d_e_atom, coord_scale, ener_scale, force_scale, vir_scale, pack_x4_flag, stream);
  }}
  if (exec_err != cudaSuccess) {{
    h->invalidate_graph();
    h->last_error = std::string("CUDA graph launch error: ") + cudaGetErrorString(exec_err);
    return -10;
  }}

  if (view->compute_energy || view->compute_virial) {{
    const cudaError_t copy_err =
        cudaMemcpyAsync(h->h_ev7_pinned, h->d_ev7, 7 * sizeof(double), cudaMemcpyDeviceToHost, stream);
    if (copy_err != cudaSuccess) {{
      h->last_error = std::string("CUDA memcpy(ev7) error: ") + cudaGetErrorString(copy_err);
      return -10;
    }}
    const cudaError_t sync_err = cudaStreamSynchronize(stream);
    if (sync_err != cudaSuccess) {{
      h->last_error = std::string("CUDA stream sync error: ") + cudaGetErrorString(sync_err);
      return -10;
    }}
    if (h_etotal) *h_etotal = h->h_ev7_pinned[0];
    if (h_virial6 && view->compute_virial) {{
      for (int k = 0; k < 6; ++k) h_virial6[k] = h->h_ev7_pinned[1 + k];
    }}
  }}
  const cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) {{
    h->last_error = std::string("CUDA error: ") + cudaGetErrorString(err);
    return -10;
  }}
  return 0;
}}

int32_t gqc_mlip_cuda_eval_host(
    gqc_mlip_cuda_handle_t h,
    const gqc_mlip_cuda_host_view_t* view,
    double* h_f,
    double* h_e_atom,
    double* h_etotal,
    double* h_virial6) {{
  if (!h || !view) return -1;
  const int32_t nlocal = view->nlocal;
  const int32_t nall = view->nall;
  if (nlocal <= 0) {{
    if (h_etotal) *h_etotal = 0.0;
    if (h_virial6) for (int k = 0; k < 6; ++k) h_virial6[k] = 0.0;
    return 0;
  }}
  if (nall < nlocal) {{
    h->last_error = "nall must be >= nlocal";
    return -1;
  }}

  // Build flat host CSR from LAMMPS int** firstneigh.
  std::vector<int32_t> row_ptr(static_cast<size_t>(nlocal + 1), 0);
  for (int32_t ii = 0; ii < view->inum; ++ii) {{
    const int32_t i = view->ilist ? view->ilist[ii] : ii;
    if (i >= 0 && i < nlocal) row_ptr[i + 1] = view->numneigh[i];
  }}
  for (int32_t i = 0; i < nlocal; ++i) row_ptr[i + 1] += row_ptr[i];
  const int32_t raw_edges = row_ptr[nlocal];
  std::vector<int32_t> col_idx(static_cast<size_t>(raw_edges));
  for (int32_t ii = 0; ii < view->inum; ++ii) {{
    const int32_t i = view->ilist ? view->ilist[ii] : ii;
    if (i < 0 || i >= nlocal) continue;
    const int32_t cnt = view->numneigh[i];
    const int32_t* jlist = view->firstneigh[i];
    int32_t off = row_ptr[i];
    for (int32_t jj = 0; jj < cnt; ++jj) {{
      col_idx[off + jj] = view->neigh_mask ? (jlist[jj] & view->neigh_mask) : jlist[jj];
    }}
  }}

  if (nall > h->cap_host_nall) {{
    const int32_t cap = nall + 64;
    double* new_hx = nullptr;
    int32_t* new_htype = nullptr;
    int32_t* new_htag = nullptr;
    int32_t* new_hmap = nullptr;
    double* new_hf = nullptr;
    double* new_hea = nullptr;
    int32_t* new_hrow = nullptr;
    if (cudaMalloc(&new_hx, static_cast<size_t>(cap) * 3 * sizeof(double)) != cudaSuccess ||
        cudaMalloc(&new_htype, static_cast<size_t>(cap) * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&new_htag, static_cast<size_t>(cap) * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&new_hmap, static_cast<size_t>(cap) * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&new_hf, static_cast<size_t>(cap) * 3 * sizeof(double)) != cudaSuccess ||
        cudaMalloc(&new_hea, static_cast<size_t>(cap) * sizeof(double)) != cudaSuccess ||
        cudaMalloc(&new_hrow, static_cast<size_t>(cap + 1) * sizeof(int32_t)) != cudaSuccess) {{
      if (new_hrow) cudaFree(new_hrow);
      if (new_hea) cudaFree(new_hea);
      if (new_hf) cudaFree(new_hf);
      if (new_hmap) cudaFree(new_hmap);
      if (new_htag) cudaFree(new_htag);
      if (new_htype) cudaFree(new_htype);
      if (new_hx) cudaFree(new_hx);
      h->last_error = "failed to allocate host-bridge GPU buffers";
      return -2;
    }}
    if (h->d_host_x) cudaFree(h->d_host_x);
    if (h->d_host_type) cudaFree(h->d_host_type);
    if (h->d_host_tag) cudaFree(h->d_host_tag);
    if (h->d_host_map) cudaFree(h->d_host_map);
    if (h->d_host_f) cudaFree(h->d_host_f);
    if (h->d_host_eatom) cudaFree(h->d_host_eatom);
    if (h->d_host_row_ptr) cudaFree(h->d_host_row_ptr);
    h->d_host_x = new_hx;
    h->d_host_type = new_htype;
    h->d_host_tag = new_htag;
    h->d_host_map = new_hmap;
    h->d_host_f = new_hf;
    h->d_host_eatom = new_hea;
    h->d_host_row_ptr = new_hrow;
    h->cap_host_nall = cap;
  }}
  if (raw_edges > h->cap_host_edges) {{
    const int32_t cap = raw_edges + 256;
    int32_t* new_hcol = nullptr;
    if (cudaMalloc(&new_hcol, static_cast<size_t>(cap) * sizeof(int32_t)) != cudaSuccess) {{
      h->last_error = "failed to allocate host-bridge edge buffer";
      return -3;
    }}
    if (h->d_host_col_idx) cudaFree(h->d_host_col_idx);
    h->d_host_col_idx = new_hcol;
    h->cap_host_edges = cap;
  }}

  auto check_host_cuda = [&](cudaError_t st, const char* what) -> bool {{
    if (st != cudaSuccess) {{
      h->last_error = std::string("CUDA error in eval_host (") + what + "): " + cudaGetErrorString(st);
      return false;
    }}
    return true;
  }};
  if (!check_host_cuda(cudaMemcpy(h->d_host_x, view->x, static_cast<size_t>(nall) * 3 * sizeof(double), cudaMemcpyHostToDevice), "copy x") ||
      !check_host_cuda(cudaMemcpy(h->d_host_type, view->type, static_cast<size_t>(nall) * sizeof(int32_t), cudaMemcpyHostToDevice), "copy type") ||
      !check_host_cuda(cudaMemcpy(h->d_host_row_ptr, row_ptr.data(), static_cast<size_t>(nlocal + 1) * sizeof(int32_t), cudaMemcpyHostToDevice), "copy row_ptr") ||
      (raw_edges > 0 && !check_host_cuda(cudaMemcpy(h->d_host_col_idx, col_idx.data(), static_cast<size_t>(raw_edges) * sizeof(int32_t), cudaMemcpyHostToDevice), "copy col_idx")) ||
      !check_host_cuda(cudaMemset(h->d_host_f, 0, static_cast<size_t>(nall) * 3 * sizeof(double)), "zero f")) {{
    return -10;
  }}

  const bool has_ghost_owner = (view->ghost_owner != nullptr && nall > nlocal);
  if (has_ghost_owner) {{
    std::vector<int32_t> h_tag(static_cast<size_t>(nall));
    std::vector<int32_t> h_map(static_cast<size_t>(nall));
    for (int32_t idx = 0; idx < nall; ++idx) {{
      h_tag[static_cast<size_t>(idx)] = idx;
      h_map[static_cast<size_t>(idx)] = (idx < nlocal) ? idx : view->ghost_owner[idx];
    }}
    if (!check_host_cuda(cudaMemcpy(h->d_host_tag, h_tag.data(), static_cast<size_t>(nall) * sizeof(int32_t), cudaMemcpyHostToDevice), "copy tag") ||
        !check_host_cuda(cudaMemcpy(h->d_host_map, h_map.data(), static_cast<size_t>(nall) * sizeof(int32_t), cudaMemcpyHostToDevice), "copy map")) {{
      return -10;
    }}
  }}

  gqc_mlip_cuda_nlist_view_t dview = {{}};
  dview.nlocal = nlocal;
  dview.nall = nall;
  dview.inum = nlocal;
  dview.d_ilist = nullptr;
  dview.d_numneigh = nullptr;
  dview.d_neighbors = h->d_host_col_idx;
  dview.d_row_ptr = h->d_host_row_ptr;
  dview.neigh_stride = raw_edges;
  dview.neigh_layout = GQC_MLIP_NLIST_LAYOUT_CSR;
  dview.neigh_mask = 0;
  dview.d_x = h->d_host_x;
  dview.x_is_f32 = 0;
  dview.d_type = h->d_host_type;
  if (has_ghost_owner) {{
    dview.d_tag = h->d_host_tag;
    dview.d_map_array = h->d_host_map;
    dview.tag_size = static_cast<int32_t>(sizeof(int32_t));
    dview.map_tag_max = nall - 1;
  }}
  dview.coord_to_angstrom = view->coord_to_angstrom;
  dview.energy_from_ev = view->energy_from_ev;
  dview.force_from_ev_ang = view->force_from_ev_ang;
  dview.virial_from_ev = view->virial_from_ev;
  dview.ago = 0;
  dview.compute_energy = view->compute_energy;
  dview.compute_virial = view->compute_virial;
  dview.newton_pair = view->newton_pair;
  dview.total_charge = view->total_charge;
  dview.spin_multiplicity = view->spin_multiplicity;

  const int32_t rc = gqc_mlip_cuda_eval_device(
      h, &dview, h->d_host_f, h_e_atom ? h->d_host_eatom : nullptr, h_etotal, h_virial6, nullptr);
  if (rc != 0) return rc;
  if (!check_host_cuda(cudaDeviceSynchronize(), "sync")) return -10;

  if (h_f) {{
    std::vector<double> f_tmp(static_cast<size_t>(nall) * 3);
    if (!check_host_cuda(cudaMemcpy(f_tmp.data(), h->d_host_f, f_tmp.size() * sizeof(double), cudaMemcpyDeviceToHost), "copy f")) {{
      return -10;
    }}
    for (int32_t idx = 0; idx < nall; ++idx) {{
      h_f[static_cast<size_t>(idx) * 3 + 0] += f_tmp[static_cast<size_t>(idx) * 3 + 0];
      h_f[static_cast<size_t>(idx) * 3 + 1] += f_tmp[static_cast<size_t>(idx) * 3 + 1];
      h_f[static_cast<size_t>(idx) * 3 + 2] += f_tmp[static_cast<size_t>(idx) * 3 + 2];
    }}
  }}
  if (h_e_atom) {{
    if (!check_host_cuda(cudaMemcpy(h_e_atom, h->d_host_eatom, static_cast<size_t>(nlocal) * sizeof(double), cudaMemcpyDeviceToHost), "copy eatom")) {{
      return -10;
    }}
  }}
  return 0;
}}

const char* gqc_mlip_cuda_last_error(gqc_mlip_cuda_handle_t h) {{
  if (h && !h->last_error.empty()) return h->last_error.c_str();
  return g_{prefix}last_error.c_str();
}}

}} // extern "C"
"""


def compile_mlip_cuda_bundle(
    traced: TracedMlipProgram,
    spec: MlipModelSpec,
    out_dir: str | Path,
    *,
    model_id: str,
    species: typing.Sequence[str] | None = None,
    precision_mode: str = "fp32",
    weight_storage_dtype: str = "float32",
    cuda_archs: typing.Sequence[str] = ("120",),
    include_ptx: bool = False,
    compress_fatbin: bool = True,
    nvcc: str = "nvcc",
    strip_binary: bool = True,
    keep_cu: bool = True,
    enable_csr_edge_fusion: bool = True,
    enable_node_local_fusion: bool = True,
) -> MlipCudaArtifact:
    """Compile any Array-API traced edge-graph or dense-nlist MLIP into a standalone CUDA ``.so`` + ``.weights.bin``."""
    # Validate complete edge-graph or dense-nlist CUDA ABI contract before compiling.
    input_names = {nd.attrs["name"] for nd in traced.program.nodes if nd.op == "input"}
    runtime_inputs = input_names - set(traced.weight_feeds.keys()) - {"bar_energy"}
    output_names = set(traced.program.outputs)
    supported_edge_inputs = {
        "edge_vec",
        "dst_idx",
        "src_idx",
        "dst_type",
        "dst_type_e",
        "src_type_e",
        "edge_mask",
        "pair_q",
        "pair_k",
        "pair_dst",
    }
    supported_dense_inputs = {
        "extended_coord",
        "extended_atype",
        "local_atype",
        "nlist",
        "nlist_mask",
        "mapping",
        "local_idx",
    }
    is_dense_nlist = "extended_coord" in runtime_inputs and "coord_grad" in output_names
    if is_dense_nlist:
        unsupported_inputs = sorted(runtime_inputs - supported_dense_inputs)
        if unsupported_inputs:
            raise ValueError(
                "compile_mlip_cuda_bundle (dense-nlist mode) requires runtime inputs "
                f"to be a subset of {sorted(supported_dense_inputs)}; got unsupported "
                f"inputs {unsupported_inputs}"
            )
        if "energy" not in output_names or "coord_grad" not in output_names:
            raise ValueError(
                "compile_mlip_cuda_bundle (dense-nlist mode) requires 'energy' + "
                f"'coord_grad' outputs; got {sorted(output_names)}"
            )
        if not spec.extra_metadata.get("nlist_sel"):
            raise ValueError(
                "compile_mlip_cuda_bundle (dense-nlist mode) requires non-empty "
                "spec.extra_metadata['nlist_sel']"
            )
    else:
        unsupported_inputs = sorted(runtime_inputs - supported_edge_inputs)
        if unsupported_inputs:
            raise ValueError(
                "compile_mlip_cuda_bundle requires an edge-graph trace whose runtime "
                f"inputs are a subset of {sorted(supported_edge_inputs)}; got unsupported "
                f"inputs {unsupported_inputs}"
            )
        if (
            "edge_vec" not in runtime_inputs
            or "energy" not in output_names
            or "edge_grad" not in output_names
        ):
            raise ValueError(
                "compile_mlip_cuda_bundle requires an edge-graph trace with 'edge_vec' "
                "input and 'energy' + 'edge_grad' outputs; got "
                f"inputs={sorted(runtime_inputs)}, outputs={sorted(output_names)}"
            )

    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    active_species = tuple(species) if species is not None else tuple(spec.type_map)

    # Normalize SM targets via the shared DFT compiler target catalog.
    canonical_archs = tuple(normalize_cuda_architecture(a) for a in cuda_archs)
    compile_archs = tuple(normalize_cuda_compile_architecture(a) for a in cuda_archs)
    primary_target = cuda_target_info(
        canonical_archs[-1] if canonical_archs else "sm_80"
    )

    # Compile through the unified TensorIR dynamic compiler (shared with DFT/CPU/WebGPU).
    core_bundle = compile_dynamic_program(
        traced.program,
        backend="cuda",
        dynamic_axes=traced.dynamic_axes,
        symbol_order=traced.symbol_order,
        weight_feeds=traced.weight_feeds,
        index_target_symbols=traced.index_target_symbols,
        target=primary_target,
        schedule=_DEFAULT_CUDA_SCHEDULE,
        gemm_precision=precision_mode,
        weight_storage_dtype=weight_storage_dtype,
        prefix="gqc_",
        enable_csr_edge_fusion=enable_csr_edge_fusion,
        enable_node_local_fusion=enable_node_local_fusion,
    )
    assert isinstance(core_bundle, CudaResidentDynamicBundle)
    bridge_cu = _build_mlip_cuda_bridge(
        spec,
        core_bundle.manifest,
        model_id=model_id,
        precision_mode=precision_mode,
        species=active_species,
        prefix="gqc_",
    )
    full_cu = core_bundle.cuda_source + "\n" + bridge_cu

    cu_path = target_dir / f"{model_id}.cu"
    weights_path = target_dir / f"{model_id}.weights.bin"
    so_path = target_dir / f"{model_id}.so"
    manifest_path = target_dir / f"{model_id}.manifest.json"

    # Stage into temporary sibling files so an interrupted or failed re-export
    # never corrupts an already-published .so / .weights.bin / manifest pair.
    stage_tag = f".tmp.{id(core_bundle)}"
    tmp_cu = target_dir / f"{model_id}{stage_tag}.cu"
    tmp_weights = target_dir / f"{model_id}{stage_tag}.weights.bin"
    tmp_so = target_dir / f"{model_id}{stage_tag}.so"

    abi_include_dir = _resolve_mlip_cuda_include_dir()
    nvcc_path = Path(shutil.which(nvcc) or nvcc).resolve()
    cuda_lib64 = nvcc_path.parents[1] / "lib64"

    # Build multi-SM gencode options and compile through the shared DFT CudaCompilerAdapter.
    arch_opts: list[str] = []
    for a in compile_archs:
        num = a.removesuffix("-real").removesuffix("-virtual")
        arch_opts.extend(["-gencode", f"arch=compute_{num},code=sm_{num}"])
    if include_ptx and compile_archs:
        last_num = compile_archs[-1].removesuffix("-real").removesuffix("-virtual")
        arch_opts.extend(
            ["-gencode", f"arch=compute_{last_num},code=compute_{last_num}"]
        )

    extra_opts: list[str] = ["-diag-suppress", "177", "-Xcompiler", "-O3"]
    if compress_fatbin:
        extra_opts.append("--compress-mode=size")
    if cuda_lib64.is_dir():
        extra_opts.extend(["-L", str(cuda_lib64), "-Xlinker", f"-rpath,{cuda_lib64}"])

    try:
        tmp_cu.write_text(full_cu, encoding="utf-8")
        tmp_weights.write_bytes(core_bundle.weights_blob)

        adapter = CudaCompilerAdapter(nvcc=nvcc_path, target=primary_target)
        compile_res = adapter.compile_shared(
            tmp_cu,
            tmp_so,
            includes=(abi_include_dir,),
            libraries=("cublas", "dl"),
            options=tuple(extra_opts),
            architecture_options=tuple(arch_opts) if arch_opts else None,
        )
        if compile_res.returncode != 0:
            raise RuntimeError(
                f"nvcc compilation failed for {model_id} (rc={compile_res.returncode}):\n"
                f"{compile_res.stderr or compile_res.stdout}"
            )
        if strip_binary and shutil.which("strip"):
            subprocess.run(["strip", "--strip-unneeded", str(tmp_so)], check=True)

        manifest = {
            "format": "gqc-mlip-cuda-v1",
            "model_id": model_id,
            "architecture": spec.architecture,
            "precision_mode": precision_mode,
            "rcut_angstrom": spec.rcut,
            "species": list(active_species),
            "cuda_archs": list(canonical_archs),
            "so_file": so_path.name,
            "so_bytes": tmp_so.stat().st_size,
            "so_sha256": file_hash(tmp_so),
            "weights_file": weights_path.name,
            "weights_bytes": len(core_bundle.weights_blob),
            "weights_sha256": core_bundle.manifest["weights_bin"]["sha256"],
            "compiler_plan": {
                "cublas_gemm_count": core_bundle.manifest["cublas_gemm_count"],
                "node_local_region_count": core_bundle.manifest[
                    "node_local_region_count"
                ],
                "csr_edge_fused": core_bundle.manifest["csr_edge_fused"],
                "bilinear_spline_scatter_count": core_bundle.manifest.get(
                    "bilinear_spline_scatter_count", 0
                ),
                "dyn_slot_count": core_bundle.manifest["dyn_slot_count"],
                "static_arena_bytes": core_bundle.manifest["static_arena_bytes"],
                "fp16_weights_bytes": core_bundle.manifest["fp16_weights_bytes"],
            },
        }
        tmp_weights.replace(weights_path)
        tmp_so.replace(so_path)
        atomic_json(manifest_path, manifest)
        if keep_cu:
            tmp_cu.replace(cu_path)
        else:
            tmp_cu.unlink(missing_ok=True)
    finally:
        tmp_cu.unlink(missing_ok=True)
        tmp_weights.unlink(missing_ok=True)
        tmp_so.unlink(missing_ok=True)
    return MlipCudaArtifact(
        out_dir=target_dir,
        so_path=so_path,
        weights_path=weights_path,
        cu_path=cu_path,
        manifest_path=manifest_path,
        manifest=manifest,
    )


def export_mlip_cuda(
    source: str | Path,
    out_dir: str | Path,
    *,
    model_id: str,
    frontend: str = "auto",
    species: typing.Sequence[str] | None = None,
    precision_mode: str = "fp32",
    weight_storage_dtype: str = "float32",
    cuda_archs: typing.Sequence[str] = ("120",),
    include_ptx: bool = False,
    nvcc: str = "nvcc",
    enable_csr_edge_fusion: bool = True,
    enable_node_local_fusion: bool = True,
    **frontend_kwargs: typing.Any,
) -> MlipCudaArtifact:
    """Model-agnostic edge-graph MLIP -> Array API -> TensorIR -> Native CUDA ``.so`` compiler.

    Supports any edge-graph registered frontend (such as ``"dpa4c"``) or a
    pure-Python Array-API callable specification ``"python:pkg.mod:fn"``.
    """
    traced, spec = load_and_trace_mlip(
        source, frontend=frontend, species=species, **frontend_kwargs
    )
    return compile_mlip_cuda_bundle(
        traced,
        spec,
        out_dir,
        model_id=model_id,
        species=species,
        precision_mode=precision_mode,
        weight_storage_dtype=weight_storage_dtype,
        cuda_archs=cuda_archs,
        include_ptx=include_ptx,
        nvcc=nvcc,
        enable_csr_edge_fusion=enable_csr_edge_fusion,
        enable_node_local_fusion=enable_node_local_fusion,
    )


def export_dpa4c_cuda(
    checkpoint_path: str | Path,
    out_dir: str | Path,
    *,
    model_id: str,
    species: typing.Sequence[str] | None = None,
    precision_mode: str = "fp32",
    spline_step: float = 0.01,
    tabulate_radial: bool = True,
    cuda_archs: typing.Sequence[str] = ("120",),
    include_ptx: bool = False,
    trust_checkpoint: bool = False,
) -> MlipCudaArtifact:
    """Convenience wrapper compiling a DPA4C checkpoint via :func:`export_mlip_cuda`."""
    return export_mlip_cuda(
        checkpoint_path,
        out_dir,
        model_id=model_id,
        frontend="dpa4c",
        species=species,
        precision_mode=precision_mode,
        cuda_archs=cuda_archs,
        include_ptx=include_ptx,
        spline_step=spline_step,
        tabulate_radial=tabulate_radial,
        trust_checkpoint=trust_checkpoint,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        "--checkpoint",
        dest="source",
        required=True,
        help="Model checkpoint path or 'python:module.path:fn' specification",
    )
    parser.add_argument(
        "--frontend",
        default="auto",
        help="Registered MLIP frontend name (default: auto, or 'dpa4c', 'python', ...)",
    )
    parser.add_argument(
        "--out-dir", required=True, help="Output directory for .so + .weights.bin"
    )
    parser.add_argument(
        "--model-id", required=True, help="Output model identifier stem"
    )
    parser.add_argument(
        "--species", nargs="+", default=None, help="Active species subset (e.g. O H)"
    )
    parser.add_argument("--precision", choices=("fp32", "tf32", "fp16"), default="fp32")
    parser.add_argument("--spline-step", type=float, default=0.01)
    parser.add_argument(
        "--archs", default="120", help="Comma-separated SM archs (e.g. 80,86,89,90,120)"
    )
    parser.add_argument("--include-ptx", action="store_true")
    parser.add_argument("--trust-checkpoint", action="store_true")
    args = parser.parse_args(argv)

    archs = tuple(a.strip() for a in args.archs.split(",") if a.strip())
    art = export_mlip_cuda(
        args.source,
        args.out_dir,
        model_id=args.model_id,
        frontend=args.frontend,
        species=args.species,
        precision_mode=args.precision,
        spline_step=args.spline_step,
        cuda_archs=archs,
        include_ptx=args.include_ptx,
        trust_checkpoint=args.trust_checkpoint,
    )
    print(json.dumps(art.manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
