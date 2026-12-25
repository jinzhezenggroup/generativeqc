"""Compile Array-API traced MLIPs to standalone zero-LibTorch CUDA shared libraries.

Bridges :mod:`generativeqc.mlip.dpa4_wasm` (Array API -> TensorIR tracing) and
:mod:`generativeqc_compiler.tensor.cuda_resident_dynamic_emit` (generic dynamic
CUDA AOT emission) into a self-contained ``<model_id>.so`` +
``<model_id>.weights.bin`` exporting the public model-agnostic C ABI declared in
``include/generativeqc/c_api/mlip_cuda.h``.
"""

from __future__ import annotations

import argparse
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
from generativeqc_compiler.tensor.dynamic_compile import (
    DEFAULT_DYNAMIC_SCHEDULE,
    compile_dynamic_program,
)

from .dpa4_wasm import LoadedDpa4Model, load_dpa4_dpmodel, trace_dpa4c_model

if typing.TYPE_CHECKING:
    from .array_api_trace import TracedMlipProgram

_DEFAULT_CUDA_SCHEDULE = DEFAULT_DYNAMIC_SCHEDULE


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
    loaded: LoadedDpa4Model,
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
    n_sid = sym_order.index("N")
    e_sid = sym_order.index("E")

    dst_type_slot = int(dyn_in["dst_type"]["slot"]) if "dst_type" in dyn_in else -1
    energy_slot = int(outs["energy"]["slot"])
    atom_energy_slot = int(outs["atom_energy"]["slot"]) if "atom_energy" in outs else -1
    rcut = float(loaded.rcut)
    n_types = len(species)
    type_list_c = ", ".join(f'"{_escape_c_str(sym)}"' for sym in species)
    weights_bytes = int(core_manifest["weights_bin"]["nbytes"])
    weights_sha = str(core_manifest["weights_bin"].get("sha256", ""))
    caps = (
        "(GQC_MLIP_CUDA_CAP_DEVICE_EVAL | GQC_MLIP_CUDA_CAP_HOST_EVAL | "
        "GQC_MLIP_CUDA_CAP_VIRIAL | GQC_MLIP_CUDA_CAP_CUDA_GRAPH"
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
static constexpr int kEnergySlot = {energy_slot};
static constexpr int kAtomEnergySlot = {atom_energy_slot};
static constexpr int kNSymId = {n_sid};
static constexpr int kESymId = {e_sid};
static constexpr int kCsrFused = {1 if core_manifest.get("csr_edge_fused") else 0};
static constexpr double kInvForceScale = 1.0 / 268435456.0; // 2^-28

static const char* const kTypeNames[{max(1, n_types)}] = {{ {type_list_c or '""'} }};

static const gqc_mlip_cuda_info_t kModelInfo = {{
  GQC_MLIP_CUDA_ABI_VERSION,
  {caps},
  kRcut,
  kNTypes,
  kTypeNames,
  "{_escape_c_str(model_id)}",
  "{_escape_c_str(loaded.architecture)}",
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
__global__ void __launch_bounds__(256) pack_x4_kernel(
    int32_t nall,
    const void* __restrict__ d_x,
    int32_t x_is_f32,
    double coord_scale,
    const int32_t* __restrict__ d_type,
    const int32_t* __restrict__ d_type_remap,
    int32_t remap_len,
    float4* __restrict__ d_x4) {{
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
}}

// Pass 1 of 8-bucket radial-binned GPU CSR builder (+ bucket 8 for skin shell).
// 8 radial buckets keep each bucket's spline working set (<83 KB for DPA4C-Air) 100% L1-resident!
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

  int32_t bc[9] = {{0, 0, 0, 0, 0, 0, 0, 0, 0}};
  const int32_t j_beg = (neigh_layout == GQC_MLIP_NLIST_LAYOUT_CSR) ? d_in_row_ptr[ii] : 0;
  const int32_t j_end = (neigh_layout == GQC_MLIP_NLIST_LAYOUT_CSR) ? d_in_row_ptr[ii + 1] : d_numneigh[i];

  constexpr float kRcutSqF = kRcutF * kRcutF;
  constexpr float kR1Sq = (0.125f * kRcutF) * (0.125f * kRcutF);
  constexpr float kR2Sq = (0.250f * kRcutF) * (0.250f * kRcutF);
  constexpr float kR3Sq = (0.375f * kRcutF) * (0.375f * kRcutF);
  constexpr float kR4Sq = (0.500f * kRcutF) * (0.500f * kRcutF);
  constexpr float kR5Sq = (0.625f * kRcutF) * (0.625f * kRcutF);
  constexpr float kR6Sq = (0.750f * kRcutF) * (0.750f * kRcutF);
  constexpr float kR7Sq = (0.875f * kRcutF) * (0.875f * kRcutF);

  for (int32_t jj = j_beg; jj < j_end; ++jj) {{
    int32_t raw_j;
    if (neigh_layout == GQC_MLIP_NLIST_LAYOUT_COL_MAJOR) {{
      raw_j = d_neighbors[static_cast<size_t>(jj) * neigh_stride + ii];
    }} else if (neigh_layout == GQC_MLIP_NLIST_LAYOUT_ROW_MAJOR) {{
      raw_j = d_neighbors[static_cast<size_t>(ii) * neigh_stride + jj];
    }} else {{
      raw_j = d_neighbors[jj];
    }}
    const int32_t j = neigh_mask ? (raw_j & neigh_mask) : raw_j;
    const float4 xj4 = __ldg(d_x4 + j);
    const float dx = xj4.x - xi4.x, dy = xj4.y - xi4.y, dz = xj4.z - xi4.z;
    const float r2 = fmaf(dx, dx, fmaf(dy, dy, dz * dz));
    if (r2 > 0.0f) {{
      if (r2 < kRcutSqF) {{
        int b = (r2 < kR4Sq)
                    ? ((r2 < kR2Sq) ? ((r2 < kR1Sq) ? 0 : 1) : ((r2 < kR3Sq) ? 2 : 3))
                    : ((r2 < kR6Sq) ? ((r2 < kR5Sq) ? 4 : 5) : ((r2 < kR7Sq) ? 6 : 7));
        bc[b]++;
      }} else {{
        bc[8]++;
      }}
    }}
  }}
  int32_t tot = 0;
#pragma unroll
  for (int b = 0; b < 8; ++b) {{
    d_bcounts[static_cast<size_t>(i) * 8 + b] = bc[b];
    tot += bc[b];
  }}
  d_counts[i] = tot + bc[8];
}}

// Pass 3 of 8-bucket radial-binned GPU CSR builder: pure 4B int32 col_idx write.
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
    const float4* __restrict__ d_x4,
    const int32_t* __restrict__ d_row_ptr,
    const int32_t* __restrict__ d_bcounts,
    int32_t* __restrict__ d_col_idx) {{
  const int32_t ii = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (ii >= inum) return;
  const int32_t i = d_ilist ? d_ilist[ii] : ii;
  if (i < 0 || i >= nlocal) return;

  const float4 xi4 = __ldg(d_x4 + i);

  int32_t p[9];
  p[0] = d_row_ptr[i];
#pragma unroll
  for (int b = 0; b < 8; ++b) {{
    p[b + 1] = p[b] + d_bcounts[static_cast<size_t>(i) * 8 + b];
  }}

  const int32_t j_beg = (neigh_layout == GQC_MLIP_NLIST_LAYOUT_CSR) ? d_in_row_ptr[ii] : 0;
  const int32_t j_end = (neigh_layout == GQC_MLIP_NLIST_LAYOUT_CSR) ? d_in_row_ptr[ii + 1] : d_numneigh[i];

  constexpr float kRcutSqF = kRcutF * kRcutF;
  constexpr float kR1Sq = (0.125f * kRcutF) * (0.125f * kRcutF);
  constexpr float kR2Sq = (0.250f * kRcutF) * (0.250f * kRcutF);
  constexpr float kR3Sq = (0.375f * kRcutF) * (0.375f * kRcutF);
  constexpr float kR4Sq = (0.500f * kRcutF) * (0.500f * kRcutF);
  constexpr float kR5Sq = (0.625f * kRcutF) * (0.625f * kRcutF);
  constexpr float kR6Sq = (0.750f * kRcutF) * (0.750f * kRcutF);
  constexpr float kR7Sq = (0.875f * kRcutF) * (0.875f * kRcutF);

  for (int32_t jj = j_beg; jj < j_end; ++jj) {{
    int32_t raw_j;
    if (neigh_layout == GQC_MLIP_NLIST_LAYOUT_COL_MAJOR) {{
      raw_j = d_neighbors[static_cast<size_t>(jj) * neigh_stride + ii];
    }} else if (neigh_layout == GQC_MLIP_NLIST_LAYOUT_ROW_MAJOR) {{
      raw_j = d_neighbors[static_cast<size_t>(ii) * neigh_stride + jj];
    }} else {{
      raw_j = d_neighbors[jj];
    }}
    const int32_t j = neigh_mask ? (raw_j & neigh_mask) : raw_j;
    const float4 xj4 = __ldg(d_x4 + j);
    const float dx = xj4.x - xi4.x, dy = xj4.y - xi4.y, dz = xj4.z - xi4.z;
    const float r2 = fmaf(dx, dx, fmaf(dy, dy, dz * dz));
    if (r2 > 0.0f) {{
      int b = 8;
      if (r2 < kRcutSqF) {{
        b = (r2 < kR4Sq)
                ? ((r2 < kR2Sq) ? ((r2 < kR1Sq) ? 0 : 1) : ((r2 < kR3Sq) ? 2 : 3))
                : ((r2 < kR6Sq) ? ((r2 < kR5Sq) ? 4 : 5) : ((r2 < kR7Sq) ? 6 : 7));
      }}
      d_col_idx[p[b]++] = j;
    }}
  }}
}}

// Lightweight copy when dynamic_arena moves during cuda_prepare (avoids re-running count_edges).
__global__ void __launch_bounds__(256) copy_i32_to_i64_kernel(
    int32_t nlocal, const int32_t* __restrict__ src, int64_t* __restrict__ dst) {{
  const int32_t i = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < nlocal) dst[i] = static_cast<int64_t>(src[i]);
}}

// Fold FP32 accumulated forces into double* d_f (+=), optionally folding single-rank periodic ghosts.
__global__ void __launch_bounds__(256) finalize_forces_kernel(
    int32_t nlocal,
    int32_t nall,
    const float* __restrict__ d_f_f32,
    const void* __restrict__ d_tag,
    const int32_t* __restrict__ d_map_array,
    int32_t tag_size,
    int32_t map_tag_max,
    double force_scale,
    double* __restrict__ d_f) {{
  const int32_t idx = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= nall) return;
  const float4 fv = reinterpret_cast<const float4*>(d_f_f32)[idx];
  const double fx = static_cast<double>(fv.x) * force_scale;
  const double fy = static_cast<double>(fv.y) * force_scale;
  const double fz = static_cast<double>(fv.z) * force_scale;
  if (idx < nlocal) {{
    atomicAdd(d_f + static_cast<size_t>(idx) * 3 + 0, fx);
    atomicAdd(d_f + static_cast<size_t>(idx) * 3 + 1, fy);
    atomicAdd(d_f + static_cast<size_t>(idx) * 3 + 2, fz);
  }} else if (d_map_array && d_tag) {{
    int64_t t = (tag_size == 8)
                    ? reinterpret_cast<const int64_t*>(d_tag)[idx]
                    : static_cast<int64_t>(reinterpret_cast<const int32_t*>(d_tag)[idx]);
    if (t >= 0 && t <= map_tag_max) {{
      const int32_t owner = d_map_array[t];
      if (owner >= 0 && owner < nlocal) {{
        atomicAdd(d_f + static_cast<size_t>(owner) * 3 + 0, fx);
        atomicAdd(d_f + static_cast<size_t>(owner) * 3 + 1, fy);
        atomicAdd(d_f + static_cast<size_t>(owner) * 3 + 2, fz);
      }}
    }}
  }} else {{
    d_f[static_cast<size_t>(idx) * 3 + 0] += fx;
    d_f[static_cast<size_t>(idx) * 3 + 1] += fy;
    d_f[static_cast<size_t>(idx) * 3 + 2] += fz;
  }}
}}

__global__ void __launch_bounds__(256) copy_scaled_eatom_kernel(
    int32_t nlocal, const double* __restrict__ src, double scale, double* __restrict__ dst) {{
  const int32_t i = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < nlocal) dst[i] = src[i] * scale;
}}

__global__ void __launch_bounds__(32) pack_ev_out_kernel(
    const double* __restrict__ d_energy,
    const double* __restrict__ d_virial6,
    double ener_scale,
    double vir_scale,
    int32_t compute_virial,
    double* __restrict__ d_ev7) {{
  if (threadIdx.x == 0) {{
    d_ev7[0] = (*d_energy) * ener_scale;
    if (compute_virial) {{
      for (int k = 0; k < 6; ++k) d_ev7[1 + k] = d_virial6[k] * vir_scale;
    }} else {{
      for (int k = 0; k < 6; ++k) d_ev7[1 + k] = 0.0;
    }}
  }}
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

  int32_t* d_counts = nullptr;
  int32_t* d_bcounts = nullptr;
  int32_t* d_row_ptr = nullptr;
  int32_t* d_dst_type_i32 = nullptr;
  int32_t* d_col_idx = nullptr;
  float4* d_x4 = nullptr;
  float* d_f_f32 = nullptr;
  double* d_virial6 = nullptr;
  double* d_ev7 = nullptr;
  double* h_ev7_pinned = nullptr;
  void* d_cub_tmp = nullptr;
  size_t cub_tmp_bytes = 0;

  // Host eval staging buffers (used only by eval_host).
  double* d_host_x = nullptr;
  int32_t* d_host_type = nullptr;
  double* d_host_f = nullptr;
  double* d_host_eatom = nullptr;
  int32_t* d_host_row_ptr = nullptr;
  int32_t* d_host_col_idx = nullptr;
  int32_t cap_host_nall = 0;
  int32_t cap_host_edges = 0;

  // Whole-step CUDA Graph cache (reused across BOTH ago==0 rebuilds and ago>0 steps
  // whenever buffer capacities / pointers remain unchanged!).
  cudaGraphExec_t graph_exec = nullptr;
  int32_t g_nlocal = 0;
  int32_t g_nall = 0;
  const void* g_dx = nullptr;
  const int32_t* g_dtype = nullptr;
  const int32_t* g_dremap = nullptr;
  double* g_df = nullptr;
  double* g_deatom = nullptr;
  const void* g_dtag = nullptr;
  const int32_t* g_dmap = nullptr;
  const void* g_dyn_arena = nullptr;
  uint64_t g_dyn_ver = 0;
  int32_t g_x_is_f32 = 0;
  int32_t g_compute_virial = 0;
  double g_coord_scale = 0.0;
  double g_ener_scale = 0.0;
  double g_force_scale = 0.0;
  double g_vir_scale = 0.0;

  void invalidate_graph() {{
    if (graph_exec) {{
      cudaGraphExecDestroy(graph_exec);
      graph_exec = nullptr;
    }}
  }}

  bool ensure_node_caps(int32_t nlocal, int32_t nall) {{
    if (nlocal > cap_nlocal) {{
      invalidate_graph();
      if (d_counts) cudaFree(d_counts);
      if (d_bcounts) cudaFree(d_bcounts);
      if (d_row_ptr) cudaFree(d_row_ptr);
      if (d_dst_type_i32) cudaFree(d_dst_type_i32);
      const int32_t cap = nlocal + (nlocal >> 3) + 64;
      if (cudaMalloc(&d_counts, static_cast<size_t>(cap + 1) * sizeof(int32_t)) != cudaSuccess) return false;
      if (cudaMalloc(&d_bcounts, static_cast<size_t>(cap) * 8 * sizeof(int32_t)) != cudaSuccess) return false;
      if (cudaMalloc(&d_row_ptr, static_cast<size_t>(cap + 1) * sizeof(int32_t)) != cudaSuccess) return false;
      if (cudaMalloc(&d_dst_type_i32, static_cast<size_t>(cap) * sizeof(int32_t)) != cudaSuccess) return false;
      size_t req_cub = 0;
      cub::DeviceScan::ExclusiveSum(nullptr, req_cub, d_counts, d_row_ptr, cap + 1);
      if (req_cub > cub_tmp_bytes) {{
        if (d_cub_tmp) cudaFree(d_cub_tmp);
        if (cudaMalloc(&d_cub_tmp, req_cub) != cudaSuccess) return false;
        cub_tmp_bytes = req_cub;
      }}
      cap_nlocal = cap;
    }}
    if (nall > cap_nall) {{
      invalidate_graph();
      if (d_x4) cudaFree(d_x4);
      if (d_f_f32) cudaFree(d_f_f32);
      const int32_t cap = nall + (nall >> 3) + 64;
      if (cudaMalloc(&d_x4, static_cast<size_t>(cap) * sizeof(float4)) != cudaSuccess) return false;
      if (cudaMalloc(&d_f_f32, static_cast<size_t>(cap) * 4 * sizeof(float)) != cudaSuccess) return false;
      cap_nall = cap;
    }}
    return true;
  }}

  bool ensure_edge_caps(int32_t n_edges) {{
    if (n_edges > cap_edges) {{
      invalidate_graph();
      if (d_col_idx) cudaFree(d_col_idx);
      d_col_idx = nullptr;
      const int32_t cap = n_edges + (n_edges >> 3) + 256;
      if (cudaMalloc(&d_col_idx, static_cast<size_t>(cap) * sizeof(int32_t)) != cudaSuccess) return false;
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
  if (h->d_dst_type_i32) cudaFree(h->d_dst_type_i32);
  if (h->d_col_idx) cudaFree(h->d_col_idx);
  if (h->d_x4) cudaFree(h->d_x4);
  if (h->d_f_f32) cudaFree(h->d_f_f32);
  if (h->d_virial6) cudaFree(h->d_virial6);
  if (h->d_ev7) cudaFree(h->d_ev7);
  if (h->h_ev7_pinned) cudaFreeHost(h->h_ev7_pinned);
  if (h->d_cub_tmp) cudaFree(h->d_cub_tmp);
  if (h->d_host_x) cudaFree(h->d_host_x);
  if (h->d_host_type) cudaFree(h->d_host_type);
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
        nall, view->d_x, view->x_is_f32, coord_scale,
        view->d_type, view->d_type_remap, view->type_remap_len, h->d_x4);
  }}
  cudaMemsetAsync(h->d_f_f32, 0, static_cast<size_t>(nall) * 4 * sizeof(float), stream);
  if (view->compute_virial) {{
    cudaMemsetAsync(h->d_virial6, 0, 6 * sizeof(double), stream);
  }}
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
  {prefix}cuda_set_csr_binding(h->core, bind);

  {prefix}cuda_eval(h->core, stream, false);

  if (d_f && nall > 0) {{
    const int blk = (nall + 255) / 256;
    {prefix}bridge::finalize_forces_kernel<<<blk, 256, 0, stream>>>(
        nlocal, nall, h->d_f_f32, view->d_tag, view->d_map_array,
        view->tag_size, view->map_tag_max, force_scale, d_f);
  }}
  if (d_e_atom && {prefix}bridge::kAtomEnergySlot >= 0 && nlocal > 0) {{
    const double* src_ea = reinterpret_cast<const double*>({prefix}cuda_slot_ptr(h->core, {prefix}bridge::kAtomEnergySlot));
    const int blk = (nlocal + 255) / 256;
    {prefix}bridge::copy_scaled_eatom_kernel<<<blk, 256, 0, stream>>>(nlocal, src_ea, ener_scale, d_e_atom);
  }}
  if (view->compute_energy || view->compute_virial) {{
    const double* src_e = reinterpret_cast<const double*>({prefix}cuda_slot_ptr(h->core, {prefix}bridge::kEnergySlot));
    {prefix}bridge::pack_ev_out_kernel<<<1, 32, 0, stream>>>(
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
  cudaStream_t stream = reinterpret_cast<cudaStream_t>(cuda_stream);
  const double coord_scale = (view->coord_to_angstrom > 0.0) ? view->coord_to_angstrom : 1.0;
  const double ener_scale  = (view->energy_from_ev > 0.0) ? view->energy_from_ev : 1.0;
  const double force_scale = (view->force_from_ev_ang > 0.0) ? view->force_from_ev_ang : 1.0;
  const double vir_scale   = (view->virial_from_ev > 0.0) ? view->virial_from_ev : 1.0;

  if (!h->ensure_node_caps(nlocal, nall)) {{
    h->last_error = "failed to allocate GPU node buffers";
    return -2;
  }}

  const bool can_reuse_topo = (view->ago > 0 && h->cached_nlocal == nlocal && h->cached_edges >= 0);

  if (!can_reuse_topo) {{
    // Prepare dynamic arena with current N first so dst_type slot is valid for Pass 1.
    const void* prev_arena = h->core->dynamic_arena;
    int64_t sym_pre[{prefix}kNumSyms] = {{}};
    sym_pre[{prefix}bridge::kNSymId] = nlocal;
    sym_pre[{prefix}bridge::kESymId] = 0;
    if ({prefix}cuda_prepare(h->core, sym_pre, {prefix}kNumSyms) != 0) {{
      h->last_error = "cuda_prepare failed";
      return -3;
    }}
    if (h->core->dynamic_arena != prev_arena) h->invalidate_graph();

    if (nall > 0) {{
      const int blk_all = (nall + 255) / 256;
      {prefix}bridge::pack_x4_kernel<<<blk_all, 256, 0, stream>>>(
          nall, view->d_x, view->x_is_f32, coord_scale,
          view->d_type, view->d_type_remap, view->type_remap_len, h->d_x4);
    }}
    int64_t* d_dst_type_i64 = ({prefix}bridge::kDstTypeSlot >= 0)
        ? reinterpret_cast<int64_t*>({prefix}cuda_slot_ptr(h->core, {prefix}bridge::kDstTypeSlot))
        : nullptr;
    cudaMemsetAsync(h->d_counts, 0, static_cast<size_t>(nlocal + 1) * sizeof(int32_t), stream);
    const int blk_in = (view->inum + 255) / 256;
    if (blk_in > 0) {{
      {prefix}bridge::count_edges_binned_kernel<<<blk_in, 256, 0, stream>>>(
          view->inum, nlocal, view->d_ilist, view->d_numneigh, view->d_neighbors,
          view->d_row_ptr, view->neigh_stride, view->neigh_layout, view->neigh_mask,
          h->d_x4, h->d_counts, h->d_bcounts, h->d_dst_type_i32, d_dst_type_i64);
    }}
    size_t cub_bytes = h->cub_tmp_bytes;
    cub::DeviceScan::ExclusiveSum(h->d_cub_tmp, cub_bytes, h->d_counts, h->d_row_ptr, nlocal + 1, stream);
    int32_t total_edges = 0;
    cudaMemcpyAsync(&total_edges, h->d_row_ptr + nlocal, sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);

    if (!h->ensure_edge_caps(total_edges)) {{
      h->last_error = "failed to allocate GPU edge buffers";
      return -4;
    }}
    h->cached_nlocal = nlocal;
    h->cached_edges = total_edges;

    // Re-prepare only when CSR edge fusion is disabled (when CSR fused, zero E-axis
    // tensors live in dynamic_arena so offsets & dynamic_arena remain invariant!).
    if constexpr (!{prefix}bridge::kCsrFused) {{
      const void* mid_arena = h->core->dynamic_arena;
      int64_t sym_full[{prefix}kNumSyms] = {{}};
      sym_full[{prefix}bridge::kNSymId] = nlocal;
      sym_full[{prefix}bridge::kESymId] = total_edges;
      if ({prefix}cuda_prepare(h->core, sym_full, {prefix}kNumSyms) != 0) {{
        h->last_error = "cuda_prepare(full) failed";
        return -5;
      }}
      if (h->core->dynamic_arena != mid_arena) h->invalidate_graph();
      if ({prefix}bridge::kDstTypeSlot >= 0) {{
        int64_t* new_dst_i64 = reinterpret_cast<int64_t*>({prefix}cuda_slot_ptr(h->core, {prefix}bridge::kDstTypeSlot));
        if (new_dst_i64 != d_dst_type_i64 && nlocal > 0) {{
          const int blk_n = (nlocal + 255) / 256;
          {prefix}bridge::copy_i32_to_i64_kernel<<<blk_n, 256, 0, stream>>>(nlocal, h->d_dst_type_i32, new_dst_i64);
        }}
      }}
    }}
    if (blk_in > 0 && total_edges > 0) {{
      {prefix}bridge::fill_edges_binned_kernel<<<blk_in, 256, 0, stream>>>(
          view->inum, nlocal, view->d_ilist, view->d_numneigh, view->d_neighbors,
          view->d_row_ptr, view->neigh_stride, view->neigh_layout, view->neigh_mask,
          h->d_x4, h->d_row_ptr, h->d_bcounts, h->d_col_idx);
    }}
    // Compute topology-invariant dst_type lookups ONCE per neighbor rebuild (skipped on ago>0!).
    {prefix}cuda_topo_eval(h->core, stream);
  }}

  // Execute core pipeline via persistent whole-step CUDA Graph (replayed on BOTH ago==0
  // and ago>0 whenever buffer pointers, offsets version, and dimensions stay unchanged!).
  const bool graph_matches =
      (h->graph_exec != nullptr &&
       h->g_nlocal == nlocal && h->g_nall == nall &&
       h->g_dx == view->d_x && h->g_dtype == view->d_type && h->g_dremap == view->d_type_remap &&
       h->g_df == d_f && h->g_deatom == d_e_atom &&
       h->g_dtag == view->d_tag && h->g_dmap == view->d_map_array &&
       h->g_dyn_arena == h->core->dynamic_arena &&
       h->g_dyn_ver == h->core->dyn_offsets_ver &&
       h->g_x_is_f32 == view->x_is_f32 && h->g_compute_virial == view->compute_virial &&
       h->g_coord_scale == coord_scale && h->g_ener_scale == ener_scale &&
       h->g_force_scale == force_scale && h->g_vir_scale == vir_scale);
  if (graph_matches) {{
    cudaGraphLaunch(h->graph_exec, stream);
  }} else if (stream != nullptr && can_reuse_topo) {{
    h->invalidate_graph();
    cudaGraph_t graph = nullptr;
    if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {{
      {prefix}run_core_pipeline(
          h, view, d_f, d_e_atom, coord_scale, ener_scale, force_scale, vir_scale, true, stream);
      if (cudaStreamEndCapture(stream, &graph) == cudaSuccess && graph != nullptr) {{
        if (cudaGraphInstantiate(&h->graph_exec, graph, nullptr, nullptr, 0) == cudaSuccess) {{
          h->g_nlocal = nlocal;
          h->g_nall = nall;
          h->g_dx = view->d_x;
          h->g_dtype = view->d_type;
          h->g_dremap = view->d_type_remap;
          h->g_df = d_f;
          h->g_deatom = d_e_atom;
          h->g_dtag = view->d_tag;
          h->g_dmap = view->d_map_array;
          h->g_dyn_arena = h->core->dynamic_arena;
          h->g_dyn_ver = h->core->dyn_offsets_ver;
          h->g_x_is_f32 = view->x_is_f32;
          h->g_compute_virial = view->compute_virial;
          h->g_coord_scale = coord_scale;
          h->g_ener_scale = ener_scale;
          h->g_force_scale = force_scale;
          h->g_vir_scale = vir_scale;
          cudaGraphLaunch(h->graph_exec, stream);
        }} else {{
          {prefix}run_core_pipeline(
              h, view, d_f, d_e_atom, coord_scale, ener_scale, force_scale, vir_scale, true, stream);
        }}
        cudaGraphDestroy(graph);
      }} else {{
        {prefix}run_core_pipeline(
            h, view, d_f, d_e_atom, coord_scale, ener_scale, force_scale, vir_scale, true, stream);
      }}
    }} else {{
      {prefix}run_core_pipeline(
          h, view, d_f, d_e_atom, coord_scale, ener_scale, force_scale, vir_scale, true, stream);
    }}
  }} else {{
    {prefix}run_core_pipeline(
        h, view, d_f, d_e_atom, coord_scale, ener_scale, force_scale, vir_scale, can_reuse_topo, stream);
  }}

  if (view->compute_energy || view->compute_virial) {{
    cudaMemcpyAsync(h->h_ev7_pinned, h->d_ev7, 7 * sizeof(double), cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);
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
    if (h->d_host_x) cudaFree(h->d_host_x);
    if (h->d_host_type) cudaFree(h->d_host_type);
    if (h->d_host_f) cudaFree(h->d_host_f);
    if (h->d_host_eatom) cudaFree(h->d_host_eatom);
    if (h->d_host_row_ptr) cudaFree(h->d_host_row_ptr);
    const int32_t cap = nall + 64;
    if (cudaMalloc(&h->d_host_x, static_cast<size_t>(cap) * 3 * sizeof(double)) != cudaSuccess ||
        cudaMalloc(&h->d_host_type, static_cast<size_t>(cap) * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&h->d_host_f, static_cast<size_t>(cap) * 3 * sizeof(double)) != cudaSuccess ||
        cudaMalloc(&h->d_host_eatom, static_cast<size_t>(cap) * sizeof(double)) != cudaSuccess ||
        cudaMalloc(&h->d_host_row_ptr, static_cast<size_t>(cap + 1) * sizeof(int32_t)) != cudaSuccess) {{
      h->last_error = "failed to allocate host-bridge GPU buffers";
      return -2;
    }}
    h->cap_host_nall = cap;
  }}
  if (raw_edges > h->cap_host_edges) {{
    if (h->d_host_col_idx) cudaFree(h->d_host_col_idx);
    const int32_t cap = raw_edges + 256;
    if (cudaMalloc(&h->d_host_col_idx, static_cast<size_t>(cap) * sizeof(int32_t)) != cudaSuccess) {{
      h->last_error = "failed to allocate host-bridge edge buffer";
      return -3;
    }}
    h->cap_host_edges = cap;
  }}

  cudaMemcpy(h->d_host_x, view->x, static_cast<size_t>(nall) * 3 * sizeof(double), cudaMemcpyHostToDevice);
  cudaMemcpy(h->d_host_type, view->type, static_cast<size_t>(nall) * sizeof(int32_t), cudaMemcpyHostToDevice);
  cudaMemcpy(h->d_host_row_ptr, row_ptr.data(), static_cast<size_t>(nlocal + 1) * sizeof(int32_t), cudaMemcpyHostToDevice);
  if (raw_edges > 0) {{
    cudaMemcpy(h->d_host_col_idx, col_idx.data(), static_cast<size_t>(raw_edges) * sizeof(int32_t), cudaMemcpyHostToDevice);
  }}
  cudaMemset(h->d_host_f, 0, static_cast<size_t>(nall) * 3 * sizeof(double));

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
  cudaDeviceSynchronize();

  if (h_f) {{
    std::vector<double> f_tmp(static_cast<size_t>(nall) * 3);
    cudaMemcpy(f_tmp.data(), h->d_host_f, f_tmp.size() * sizeof(double), cudaMemcpyDeviceToHost);
    for (int32_t idx = 0; idx < nall; ++idx) {{
      int32_t dst = idx;
      if (idx >= nlocal && view->ghost_owner && view->ghost_owner[idx] >= 0) {{
        dst = view->ghost_owner[idx];
      }}
      h_f[static_cast<size_t>(dst) * 3 + 0] += f_tmp[static_cast<size_t>(idx) * 3 + 0];
      h_f[static_cast<size_t>(dst) * 3 + 1] += f_tmp[static_cast<size_t>(idx) * 3 + 1];
      h_f[static_cast<size_t>(dst) * 3 + 2] += f_tmp[static_cast<size_t>(idx) * 3 + 2];
    }}
  }}
  if (h_e_atom) {{
    cudaMemcpy(h_e_atom, h->d_host_eatom, static_cast<size_t>(nlocal) * sizeof(double), cudaMemcpyDeviceToHost);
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
    loaded: LoadedDpa4Model,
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
) -> MlipCudaArtifact:
    """Compile any Array-API traced MLIP into a standalone zero-LibTorch CUDA ``.so`` + ``.weights.bin``."""
    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    active_species = tuple(species) if species is not None else tuple(loaded.type_map)

    # Normalize SM targets via the shared DFT compiler target catalog.
    canonical_archs = tuple(normalize_cuda_architecture(a) for a in cuda_archs)
    compile_archs = tuple(normalize_cuda_compile_architecture(a) for a in cuda_archs)
    primary_target = cuda_target_info(canonical_archs[-1] if canonical_archs else "sm_80")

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
    )
    bridge_cu = _build_mlip_cuda_bridge(
        loaded,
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

    cu_path.write_text(full_cu, encoding="utf-8")
    weights_path.write_bytes(core_bundle.weights_blob)

    repo_include = Path(__file__).resolve().parents[3] / "include"
    nvcc_path = Path(shutil.which(nvcc) or nvcc).resolve()
    cuda_lib64 = nvcc_path.parents[1] / "lib64"

    # Build multi-SM gencode options and compile through the shared DFT CudaCompilerAdapter.
    arch_opts: list[str] = []
    for a in compile_archs:
        num = a.removesuffix("-real").removesuffix("-virtual")
        arch_opts.extend(["-gencode", f"arch=compute_{num},code=sm_{num}"])
    if include_ptx and compile_archs:
        last_num = compile_archs[-1].removesuffix("-real").removesuffix("-virtual")
        arch_opts.extend(["-gencode", f"arch=compute_{last_num},code=compute_{last_num}"])

    extra_opts: list[str] = ["-diag-suppress", "177", "-Xcompiler", "-O3"]
    if compress_fatbin:
        extra_opts.append("--compress-mode=size")
    if cuda_lib64.is_dir():
        extra_opts.extend(["-L", str(cuda_lib64), "-Xlinker", f"-rpath,{cuda_lib64}"])

    adapter = CudaCompilerAdapter(nvcc=nvcc_path, target=primary_target)
    compile_res = adapter.compile_shared(
        cu_path,
        so_path,
        includes=(repo_include,),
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
        subprocess.run(["strip", "--strip-unneeded", str(so_path)], check=True)

    manifest = {
        "format": "gqc-mlip-cuda-v1",
        "model_id": model_id,
        "architecture": loaded.architecture,
        "precision_mode": precision_mode,
        "rcut_angstrom": loaded.rcut,
        "species": list(active_species),
        "cuda_archs": list(canonical_archs),
        "so_file": so_path.name,
        "so_bytes": so_path.stat().st_size,
        "so_sha256": file_hash(so_path),
        "weights_file": weights_path.name,
        "weights_bytes": len(core_bundle.weights_blob),
        "weights_sha256": core_bundle.manifest["weights_bin"]["sha256"],
        "compiler_plan": {
            "cublas_gemm_count": core_bundle.manifest["cublas_gemm_count"],
            "node_local_region_count": core_bundle.manifest["node_local_region_count"],
            "csr_edge_fused": core_bundle.manifest["csr_edge_fused"],
            "dyn_slot_count": core_bundle.manifest["dyn_slot_count"],
            "static_arena_bytes": core_bundle.manifest["static_arena_bytes"],
            "fp16_weights_bytes": core_bundle.manifest["fp16_weights_bytes"],
        },
    }
    atomic_json(manifest_path, manifest)
    if not keep_cu:
        cu_path.unlink(missing_ok=True)
    return MlipCudaArtifact(
        out_dir=target_dir,
        so_path=so_path,
        weights_path=weights_path,
        cu_path=cu_path,
        manifest_path=manifest_path,
        manifest=manifest,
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
    """End-to-end DPA4C ``.pt`` -> Array API -> TensorIR -> Native CUDA ``.so`` compiler."""
    loaded = load_dpa4_dpmodel(checkpoint_path, trust_checkpoint=trust_checkpoint)
    traced = trace_dpa4c_model(
        loaded,
        species=species,
        tabulate_radial=tabulate_radial,
        spline_step=spline_step,
        differentiate_wrt="edge_vec",
    )
    return compile_mlip_cuda_bundle(
        traced,
        loaded,
        out_dir,
        model_id=model_id,
        species=species,
        precision_mode=precision_mode,
        cuda_archs=cuda_archs,
        include_ptx=include_ptx,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, help="Path to DPA4C .pt checkpoint")
    parser.add_argument("--out-dir", required=True, help="Output directory for .so + .weights.bin")
    parser.add_argument("--model-id", required=True, help="Output model identifier stem")
    parser.add_argument("--species", nargs="+", default=None, help="Active species subset (e.g. O H)")
    parser.add_argument("--precision", choices=("fp32", "tf32", "fp16"), default="fp32")
    parser.add_argument("--spline-step", type=float, default=0.01)
    parser.add_argument("--archs", default="120", help="Comma-separated SM archs (e.g. 80,86,89,90,120)")
    parser.add_argument("--include-ptx", action="store_true")
    parser.add_argument("--trust-checkpoint", action="store_true")
    args = parser.parse_args(argv)

    archs = tuple(a.strip() for a in args.archs.split(",") if a.strip())
    art = export_dpa4c_cuda(
        args.checkpoint,
        args.out_dir,
        model_id=args.model_id,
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
