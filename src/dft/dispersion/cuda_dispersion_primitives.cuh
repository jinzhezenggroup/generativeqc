#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#include "runtime/cuda_atomic.cuh"

namespace generativeqc::dft::dispersion::cuda_detail {

// FP64 atomic addition delegating to runtime::atomic_add_fp64 (native sm_60+
// atomicAdd with integer-CAS fallback for older targets).
__device__ inline double atomic_add_f64(double* addr, double val) noexcept {
  return runtime::atomic_add_fp64(addr, val);
}

// Full-warp butterfly sum reduction; lane 0 receives the warp sum.
__device__ inline double warp_reduce_sum(double val) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    val += __shfl_down_sync(0xffffffffu, val, offset);
  }
  return val;
}

// Warp-level owner reduction for CSR-sorted neighbor arrays: when all active
// lanes in a warp share the same owner atom (the common case in CSR order),
// collapse up to 32 global FP64 atomics into 1. Requires all 32 lanes converged.
__device__ inline void warp_atomic_add_owner(bool active, std::uint32_t owner, double val,
                                             double* target) {
  const unsigned active_mask = __ballot_sync(0xffffffffu, active);
  if (active_mask == 0u) return;
  const int first_lane = __ffs(static_cast<int>(active_mask)) - 1;
  const std::uint32_t first_owner = __shfl_sync(0xffffffffu, owner, first_lane);
  if (__all_sync(0xffffffffu, !active || owner == first_owner)) {
    const double sum = warp_reduce_sum(active ? val : 0.0);
    if ((threadIdx.x & 31u) == 0u && sum != 0.0) {
      atomic_add_f64(target + first_owner, sum);
    }
  } else if (active && val != 0.0) {
    atomic_add_f64(target + owner, val);
  }
}

// Three-component variant of warp_atomic_add_owner for 3-vector per-atom targets.
__device__ inline void warp_atomic_add_owner_vec3(bool active, std::uint32_t owner, double gx,
                                                  double gy, double gz, double* grad) {
  const unsigned active_mask = __ballot_sync(0xffffffffu, active);
  if (active_mask == 0u) return;
  const int first_lane = __ffs(static_cast<int>(active_mask)) - 1;
  const std::uint32_t first_owner = __shfl_sync(0xffffffffu, owner, first_lane);
  if (__all_sync(0xffffffffu, !active || owner == first_owner)) {
    const double sx = warp_reduce_sum(active ? gx : 0.0);
    const double sy = warp_reduce_sum(active ? gy : 0.0);
    const double sz = warp_reduce_sum(active ? gz : 0.0);
    if ((threadIdx.x & 31u) == 0u) {
      if (sx != 0.0) atomic_add_f64(grad + 3u * first_owner + 0u, sx);
      if (sy != 0.0) atomic_add_f64(grad + 3u * first_owner + 1u, sy);
      if (sz != 0.0) atomic_add_f64(grad + 3u * first_owner + 2u, sz);
    }
  } else if (active) {
    if (gx != 0.0) atomic_add_f64(grad + 3u * owner + 0u, gx);
    if (gy != 0.0) atomic_add_f64(grad + 3u * owner + 1u, gy);
    if (gz != 0.0) atomic_add_f64(grad + 3u * owner + 2u, gz);
  }
}

// Block-level reduction for scalar energy and symmetric 3x3 virial (6 unique
// components: xx, xy, xz, yy, yz, zz), cutting global FP64 atomics by
// ThreadsPerBlock. Requires all threads in the block to reach this call.
template <unsigned ThreadsPerBlock>
__device__ inline void block_reduce_add_energy_virial6(double local_e, const double local_vir[6],
                                                       double* energy_out, double* virial) {
  static_assert(ThreadsPerBlock % 32u == 0u && ThreadsPerBlock <= 1024u,
                "ThreadsPerBlock must be a warp multiple <= 1024");
  constexpr unsigned kWarps = ThreadsPerBlock / 32u;
  __shared__ double s_warp[7][kWarps];
  const unsigned lane = threadIdx.x & 31u;
  const unsigned warp = threadIdx.x >> 5;

  if (energy_out != nullptr) {
    const double we = warp_reduce_sum(local_e);
    if (lane == 0u) s_warp[0][warp] = we;
  }
  if (virial != nullptr) {
#pragma unroll
    for (int c = 0; c < 6; ++c) {
      const double wv = warp_reduce_sum(local_vir[c]);
      if (lane == 0u) s_warp[1 + c][warp] = wv;
    }
  }
  __syncthreads();
  if (warp == 0u) {
    if (energy_out != nullptr) {
      const double be = warp_reduce_sum((lane < kWarps) ? s_warp[0][lane] : 0.0);
      if (lane == 0u && be != 0.0) atomic_add_f64(energy_out, be);
    }
    if (virial != nullptr) {
      double bv[6];
#pragma unroll
      for (int c = 0; c < 6; ++c) {
        bv[c] = warp_reduce_sum((lane < kWarps) ? s_warp[1 + c][lane] : 0.0);
      }
      if (lane == 0u) {
        if (bv[0] != 0.0) atomic_add_f64(virial + 0, bv[0]);
        if (bv[1] != 0.0) {
          atomic_add_f64(virial + 1, bv[1]);
          atomic_add_f64(virial + 3, bv[1]);
        }
        if (bv[2] != 0.0) {
          atomic_add_f64(virial + 2, bv[2]);
          atomic_add_f64(virial + 6, bv[2]);
        }
        if (bv[3] != 0.0) atomic_add_f64(virial + 4, bv[3]);
        if (bv[4] != 0.0) {
          atomic_add_f64(virial + 5, bv[4]);
          atomic_add_f64(virial + 7, bv[4]);
        }
        if (bv[5] != 0.0) atomic_add_f64(virial + 8, bv[5]);
      }
    }
  }
}

}  // namespace generativeqc::dft::dispersion::cuda_detail
