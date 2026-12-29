#ifndef GENERATIVEQC_TENSOR_CUDA_OZAKI_II_CUH
#define GENERATIVEQC_TENSOR_CUDA_OZAKI_II_CUH

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>

#include "runtime/cuda_resources.cuh"
#include "tensor/cuda_ozaki_ii.hpp"

namespace generativeqc::tensor::ozaki_ii {

namespace detail {

inline constexpr int kZeroExp = std::numeric_limits<int>::min() + 1;
inline constexpr int kNonFiniteExp = std::numeric_limits<int>::min();
inline constexpr unsigned long long kNonFiniteBits = 0x7ff8000000000000ULL;
inline constexpr std::size_t kPadAlign = 16;
inline constexpr std::size_t kSlabAlign = 256;

[[nodiscard]] constexpr std::size_t align_up(std::size_t value, std::size_t alignment) noexcept {
  return ((value + alignment - 1) / alignment) * alignment;
}

__device__ __forceinline__ unsigned long long encode_abs_bits(double v) {
  if (!isfinite(v)) return kNonFiniteBits;
  const unsigned long long bits =
      static_cast<unsigned long long>(__double_as_longlong(v)) & 0x7fffffffffffffffULL;
  return bits;
}

__device__ __forceinline__ int decode_bits_to_raw_exp(unsigned long long bits, int* anomaly_flag) {
  if (bits == 0ULL) return kZeroExp;
  if (bits >= 0x7ff0000000000000ULL) {
    if (anomaly_flag != nullptr) atomicOr(anomaly_flag, 1);
    return kNonFiniteExp;
  }
  const double v = __longlong_as_double(static_cast<long long>(bits));
  const int e = ilogb(v);
  if (e > kExtremeExpLimit || e < -kExtremeExpLimit) {
    if (anomaly_flag != nullptr) atomicOr(anomaly_flag, 2);
  }
  return e;
}

__device__ __forceinline__ double scale_f64_pow2(double dv, int exp_total) {
  if (exp_total >= -1022 && exp_total <= 1023) {
    const double s = __longlong_as_double(static_cast<long long>(1023 + exp_total) << 52);
    return dv * s;
  }
  return ldexp(dv, exp_total);
}

__device__ __forceinline__ double make_inv_pow2_scale(int e, bool& fast_scale) {
  fast_scale = (e >= -1021 && e <= 1021);
  return fast_scale ? __longlong_as_double(static_cast<long long>(1023 - e) << 52) : 0.0;
}

__device__ __forceinline__ double scale_extract_pow2(double v, int e, bool fast_scale,
                                                     double inv_scale) {
  return fast_scale ? (v * inv_scale) : ldexp(v, -e);
}

__device__ __forceinline__ double make_pos_pow2_scale(int phi, bool& fast_phi) {
  fast_phi = (phi >= -1021 && phi <= 1021);
  return fast_phi ? __longlong_as_double(static_cast<long long>(1023 + phi) << 52) : 0.0;
}

__device__ __forceinline__ double scale_phi_pow2(double u, int phi, bool fast_phi,
                                                 double phi_scale) {
  return fast_phi ? (u * phi_scale) : ldexp(u, phi);
}

struct StridedSource {
  const double* base;
  std::size_t ld;
  long long stride;
  std::size_t row_off;
  std::size_t col_off;
  bool transpose;

  __device__ __forceinline__ const double* matrix_ptr(std::size_t b) const {
    const double* m = base + static_cast<std::ptrdiff_t>(b) * stride;
    return transpose ? (m + col_off * ld + row_off) : (m + row_off * ld + col_off);
  }
  __device__ __forceinline__ std::size_t ld_of(std::size_t) const { return ld; }
  __device__ __forceinline__ std::size_t rows_of(std::size_t, std::size_t r_tile) const {
    return r_tile;
  }
  __device__ __forceinline__ std::size_t cols_of(std::size_t, std::size_t k_tile) const {
    return k_tile;
  }
};

struct PtrArraySource {
  const double* const* ptrs;
  std::size_t ld;
  std::size_t row_off;
  std::size_t col_off;
  bool transpose;

  __device__ __forceinline__ const double* matrix_ptr(std::size_t b) const {
    const double* m = ptrs[b];
    return transpose ? (m + col_off * ld + row_off) : (m + row_off * ld + col_off);
  }
  __device__ __forceinline__ std::size_t ld_of(std::size_t) const { return ld; }
  __device__ __forceinline__ std::size_t rows_of(std::size_t, std::size_t r_tile) const {
    return r_tile;
  }
  __device__ __forceinline__ std::size_t cols_of(std::size_t, std::size_t k_tile) const {
    return k_tile;
  }
};

struct GroupedSource {
  const ozaki::GroupedGemmDesc* descs;
  std::size_t col_off;
  bool transpose;
  bool is_b;

  __device__ __forceinline__ const double* matrix_ptr(std::size_t b) const {
    const auto& d = descs[b];
    const double* m = is_b ? d.b : d.a;
    const std::size_t ld = is_b ? d.ldb : d.lda;
    return transpose ? (m + col_off * ld) : (m + col_off);
  }
  __device__ __forceinline__ std::size_t ld_of(std::size_t b) const {
    return is_b ? descs[b].ldb : descs[b].lda;
  }
  __device__ __forceinline__ std::size_t rows_of(std::size_t b, std::size_t) const {
    return is_b ? descs[b].n : descs[b].m;
  }
  __device__ __forceinline__ std::size_t cols_of(std::size_t b, std::size_t k_tile) const {
    const std::size_t kf = descs[b].k;
    if (kf <= col_off) return 0;
    const std::size_t rem = kf - col_off;
    return (rem < k_tile) ? rem : k_tile;
  }
};

struct StridedDest {
  double* base;
  std::size_t ld;
  long long stride;
  std::size_t row_off;
  std::size_t col_off;

  __device__ __forceinline__ double* matrix_ptr(std::size_t b) const {
    return base + static_cast<std::ptrdiff_t>(b) * stride + row_off * ld + col_off;
  }
  __device__ __forceinline__ std::size_t ld_of(std::size_t) const { return ld; }
  __device__ __forceinline__ std::size_t m_of(std::size_t, std::size_t m_tile) const {
    return m_tile;
  }
  __device__ __forceinline__ std::size_t n_of(std::size_t, std::size_t n_tile) const {
    return n_tile;
  }
};

struct PtrArrayDest {
  double* const* ptrs;
  std::size_t ld;
  std::size_t row_off;
  std::size_t col_off;

  __device__ __forceinline__ double* matrix_ptr(std::size_t b) const {
    return ptrs[b] + row_off * ld + col_off;
  }
  __device__ __forceinline__ std::size_t ld_of(std::size_t) const { return ld; }
  __device__ __forceinline__ std::size_t m_of(std::size_t, std::size_t m_tile) const {
    return m_tile;
  }
  __device__ __forceinline__ std::size_t n_of(std::size_t, std::size_t n_tile) const {
    return n_tile;
  }
};

struct GroupedDest {
  const ozaki::GroupedGemmDesc* descs;

  __device__ __forceinline__ double* matrix_ptr(std::size_t b) const { return descs[b].c; }
  __device__ __forceinline__ std::size_t ld_of(std::size_t b) const { return descs[b].ldc; }
  __device__ __forceinline__ std::size_t m_of(std::size_t b, std::size_t) const {
    return descs[b].m;
  }
  __device__ __forceinline__ std::size_t n_of(std::size_t b, std::size_t) const {
    return descs[b].n;
  }
};

/** Device-side constant-bank modular reduction helpers using __constant__ mirrors for SM89 speed.
 */
__device__ __forceinline__ std::uint32_t d_barrett_u32(std::uint32_t x, int p) {
  return barrett_mod_u32(x, p);
}

__device__ __forceinline__ std::uint32_t d_barrett_i32(std::int32_t x, int p) {
  return barrett_mod_i32(x, p);
}

__device__ __forceinline__ signed char d_centered_mod_i64(std::int64_t q, int p) {
  return centered_mod_i64(q, p);
}

/** Warp-per-row contiguous CRT encoding for `k_tile <= 128` (zero shared mem, single pass).
 *  Writes centered INT8 residues into `dst[w, b, row, k]` for `w in [0, wave)` (moduli `p0 + w`).
 *  Grid: `(ceil(r_pad/8), batch)`, Block: `(32, 8)`. */
template <class Source>
static __global__ void k_crt_encode_row_contig_warp(
    Source src, signed char* __restrict__ dst, int* __restrict__ mu_out,
    int* __restrict__ e_raw_out, int* __restrict__ anomaly_flag, std::size_t r_tile,
    std::size_t r_pad, std::size_t k_tile, std::size_t k_pad, std::size_t batch,
    std::size_t plane_stride, int p0, int wave, double l_budget, bool compute_scales) {
  const std::size_t row = static_cast<std::size_t>(blockIdx.x) * 8 + threadIdx.y;
  const std::size_t b = blockIdx.y;
  if (row >= r_pad || b >= batch) return;

  const unsigned lane = threadIdx.x;
  const std::size_t row_cell = (b * r_pad + row) * k_pad;
  const std::size_t r_loc = src.rows_of(b, r_tile);
  const std::size_t k_loc = src.cols_of(b, k_tile);

  if (row >= r_loc || k_loc == 0) {
    if (compute_scales && lane == 0 && row < r_tile) {
      mu_out[b * r_tile + row] = kZeroExp;
      e_raw_out[b * r_tile + row] = kZeroExp;
    }
    for (int w = 0; w < wave; ++w) {
      signed char* const plane = dst + static_cast<std::size_t>(w) * plane_stride + row_cell;
      for (std::size_t k = lane; k < k_pad; k += 32) plane[k] = 0;
    }
    return;
  }

  const double* const row_ptr = src.matrix_ptr(b) + row * src.ld_of(b);
  int e = kZeroExp;
  int mu = kZeroExp;
  int phi = 0;

  if (compute_scales) {
    double lmax = 0.0;
    int lbad = 0;
    for (std::size_t k = lane; k < k_loc; k += 32) {
      const double v = row_ptr[k];
      if (!isfinite(v)) {
        lbad = 1;
      } else {
        lmax = fmax(lmax, fabs(v));
      }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      lmax = fmax(lmax, __shfl_xor_sync(0xffffffffU, lmax, off));
      lbad |= __shfl_xor_sync(0xffffffffU, lbad, off);
    }
    if (lbad != 0) {
      if (lane == 0) {
        mu_out[b * r_tile + row] = kNonFiniteExp;
        e_raw_out[b * r_tile + row] = kNonFiniteExp;
        if (anomaly_flag != nullptr) atomicOr(anomaly_flag, 1);
      }
      for (int w = 0; w < wave; ++w) {
        signed char* const plane = dst + static_cast<std::size_t>(w) * plane_stride + row_cell;
        for (std::size_t k = lane; k < k_pad; k += 32) plane[k] = 0;
      }
      return;
    }
    if (lmax == 0.0) {
      if (lane == 0) {
        mu_out[b * r_tile + row] = kZeroExp;
        e_raw_out[b * r_tile + row] = kZeroExp;
      }
      for (int w = 0; w < wave; ++w) {
        signed char* const plane = dst + static_cast<std::size_t>(w) * plane_stride + row_cell;
        for (std::size_t k = lane; k < k_pad; k += 32) plane[k] = 0;
      }
      return;
    }
    e = ilogb(lmax);
    if (lane == 0 && (e > kExtremeExpLimit || e < -kExtremeExpLimit) && anomaly_flag != nullptr) {
      atomicOr(anomaly_flag, 2);
    }
    bool fast_inv = false;
    const double inv_scale = make_inv_pow2_scale(e, fast_inv);
    double lsq = 0.0;
    for (std::size_t k = lane; k < k_loc; k += 32) {
      const double u = scale_extract_pow2(row_ptr[k], e, fast_inv, inv_scale);
      lsq = __fma_rn(u, u, lsq);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      lsq += __shfl_xor_sync(0xffffffffU, lsq, off);
    }
    const double norm_s = sqrt(lsq);
    phi = static_cast<int>(floor(log2(l_budget / norm_s)));
    mu = phi - e;
    if (lane == 0) {
      mu_out[b * r_tile + row] = mu;
      e_raw_out[b * r_tile + row] = e;
    }
  } else {
    mu = mu_out[b * r_tile + row];
    e = e_raw_out[b * r_tile + row];
    if (mu == kZeroExp || mu == kNonFiniteExp) {
      for (int w = 0; w < wave; ++w) {
        signed char* const plane = dst + static_cast<std::size_t>(w) * plane_stride + row_cell;
        for (std::size_t k = lane; k < k_pad; k += 32) plane[k] = 0;
      }
      return;
    }
    phi = mu + e;
  }

  bool fast_inv = false;
  const double inv_scale = make_inv_pow2_scale(e, fast_inv);
  bool fast_phi = false;
  const double phi_scale = make_pos_pow2_scale(phi, fast_phi);

  for (std::size_t k = lane; k < k_pad; k += 32) {
    if (k >= k_loc) {
      for (int w = 0; w < wave; ++w) {
        dst[static_cast<std::size_t>(w) * plane_stride + row_cell + k] = 0;
      }
    } else {
      const double u = scale_extract_pow2(row_ptr[k], e, fast_inv, inv_scale);
      const std::int64_t q = __double2ll_rn(scale_phi_pow2(u, phi, fast_phi, phi_scale));
      for (int w = 0; w < wave; ++w) {
        dst[static_cast<std::size_t>(w) * plane_stride + row_cell + k] =
            d_centered_mod_i64(q, p0 + w);
      }
    }
  }
}

/** Block-per-row contiguous CRT encoding for general `k_tile`.
 *  Grid: `(r_pad, batch)`, Block: `256`. */
template <class Source>
static __global__ void k_crt_encode_row_contig(
    Source src, signed char* __restrict__ dst, int* __restrict__ mu_out,
    int* __restrict__ e_raw_out, int* __restrict__ anomaly_flag, std::size_t r_tile,
    std::size_t r_pad, std::size_t k_tile, std::size_t k_pad, std::size_t batch,
    std::size_t plane_stride, int p0, int wave, double l_budget, bool compute_scales) {
  const std::size_t row = blockIdx.x;
  const std::size_t b = blockIdx.y;
  if (row >= r_pad || b >= batch) return;

  const unsigned tid = threadIdx.x;
  const unsigned lane = tid & 31U;
  const unsigned warp = tid >> 5;
  const std::size_t row_cell = (b * r_pad + row) * k_pad;
  const std::size_t r_loc = src.rows_of(b, r_tile);
  const std::size_t k_loc = src.cols_of(b, k_tile);

  if (row >= r_loc || k_loc == 0) {
    if (compute_scales && tid == 0 && row < r_tile) {
      mu_out[b * r_tile + row] = kZeroExp;
      e_raw_out[b * r_tile + row] = kZeroExp;
    }
    for (int w = 0; w < wave; ++w) {
      signed char* const plane = dst + static_cast<std::size_t>(w) * plane_stride + row_cell;
      for (std::size_t k = tid; k < k_pad; k += 256) plane[k] = 0;
    }
    return;
  }

  const double* const row_ptr = src.matrix_ptr(b) + row * src.ld_of(b);
  __shared__ double s_val[8];
  __shared__ int s_bad[8];
  __shared__ int s_e;
  __shared__ int s_mu;
  __shared__ int s_phi;

  if (compute_scales) {
    double lmax = 0.0;
    int lbad = 0;
    for (std::size_t k = tid; k < k_loc; k += 256) {
      const double v = row_ptr[k];
      if (!isfinite(v)) {
        lbad = 1;
      } else {
        lmax = fmax(lmax, fabs(v));
      }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      lmax = fmax(lmax, __shfl_xor_sync(0xffffffffU, lmax, off));
      lbad |= __shfl_xor_sync(0xffffffffU, lbad, off);
    }
    if (lane == 0) {
      s_val[warp] = lmax;
      s_bad[warp] = lbad;
    }
    __syncthreads();

    if (tid == 0) {
      double gmax = 0.0;
      int gbad = 0;
      for (int w = 0; w < 8; ++w) {
        gmax = fmax(gmax, s_val[w]);
        gbad |= s_bad[w];
      }
      if (gbad != 0) {
        s_e = kNonFiniteExp;
        s_mu = kNonFiniteExp;
        s_phi = 0;
        mu_out[b * r_tile + row] = kNonFiniteExp;
        e_raw_out[b * r_tile + row] = kNonFiniteExp;
        if (anomaly_flag != nullptr) atomicOr(anomaly_flag, 1);
      } else if (gmax == 0.0) {
        s_e = kZeroExp;
        s_mu = kZeroExp;
        s_phi = 0;
        mu_out[b * r_tile + row] = kZeroExp;
        e_raw_out[b * r_tile + row] = kZeroExp;
      } else {
        const int e = ilogb(gmax);
        s_e = e;
        e_raw_out[b * r_tile + row] = e;
        if ((e > kExtremeExpLimit || e < -kExtremeExpLimit) && anomaly_flag != nullptr) {
          atomicOr(anomaly_flag, 2);
        }
      }
    }
    __syncthreads();

    if (s_e == kZeroExp || s_e == kNonFiniteExp) {
      for (int w = 0; w < wave; ++w) {
        signed char* const plane = dst + static_cast<std::size_t>(w) * plane_stride + row_cell;
        for (std::size_t k = tid; k < k_pad; k += 256) plane[k] = 0;
      }
      return;
    }

    const int e = s_e;
    bool fast_inv = false;
    const double inv_scale = make_inv_pow2_scale(e, fast_inv);
    double lsq = 0.0;
    for (std::size_t k = tid; k < k_loc; k += 256) {
      const double u = scale_extract_pow2(row_ptr[k], e, fast_inv, inv_scale);
      lsq = __fma_rn(u, u, lsq);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      lsq += __shfl_xor_sync(0xffffffffU, lsq, off);
    }
    if (lane == 0) s_val[warp] = lsq;
    __syncthreads();

    if (tid == 0) {
      double gsq = 0.0;
      for (int w = 0; w < 8; ++w) gsq += s_val[w];
      const double norm_s = sqrt(gsq);
      const int phi = static_cast<int>(floor(log2(l_budget / norm_s)));
      s_phi = phi;
      s_mu = phi - e;
      mu_out[b * r_tile + row] = s_mu;
    }
    __syncthreads();
  } else {
    if (tid == 0) {
      s_mu = mu_out[b * r_tile + row];
      s_e = e_raw_out[b * r_tile + row];
      s_phi = (s_mu == kZeroExp || s_mu == kNonFiniteExp) ? 0 : (s_mu + s_e);
    }
    __syncthreads();
    if (s_mu == kZeroExp || s_mu == kNonFiniteExp) {
      for (int w = 0; w < wave; ++w) {
        signed char* const plane = dst + static_cast<std::size_t>(w) * plane_stride + row_cell;
        for (std::size_t k = tid; k < k_pad; k += 256) plane[k] = 0;
      }
      return;
    }
  }

  const int e = s_e;
  const int phi = s_phi;
  bool fast_inv = false;
  const double inv_scale = make_inv_pow2_scale(e, fast_inv);
  bool fast_phi = false;
  const double phi_scale = make_pos_pow2_scale(phi, fast_phi);

  for (std::size_t k = tid; k < k_pad; k += 256) {
    if (k >= k_loc) {
      for (int w = 0; w < wave; ++w) {
        dst[static_cast<std::size_t>(w) * plane_stride + row_cell + k] = 0;
      }
    } else {
      const double u = scale_extract_pow2(row_ptr[k], e, fast_inv, inv_scale);
      const std::int64_t q = __double2ll_rn(scale_phi_pow2(u, phi, fast_phi, phi_scale));
      for (int w = 0; w < wave; ++w) {
        dst[static_cast<std::size_t>(w) * plane_stride + row_cell + k] =
            d_centered_mod_i64(q, p0 + w);
      }
    }
  }
}

/** Direct single-kernel strided column-scale computation for `k_tile <= 512`.
 *  Grid: `(ceil(r_tile/32), 1, batch)`, Block: `(32, 8)`. */
template <class Source>
static __global__ void k_crt_col_stats_strided_direct(Source src, int* __restrict__ mu_out,
                                                      int* __restrict__ e_raw_out,
                                                      int* __restrict__ anomaly_flag,
                                                      std::size_t r_tile, std::size_t k_tile,
                                                      std::size_t batch, double l_budget) {
  const std::size_t b = blockIdx.z;
  const std::size_t r = static_cast<std::size_t>(blockIdx.x) * 32 + threadIdx.x;
  if (b >= batch || r >= r_tile) return;

  const std::size_t r_loc = src.rows_of(b, r_tile);
  const std::size_t k_loc = src.cols_of(b, k_tile);
  __shared__ unsigned long long s_bits[8][33];
  __shared__ int s_exp[32];
  __shared__ double s_sq[8][33];

  unsigned long long lbits = 0ULL;
  if (r < r_loc && k_loc > 0) {
    const double* const mat = src.matrix_ptr(b);
    const std::size_t ld = src.ld_of(b);
    for (std::size_t k = threadIdx.y; k < k_loc; k += 8) {
      const unsigned long long cand = encode_abs_bits(mat[k * ld + r]);
      if (cand > lbits) lbits = cand;
    }
  }
  s_bits[threadIdx.y][threadIdx.x] = lbits;
  __syncthreads();

  if (threadIdx.y == 0) {
    unsigned long long mx = s_bits[0][threadIdx.x];
    for (int ty = 1; ty < 8; ++ty) {
      const unsigned long long c = s_bits[ty][threadIdx.x];
      if (c > mx) mx = c;
    }
    const int e = (r < r_loc && k_loc > 0) ? decode_bits_to_raw_exp(mx, anomaly_flag) : kZeroExp;
    s_exp[threadIdx.x] = e;
    e_raw_out[b * r_tile + r] = e;
    if (e == kZeroExp || e == kNonFiniteExp) mu_out[b * r_tile + r] = e;
  }
  __syncthreads();

  const int e = s_exp[threadIdx.x];
  double lsq = 0.0;
  if (r < r_loc && k_loc > 0 && e != kZeroExp && e != kNonFiniteExp) {
    bool fast_inv = false;
    const double inv_scale = make_inv_pow2_scale(e, fast_inv);
    const double* const mat = src.matrix_ptr(b);
    const std::size_t ld = src.ld_of(b);
    for (std::size_t k = threadIdx.y; k < k_loc; k += 8) {
      const double u = scale_extract_pow2(mat[k * ld + r], e, fast_inv, inv_scale);
      lsq = __fma_rn(u, u, lsq);
    }
  }
  s_sq[threadIdx.y][threadIdx.x] = lsq;
  __syncthreads();

  if (threadIdx.y == 0 && e != kZeroExp && e != kNonFiniteExp) {
    double gsq = 0.0;
    for (int ty = 0; ty < 8; ++ty) gsq += s_sq[ty][threadIdx.x];
    const double norm_s = sqrt(gsq);
    const int phi = static_cast<int>(floor(log2(l_budget / norm_s)));
    mu_out[b * r_tile + r] = phi - e;
  }
}

/** Multi-block strided column max-abs pass for `k_tile > 512`.
 *  Grid: `(ceil(r_tile/32), ky_blocks, batch)`, Block: `(32, 8)`. */
template <class Source>
static __global__ void k_crt_col_max_strided(Source src, unsigned long long* __restrict__ max_bits,
                                             std::size_t r_tile, std::size_t k_tile,
                                             std::size_t batch) {
  const std::size_t b = blockIdx.z;
  const std::size_t r = static_cast<std::size_t>(blockIdx.x) * 32 + threadIdx.x;
  if (b >= batch) return;
  const std::size_t r_loc = src.rows_of(b, r_tile);
  const std::size_t k_loc = src.cols_of(b, k_tile);

  __shared__ unsigned long long s_bits[8][33];
  unsigned long long lbits = 0ULL;
  if (r < r_loc && k_loc > 0) {
    const double* const mat = src.matrix_ptr(b);
    const std::size_t ld = src.ld_of(b);
    const std::size_t k_stride = static_cast<std::size_t>(gridDim.y) * 8;
    for (std::size_t k = static_cast<std::size_t>(blockIdx.y) * 8 + threadIdx.y; k < k_loc;
         k += k_stride) {
      const unsigned long long cand = encode_abs_bits(mat[k * ld + r]);
      if (cand > lbits) lbits = cand;
    }
  }
  s_bits[threadIdx.y][threadIdx.x] = lbits;
  __syncthreads();

  if (threadIdx.y == 0 && r < r_loc) {
    unsigned long long mx = s_bits[0][threadIdx.x];
    for (int ty = 1; ty < 8; ++ty) {
      const unsigned long long c = s_bits[ty][threadIdx.x];
      if (c > mx) mx = c;
    }
    if (mx != 0ULL) atomicMax(&max_bits[b * r_tile + r], mx);
  }
}

static __global__ void k_crt_bits_to_raw_exp(const unsigned long long* __restrict__ max_bits,
                                             int* __restrict__ e_raw_out,
                                             int* __restrict__ anomaly_flag, std::size_t total) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < total) e_raw_out[idx] = decode_bits_to_raw_exp(max_bits[idx], anomaly_flag);
}

/** Multi-block strided column scaled sum-of-squares pass for `k_tile > 512`.
 *  Grid: `(ceil(r_tile/32), ky_blocks, batch)`, Block: `(32, 8)`. */
template <class Source>
static __global__ void k_crt_col_sumsq_strided(Source src, const int* __restrict__ e_raw,
                                               double* __restrict__ sq_out, std::size_t r_tile,
                                               std::size_t k_tile, std::size_t batch) {
  const std::size_t b = blockIdx.z;
  const std::size_t r = static_cast<std::size_t>(blockIdx.x) * 32 + threadIdx.x;
  if (b >= batch) return;
  const std::size_t r_loc = src.rows_of(b, r_tile);
  const std::size_t k_loc = src.cols_of(b, k_tile);

  __shared__ double s_sq[8][33];
  double lsq = 0.0;
  if (r < r_loc && k_loc > 0) {
    const int e = e_raw[b * r_tile + r];
    if (e != kZeroExp && e != kNonFiniteExp) {
      bool fast_inv = false;
      const double inv_scale = make_inv_pow2_scale(e, fast_inv);
      const double* const mat = src.matrix_ptr(b);
      const std::size_t ld = src.ld_of(b);
      const std::size_t k_stride = static_cast<std::size_t>(gridDim.y) * 8;
      for (std::size_t k = static_cast<std::size_t>(blockIdx.y) * 8 + threadIdx.y; k < k_loc;
           k += k_stride) {
        const double u = scale_extract_pow2(mat[k * ld + r], e, fast_inv, inv_scale);
        lsq = __fma_rn(u, u, lsq);
      }
    }
  }
  s_sq[threadIdx.y][threadIdx.x] = lsq;
  __syncthreads();

  if (threadIdx.y == 0 && r < r_loc) {
    double gsq = 0.0;
    for (int ty = 0; ty < 8; ++ty) gsq += s_sq[ty][threadIdx.x];
    if (gsq > 0.0) atomicAdd(&sq_out[b * r_tile + r], gsq);
  }
}

static __global__ void k_crt_finalize_col_scales(const int* __restrict__ e_raw,
                                                 const double* __restrict__ sq_in,
                                                 int* __restrict__ mu_out, std::size_t total,
                                                 double l_budget) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int e = e_raw[idx];
  if (e == kZeroExp || e == kNonFiniteExp) {
    mu_out[idx] = e;
    return;
  }
  const double gsq = sq_in[idx];
  if (gsq <= 0.0) {
    mu_out[idx] = kZeroExp;
    return;
  }
  const int phi = static_cast<int>(floor(log2(l_budget / sqrt(gsq))));
  mu_out[idx] = phi - e;
}

/** Bank-conflict-free 32x32 shared-memory transpose + CRT centered INT8 encoding.
 *  Grid: `(ceil(r_pad/32), ceil(k_pad/32), batch)`, Block: `(32, 8)`. */
template <class Source>
static __global__ void k_crt_encode_transpose_32x32(
    Source src, const int* __restrict__ mu_in, const int* __restrict__ e_raw_in,
    signed char* __restrict__ dst, std::size_t r_tile, std::size_t r_pad, std::size_t k_tile,
    std::size_t k_pad, std::size_t batch, std::size_t plane_stride, int p0, int wave) {
  const std::size_t b = blockIdx.z;
  if (b >= batch) return;
  const std::size_t r_loc = src.rows_of(b, r_tile);
  const std::size_t k_loc = src.cols_of(b, k_tile);
  const double* const mat = (r_loc > 0 && k_loc > 0) ? src.matrix_ptr(b) : nullptr;
  const std::size_t ld = src.ld_of(b);
  __shared__ double tile[32][33];

  const std::size_t tx = threadIdx.x;
  const std::size_t ty = threadIdx.y;
  const std::size_t r_base = static_cast<std::size_t>(blockIdx.x) * 32;
  const std::size_t k_base = static_cast<std::size_t>(blockIdx.y) * 32;

  for (std::size_t step = 0; step < 32; step += 8) {
    const std::size_t k_in = k_base + ty + step;
    const std::size_t r_in = r_base + tx;
    double v = 0.0;
    if (k_in < k_loc && r_in < r_loc) v = mat[k_in * ld + r_in];
    tile[ty + step][tx] = v;
  }
  __syncthreads();

  const std::size_t out_k = k_base + tx;
  if (out_k >= k_pad) return;

  for (std::size_t step = 0; step < 32; step += 8) {
    const std::size_t out_r = r_base + ty + step;
    if (out_r >= r_pad) continue;
    const std::size_t row_cell = (b * r_pad + out_r) * k_pad + out_k;
    const bool active = (out_r < r_loc && out_k < k_loc);
    const int mu = active ? mu_in[b * r_tile + out_r] : kZeroExp;
    const int e = active ? e_raw_in[b * r_tile + out_r] : kZeroExp;
    if (!active || mu == kZeroExp || mu == kNonFiniteExp || e == kZeroExp || e == kNonFiniteExp) {
      for (int w = 0; w < wave; ++w) {
        dst[static_cast<std::size_t>(w) * plane_stride + row_cell] = 0;
      }
    } else {
      const int phi = mu + e;
      bool fast_inv = false;
      const double inv_scale = make_inv_pow2_scale(e, fast_inv);
      bool fast_phi = false;
      const double phi_scale = make_pos_pow2_scale(phi, fast_phi);
      const double u = scale_extract_pow2(tile[tx][ty + step], e, fast_inv, inv_scale);
      const std::int64_t q = __double2ll_rn(scale_phi_pow2(u, phi, fast_phi, phi_scale));
      for (int w = 0; w < wave; ++w) {
        dst[static_cast<std::size_t>(w) * plane_stride + row_cell] = d_centered_mod_i64(q, p0 + w);
      }
    }
  }
}

/** Fused single-pass exact 128-bit CRT reconstruction (Mode 1: all s planes resident).
 *  Grid: `(ceil(n_tile/32), min(ceil(m_tile/8), 65535), batch)`, Block: `(32, 8)`. */
template <class Dest>
static __global__ void k_crt_reconstruct_all(
    const std::int32_t* __restrict__ c_i32, std::size_t plane_stride, const int* __restrict__ mu_a,
    const int* __restrict__ mu_b, Dest dst, std::size_t m_tile, std::size_t m_pad,
    std::size_t n_tile, std::size_t n_pad, std::size_t batch, bool broadcast_a, bool broadcast_b,
    CrtTable tbl, double alpha, double beta, bool first_k_tile) {
  const std::size_t b = blockIdx.z;
  const std::size_t j = static_cast<std::size_t>(blockIdx.x) * 32 + threadIdx.x;
  if (b >= batch) return;
  const std::size_t m_loc = dst.m_of(b, m_tile);
  const std::size_t n_loc = dst.n_of(b, n_tile);
  if (j >= n_loc) return;

  const int nb = mu_b[(broadcast_b ? 0 : b) * n_tile + j];
  double* const c_mat = dst.matrix_ptr(b);
  const std::size_t ldc = dst.ld_of(b);
  const std::size_t a_base = (broadcast_a ? 0 : b) * m_tile;
  const std::size_t c_batch_base = b * m_pad;
  const std::size_t i_step = static_cast<std::size_t>(gridDim.y) * 8;

  for (std::size_t i = static_cast<std::size_t>(blockIdx.y) * 8 + threadIdx.y; i < m_loc;
       i += i_step) {
    const int ma = mu_a[a_base + i];
    double& out = c_mat[i * ldc + j];
    if (ma == kNonFiniteExp || nb == kNonFiniteExp) {
      out = nan("");
      continue;
    }

    double term = 0.0;
    if (ma != kZeroExp && nb != kZeroExp) {
      const std::size_t cell = (c_batch_base + i) * n_pad + j;
      U128 acc{0ULL, 0ULL};
      float q_sum = 0.0f;
      for (int p = 0; p < tbl.s; ++p) {
        const std::int32_t raw = c_i32[static_cast<std::size_t>(p) * plane_stride + cell];
        const std::uint32_t rem = d_barrett_i32(raw, p);
        const std::uint32_t u = d_barrett_u32(rem * static_cast<std::uint32_t>(tbl.yp[p]), p);
        const std::int32_t r = (u > static_cast<std::uint32_t>(half_mod_at(p)))
                                   ? (static_cast<std::int32_t>(u) - mod_at(p))
                                   : static_cast<std::int32_t>(u);
        mul_i32_u128_acc(acc, r, {tbl.Mp_lo[p], tbl.Mp_hi[p]});
        q_sum = __fmaf_rn(static_cast<float>(r), inv_mod_f32_at(p), q_sum);
      }
      const std::int32_t q = __float2int_rn(q_sum);
      mul_i32_u128_acc(acc, -q, {tbl.M_lo, tbl.M_hi});
      acc = s128_boundary_fix(acc, {tbl.M_lo, tbl.M_hi}, {tbl.half_M_lo, tbl.half_M_hi});
      const double c_int = s128_to_double(acc);
      if (c_int != 0.0) {
        term = scale_f64_pow2(c_int, -(ma + nb));
      }
    }

    if (first_k_tile) {
      if (beta == 0.0) {
        out = __dmul_rn(alpha, term);
      } else if (beta == 1.0) {
        out = __fma_rn(alpha, term, out);
      } else {
        out = __fma_rn(alpha, term, __dmul_rn(beta, out));
      }
    } else {
      out = __fma_rn(alpha, term, out);
    }
  }
}

/** Compute-and-discard wave CRT accumulator (Mode 2: bounded workspace when all s planes exceed
 * cap). Accumulates `cur_w` moduli `[p0, p0 + cur_w)` into `(acc_lo, acc_hi, q_sum_buf)`,
 * finalizing into FP64 `C` directly on `last_wave`. */
template <class Dest>
static __global__ void k_crt_wave_accumulate(
    const std::int32_t* __restrict__ c_i32, std::size_t plane_stride,
    std::uint64_t* __restrict__ acc_lo, std::uint64_t* __restrict__ acc_hi,
    float* __restrict__ q_sum_buf, const int* __restrict__ mu_a, const int* __restrict__ mu_b,
    Dest dst, std::size_t m_tile, std::size_t m_pad, std::size_t n_tile, std::size_t n_pad,
    std::size_t batch, bool broadcast_a, bool broadcast_b, CrtTable tbl, int p0, int cur_w,
    bool first_wave, bool last_wave, double alpha, double beta, bool first_k_tile) {
  const std::size_t b = blockIdx.z;
  const std::size_t j = static_cast<std::size_t>(blockIdx.x) * 32 + threadIdx.x;
  if (b >= batch) return;
  const std::size_t m_loc = dst.m_of(b, m_tile);
  const std::size_t n_loc = dst.n_of(b, n_tile);
  if (j >= n_loc) return;

  const int nb = mu_b[(broadcast_b ? 0 : b) * n_tile + j];
  double* const c_mat = dst.matrix_ptr(b);
  const std::size_t ldc = dst.ld_of(b);
  const std::size_t a_base = (broadcast_a ? 0 : b) * m_tile;
  const std::size_t c_batch_base = b * m_pad;
  const std::size_t i_step = static_cast<std::size_t>(gridDim.y) * 8;

  for (std::size_t i = static_cast<std::size_t>(blockIdx.y) * 8 + threadIdx.y; i < m_loc;
       i += i_step) {
    const int ma = mu_a[a_base + i];
    const std::size_t cell = (c_batch_base + i) * n_pad + j;
    if (ma == kNonFiniteExp || nb == kNonFiniteExp) {
      if (last_wave) c_mat[i * ldc + j] = nan("");
      continue;
    }
    if (ma == kZeroExp || nb == kZeroExp) {
      if (last_wave) {
        double& out = c_mat[i * ldc + j];
        if (first_k_tile) {
          out = (beta == 0.0) ? 0.0 : __dmul_rn(beta, out);
        }
      }
      continue;
    }

    U128 acc = first_wave ? U128{0ULL, 0ULL} : U128{acc_lo[cell], acc_hi[cell]};
    float q_sum = first_wave ? 0.0f : q_sum_buf[cell];
    for (int w = 0; w < cur_w; ++w) {
      const int p = p0 + w;
      const std::int32_t raw = c_i32[static_cast<std::size_t>(w) * plane_stride + cell];
      const std::uint32_t rem = d_barrett_i32(raw, p);
      const std::uint32_t u = d_barrett_u32(rem * static_cast<std::uint32_t>(tbl.yp[p]), p);
      const std::int32_t r = (u > static_cast<std::uint32_t>(half_mod_at(p)))
                                 ? (static_cast<std::int32_t>(u) - mod_at(p))
                                 : static_cast<std::int32_t>(u);
      mul_i32_u128_acc(acc, r, {tbl.Mp_lo[p], tbl.Mp_hi[p]});
      q_sum = __fmaf_rn(static_cast<float>(r), inv_mod_f32_at(p), q_sum);
    }

    if (!last_wave) {
      acc_lo[cell] = acc.lo;
      acc_hi[cell] = acc.hi;
      q_sum_buf[cell] = q_sum;
      continue;
    }

    const std::int32_t q = __float2int_rn(q_sum);
    mul_i32_u128_acc(acc, -q, {tbl.M_lo, tbl.M_hi});
    acc = s128_boundary_fix(acc, {tbl.M_lo, tbl.M_hi}, {tbl.half_M_lo, tbl.half_M_hi});
    const double c_int = s128_to_double(acc);
    const double term = (c_int != 0.0) ? scale_f64_pow2(c_int, -(ma + nb)) : 0.0;

    double& out = c_mat[i * ldc + j];
    if (first_k_tile) {
      if (beta == 0.0) {
        out = __dmul_rn(alpha, term);
      } else if (beta == 1.0) {
        out = __fma_rn(alpha, term, out);
      } else {
        out = __fma_rn(alpha, term, __dmul_rn(beta, out));
      }
    } else {
      out = __fma_rn(alpha, term, out);
    }
  }
}

struct CrtLayout {
  std::size_t m_pad{0};
  std::size_t n_pad{0};
  std::size_t k_pad{0};
  std::size_t a_batches{0};
  std::size_t b_batches{0};
  std::size_t plane_stride_a{0};
  std::size_t plane_stride_b{0};
  std::size_t plane_stride_c{0};
  int wave{0};
  bool wave_mode{false};
  std::size_t off_a{0};
  std::size_t off_b{0};
  std::size_t off_c{0};
  std::size_t off_acc_lo{0};
  std::size_t off_acc_hi{0};
  std::size_t off_q_sum{0};
  std::size_t off_mu_a{0};
  std::size_t off_mu_b{0};
  std::size_t off_ea_raw{0};
  std::size_t off_eb_raw{0};
  std::size_t off_bits_a{0};
  std::size_t off_bits_b{0};
  std::size_t off_sq_a{0};
  std::size_t off_sq_b{0};
  std::size_t off_anomaly{0};
  std::size_t total_bytes{0};
};

[[nodiscard]] inline CrtLayout compute_crt_layout(std::size_t m_tile, std::size_t n_tile,
                                                  std::size_t k_tile, std::size_t chunk, int s,
                                                  int wave, bool broadcast_a,
                                                  bool broadcast_b) noexcept {
  CrtLayout l{};
  l.m_pad = align_up(m_tile, kPadAlign);
  l.n_pad = align_up(n_tile, kPadAlign);
  l.k_pad = align_up(k_tile, kPadAlign);
  l.a_batches = broadcast_a ? 1 : chunk;
  l.b_batches = broadcast_b ? 1 : chunk;
  l.wave = std::min(wave, s);
  l.wave_mode = (l.wave < s);

  const auto mul_safe = [](std::size_t x, std::size_t y) noexcept -> std::size_t {
    if (x == 0 || y == 0) return 0;
    if (x > (std::numeric_limits<std::size_t>::max() / y))
      return std::numeric_limits<std::size_t>::max();
    return x * y;
  };
  const auto add_safe = [](std::size_t x, std::size_t y) noexcept -> std::size_t {
    if (x > std::numeric_limits<std::size_t>::max() - y)
      return std::numeric_limits<std::size_t>::max();
    return x + y;
  };

  l.plane_stride_a = mul_safe(l.a_batches, mul_safe(l.m_pad, l.k_pad));
  l.plane_stride_b = mul_safe(l.b_batches, mul_safe(l.n_pad, l.k_pad));
  l.plane_stride_c = mul_safe(chunk, mul_safe(l.m_pad, l.n_pad));

  const auto w_sz = static_cast<std::size_t>(l.wave);
  const std::size_t a_bytes = align_up(mul_safe(w_sz, l.plane_stride_a), kSlabAlign);
  const std::size_t b_bytes = align_up(mul_safe(w_sz, l.plane_stride_b), kSlabAlign);
  const std::size_t c_bytes =
      align_up(mul_safe(w_sz, mul_safe(l.plane_stride_c, sizeof(std::int32_t))), kSlabAlign);
  const std::size_t acc64_bytes =
      l.wave_mode ? align_up(mul_safe(l.plane_stride_c, sizeof(std::uint64_t)), kSlabAlign) : 0;
  const std::size_t qsum_bytes =
      l.wave_mode ? align_up(mul_safe(l.plane_stride_c, sizeof(float)), kSlabAlign) : 0;
  const std::size_t a_rows = mul_safe(l.a_batches, m_tile);
  const std::size_t b_rows = mul_safe(l.b_batches, n_tile);
  const std::size_t mu_a_bytes = align_up(mul_safe(a_rows, sizeof(int)), kSlabAlign);
  const std::size_t mu_b_bytes = align_up(mul_safe(b_rows, sizeof(int)), kSlabAlign);
  const std::size_t bits_a_bytes =
      align_up(mul_safe(a_rows, sizeof(unsigned long long)), kSlabAlign);
  const std::size_t bits_b_bytes =
      align_up(mul_safe(b_rows, sizeof(unsigned long long)), kSlabAlign);
  const std::size_t sq_a_bytes = align_up(mul_safe(a_rows, sizeof(double)), kSlabAlign);
  const std::size_t sq_b_bytes = align_up(mul_safe(b_rows, sizeof(double)), kSlabAlign);

  std::size_t cur = 0;
  l.off_a = cur;
  cur = add_safe(cur, a_bytes);
  l.off_b = cur;
  cur = add_safe(cur, b_bytes);
  l.off_c = cur;
  cur = add_safe(cur, c_bytes);
  l.off_acc_lo = cur;
  cur = add_safe(cur, acc64_bytes);
  l.off_acc_hi = cur;
  cur = add_safe(cur, acc64_bytes);
  l.off_q_sum = cur;
  cur = add_safe(cur, qsum_bytes);
  l.off_mu_a = cur;
  cur = add_safe(cur, mu_a_bytes);
  l.off_mu_b = cur;
  cur = add_safe(cur, mu_b_bytes);
  l.off_ea_raw = cur;
  cur = add_safe(cur, mu_a_bytes);
  l.off_eb_raw = cur;
  cur = add_safe(cur, mu_b_bytes);
  l.off_bits_a = cur;
  cur = add_safe(cur, bits_a_bytes);
  l.off_bits_b = cur;
  cur = add_safe(cur, bits_b_bytes);
  l.off_sq_a = cur;
  cur = add_safe(cur, sq_a_bytes);
  l.off_sq_b = cur;
  cur = add_safe(cur, sq_b_bytes);
  l.off_anomaly = cur;
  cur = add_safe(cur, kSlabAlign);
  l.total_bytes = cur;
  return l;
}

template <class Source>
inline cudaError_t launch_crt_encode(Source src, bool k_is_contiguous, signed char* dst,
                                     int* mu_out, int* e_raw_out, unsigned long long* bits_scratch,
                                     double* sq_scratch, int* anomaly_flag, std::size_t r_tile,
                                     std::size_t r_pad, std::size_t k_tile, std::size_t k_pad,
                                     std::size_t batch, std::size_t plane_stride, int p0, int wave,
                                     double l_budget, bool compute_scales,
                                     cudaStream_t stream) noexcept {
  if (k_is_contiguous) {
    if (k_tile <= 128) {
      const dim3 grid(static_cast<unsigned>((r_pad + 7) / 8), static_cast<unsigned>(batch));
      k_crt_encode_row_contig_warp<Source><<<grid, dim3(32, 8), 0, stream>>>(
          src, dst, mu_out, e_raw_out, anomaly_flag, r_tile, r_pad, k_tile, k_pad, batch,
          plane_stride, p0, wave, l_budget, compute_scales);
      return cudaGetLastError();
    }
    const dim3 grid(static_cast<unsigned>(r_pad), static_cast<unsigned>(batch));
    k_crt_encode_row_contig<Source>
        <<<grid, 256, 0, stream>>>(src, dst, mu_out, e_raw_out, anomaly_flag, r_tile, r_pad, k_tile,
                                   k_pad, batch, plane_stride, p0, wave, l_budget, compute_scales);
    return cudaGetLastError();
  }

  cudaError_t err = cudaSuccess;
  if (compute_scales) {
    const unsigned rx_blocks = static_cast<unsigned>((r_tile + 31) / 32);
    if (k_tile <= 512) {
      k_crt_col_stats_strided_direct<Source>
          <<<dim3(rx_blocks, 1U, static_cast<unsigned>(batch)), dim3(32, 8), 0, stream>>>(
              src, mu_out, e_raw_out, anomaly_flag, r_tile, k_tile, batch, l_budget);
      if ((err = cudaGetLastError()) != cudaSuccess) return err;
    } else {
      const std::size_t total_rows = batch * r_tile;
      err = cudaMemsetAsync(bits_scratch, 0, total_rows * sizeof(unsigned long long), stream);
      if (err != cudaSuccess) return err;
      err = cudaMemsetAsync(sq_scratch, 0, total_rows * sizeof(double), stream);
      if (err != cudaSuccess) return err;

      const unsigned ky_blocks =
          static_cast<unsigned>(std::clamp<std::size_t>((k_tile + 63) / 64, 1, 64));
      k_crt_col_max_strided<Source>
          <<<dim3(rx_blocks, ky_blocks, static_cast<unsigned>(batch)), dim3(32, 8), 0, stream>>>(
              src, bits_scratch, r_tile, k_tile, batch);
      if ((err = cudaGetLastError()) != cudaSuccess) return err;

      const unsigned exp_blocks = static_cast<unsigned>((total_rows + 255) / 256);
      k_crt_bits_to_raw_exp<<<exp_blocks, 256, 0, stream>>>(bits_scratch, e_raw_out, anomaly_flag,
                                                            total_rows);
      if ((err = cudaGetLastError()) != cudaSuccess) return err;

      k_crt_col_sumsq_strided<Source>
          <<<dim3(rx_blocks, ky_blocks, static_cast<unsigned>(batch)), dim3(32, 8), 0, stream>>>(
              src, e_raw_out, sq_scratch, r_tile, k_tile, batch);
      if ((err = cudaGetLastError()) != cudaSuccess) return err;

      k_crt_finalize_col_scales<<<exp_blocks, 256, 0, stream>>>(e_raw_out, sq_scratch, mu_out,
                                                                total_rows, l_budget);
      if ((err = cudaGetLastError()) != cudaSuccess) return err;
    }
  }

  const dim3 tgrid(static_cast<unsigned>((r_pad + 31) / 32),
                   static_cast<unsigned>((k_pad + 31) / 32), static_cast<unsigned>(batch));
  k_crt_encode_transpose_32x32<Source><<<tgrid, dim3(32, 8), 0, stream>>>(
      src, mu_out, e_raw_out, dst, r_tile, r_pad, k_tile, k_pad, batch, plane_stride, p0, wave);
  return cudaGetLastError();
}

/** Execute `cur_w` INT8 Tensor Core GEMMs for moduli `[0, cur_w)` across `chunk` batches.
 *  Fuses ALL `cur_w * chunk` GEMMs into ONE `cublasGemmStridedBatchedEx` launch whenever
 *  neither operand is broadcast! */
inline cublasStatus_t run_crt_int8_gemms(cublasHandle_t handle, const signed char* a_rns,
                                         const signed char* b_rns, std::int32_t* c_i32,
                                         const CrtLayout& l, std::size_t chunk, int cur_w,
                                         bool broadcast_a, bool broadcast_b,
                                         ozaki::Stats& stats) noexcept {
  const int m_i = static_cast<int>(l.n_pad);
  const int n_i = static_cast<int>(l.m_pad);
  const int k_i = static_cast<int>(l.k_pad);
  const std::int32_t one_i32 = 1;
  const std::int32_t zero_i32 = 0;

  const long long mat_stride_a = static_cast<long long>(l.m_pad * l.k_pad);
  const long long mat_stride_b = static_cast<long long>(l.n_pad * l.k_pad);
  const long long mat_stride_c = static_cast<long long>(l.m_pad * l.n_pad);

  if (!broadcast_a && !broadcast_b) {
    const std::size_t total_batch = static_cast<std::size_t>(cur_w) * chunk;
    if (total_batch == 1) {
      const cublasStatus_t st =
          cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, m_i, n_i, k_i, &one_i32, b_rns, CUDA_R_8I,
                       k_i, a_rns, CUDA_R_8I, k_i, &zero_i32, c_i32, CUDA_R_32I, m_i,
                       CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT);
      if (st != CUBLAS_STATUS_SUCCESS) return st;
      stats.int8_gemms += 1;
      return CUBLAS_STATUS_SUCCESS;
    }
    if (total_batch <= 65535) {
      const cublasStatus_t st = cublasGemmStridedBatchedEx(
          handle, CUBLAS_OP_T, CUBLAS_OP_N, m_i, n_i, k_i, &one_i32, b_rns, CUDA_R_8I, k_i,
          mat_stride_b, a_rns, CUDA_R_8I, k_i, mat_stride_a, &zero_i32, c_i32, CUDA_R_32I, m_i,
          mat_stride_c, static_cast<int>(total_batch), CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT);
      if (st != CUBLAS_STATUS_SUCCESS) return st;
      stats.int8_gemms += total_batch;
      return CUBLAS_STATUS_SUCCESS;
    }
  }

  // Broadcast or huge batch (> 65535): launch one strided-batched GEMM per modulus in wave.
  const long long sb = broadcast_b ? 0LL : mat_stride_b;
  const long long sa = broadcast_a ? 0LL : mat_stride_a;
  const int chunk_i = static_cast<int>(chunk);
  for (int w = 0; w < cur_w; ++w) {
    const signed char* const a_p = a_rns + static_cast<std::size_t>(w) * l.plane_stride_a;
    const signed char* const b_p = b_rns + static_cast<std::size_t>(w) * l.plane_stride_b;
    std::int32_t* const c_p = c_i32 + static_cast<std::size_t>(w) * l.plane_stride_c;
    const cublasStatus_t st = cublasGemmStridedBatchedEx(
        handle, CUBLAS_OP_T, CUBLAS_OP_N, m_i, n_i, k_i, &one_i32, b_p, CUDA_R_8I, k_i, sb, a_p,
        CUDA_R_8I, k_i, sa, &zero_i32, c_p, CUDA_R_32I, m_i, mat_stride_c, chunk_i,
        CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT);
    if (st != CUBLAS_STATUS_SUCCESS) return st;
    stats.int8_gemms += chunk;
  }
  return CUBLAS_STATUS_SUCCESS;
}

static __global__ void k_crt_esc_check(const int* __restrict__ mu, const int* __restrict__ e_raw,
                                       int* __restrict__ anomaly_flag, std::size_t total,
                                       int min_effective_bits) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int m = mu[idx];
  if (m != kZeroExp && m != kNonFiniteExp) {
    const int phi = m + e_raw[idx];
    if (phi < min_effective_bits && anomaly_flag != nullptr) {
      atomicOr(anomaly_flag, 4);
    }
  }
}

inline cudaError_t launch_crt_esc_check(const int* mu, const int* e_raw, std::size_t total,
                                        int* anomaly_flag, int min_effective_bits,
                                        cudaStream_t stream) noexcept {
  if (min_effective_bits <= 0 || total == 0 || anomaly_flag == nullptr) return cudaSuccess;
  const unsigned blocks = static_cast<unsigned>((total + 255) / 256);
  k_crt_esc_check<<<blocks, 256, 0, stream>>>(mu, e_raw, anomaly_flag, total, min_effective_bits);
  return cudaGetLastError();
}

inline bool has_device_anomaly(const int* d_anomaly, cudaStream_t stream,
                               const ozaki::Config& cfg) noexcept {
  if (!cfg.enable_anomaly_fallback) return false;
  if (d_anomaly == nullptr) return true;
  cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
  const cudaError_t cap_err = cudaStreamIsCapturing(stream, &cap_status);
  if (cap_err != cudaSuccess || cap_status != cudaStreamCaptureStatusNone) {
    if (cap_err != cudaSuccess) (void)cudaGetLastError();
    return true;
  }
  int h_flag = 0;
  // Drain the stream on early return so the async D2H write never outlives stack local `h_flag`.
  runtime::CudaStreamDrainGuard drain(stream);
  drain.arm();
  if (cudaMemcpyAsync(&h_flag, d_anomaly, sizeof(int), cudaMemcpyDeviceToHost, stream) !=
      cudaSuccess) {
    (void)cudaGetLastError();
    return true;
  }
  if (cudaStreamSynchronize(stream) != cudaSuccess) {
    (void)cudaGetLastError();
    return true;
  }
  drain.disarm();
  return h_flag != 0;
}

inline cublasStatus_t fallback_dgemm_rm(cublasHandle_t handle, bool trans_a, bool trans_b,
                                        std::size_t m, std::size_t n, std::size_t k, double alpha,
                                        const double* a, std::size_t lda, const double* b,
                                        std::size_t ldb, double beta, double* c,
                                        std::size_t ldc) noexcept {
  return cublasDgemm(handle, trans_b ? CUBLAS_OP_T : CUBLAS_OP_N,
                     trans_a ? CUBLAS_OP_T : CUBLAS_OP_N, static_cast<int>(n), static_cast<int>(m),
                     static_cast<int>(k), &alpha, b, static_cast<int>(ldb), a,
                     static_cast<int>(lda), &beta, c, static_cast<int>(ldc));
}

inline cublasStatus_t fallback_dgemm_strided_rm(cublasHandle_t handle, bool trans_a, bool trans_b,
                                                std::size_t m, std::size_t n, std::size_t k,
                                                double alpha, const double* a, std::size_t lda,
                                                long long stride_a, const double* b,
                                                std::size_t ldb, long long stride_b, double beta,
                                                double* c, std::size_t ldc, long long stride_c,
                                                std::size_t batch) noexcept {
  return cublasDgemmStridedBatched(
      handle, trans_b ? CUBLAS_OP_T : CUBLAS_OP_N, trans_a ? CUBLAS_OP_T : CUBLAS_OP_N,
      static_cast<int>(n), static_cast<int>(m), static_cast<int>(k), &alpha, b,
      static_cast<int>(ldb), stride_b, a, static_cast<int>(lda), stride_a, &beta, c,
      static_cast<int>(ldc), stride_c, static_cast<int>(batch));
}

__global__ void k_offset_ptr_array(const double* const* __restrict__ src,
                                   const double** __restrict__ dst, std::size_t count,
                                   std::ptrdiff_t elem_offset) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + static_cast<std::size_t>(threadIdx.x);
  if (idx < count) dst[idx] = src[idx] + elem_offset;
}

inline void record_local_fallback(ozaki::Stats& stats) noexcept {
  ++stats.fallback_calls;
  ++stats.local_fallback_calls;
  record_process_ozaki_ii_local_fallback(1);
}

inline cublasStatus_t fallback_dgemm_ptr_cm(cublasHandle_t handle, cublasOperation_t op_a,
                                            cublasOperation_t op_b, std::size_t m_cm,
                                            std::size_t n_cm, std::size_t k_cm, double alpha,
                                            const double* const* a_array, std::size_t lda,
                                            const double* const* b_array, std::size_t ldb,
                                            double beta, double* const* c_array, std::size_t ldc,
                                            std::size_t batch) noexcept {
  return cublasDgemmBatched(handle, op_a, op_b, static_cast<int>(m_cm), static_cast<int>(n_cm),
                            static_cast<int>(k_cm), &alpha, a_array, static_cast<int>(lda), b_array,
                            static_cast<int>(ldb), &beta, c_array, static_cast<int>(ldc),
                            static_cast<int>(batch));
}

inline cublasStatus_t fallback_dgemm_grouped_rm(cublasHandle_t handle, bool trans_a, bool trans_b,
                                                const ozaki::GroupedGemmDesc* h_descs,
                                                std::size_t count, double alpha,
                                                double beta) noexcept {
  if (h_descs == nullptr) return CUBLAS_STATUS_NOT_SUPPORTED;
  for (std::size_t i = 0; i < count; ++i) {
    const auto& d = h_descs[i];
    if (d.m == 0 || d.n == 0 || d.k == 0) continue;
    const cublasStatus_t st = fallback_dgemm_rm(handle, trans_a, trans_b, d.m, d.n, d.k, alpha, d.a,
                                                d.lda, d.b, d.ldb, beta, d.c, d.ldc);
    if (st != CUBLAS_STATUS_SUCCESS) return st;
  }
  return CUBLAS_STATUS_SUCCESS;
}

/** Execute one Ozaki-II CRT tile (either Mode 1 all-s fused or Mode 2 compute-and-discard waves).
 *  Returns CUBLAS_STATUS_NOT_SUPPORTED when anomaly detection requests transparent cuBLAS fallback
 *  (always BEFORE modifying destination C). */
template <class SourceA, class SourceB, class Dest>
inline cublasStatus_t execute_crt_tile(cublasHandle_t handle, cudaStream_t stream, std::byte* slab,
                                       const CrtLayout& l, const CrtTable& tbl,
                                       const ozaki::Config& cfg, SourceA src_a, bool a_contig,
                                       SourceB src_b, bool b_contig, Dest dst, std::size_t m_tile,
                                       std::size_t n_tile, std::size_t k_tile, std::size_t chunk,
                                       bool broadcast_a, bool broadcast_b, double alpha,
                                       double beta, bool first_k_tile, bool allow_anomaly_fallback,
                                       ozaki::Stats& stats) noexcept {
  auto* const a_rns = reinterpret_cast<signed char*>(slab + l.off_a);
  auto* const b_rns = reinterpret_cast<signed char*>(slab + l.off_b);
  auto* const c_i32 = reinterpret_cast<std::int32_t*>(slab + l.off_c);
  auto* const acc_lo = reinterpret_cast<std::uint64_t*>(slab + l.off_acc_lo);
  auto* const acc_hi = reinterpret_cast<std::uint64_t*>(slab + l.off_acc_hi);
  auto* const q_sum_buf = reinterpret_cast<float*>(slab + l.off_q_sum);
  auto* const mu_a = reinterpret_cast<int*>(slab + l.off_mu_a);
  auto* const mu_b = reinterpret_cast<int*>(slab + l.off_mu_b);
  auto* const ea_raw = reinterpret_cast<int*>(slab + l.off_ea_raw);
  auto* const eb_raw = reinterpret_cast<int*>(slab + l.off_eb_raw);
  auto* const bits_a = reinterpret_cast<unsigned long long*>(slab + l.off_bits_a);
  auto* const bits_b = reinterpret_cast<unsigned long long*>(slab + l.off_bits_b);
  auto* const sq_a = reinterpret_cast<double*>(slab + l.off_sq_a);
  auto* const sq_b = reinterpret_cast<double*>(slab + l.off_sq_b);
  auto* const d_anomaly = reinterpret_cast<int*>(slab + l.off_anomaly);

  if (cudaMemsetAsync(d_anomaly, 0, sizeof(int), stream) != cudaSuccess) {
    return CUBLAS_STATUS_EXECUTION_FAILED;
  }

  const double l_budget = tbl.L_gemm - 0.5 * std::sqrt(static_cast<double>(k_tile));
  const unsigned gx = static_cast<unsigned>((n_tile + 31) / 32);
  const unsigned gy = static_cast<unsigned>(std::min<std::size_t>((m_tile + 7) / 8, 65535));
  const dim3 acc_grid(gx, gy, static_cast<unsigned>(chunk));

  if (!l.wave_mode) {
    if (launch_crt_encode(src_a, a_contig, a_rns, mu_a, ea_raw, bits_a, sq_a, d_anomaly, m_tile,
                          l.m_pad, k_tile, l.k_pad, l.a_batches, l.plane_stride_a, 0, tbl.s,
                          l_budget, /*compute_scales=*/true, stream) != cudaSuccess) {
      return CUBLAS_STATUS_EXECUTION_FAILED;
    }
    if (launch_crt_encode(src_b, b_contig, b_rns, mu_b, eb_raw, bits_b, sq_b, d_anomaly, n_tile,
                          l.n_pad, k_tile, l.k_pad, l.b_batches, l.plane_stride_b, 0, tbl.s,
                          l_budget, /*compute_scales=*/true, stream) != cudaSuccess) {
      return CUBLAS_STATUS_EXECUTION_FAILED;
    }
    if (allow_anomaly_fallback) {
      if (launch_crt_esc_check(mu_a, ea_raw, l.a_batches * m_tile, d_anomaly,
                               cfg.min_effective_bits, stream) != cudaSuccess ||
          launch_crt_esc_check(mu_b, eb_raw, l.b_batches * n_tile, d_anomaly,
                               cfg.min_effective_bits, stream) != cudaSuccess) {
        return CUBLAS_STATUS_EXECUTION_FAILED;
      }
      if (has_device_anomaly(d_anomaly, stream, cfg)) {
        return CUBLAS_STATUS_NOT_SUPPORTED;
      }
    }

    const cublasStatus_t st = run_crt_int8_gemms(handle, a_rns, b_rns, c_i32, l, chunk, tbl.s,
                                                 broadcast_a, broadcast_b, stats);
    if (st != CUBLAS_STATUS_SUCCESS) return st;

    k_crt_reconstruct_all<Dest><<<acc_grid, dim3(32, 8), 0, stream>>>(
        c_i32, l.plane_stride_c, mu_a, mu_b, dst, m_tile, l.m_pad, n_tile, l.n_pad, chunk,
        broadcast_a, broadcast_b, tbl, alpha, beta, first_k_tile);
    if (cudaGetLastError() != cudaSuccess) return CUBLAS_STATUS_EXECUTION_FAILED;
    return CUBLAS_STATUS_SUCCESS;
  }

  // Mode 2: Compute-and-discard wave execution (strictly bounded workspace).
  for (int p0 = 0; p0 < tbl.s; p0 += l.wave) {
    const int cur_w = std::min(l.wave, tbl.s - p0);
    const bool first_wave = (p0 == 0);
    const bool last_wave = (p0 + cur_w >= tbl.s);

    if (launch_crt_encode(src_a, a_contig, a_rns, mu_a, ea_raw, bits_a, sq_a, d_anomaly, m_tile,
                          l.m_pad, k_tile, l.k_pad, l.a_batches, l.plane_stride_a, p0, cur_w,
                          l_budget, first_wave, stream) != cudaSuccess) {
      return CUBLAS_STATUS_EXECUTION_FAILED;
    }
    if (launch_crt_encode(src_b, b_contig, b_rns, mu_b, eb_raw, bits_b, sq_b, d_anomaly, n_tile,
                          l.n_pad, k_tile, l.k_pad, l.b_batches, l.plane_stride_b, p0, cur_w,
                          l_budget, first_wave, stream) != cudaSuccess) {
      return CUBLAS_STATUS_EXECUTION_FAILED;
    }
    if (first_wave && allow_anomaly_fallback) {
      if (launch_crt_esc_check(mu_a, ea_raw, l.a_batches * m_tile, d_anomaly,
                               cfg.min_effective_bits, stream) != cudaSuccess ||
          launch_crt_esc_check(mu_b, eb_raw, l.b_batches * n_tile, d_anomaly,
                               cfg.min_effective_bits, stream) != cudaSuccess) {
        return CUBLAS_STATUS_EXECUTION_FAILED;
      }
      if (has_device_anomaly(d_anomaly, stream, cfg)) {
        return CUBLAS_STATUS_NOT_SUPPORTED;
      }
    }

    const cublasStatus_t st = run_crt_int8_gemms(handle, a_rns, b_rns, c_i32, l, chunk, cur_w,
                                                 broadcast_a, broadcast_b, stats);
    if (st != CUBLAS_STATUS_SUCCESS) return st;

    k_crt_wave_accumulate<Dest><<<acc_grid, dim3(32, 8), 0, stream>>>(
        c_i32, l.plane_stride_c, acc_lo, acc_hi, q_sum_buf, mu_a, mu_b, dst, m_tile, l.m_pad,
        n_tile, l.n_pad, chunk, broadcast_a, broadcast_b, tbl, p0, cur_w, first_wave, last_wave,
        alpha, beta, first_k_tile);
    if (cudaGetLastError() != cudaSuccess) return CUBLAS_STATUS_EXECUTION_FAILED;
  }
  ++stats.crt_wave_calls;
  return CUBLAS_STATUS_SUCCESS;
}

/** Choose `(mt, nt, kt, wave)` for a single GEMM so layout strictly obeys `cap`. */
inline bool plan_single_crt_tiles(std::size_t m, std::size_t n, std::size_t k, std::size_t max_k,
                                  int s, std::size_t cap, std::size_t& mt_out, std::size_t& nt_out,
                                  std::size_t& kt_out, int& wave_out) noexcept {
  const std::size_t kt0 = std::min(k, max_k);
  const bool outer_m = (m <= n);

  // First try Mode 1 (all s moduli resident -> 1 fused batched IMMA launch + 1 CRT reconstruct).
  {
    std::size_t mt = m, nt = n, kt = kt0;
    auto l = compute_crt_layout(mt, nt, kt, 1, s, s, false, false);
    while (l.total_bytes > cap) {
      if (outer_m) {
        if (nt > 128) {
          nt = std::min(n, align_up((nt + 1) / 2, kPadAlign));
        } else if (mt > 128) {
          mt = std::min(m, align_up((mt + 1) / 2, kPadAlign));
        } else if (kt > 256) {
          kt = std::min(k, align_up((kt + 1) / 2, kPadAlign));
        } else {
          break;
        }
      } else {
        if (mt > 128) {
          mt = std::min(m, align_up((mt + 1) / 2, kPadAlign));
        } else if (nt > 128) {
          nt = std::min(n, align_up((nt + 1) / 2, kPadAlign));
        } else if (kt > 256) {
          kt = std::min(k, align_up((kt + 1) / 2, kPadAlign));
        } else {
          break;
        }
      }
      l = compute_crt_layout(mt, nt, kt, 1, s, s, false, false);
    }
    if (l.total_bytes <= cap) {
      mt_out = mt;
      nt_out = nt;
      kt_out = kt;
      wave_out = s;
      return true;
    }
  }

  // Fallback Mode 2: Compute-and-discard wave tiling (`wave = 4, 2, 1`).
  for (int w : {4, 2, 1}) {
    std::size_t mt = m, nt = n, kt = kt0;
    auto l = compute_crt_layout(mt, nt, kt, 1, s, w, false, false);
    while (l.total_bytes > cap) {
      if (mt >= nt && mt >= kt && mt > 64) {
        mt = std::min(m, align_up((mt + 1) / 2, kPadAlign));
      } else if (nt >= mt && nt >= kt && nt > 64) {
        nt = std::min(n, align_up((nt + 1) / 2, kPadAlign));
      } else if (kt > 64) {
        kt = std::min(k, align_up((kt + 1) / 2, kPadAlign));
      } else {
        break;
      }
      l = compute_crt_layout(mt, nt, kt, 1, s, w, false, false);
    }
    if (l.total_bytes <= cap) {
      mt_out = mt;
      nt_out = nt;
      kt_out = kt;
      wave_out = w;
      return true;
    }
  }
  return false;
}

/** Choose `(chunk, kt, wave)` for batched/grouped GEMM strictly within `cap`. */
inline bool plan_batched_crt_tiles(std::size_t m, std::size_t n, std::size_t k, std::size_t batch,
                                   std::size_t max_k, int s, bool bcast_a, bool bcast_b,
                                   std::size_t cap, std::size_t& chunk_out, std::size_t& kt_out,
                                   int& wave_out) noexcept {
  const std::size_t kt0 = std::min(k, max_k);
  const std::size_t max_chunk = std::min<std::size_t>(batch, 65535);

  // Prefer Mode 1 (all s moduli resident).
  {
    std::size_t chunk = max_chunk;
    std::size_t kt = kt0;
    auto l = compute_crt_layout(m, n, kt, chunk, s, s, bcast_a, bcast_b);
    while (l.total_bytes > cap) {
      if (chunk > 1) {
        chunk = std::max<std::size_t>(1, chunk / 2);
      } else if (kt > 256) {
        kt = std::min(k, align_up((kt + 1) / 2, kPadAlign));
      } else {
        break;
      }
      l = compute_crt_layout(m, n, kt, chunk, s, s, bcast_a, bcast_b);
    }
    if (l.total_bytes <= cap) {
      chunk_out = chunk;
      kt_out = kt;
      wave_out = s;
      return true;
    }
  }

  // Fallback Mode 2: Compute-and-discard waves (`wave = 4, 2, 1`).
  for (int w : {4, 2, 1}) {
    std::size_t chunk = max_chunk;
    std::size_t kt = kt0;
    auto l = compute_crt_layout(m, n, kt, chunk, s, w, bcast_a, bcast_b);
    while (l.total_bytes > cap) {
      if (chunk > 1) {
        chunk = std::max<std::size_t>(1, chunk / 2);
      } else if (kt > 64) {
        kt = std::min(k, align_up((kt + 1) / 2, kPadAlign));
      } else {
        break;
      }
      l = compute_crt_layout(m, n, kt, chunk, s, w, bcast_a, bcast_b);
    }
    if (l.total_bytes <= cap) {
      chunk_out = chunk;
      kt_out = kt;
      wave_out = w;
      return true;
    }
  }
  return false;
}

}  // namespace detail

/** Row-major FP64 GEMM `C = alpha * op(A) * op(B) + beta * C` via Ozaki Scheme II (CRT).
 *  Uses s = 14..16 pairwise-coprime INT8 moduli (14..16 IMMA Tensor Core GEMMs vs Ozaki-I's 36).
 *  Transparently falls back to `cublasDgemm` on small shapes, non-finite inputs, extreme exponents,
 *  or tight VRAM. */
inline cublasStatus_t dgemm_rm(cublasHandle_t handle, cudaStream_t stream,
                               ozaki::Workspace& workspace, const ozaki::Config& cfg, bool trans_a,
                               bool trans_b, std::size_t m, std::size_t n, std::size_t k,
                               double alpha, const double* a, std::size_t lda, const double* b,
                               std::size_t ldb, double beta, double* c, std::size_t ldc) noexcept {
  if (m == 0 || n == 0 || k == 0) return CUBLAS_STATUS_SUCCESS;
  if (!std::isfinite(alpha) || !std::isfinite(beta) || alpha == 0.0 ||
      cfg.crt_moduli < kMinModuli || cfg.crt_moduli > kMaxModuli ||
      !ozaki::should_use_ozaki(cfg, m, n, k)) {
    ++workspace.stats().fallback_calls;
    return detail::fallback_dgemm_rm(handle, trans_a, trans_b, m, n, k, alpha, a, lda, b, ldb, beta,
                                     c, ldc);
  }

  const CrtTable& tbl = table_for_moduli(cfg.crt_moduli);
  const int s = tbl.s;
  const std::size_t max_k = std::min<std::size_t>(cfg.max_k_tile, kHardMaxKTile);
  const auto ideal = detail::compute_crt_layout(m, n, std::min(k, max_k), 1, s, s, false, false);
  const std::size_t req_bytes = std::min(ideal.total_bytes, cfg.max_workspace_bytes);
  std::size_t cap = 0;
  std::byte* slab = workspace.acquire(req_bytes, cfg.max_workspace_bytes, &cap);
  if (slab == nullptr || cap == 0) {
    ++workspace.stats().fallback_calls;
    return detail::fallback_dgemm_rm(handle, trans_a, trans_b, m, n, k, alpha, a, lda, b, ldb, beta,
                                     c, ldc);
  }

  std::size_t mt = m, nt = n, kt = std::min(k, max_k);
  int wave = s;
  if (!detail::plan_single_crt_tiles(m, n, k, max_k, s, cap, mt, nt, kt, wave)) {
    ++workspace.stats().fallback_calls;
    return detail::fallback_dgemm_rm(handle, trans_a, trans_b, m, n, k, alpha, a, lda, b, ldb, beta,
                                     c, ldc);
  }

  const bool a_contig = !trans_a;
  const bool b_contig = trans_b;
  const bool outer_m = (m <= n);
  const bool single_tile = (mt >= m && nt >= n && kt >= k);

  // Fast path: Mode 1 (`wave == s`) pins the smaller operand across the outer loop!
  if (wave == s && !single_tile) {
    for (std::size_t k0 = 0; k0 < k; k0 += kt) {
      const std::size_t cur_k = std::min(kt, k - k0);
      const bool first_k = (k0 == 0);
      const double l_budget = tbl.L_gemm - 0.5 * std::sqrt(static_cast<double>(cur_k));

      if (outer_m) {
        for (std::size_t m0 = 0; m0 < m; m0 += mt) {
          const std::size_t cur_m = std::min(mt, m - m0);
          const std::size_t max_cur_n = std::min(nt, n);
          const auto pinned_l =
              detail::compute_crt_layout(cur_m, max_cur_n, cur_k, 1, s, s, false, false);
          auto* const d_anomaly = reinterpret_cast<int*>(slab + pinned_l.off_anomaly);
          if (cudaMemsetAsync(d_anomaly, 0, sizeof(int), stream) != cudaSuccess) {
            return CUBLAS_STATUS_EXECUTION_FAILED;
          }
          const detail::StridedSource src_a{a, lda, 0LL, m0, k0, trans_a};
          if (detail::launch_crt_encode(
                  src_a, a_contig, reinterpret_cast<signed char*>(slab + pinned_l.off_a),
                  reinterpret_cast<int*>(slab + pinned_l.off_mu_a),
                  reinterpret_cast<int*>(slab + pinned_l.off_ea_raw),
                  reinterpret_cast<unsigned long long*>(slab + pinned_l.off_bits_a),
                  reinterpret_cast<double*>(slab + pinned_l.off_sq_a), d_anomaly, cur_m,
                  pinned_l.m_pad, cur_k, pinned_l.k_pad, 1, pinned_l.plane_stride_a, 0, s, l_budget,
                  true, stream) != cudaSuccess) {
            return CUBLAS_STATUS_EXECUTION_FAILED;
          }
          if (detail::launch_crt_esc_check(reinterpret_cast<const int*>(slab + pinned_l.off_mu_a),
                                           reinterpret_cast<const int*>(slab + pinned_l.off_ea_raw),
                                           cur_m, d_anomaly, cfg.min_effective_bits,
                                           stream) != cudaSuccess) {
            return CUBLAS_STATUS_EXECUTION_FAILED;
          }
          const double* const a_strip = trans_a ? (a + k0 * lda + m0) : (a + m0 * lda + k0);
          const double beta_eff = first_k ? beta : 1.0;
          if (detail::has_device_anomaly(d_anomaly, stream, cfg)) {
            detail::record_local_fallback(workspace.stats());
            const double* const b_strip = trans_b ? (b + k0) : (b + k0 * ldb);
            double* const c_strip = c + m0 * ldc;
            const cublasStatus_t fb_st =
                detail::fallback_dgemm_rm(handle, trans_a, trans_b, cur_m, n, cur_k, alpha, a_strip,
                                          lda, b_strip, ldb, beta_eff, c_strip, ldc);
            if (fb_st != CUBLAS_STATUS_SUCCESS) return fb_st;
            continue;
          }
          for (std::size_t n0 = 0; n0 < n; n0 += nt) {
            const std::size_t cur_n = std::min(nt, n - n0);
            detail::CrtLayout step_l = pinned_l;
            step_l.n_pad = detail::align_up(cur_n, detail::kPadAlign);
            step_l.plane_stride_b = step_l.n_pad * step_l.k_pad;
            step_l.plane_stride_c = step_l.m_pad * step_l.n_pad;
            if (cudaMemsetAsync(d_anomaly, 0, sizeof(int), stream) != cudaSuccess) {
              return CUBLAS_STATUS_EXECUTION_FAILED;
            }
            const detail::StridedSource src_b{b, ldb, 0LL, n0, k0, !trans_b};
            if (detail::launch_crt_encode(
                    src_b, b_contig, reinterpret_cast<signed char*>(slab + step_l.off_b),
                    reinterpret_cast<int*>(slab + step_l.off_mu_b),
                    reinterpret_cast<int*>(slab + step_l.off_eb_raw),
                    reinterpret_cast<unsigned long long*>(slab + step_l.off_bits_b),
                    reinterpret_cast<double*>(slab + step_l.off_sq_b), d_anomaly, cur_n,
                    step_l.n_pad, cur_k, step_l.k_pad, 1, step_l.plane_stride_b, 0, s, l_budget,
                    true, stream) != cudaSuccess) {
              return CUBLAS_STATUS_EXECUTION_FAILED;
            }
            if (detail::launch_crt_esc_check(reinterpret_cast<const int*>(slab + step_l.off_mu_b),
                                             reinterpret_cast<const int*>(slab + step_l.off_eb_raw),
                                             cur_n, d_anomaly, cfg.min_effective_bits,
                                             stream) != cudaSuccess) {
              return CUBLAS_STATUS_EXECUTION_FAILED;
            }
            const double* const b_tile = trans_b ? (b + n0 * ldb + k0) : (b + k0 * ldb + n0);
            double* const c_tile = c + m0 * ldc + n0;
            if (detail::has_device_anomaly(d_anomaly, stream, cfg)) {
              detail::record_local_fallback(workspace.stats());
              const cublasStatus_t fb_st =
                  detail::fallback_dgemm_rm(handle, trans_a, trans_b, cur_m, cur_n, cur_k, alpha,
                                            a_strip, lda, b_tile, ldb, beta_eff, c_tile, ldc);
              if (fb_st != CUBLAS_STATUS_SUCCESS) return fb_st;
              continue;
            }
            const cublasStatus_t st = detail::run_crt_int8_gemms(
                handle, reinterpret_cast<const signed char*>(slab + step_l.off_a),
                reinterpret_cast<const signed char*>(slab + step_l.off_b),
                reinterpret_cast<std::int32_t*>(slab + step_l.off_c), step_l, 1, s, false, false,
                workspace.stats());
            if (st != CUBLAS_STATUS_SUCCESS) {
              detail::record_local_fallback(workspace.stats());
              const cublasStatus_t fb_st =
                  detail::fallback_dgemm_rm(handle, trans_a, trans_b, cur_m, cur_n, cur_k, alpha,
                                            a_strip, lda, b_tile, ldb, beta_eff, c_tile, ldc);
              if (fb_st != CUBLAS_STATUS_SUCCESS) return fb_st;
              continue;
            }
            const detail::StridedDest dst_c{c, ldc, 0LL, m0, n0};
            const unsigned gx = static_cast<unsigned>((cur_n + 31) / 32);
            const unsigned gy =
                static_cast<unsigned>(std::min<std::size_t>((cur_m + 7) / 8, 65535));
            detail::k_crt_reconstruct_all<detail::StridedDest>
                <<<dim3(gx, gy, 1U), dim3(32, 8), 0, stream>>>(
                    reinterpret_cast<const std::int32_t*>(slab + step_l.off_c),
                    step_l.plane_stride_c, reinterpret_cast<const int*>(slab + step_l.off_mu_a),
                    reinterpret_cast<const int*>(slab + step_l.off_mu_b), dst_c, cur_m,
                    step_l.m_pad, cur_n, step_l.n_pad, 1, false, false, tbl, alpha, beta, first_k);
            if (cudaGetLastError() != cudaSuccess) return CUBLAS_STATUS_EXECUTION_FAILED;
          }
        }
      } else {
        for (std::size_t n0 = 0; n0 < n; n0 += nt) {
          const std::size_t cur_n = std::min(nt, n - n0);
          const std::size_t max_cur_m = std::min(mt, m);
          const auto pinned_l =
              detail::compute_crt_layout(max_cur_m, cur_n, cur_k, 1, s, s, false, false);
          auto* const d_anomaly = reinterpret_cast<int*>(slab + pinned_l.off_anomaly);
          if (cudaMemsetAsync(d_anomaly, 0, sizeof(int), stream) != cudaSuccess) {
            return CUBLAS_STATUS_EXECUTION_FAILED;
          }
          const detail::StridedSource src_b{b, ldb, 0LL, n0, k0, !trans_b};
          if (detail::launch_crt_encode(
                  src_b, b_contig, reinterpret_cast<signed char*>(slab + pinned_l.off_b),
                  reinterpret_cast<int*>(slab + pinned_l.off_mu_b),
                  reinterpret_cast<int*>(slab + pinned_l.off_eb_raw),
                  reinterpret_cast<unsigned long long*>(slab + pinned_l.off_bits_b),
                  reinterpret_cast<double*>(slab + pinned_l.off_sq_b), d_anomaly, cur_n,
                  pinned_l.n_pad, cur_k, pinned_l.k_pad, 1, pinned_l.plane_stride_b, 0, s, l_budget,
                  true, stream) != cudaSuccess) {
            return CUBLAS_STATUS_EXECUTION_FAILED;
          }
          if (detail::launch_crt_esc_check(reinterpret_cast<const int*>(slab + pinned_l.off_mu_b),
                                           reinterpret_cast<const int*>(slab + pinned_l.off_eb_raw),
                                           cur_n, d_anomaly, cfg.min_effective_bits,
                                           stream) != cudaSuccess) {
            return CUBLAS_STATUS_EXECUTION_FAILED;
          }
          const double* const b_strip = trans_b ? (b + n0 * ldb + k0) : (b + k0 * ldb + n0);
          const double beta_eff = first_k ? beta : 1.0;
          if (detail::has_device_anomaly(d_anomaly, stream, cfg)) {
            detail::record_local_fallback(workspace.stats());
            const double* const a_strip = trans_a ? (a + k0 * lda) : (a + k0);
            double* const c_strip = c + n0;
            const cublasStatus_t fb_st =
                detail::fallback_dgemm_rm(handle, trans_a, trans_b, m, cur_n, cur_k, alpha, a_strip,
                                          lda, b_strip, ldb, beta_eff, c_strip, ldc);
            if (fb_st != CUBLAS_STATUS_SUCCESS) return fb_st;
            continue;
          }
          for (std::size_t m0 = 0; m0 < m; m0 += mt) {
            const std::size_t cur_m = std::min(mt, m - m0);
            detail::CrtLayout step_l = pinned_l;
            step_l.m_pad = detail::align_up(cur_m, detail::kPadAlign);
            step_l.plane_stride_a = step_l.m_pad * step_l.k_pad;
            step_l.plane_stride_c = step_l.m_pad * step_l.n_pad;
            if (cudaMemsetAsync(d_anomaly, 0, sizeof(int), stream) != cudaSuccess) {
              return CUBLAS_STATUS_EXECUTION_FAILED;
            }
            const detail::StridedSource src_a{a, lda, 0LL, m0, k0, trans_a};
            if (detail::launch_crt_encode(
                    src_a, a_contig, reinterpret_cast<signed char*>(slab + step_l.off_a),
                    reinterpret_cast<int*>(slab + step_l.off_mu_a),
                    reinterpret_cast<int*>(slab + step_l.off_ea_raw),
                    reinterpret_cast<unsigned long long*>(slab + step_l.off_bits_a),
                    reinterpret_cast<double*>(slab + step_l.off_sq_a), d_anomaly, cur_m,
                    step_l.m_pad, cur_k, step_l.k_pad, 1, step_l.plane_stride_a, 0, s, l_budget,
                    true, stream) != cudaSuccess) {
              return CUBLAS_STATUS_EXECUTION_FAILED;
            }
            if (detail::launch_crt_esc_check(reinterpret_cast<const int*>(slab + step_l.off_mu_a),
                                             reinterpret_cast<const int*>(slab + step_l.off_ea_raw),
                                             cur_m, d_anomaly, cfg.min_effective_bits,
                                             stream) != cudaSuccess) {
              return CUBLAS_STATUS_EXECUTION_FAILED;
            }
            const double* const a_tile = trans_a ? (a + k0 * lda + m0) : (a + m0 * lda + k0);
            double* const c_tile = c + m0 * ldc + n0;
            if (detail::has_device_anomaly(d_anomaly, stream, cfg)) {
              detail::record_local_fallback(workspace.stats());
              const cublasStatus_t fb_st =
                  detail::fallback_dgemm_rm(handle, trans_a, trans_b, cur_m, cur_n, cur_k, alpha,
                                            a_tile, lda, b_strip, ldb, beta_eff, c_tile, ldc);
              if (fb_st != CUBLAS_STATUS_SUCCESS) return fb_st;
              continue;
            }
            const cublasStatus_t st = detail::run_crt_int8_gemms(
                handle, reinterpret_cast<const signed char*>(slab + step_l.off_a),
                reinterpret_cast<const signed char*>(slab + step_l.off_b),
                reinterpret_cast<std::int32_t*>(slab + step_l.off_c), step_l, 1, s, false, false,
                workspace.stats());
            if (st != CUBLAS_STATUS_SUCCESS) {
              detail::record_local_fallback(workspace.stats());
              const cublasStatus_t fb_st =
                  detail::fallback_dgemm_rm(handle, trans_a, trans_b, cur_m, cur_n, cur_k, alpha,
                                            a_tile, lda, b_strip, ldb, beta_eff, c_tile, ldc);
              if (fb_st != CUBLAS_STATUS_SUCCESS) return fb_st;
              continue;
            }
            const detail::StridedDest dst_c{c, ldc, 0LL, m0, n0};
            const unsigned gx = static_cast<unsigned>((cur_n + 31) / 32);
            const unsigned gy =
                static_cast<unsigned>(std::min<std::size_t>((cur_m + 7) / 8, 65535));
            detail::k_crt_reconstruct_all<detail::StridedDest>
                <<<dim3(gx, gy, 1U), dim3(32, 8), 0, stream>>>(
                    reinterpret_cast<const std::int32_t*>(slab + step_l.off_c),
                    step_l.plane_stride_c, reinterpret_cast<const int*>(slab + step_l.off_mu_a),
                    reinterpret_cast<const int*>(slab + step_l.off_mu_b), dst_c, cur_m,
                    step_l.m_pad, cur_n, step_l.n_pad, 1, false, false, tbl, alpha, beta, first_k);
            if (cudaGetLastError() != cudaSuccess) return CUBLAS_STATUS_EXECUTION_FAILED;
          }
        }
      }
    }
  } else {
    // Single-tile Mode 1 OR bounded-workspace Mode 2 (compute-and-discard waves).
    for (std::size_t k0 = 0; k0 < k; k0 += kt) {
      const std::size_t cur_k = std::min(kt, k - k0);
      const bool first_k = (k0 == 0);
      const double beta_eff = first_k ? beta : 1.0;
      for (std::size_t m0 = 0; m0 < m; m0 += mt) {
        const std::size_t cur_m = std::min(mt, m - m0);
        for (std::size_t n0 = 0; n0 < n; n0 += nt) {
          const std::size_t cur_n = std::min(nt, n - n0);
          const auto step_l =
              detail::compute_crt_layout(cur_m, cur_n, cur_k, 1, s, wave, false, false);
          const detail::StridedSource src_a{a, lda, 0LL, m0, k0, trans_a};
          const detail::StridedSource src_b{b, ldb, 0LL, n0, k0, !trans_b};
          const detail::StridedDest dst_c{c, ldc, 0LL, m0, n0};
          const cublasStatus_t st = detail::execute_crt_tile(
              handle, stream, slab, step_l, tbl, cfg, src_a, a_contig, src_b, b_contig, dst_c,
              cur_m, cur_n, cur_k, 1, false, false, alpha, beta, first_k,
              /*allow_anomaly_fallback=*/true, workspace.stats());
          if (st != CUBLAS_STATUS_SUCCESS) {
            detail::record_local_fallback(workspace.stats());
            const double* const a_tile = trans_a ? (a + k0 * lda + m0) : (a + m0 * lda + k0);
            const double* const b_tile = trans_b ? (b + n0 * ldb + k0) : (b + k0 * ldb + n0);
            double* const c_tile = c + m0 * ldc + n0;
            const cublasStatus_t fb_st =
                detail::fallback_dgemm_rm(handle, trans_a, trans_b, cur_m, cur_n, cur_k, alpha,
                                          a_tile, lda, b_tile, ldb, beta_eff, c_tile, ldc);
            if (fb_st != CUBLAS_STATUS_SUCCESS) return fb_st;
            continue;
          }
        }
      }
    }
  }

  ++workspace.stats().calls;
  ++workspace.stats().crt_calls;
  workspace.stats().emulated_flops += 2ULL * static_cast<std::uint64_t>(m) *
                                      static_cast<std::uint64_t>(n) * static_cast<std::uint64_t>(k);
  return CUBLAS_STATUS_SUCCESS;
}

/** Row-major strided-batched FP64 GEMM accelerated via Ozaki-II CRT. */
inline cublasStatus_t dgemm_strided_batched_rm(
    cublasHandle_t handle, cudaStream_t stream, ozaki::Workspace& workspace,
    const ozaki::Config& cfg, bool trans_a, bool trans_b, std::size_t m, std::size_t n,
    std::size_t k, double alpha, const double* a, std::size_t lda, long long stride_a,
    const double* b, std::size_t ldb, long long stride_b, double beta, double* c, std::size_t ldc,
    long long stride_c, std::size_t batch) noexcept {
  if (m == 0 || n == 0 || k == 0 || batch == 0) return CUBLAS_STATUS_SUCCESS;
  if (batch == 1) {
    return dgemm_rm(handle, stream, workspace, cfg, trans_a, trans_b, m, n, k, alpha, a, lda, b,
                    ldb, beta, c, ldc);
  }
  if (!std::isfinite(alpha) || !std::isfinite(beta) || alpha == 0.0 ||
      cfg.crt_moduli < kMinModuli || cfg.crt_moduli > kMaxModuli ||
      !ozaki::should_use_ozaki_batched(cfg, m, n, k, batch)) {
    ++workspace.stats().fallback_calls;
    return detail::fallback_dgemm_strided_rm(handle, trans_a, trans_b, m, n, k, alpha, a, lda,
                                             stride_a, b, ldb, stride_b, beta, c, ldc, stride_c,
                                             batch);
  }

  const CrtTable& tbl = table_for_moduli(cfg.crt_moduli);
  const int s = tbl.s;
  const bool bcast_a = (stride_a == 0);
  const bool bcast_b = (stride_b == 0);
  const std::size_t max_k = std::min<std::size_t>(cfg.max_k_tile, kHardMaxKTile);
  const auto ideal = detail::compute_crt_layout(
      m, n, std::min(k, max_k), std::min<std::size_t>(batch, 65535), s, s, bcast_a, bcast_b);
  const std::size_t req_bytes = std::min(ideal.total_bytes, cfg.max_workspace_bytes);
  std::size_t cap = 0;
  std::byte* slab = workspace.acquire(req_bytes, cfg.max_workspace_bytes, &cap);
  if (slab == nullptr || cap == 0) {
    ++workspace.stats().fallback_calls;
    return detail::fallback_dgemm_strided_rm(handle, trans_a, trans_b, m, n, k, alpha, a, lda,
                                             stride_a, b, ldb, stride_b, beta, c, ldc, stride_c,
                                             batch);
  }

  std::size_t chunk = std::min<std::size_t>(batch, 65535);
  std::size_t kt = std::min(k, max_k);
  int wave = s;
  if (!detail::plan_batched_crt_tiles(m, n, k, batch, max_k, s, bcast_a, bcast_b, cap, chunk, kt,
                                      wave)) {
    ++workspace.stats().fallback_calls;
    return detail::fallback_dgemm_strided_rm(handle, trans_a, trans_b, m, n, k, alpha, a, lda,
                                             stride_a, b, ldb, stride_b, beta, c, ldc, stride_c,
                                             batch);
  }

  const bool a_contig = !trans_a;
  const bool b_contig = trans_b;

  for (std::size_t k0 = 0; k0 < k; k0 += kt) {
    const std::size_t cur_k = std::min(kt, k - k0);
    const bool first_k = (k0 == 0);
    const double beta_eff = first_k ? beta : 1.0;
    for (std::size_t b0 = 0; b0 < batch; b0 += chunk) {
      const std::size_t cur_chunk = std::min(chunk, batch - b0);
      const auto step_l =
          detail::compute_crt_layout(m, n, cur_k, cur_chunk, s, wave, bcast_a, bcast_b);
      const double* const a_base = bcast_a ? a : (a + static_cast<std::ptrdiff_t>(b0) * stride_a);
      const double* const b_base = bcast_b ? b : (b + static_cast<std::ptrdiff_t>(b0) * stride_b);
      double* const c_tile = c + static_cast<std::ptrdiff_t>(b0) * stride_c;
      const detail::StridedSource src_a{a_base, lda, bcast_a ? 0LL : stride_a, 0, k0, trans_a};
      const detail::StridedSource src_b{b_base, ldb, bcast_b ? 0LL : stride_b, 0, k0, !trans_b};
      const detail::StridedDest dst_c{c_tile, ldc, stride_c, 0, 0};
      const cublasStatus_t st = detail::execute_crt_tile(
          handle, stream, slab, step_l, tbl, cfg, src_a, a_contig, src_b, b_contig, dst_c, m, n,
          cur_k, cur_chunk, bcast_a, bcast_b, alpha, beta, first_k,
          /*allow_anomaly_fallback=*/true, workspace.stats());
      if (st != CUBLAS_STATUS_SUCCESS) {
        detail::record_local_fallback(workspace.stats());
        const double* const a_tile = trans_a ? (a_base + k0 * lda) : (a_base + k0);
        const double* const b_tile = trans_b ? (b_base + k0) : (b_base + k0 * ldb);
        const cublasStatus_t fb_st = detail::fallback_dgemm_strided_rm(
            handle, trans_a, trans_b, m, n, cur_k, alpha, a_tile, lda, bcast_a ? 0LL : stride_a,
            b_tile, ldb, bcast_b ? 0LL : stride_b, beta_eff, c_tile, ldc, stride_c, cur_chunk);
        if (fb_st != CUBLAS_STATUS_SUCCESS) return fb_st;
        continue;
      }
    }
  }

  ++workspace.stats().calls;
  ++workspace.stats().batched_calls;
  ++workspace.stats().crt_calls;
  workspace.stats().emulated_flops += 2ULL * static_cast<std::uint64_t>(batch) *
                                      static_cast<std::uint64_t>(m) *
                                      static_cast<std::uint64_t>(n) * static_cast<std::uint64_t>(k);
  return CUBLAS_STATUS_SUCCESS;
}

/** Column-major pointer-array batched FP64 GEMM accelerated via Ozaki-II CRT. */
inline cublasStatus_t dgemm_ptr_batched_cm(cublasHandle_t handle, cudaStream_t stream,
                                           ozaki::Workspace& workspace, const ozaki::Config& cfg,
                                           cublasOperation_t op_a, cublasOperation_t op_b,
                                           std::size_t m_cm, std::size_t n_cm, std::size_t k_cm,
                                           double alpha, const double* const* a_array,
                                           std::size_t lda, const double* const* b_array,
                                           std::size_t ldb, double beta, double* const* c_array,
                                           std::size_t ldc, std::size_t batch) noexcept {
  if (m_cm == 0 || n_cm == 0 || k_cm == 0 || batch == 0) return CUBLAS_STATUS_SUCCESS;
  const std::size_t m = n_cm;
  const std::size_t n = m_cm;
  const std::size_t k = k_cm;
  if (!std::isfinite(alpha) || !std::isfinite(beta) || alpha == 0.0 || !cfg.enable_ptr_batched ||
      cfg.crt_moduli < kMinModuli || cfg.crt_moduli > kMaxModuli ||
      !ozaki::should_use_ozaki_batched(cfg, m, n, k, batch)) {
    ++workspace.stats().fallback_calls;
    return detail::fallback_dgemm_ptr_cm(handle, op_a, op_b, m_cm, n_cm, k_cm, alpha, a_array, lda,
                                         b_array, ldb, beta, c_array, ldc, batch);
  }

  const CrtTable& tbl = table_for_moduli(cfg.crt_moduli);
  const int s = tbl.s;
  const std::size_t max_k = std::min<std::size_t>(cfg.max_k_tile, kHardMaxKTile);
  const auto ideal = detail::compute_crt_layout(
      m, n, std::min(k, max_k), std::min<std::size_t>(batch, 65535), s, s, false, false);
  const std::size_t req_bytes = std::min(ideal.total_bytes, cfg.max_workspace_bytes);
  std::size_t cap = 0;
  std::byte* slab = workspace.acquire(req_bytes, cfg.max_workspace_bytes, &cap);
  if (slab == nullptr || cap == 0) {
    ++workspace.stats().fallback_calls;
    return detail::fallback_dgemm_ptr_cm(handle, op_a, op_b, m_cm, n_cm, k_cm, alpha, a_array, lda,
                                         b_array, ldb, beta, c_array, ldc, batch);
  }

  std::size_t chunk = std::min<std::size_t>(batch, 65535);
  std::size_t kt = std::min(k, max_k);
  int wave = s;
  if (!detail::plan_batched_crt_tiles(m, n, k, batch, max_k, s, false, false, cap, chunk, kt,
                                      wave)) {
    ++workspace.stats().fallback_calls;
    return detail::fallback_dgemm_ptr_cm(handle, op_a, op_b, m_cm, n_cm, k_cm, alpha, a_array, lda,
                                         b_array, ldb, beta, c_array, ldc, batch);
  }

  const bool trans_left_rm = (op_b == CUBLAS_OP_T);
  const bool trans_right_rm = (op_a == CUBLAS_OP_T);
  const bool left_contig = !trans_left_rm;
  const bool right_contig = trans_right_rm;

  for (std::size_t k0 = 0; k0 < k; k0 += kt) {
    const std::size_t cur_k = std::min(kt, k - k0);
    const bool first_k = (k0 == 0);
    const double beta_eff = first_k ? beta : 1.0;
    for (std::size_t b0 = 0; b0 < batch; b0 += chunk) {
      const std::size_t cur_chunk = std::min(chunk, batch - b0);
      const auto step_l = detail::compute_crt_layout(m, n, cur_k, cur_chunk, s, wave, false, false);
      const detail::PtrArraySource src_left{b_array + b0, ldb, 0, k0, trans_left_rm};
      const detail::PtrArraySource src_right{a_array + b0, lda, 0, k0, !trans_right_rm};
      const detail::PtrArrayDest dst_c{c_array + b0, ldc, 0, 0};
      const cublasStatus_t st = detail::execute_crt_tile(
          handle, stream, slab, step_l, tbl, cfg, src_left, left_contig, src_right, right_contig,
          dst_c, m, n, cur_k, cur_chunk, false, false, alpha, beta, first_k,
          /*allow_anomaly_fallback=*/true, workspace.stats());
      if (st != CUBLAS_STATUS_SUCCESS) {
        detail::record_local_fallback(workspace.stats());
        const double* const* a_sub = a_array + b0;
        const double* const* b_sub = b_array + b0;
        if (k0 > 0) {
          const std::size_t ptr_bytes = cur_chunk * sizeof(const double*);
          if (2 * ptr_bytes > cap) return st;
          auto** const a_off = reinterpret_cast<const double**>(slab);
          auto** const b_off = reinterpret_cast<const double**>(
              slab + detail::align_up(ptr_bytes, detail::kSlabAlign));
          const unsigned blks = static_cast<unsigned>((cur_chunk + 255) / 256);
          const std::ptrdiff_t a_elem_off =
              static_cast<std::ptrdiff_t>(k0) *
              static_cast<std::ptrdiff_t>(op_a == CUBLAS_OP_N ? lda : 1);
          const std::ptrdiff_t b_elem_off =
              static_cast<std::ptrdiff_t>(k0) *
              static_cast<std::ptrdiff_t>(op_b == CUBLAS_OP_N ? 1 : ldb);
          detail::k_offset_ptr_array<<<blks, 256, 0, stream>>>(a_array + b0, a_off, cur_chunk,
                                                               a_elem_off);
          detail::k_offset_ptr_array<<<blks, 256, 0, stream>>>(b_array + b0, b_off, cur_chunk,
                                                               b_elem_off);
          if (cudaGetLastError() != cudaSuccess) return CUBLAS_STATUS_EXECUTION_FAILED;
          a_sub = a_off;
          b_sub = b_off;
        }
        const cublasStatus_t fb_st =
            detail::fallback_dgemm_ptr_cm(handle, op_a, op_b, m_cm, n_cm, cur_k, alpha, a_sub, lda,
                                          b_sub, ldb, beta_eff, c_array + b0, ldc, cur_chunk);
        if (fb_st != CUBLAS_STATUS_SUCCESS) return fb_st;
        continue;
      }
    }
  }

  ++workspace.stats().calls;
  ++workspace.stats().batched_calls;
  ++workspace.stats().crt_calls;
  workspace.stats().emulated_flops += 2ULL * static_cast<std::uint64_t>(batch) *
                                      static_cast<std::uint64_t>(m) *
                                      static_cast<std::uint64_t>(n) * static_cast<std::uint64_t>(k);
  return CUBLAS_STATUS_SUCCESS;
}

/** Heterogeneous grouped row-major FP64 GEMM accelerated via Ozaki-II CRT. */
inline cublasStatus_t dgemm_grouped_rm(
    cublasHandle_t handle, cudaStream_t stream, ozaki::Workspace& workspace,
    const ozaki::Config& cfg, bool trans_a, bool trans_b, const ozaki::GroupedGemmDesc* d_descs,
    const ozaki::GroupedGemmDesc* h_descs, std::size_t count, std::size_t max_m, std::size_t max_n,
    std::size_t max_k, std::uint64_t total_macs, double alpha, double beta) noexcept {
  if (count == 0 || max_m == 0 || max_n == 0 || max_k == 0) return CUBLAS_STATUS_SUCCESS;
  if (d_descs == nullptr || !std::isfinite(alpha) || !std::isfinite(beta) || alpha == 0.0 ||
      cfg.crt_moduli < kMinModuli || cfg.crt_moduli > kMaxModuli ||
      !ozaki::should_use_ozaki_grouped(cfg, max_m, max_n, max_k, count, total_macs)) {
    ++workspace.stats().fallback_calls;
    return detail::fallback_dgemm_grouped_rm(handle, trans_a, trans_b, h_descs, count, alpha, beta);
  }

  const CrtTable& tbl = table_for_moduli(cfg.crt_moduli);
  const int s = tbl.s;
  const std::size_t k_cap = std::min<std::size_t>(cfg.max_k_tile, kHardMaxKTile);
  const auto ideal =
      detail::compute_crt_layout(max_m, max_n, std::min(max_k, k_cap),
                                 std::min<std::size_t>(count, 65535), s, s, false, false);
  const std::size_t req_bytes = std::min(ideal.total_bytes, cfg.max_workspace_bytes);
  std::size_t cap = 0;
  std::byte* slab = workspace.acquire(req_bytes, cfg.max_workspace_bytes, &cap);
  if (slab == nullptr || cap == 0) {
    ++workspace.stats().fallback_calls;
    return detail::fallback_dgemm_grouped_rm(handle, trans_a, trans_b, h_descs, count, alpha, beta);
  }

  std::size_t chunk = std::min<std::size_t>(count, 65535);
  std::size_t kt = std::min(max_k, k_cap);
  int wave = s;
  if (!detail::plan_batched_crt_tiles(max_m, max_n, max_k, count, k_cap, s, false, false, cap,
                                      chunk, kt, wave)) {
    ++workspace.stats().fallback_calls;
    return detail::fallback_dgemm_grouped_rm(handle, trans_a, trans_b, h_descs, count, alpha, beta);
  }

  const bool a_contig = !trans_a;
  const bool b_contig = trans_b;

  for (std::size_t k0 = 0; k0 < max_k; k0 += kt) {
    const std::size_t cur_k = std::min(kt, max_k - k0);
    const bool first_k = (k0 == 0);
    const double beta_eff = first_k ? beta : 1.0;
    for (std::size_t b0 = 0; b0 < count; b0 += chunk) {
      const std::size_t cur_chunk = std::min(chunk, count - b0);
      const auto step_l =
          detail::compute_crt_layout(max_m, max_n, cur_k, cur_chunk, s, wave, false, false);
      const detail::GroupedSource src_a{d_descs + b0, k0, trans_a, /*is_b=*/false};
      const detail::GroupedSource src_b{d_descs + b0, k0, !trans_b, /*is_b=*/true};
      const detail::GroupedDest dst_c{d_descs + b0};
      const cublasStatus_t st = detail::execute_crt_tile(
          handle, stream, slab, step_l, tbl, cfg, src_a, a_contig, src_b, b_contig, dst_c, max_m,
          max_n, cur_k, cur_chunk, false, false, alpha, beta, first_k,
          /*allow_anomaly_fallback=*/(h_descs != nullptr), workspace.stats());
      if (st != CUBLAS_STATUS_SUCCESS) {
        if (h_descs == nullptr) return st;
        detail::record_local_fallback(workspace.stats());
        for (std::size_t idx = b0; idx < b0 + cur_chunk; ++idx) {
          const auto& d = h_descs[idx];
          if (d.m == 0 || d.n == 0 || d.k == 0) continue;
          if (k0 >= d.k) continue;
          const std::size_t dk = std::min(cur_k, d.k - k0);
          const double* const a_tile = trans_a ? (d.a + k0 * d.lda) : (d.a + k0);
          const double* const b_tile = trans_b ? (d.b + k0) : (d.b + k0 * d.ldb);
          const cublasStatus_t fb_st =
              detail::fallback_dgemm_rm(handle, trans_a, trans_b, d.m, d.n, dk, alpha, a_tile,
                                        d.lda, b_tile, d.ldb, beta_eff, d.c, d.ldc);
          if (fb_st != CUBLAS_STATUS_SUCCESS) return fb_st;
        }
        continue;
      }
    }
  }

  ++workspace.stats().calls;
  ++workspace.stats().batched_calls;
  ++workspace.stats().grouped_calls;
  ++workspace.stats().crt_calls;
  workspace.stats().emulated_flops += 2ULL * total_macs;
  return CUBLAS_STATUS_SUCCESS;
}

// ============================================================================
// OzII-RescaleBE Chained Mode-Products ("You Only Convert Twice", arXiv:2610.05059)
//   1) 2-mode: Y = alpha * (A * X * B^T) + beta * Y
//   2) 3-mode: Y = alpha * (X x1 A x2 B x3 C) + beta * Y
// ============================================================================

namespace detail {

/** Single-block scalar Frobenius-norm scale computation per batch tensor (`rows * cols <= 16384`).
 *  Grid: `(batch)`, Block: `256`. */
static __global__ void k_crt_tensor_scalar_stats_small(
    const double* __restrict__ x_base, std::size_t rows, std::size_t cols, std::size_t ldx,
    long long stride_x, int* __restrict__ mu_x_out, int* __restrict__ e_x_out,
    int* __restrict__ anomaly_flag, std::size_t batch, double l_budget) {
  const std::size_t b = blockIdx.x;
  if (b >= batch) return;

  const unsigned tid = threadIdx.x;
  const unsigned lane = tid & 31U;
  const unsigned warp = tid >> 5;
  const double* const x_mat = x_base + static_cast<std::ptrdiff_t>(b) * stride_x;
  const std::size_t total = rows * cols;

  __shared__ double s_val[8];
  __shared__ int s_bad[8];
  __shared__ int s_e;

  double lmax = 0.0;
  int lbad = 0;
  for (std::size_t idx = tid; idx < total; idx += 256) {
    const std::size_t r = idx / cols;
    const std::size_t c = idx - r * cols;
    const double v = x_mat[r * ldx + c];
    if (!isfinite(v)) {
      lbad = 1;
    } else {
      lmax = fmax(lmax, fabs(v));
    }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    lmax = fmax(lmax, __shfl_xor_sync(0xffffffffU, lmax, off));
    lbad |= __shfl_xor_sync(0xffffffffU, lbad, off);
  }
  if (lane == 0) {
    s_val[warp] = lmax;
    s_bad[warp] = lbad;
  }
  __syncthreads();

  if (tid == 0) {
    double gmax = 0.0;
    int gbad = 0;
    for (int w = 0; w < 8; ++w) {
      gmax = fmax(gmax, s_val[w]);
      gbad |= s_bad[w];
    }
    if (gbad != 0) {
      s_e = kNonFiniteExp;
      mu_x_out[b] = kNonFiniteExp;
      e_x_out[b] = kNonFiniteExp;
      if (anomaly_flag != nullptr) atomicOr(anomaly_flag, 1);
    } else if (gmax == 0.0) {
      s_e = kZeroExp;
      mu_x_out[b] = kZeroExp;
      e_x_out[b] = kZeroExp;
    } else {
      const int e = ilogb(gmax);
      s_e = e;
      e_x_out[b] = e;
      if ((e > kExtremeExpLimit || e < -kExtremeExpLimit) && anomaly_flag != nullptr) {
        atomicOr(anomaly_flag, 2);
      }
    }
  }
  __syncthreads();

  const int e = s_e;
  if (e == kZeroExp || e == kNonFiniteExp) return;

  bool fast_inv = false;
  const double inv_scale = make_inv_pow2_scale(e, fast_inv);
  double lsq = 0.0;
  for (std::size_t idx = tid; idx < total; idx += 256) {
    const std::size_t r = idx / cols;
    const std::size_t c = idx - r * cols;
    const double u = scale_extract_pow2(x_mat[r * ldx + c], e, fast_inv, inv_scale);
    lsq = __fma_rn(u, u, lsq);
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    lsq += __shfl_xor_sync(0xffffffffU, lsq, off);
  }
  if (lane == 0) s_val[warp] = lsq;
  __syncthreads();

  if (tid == 0) {
    double gsq = 0.0;
    for (int w = 0; w < 8; ++w) gsq += s_val[w];
    const int phi = static_cast<int>(floor(log2(l_budget / sqrt(gsq))));
    mu_x_out[b] = phi - e;
  }
}

/** Multi-block scalar tensor max-abs pass for large tensors (`rows * cols > 16384`).
 *  Grid: `(blocks_per_batch, batch)`, Block: `256`. */
static __global__ void k_crt_tensor_scalar_max_large(const double* __restrict__ x_base,
                                                     std::size_t rows, std::size_t cols,
                                                     std::size_t ldx, long long stride_x,
                                                     unsigned long long* __restrict__ max_bits,
                                                     std::size_t batch) {
  const std::size_t b = blockIdx.y;
  if (b >= batch) return;

  const unsigned tid = threadIdx.x;
  const unsigned lane = tid & 31U;
  const unsigned warp = tid >> 5;
  const double* const x_mat = x_base + static_cast<std::ptrdiff_t>(b) * stride_x;
  const std::size_t total = rows * cols;
  const std::size_t stride = static_cast<std::size_t>(gridDim.x) * 256;

  __shared__ unsigned long long s_bits[8];
  unsigned long long lbits = 0ULL;
  for (std::size_t idx = static_cast<std::size_t>(blockIdx.x) * 256 + tid; idx < total;
       idx += stride) {
    const std::size_t r = idx / cols;
    const std::size_t c = idx - r * cols;
    const unsigned long long cand = encode_abs_bits(x_mat[r * ldx + c]);
    if (cand > lbits) lbits = cand;
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const unsigned long long other = __shfl_xor_sync(0xffffffffU, lbits, off);
    if (other > lbits) lbits = other;
  }
  if (lane == 0) s_bits[warp] = lbits;
  __syncthreads();

  if (tid == 0) {
    unsigned long long mx = s_bits[0];
    for (int w = 1; w < 8; ++w) {
      if (s_bits[w] > mx) mx = s_bits[w];
    }
    if (mx != 0ULL) atomicMax(&max_bits[b], mx);
  }
}

/** Multi-block scalar tensor scaled sum-of-squares pass for large tensors. */
static __global__ void k_crt_tensor_scalar_sumsq_large(const double* __restrict__ x_base,
                                                       std::size_t rows, std::size_t cols,
                                                       std::size_t ldx, long long stride_x,
                                                       const int* __restrict__ e_x_in,
                                                       double* __restrict__ sq_out,
                                                       std::size_t batch) {
  const std::size_t b = blockIdx.y;
  if (b >= batch) return;
  const int e = e_x_in[b];
  if (e == kZeroExp || e == kNonFiniteExp) return;

  const unsigned tid = threadIdx.x;
  const unsigned lane = tid & 31U;
  const unsigned warp = tid >> 5;
  const double* const x_mat = x_base + static_cast<std::ptrdiff_t>(b) * stride_x;
  const std::size_t total = rows * cols;
  const std::size_t stride = static_cast<std::size_t>(gridDim.x) * 256;

  bool fast_inv = false;
  const double inv_scale = make_inv_pow2_scale(e, fast_inv);

  __shared__ double s_sq[8];
  double lsq = 0.0;
  for (std::size_t idx = static_cast<std::size_t>(blockIdx.x) * 256 + tid; idx < total;
       idx += stride) {
    const std::size_t r = idx / cols;
    const std::size_t c = idx - r * cols;
    const double u = scale_extract_pow2(x_mat[r * ldx + c], e, fast_inv, inv_scale);
    lsq = __fma_rn(u, u, lsq);
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    lsq += __shfl_xor_sync(0xffffffffU, lsq, off);
  }
  if (lane == 0) s_sq[warp] = lsq;
  __syncthreads();

  if (tid == 0) {
    double gsq = 0.0;
    for (int w = 0; w < 8; ++w) gsq += s_sq[w];
    if (gsq > 0.0) atomicAdd(&sq_out[b], gsq);
  }
}

/** Bank-conflict-free 32x32 transpose + scalar-scaled CRT INT8 encode for 2-mode `X[k1, k2]` ->
 *  `X_rns_T[s, b, k2p, k1p]`.
 *  Grid: `(ceil(k2p/32), ceil(k1p/32), batch)`, Block: `(32, 8)`. */
static __global__ void k_crt_encode_scalar_transpose_32x32(
    const double* __restrict__ x_base, std::size_t k1, std::size_t k2, std::size_t ldx,
    long long stride_x, const int* __restrict__ mu_x, const int* __restrict__ e_x,
    signed char* __restrict__ dst, std::size_t k1p, std::size_t k2p, std::size_t batch,
    std::size_t plane_stride, int s) {
  const std::size_t b = blockIdx.z;
  if (b >= batch) return;
  const double* const mat = x_base + static_cast<std::ptrdiff_t>(b) * stride_x;

  __shared__ double tile[32][33];
  const std::size_t tx = threadIdx.x;
  const std::size_t ty = threadIdx.y;
  const std::size_t k2_base = static_cast<std::size_t>(blockIdx.x) * 32;
  const std::size_t k1_base = static_cast<std::size_t>(blockIdx.y) * 32;

  for (std::size_t step = 0; step < 32; step += 8) {
    const std::size_t j1 = k1_base + ty + step;
    const std::size_t j2 = k2_base + tx;
    double v = 0.0;
    if (j1 < k1 && j2 < k2) v = mat[j1 * ldx + j2];
    tile[ty + step][tx] = v;
  }
  __syncthreads();

  const std::size_t out_j1 = k1_base + tx;
  if (out_j1 >= k1p) return;

  const int mu = mu_x[b];
  const int e = e_x[b];
  const bool valid_scale =
      (mu != kZeroExp && mu != kNonFiniteExp && e != kZeroExp && e != kNonFiniteExp);
  const int phi = valid_scale ? (mu + e) : 0;
  bool fast_inv = false;
  const double inv_scale = valid_scale ? make_inv_pow2_scale(e, fast_inv) : 0.0;
  bool fast_phi = false;
  const double phi_scale = valid_scale ? make_pos_pow2_scale(phi, fast_phi) : 0.0;

  for (std::size_t step = 0; step < 32; step += 8) {
    const std::size_t out_j2 = k2_base + ty + step;
    if (out_j2 >= k2p) continue;
    const std::size_t cell = (b * k2p + out_j2) * k1p + out_j1;
    if (!valid_scale || out_j1 >= k1 || out_j2 >= k2) {
      for (int p = 0; p < s; ++p) dst[static_cast<std::size_t>(p) * plane_stride + cell] = 0;
    } else {
      const double u = scale_extract_pow2(tile[tx][ty + step], e, fast_inv, inv_scale);
      const std::int64_t q = __double2ll_rn(scale_phi_pow2(u, phi, fast_phi, phi_scale));
      for (int p = 0; p < s; ++p) {
        dst[static_cast<std::size_t>(p) * plane_stride + cell] = d_centered_mod_i64(q, p);
      }
    }
  }
}

/** Coalesced direct scalar-scaled CRT INT8 encode for 3-mode `X[rows, cols]` ->
 *  `X_rns[s, b, rows_pad, cols_pad]`.
 *  Grid: `(ceil(cols_pad/32), min(ceil(rows_pad/8), 65535), batch)`, Block: `(32, 8)`. */
static __global__ void k_crt_encode_scalar_direct(
    const double* __restrict__ x_base, std::size_t rows, std::size_t cols, long long stride_x,
    const int* __restrict__ mu_x, const int* __restrict__ e_x, signed char* __restrict__ dst,
    std::size_t rows_pad, std::size_t cols_pad, std::size_t batch, std::size_t plane_stride,
    int s) {
  const std::size_t b = blockIdx.z;
  const std::size_t col = static_cast<std::size_t>(blockIdx.x) * 32 + threadIdx.x;
  if (b >= batch || col >= cols_pad) return;

  const double* const x_mat = x_base + static_cast<std::ptrdiff_t>(b) * stride_x;
  const int mu = mu_x[b];
  const int e = e_x[b];
  const bool valid_scale =
      (mu != kZeroExp && mu != kNonFiniteExp && e != kZeroExp && e != kNonFiniteExp);
  const int phi = valid_scale ? (mu + e) : 0;
  bool fast_inv = false;
  const double inv_scale = valid_scale ? make_inv_pow2_scale(e, fast_inv) : 0.0;
  bool fast_phi = false;
  const double phi_scale = valid_scale ? make_pos_pow2_scale(phi, fast_phi) : 0.0;

  const std::size_t r_step = static_cast<std::size_t>(gridDim.y) * 8;
  for (std::size_t r = static_cast<std::size_t>(blockIdx.y) * 8 + threadIdx.y; r < rows_pad;
       r += r_step) {
    const std::size_t cell = (b * rows_pad + r) * cols_pad + col;
    if (!valid_scale || r >= rows || col >= cols) {
      for (int p = 0; p < s; ++p) dst[static_cast<std::size_t>(p) * plane_stride + cell] = 0;
    } else {
      const double u = scale_extract_pow2(x_mat[r * cols + col], e, fast_inv, inv_scale);
      const std::int64_t q = __double2ll_rn(scale_phi_pow2(u, phi, fast_phi, phi_scale));
      for (int p = 0; p < s; ++p) {
        dst[static_cast<std::size_t>(p) * plane_stride + cell] = d_centered_mod_i64(q, p);
      }
    }
  }
}

inline cudaError_t launch_scalar_tensor_stats(const double* x_base, std::size_t rows,
                                              std::size_t cols, std::size_t ldx, long long stride_x,
                                              int* mu_x, int* e_x, unsigned long long* bits_x,
                                              double* sq_x, int* anomaly_flag, std::size_t batch,
                                              double l_budget, cudaStream_t stream) noexcept {
  const std::size_t total = rows * cols;
  if (total <= 16384) {
    k_crt_tensor_scalar_stats_small<<<static_cast<unsigned>(batch), 256, 0, stream>>>(
        x_base, rows, cols, ldx, stride_x, mu_x, e_x, anomaly_flag, batch, l_budget);
    return cudaGetLastError();
  }
  cudaError_t err = cudaMemsetAsync(bits_x, 0, batch * sizeof(unsigned long long), stream);
  if (err != cudaSuccess) return err;
  err = cudaMemsetAsync(sq_x, 0, batch * sizeof(double), stream);
  if (err != cudaSuccess) return err;

  const unsigned blocks =
      static_cast<unsigned>(std::clamp<std::size_t>((total + 1023) / 1024, 1, 64));
  k_crt_tensor_scalar_max_large<<<dim3(blocks, static_cast<unsigned>(batch)), 256, 0, stream>>>(
      x_base, rows, cols, ldx, stride_x, bits_x, batch);
  if ((err = cudaGetLastError()) != cudaSuccess) return err;

  const unsigned exp_blocks = static_cast<unsigned>((batch + 255) / 256);
  k_crt_bits_to_raw_exp<<<exp_blocks, 256, 0, stream>>>(bits_x, e_x, anomaly_flag, batch);
  if ((err = cudaGetLastError()) != cudaSuccess) return err;

  k_crt_tensor_scalar_sumsq_large<<<dim3(blocks, static_cast<unsigned>(batch)), 256, 0, stream>>>(
      x_base, rows, cols, ldx, stride_x, e_x, sq_x, batch);
  if ((err = cudaGetLastError()) != cudaSuccess) return err;

  k_crt_finalize_col_scales<<<exp_blocks, 256, 0, stream>>>(e_x, sq_x, mu_x, batch, l_budget);
  return cudaGetLastError();
}

/** 2-mode RescaleBE transition: `Z_i32[s, b, m1p, k2p] -> Z_rns[s, b, m1p, k2p]` (zero FP64!).
 *  Grid: `(ceil(k2p/32), min(ceil(m1p/8), 65535), batch)`, Block: `(32, 8)`. */
static __global__ void k_rescale_be_2d(const std::int32_t* __restrict__ z_i32,
                                       signed char* __restrict__ z_rns,
                                       const int* __restrict__ mu_a, const int* __restrict__ mu_x,
                                       std::size_t m1, std::size_t m1p, std::size_t k2,
                                       std::size_t k2p, std::size_t batch, bool bcast_a,
                                       std::size_t plane_stride, RescaleBeTable rtbl) {
  const std::size_t b = blockIdx.z;
  const std::size_t j = static_cast<std::size_t>(blockIdx.x) * 32 + threadIdx.x;
  if (b >= batch || j >= k2p) return;

  const int mx = mu_x[b];
  const std::size_t a_base = (bcast_a ? 0 : b) * m1;
  const std::size_t i_step = static_cast<std::size_t>(gridDim.y) * 8;

  for (std::size_t i = static_cast<std::size_t>(blockIdx.y) * 8 + threadIdx.y; i < m1p;
       i += i_step) {
    const std::size_t cell = (b * m1p + i) * k2p + j;
    const bool active = (i < m1 && j < k2 && mx != kZeroExp && mx != kNonFiniteExp &&
                         mu_a[a_base + i] != kZeroExp && mu_a[a_base + i] != kNonFiniteExp);
    if (!active) {
      for (int p = 0; p < rtbl.s; ++p) z_rns[static_cast<std::size_t>(p) * plane_stride + cell] = 0;
      continue;
    }
    signed char out_i8[kMaxModuli];
    (void)rescale_be_step(z_i32, plane_stride, cell, rtbl, out_i8);
    for (int p = 0; p < rtbl.s; ++p) {
      z_rns[static_cast<std::size_t>(p) * plane_stride + cell] = out_i8[p];
    }
  }
}

/** Final 2-mode 128-bit CRT reconstruction with normalized double-double P factor.
 *  Grid: `(ceil(m2/32), min(ceil(m1/8), 65535), batch)`, Block: `(32, 8)`. */
static __global__ void k_crt_reconstruct_mode2(
    const std::int32_t* __restrict__ y_i32, std::size_t plane_stride, const int* __restrict__ mu_a,
    const int* __restrict__ mu_b, const int* __restrict__ mu_x, double* __restrict__ y_base,
    std::size_t m1, std::size_t m1p, std::size_t m2, std::size_t m2p, std::size_t ldy,
    long long stride_y, std::size_t batch, bool bcast_a, bool bcast_b, CrtTable tbl,
    RescaleBeTable rtbl, double alpha, double beta) {
  const std::size_t b = blockIdx.z;
  const std::size_t j = static_cast<std::size_t>(blockIdx.x) * 32 + threadIdx.x;
  if (b >= batch || j >= m2) return;

  const int mx = mu_x[b];
  const int mb = mu_b[(bcast_b ? 0 : b) * m2 + j];
  double* const y_mat = y_base + static_cast<std::ptrdiff_t>(b) * stride_y;
  const std::size_t a_base = (bcast_a ? 0 : b) * m1;
  const std::size_t i_step = static_cast<std::size_t>(gridDim.y) * 8;

  for (std::size_t i = static_cast<std::size_t>(blockIdx.y) * 8 + threadIdx.y; i < m1;
       i += i_step) {
    const int ma = mu_a[a_base + i];
    double& out = y_mat[i * ldy + j];
    if (ma == kNonFiniteExp || mb == kNonFiniteExp || mx == kNonFiniteExp) {
      out = nan("");
      continue;
    }
    double term = 0.0;
    if (ma != kZeroExp && mb != kZeroExp && mx != kZeroExp) {
      const std::size_t cell = (b * m1p + i) * m2p + j;
      U128 acc{0ULL, 0ULL};
      float q_sum = 0.0f;
      for (int p = 0; p < tbl.s; ++p) {
        const std::int32_t raw = y_i32[static_cast<std::size_t>(p) * plane_stride + cell];
        const std::uint32_t rem = d_barrett_i32(raw, p);
        const std::uint32_t u = d_barrett_u32(rem * static_cast<std::uint32_t>(tbl.yp[p]), p);
        const std::int32_t r = (u > static_cast<std::uint32_t>(half_mod_at(p)))
                                   ? (static_cast<std::int32_t>(u) - mod_at(p))
                                   : static_cast<std::int32_t>(u);
        mul_i32_u128_acc(acc, r, {tbl.Mp_lo[p], tbl.Mp_hi[p]});
        q_sum = __fmaf_rn(static_cast<float>(r), inv_mod_f32_at(p), q_sum);
      }
      const std::int32_t q = __float2int_rn(q_sum);
      mul_i32_u128_acc(acc, -q, {tbl.M_lo, tbl.M_hi});
      acc = s128_boundary_fix(acc, {tbl.M_lo, tbl.M_hi}, {tbl.half_M_lo, tbl.half_M_hi});
      const double c_int = s128_to_double(acc);
      if (c_int != 0.0) {
        const double scaled_p = __fma_rn(c_int, rtbl.P_norm_lo, __dmul_rn(c_int, rtbl.P_norm_hi));
        term = scale_f64_pow2(scaled_p, rtbl.e_P - ma - mb - mx);
      }
    }
    if (beta == 0.0) {
      out = __dmul_rn(alpha, term);
    } else if (beta == 1.0) {
      out = __fma_rn(alpha, term, out);
    } else {
      out = __fma_rn(alpha, term, __dmul_rn(beta, out));
    }
  }
}

/** 3-mode RescaleBE #1 + fused mode-(2,3) permutation:
 *  `Z1_i32[s, b, (k1*k2)_pad, m3p] -> Z1_rns[s, b, (k1*m3)_pad, k2p]`.
 *  Grid: `(ceil(k2p/32), min(ceil(m13_pad/8), 65535), batch)`, Block: `(32, 8)`. */
static __global__ void k_rescale_be_permute_3d_m23(
    const std::int32_t* __restrict__ z1_i32, signed char* __restrict__ z1_rns,
    const int* __restrict__ mu_c, const int* __restrict__ mu_x, std::size_t k1, std::size_t k2,
    std::size_t m3, std::size_t m12_pad, std::size_t m3p, std::size_t m13_pad, std::size_t k2p,
    std::size_t batch, bool bcast_c, std::size_t plane_in, std::size_t plane_out,
    RescaleBeTable rtbl) {
  const std::size_t b = blockIdx.z;
  const std::size_t j2 = static_cast<std::size_t>(blockIdx.x) * 32 + threadIdx.x;
  if (b >= batch || j2 >= k2p) return;

  const int mx = mu_x[b];
  const std::size_t c_base = (bcast_c ? 0 : b) * m3;
  const std::size_t n_rows = k1 * m3;
  const std::size_t r_step = static_cast<std::size_t>(gridDim.y) * 8;

  for (std::size_t r_out = static_cast<std::size_t>(blockIdx.y) * 8 + threadIdx.y; r_out < m13_pad;
       r_out += r_step) {
    const std::size_t out_cell = (b * m13_pad + r_out) * k2p + j2;
    if (r_out >= n_rows || j2 >= k2 || mx == kZeroExp || mx == kNonFiniteExp) {
      for (int p = 0; p < rtbl.s; ++p)
        z1_rns[static_cast<std::size_t>(p) * plane_out + out_cell] = 0;
      continue;
    }
    const std::size_t j1 = r_out / m3;
    const std::size_t i3 = r_out - j1 * m3;
    const int mc = mu_c[c_base + i3];
    if (mc == kZeroExp || mc == kNonFiniteExp) {
      for (int p = 0; p < rtbl.s; ++p)
        z1_rns[static_cast<std::size_t>(p) * plane_out + out_cell] = 0;
      continue;
    }
    const std::size_t in_cell = (b * m12_pad + (j1 * k2 + j2)) * m3p + i3;
    signed char out_i8[kMaxModuli];
    (void)rescale_be_step(z1_i32, plane_in, in_cell, rtbl, out_i8);
    for (int p = 0; p < rtbl.s; ++p) {
      z1_rns[static_cast<std::size_t>(p) * plane_out + out_cell] = out_i8[p];
    }
  }
}

/** 3-mode RescaleBE #2 + fused mode-(1,2,3) permutation:
 *  `Z2_i32[s, b, (k1*m3)_pad, m2p] -> Z2_rns[s, b, (m2*m3)_pad, k1p]`.
 *  Grid: `(ceil(k1p/32), min(ceil(m23_pad/8), 65535), batch)`, Block: `(32, 8)`. */
static __global__ void k_rescale_be_permute_3d_m123(
    const std::int32_t* __restrict__ z2_i32, signed char* __restrict__ z2_rns,
    const int* __restrict__ mu_b, const int* __restrict__ mu_c, const int* __restrict__ mu_x,
    std::size_t k1, std::size_t m2, std::size_t m3, std::size_t m13_pad, std::size_t m2p,
    std::size_t m23_pad, std::size_t k1p, std::size_t batch, bool bcast_b, bool bcast_c,
    std::size_t plane_in, std::size_t plane_out, RescaleBeTable rtbl) {
  const std::size_t b = blockIdx.z;
  const std::size_t j1 = static_cast<std::size_t>(blockIdx.x) * 32 + threadIdx.x;
  if (b >= batch || j1 >= k1p) return;

  const int mx = mu_x[b];
  const std::size_t b_base = (bcast_b ? 0 : b) * m2;
  const std::size_t c_base = (bcast_c ? 0 : b) * m3;
  const std::size_t n_rows = m2 * m3;
  const std::size_t r_step = static_cast<std::size_t>(gridDim.y) * 8;

  for (std::size_t r_out = static_cast<std::size_t>(blockIdx.y) * 8 + threadIdx.y; r_out < m23_pad;
       r_out += r_step) {
    const std::size_t out_cell = (b * m23_pad + r_out) * k1p + j1;
    if (r_out >= n_rows || j1 >= k1 || mx == kZeroExp || mx == kNonFiniteExp) {
      for (int p = 0; p < rtbl.s; ++p)
        z2_rns[static_cast<std::size_t>(p) * plane_out + out_cell] = 0;
      continue;
    }
    const std::size_t i2 = r_out / m3;
    const std::size_t i3 = r_out - i2 * m3;
    const int mb = mu_b[b_base + i2];
    const int mc = mu_c[c_base + i3];
    if (mb == kZeroExp || mb == kNonFiniteExp || mc == kZeroExp || mc == kNonFiniteExp) {
      for (int p = 0; p < rtbl.s; ++p)
        z2_rns[static_cast<std::size_t>(p) * plane_out + out_cell] = 0;
      continue;
    }
    const std::size_t in_cell = (b * m13_pad + (j1 * m3 + i3)) * m2p + i2;
    signed char out_i8[kMaxModuli];
    (void)rescale_be_step(z2_i32, plane_in, in_cell, rtbl, out_i8);
    for (int p = 0; p < rtbl.s; ++p) {
      z2_rns[static_cast<std::size_t>(p) * plane_out + out_cell] = out_i8[p];
    }
  }
}

/** Final 3-mode 128-bit CRT reconstruction with normalized double-double P^2 factor.
 *  Grid: `(ceil(m2*m3/32), min(ceil(m1/8), 65535), batch)`, Block: `(32, 8)`. */
static __global__ void k_crt_reconstruct_mode3(
    const std::int32_t* __restrict__ y_i32, std::size_t plane_stride, const int* __restrict__ mu_a,
    const int* __restrict__ mu_b, const int* __restrict__ mu_c, const int* __restrict__ mu_x,
    double* __restrict__ y_base, std::size_t m1, std::size_t m2, std::size_t m3, std::size_t m1p,
    std::size_t m23_pad, long long stride_y, std::size_t batch, bool bcast_a, bool bcast_b,
    bool bcast_c, CrtTable tbl, RescaleBeTable rtbl, double alpha, double beta) {
  const std::size_t b = blockIdx.z;
  const std::size_t col = static_cast<std::size_t>(blockIdx.x) * 32 + threadIdx.x;
  const std::size_t m23 = m2 * m3;
  if (b >= batch || col >= m23) return;

  const std::size_t i2 = col / m3;
  const std::size_t i3 = col - i2 * m3;
  const int mx = mu_x[b];
  const int mb = mu_b[(bcast_b ? 0 : b) * m2 + i2];
  const int mc = mu_c[(bcast_c ? 0 : b) * m3 + i3];
  double* const y_mat = y_base + static_cast<std::ptrdiff_t>(b) * stride_y;
  const std::size_t a_base = (bcast_a ? 0 : b) * m1;
  const std::size_t i_step = static_cast<std::size_t>(gridDim.y) * 8;

  for (std::size_t i1 = static_cast<std::size_t>(blockIdx.y) * 8 + threadIdx.y; i1 < m1;
       i1 += i_step) {
    const int ma = mu_a[a_base + i1];
    double& out = y_mat[i1 * m23 + col];
    if (ma == kNonFiniteExp || mb == kNonFiniteExp || mc == kNonFiniteExp || mx == kNonFiniteExp) {
      out = nan("");
      continue;
    }
    double term = 0.0;
    if (ma != kZeroExp && mb != kZeroExp && mc != kZeroExp && mx != kZeroExp) {
      const std::size_t cell = (b * m1p + i1) * m23_pad + col;
      U128 acc{0ULL, 0ULL};
      float q_sum = 0.0f;
      for (int p = 0; p < tbl.s; ++p) {
        const std::int32_t raw = y_i32[static_cast<std::size_t>(p) * plane_stride + cell];
        const std::uint32_t rem = d_barrett_i32(raw, p);
        const std::uint32_t u = d_barrett_u32(rem * static_cast<std::uint32_t>(tbl.yp[p]), p);
        const std::int32_t r = (u > static_cast<std::uint32_t>(half_mod_at(p)))
                                   ? (static_cast<std::int32_t>(u) - mod_at(p))
                                   : static_cast<std::int32_t>(u);
        mul_i32_u128_acc(acc, r, {tbl.Mp_lo[p], tbl.Mp_hi[p]});
        q_sum = __fmaf_rn(static_cast<float>(r), inv_mod_f32_at(p), q_sum);
      }
      const std::int32_t q = __float2int_rn(q_sum);
      mul_i32_u128_acc(acc, -q, {tbl.M_lo, tbl.M_hi});
      acc = s128_boundary_fix(acc, {tbl.M_lo, tbl.M_hi}, {tbl.half_M_lo, tbl.half_M_hi});
      const double c_int = s128_to_double(acc);
      if (c_int != 0.0) {
        const double scaled_p2 =
            __fma_rn(c_int, rtbl.P2_norm_lo, __dmul_rn(c_int, rtbl.P2_norm_hi));
        term = scale_f64_pow2(scaled_p2, rtbl.e_P2 - ma - mb - mc - mx);
      }
    }
    if (beta == 0.0) {
      out = __dmul_rn(alpha, term);
    } else if (beta == 1.0) {
      out = __fma_rn(alpha, term, out);
    } else {
      out = __fma_rn(alpha, term, __dmul_rn(beta, out));
    }
  }
}

/** Launch `s * chunk` row-major INT8 GEMMs `C[m_pad, n_pad] = A[m_pad, k_pad] * B[n_pad, k_pad]^T`
 *  in ONE fused `cublasGemmStridedBatchedEx` call when neither operand is broadcast. */
inline cublasStatus_t run_rns_batched_gemm(cublasHandle_t handle, const signed char* a_rns,
                                           std::size_t plane_stride_a, const signed char* b_rns,
                                           std::size_t plane_stride_b, std::int32_t* c_i32,
                                           std::size_t plane_stride_c, std::size_t m_pad,
                                           std::size_t n_pad, std::size_t k_pad, std::size_t chunk,
                                           int s, bool bcast_a, bool bcast_b,
                                           ozaki::Stats& stats) noexcept {
  const int m_i = static_cast<int>(n_pad);
  const int n_i = static_cast<int>(m_pad);
  const int k_i = static_cast<int>(k_pad);
  const std::int32_t one_i32 = 1;
  const std::int32_t zero_i32 = 0;

  const long long mat_sa = static_cast<long long>(m_pad * k_pad);
  const long long mat_sb = static_cast<long long>(n_pad * k_pad);
  const long long mat_sc = static_cast<long long>(m_pad * n_pad);

  if (chunk == 1 || (!bcast_a && !bcast_b)) {
    const std::size_t total = static_cast<std::size_t>(s) * chunk;
    if (total <= 65535) {
      const cublasStatus_t st = cublasGemmStridedBatchedEx(
          handle, CUBLAS_OP_T, CUBLAS_OP_N, m_i, n_i, k_i, &one_i32, b_rns, CUDA_R_8I, k_i, mat_sb,
          a_rns, CUDA_R_8I, k_i, mat_sa, &zero_i32, c_i32, CUDA_R_32I, m_i, mat_sc,
          static_cast<int>(total), CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT);
      if (st != CUBLAS_STATUS_SUCCESS) return st;
      stats.int8_gemms += total;
      return CUBLAS_STATUS_SUCCESS;
    }
  }

  const long long sa = bcast_a ? 0LL : mat_sa;
  const long long sb = bcast_b ? 0LL : mat_sb;
  const int chunk_i = static_cast<int>(chunk);
  for (int p = 0; p < s; ++p) {
    const signed char* const ap = a_rns + static_cast<std::size_t>(p) * plane_stride_a;
    const signed char* const bp = b_rns + static_cast<std::size_t>(p) * plane_stride_b;
    std::int32_t* const cp = c_i32 + static_cast<std::size_t>(p) * plane_stride_c;
    const cublasStatus_t st = cublasGemmStridedBatchedEx(
        handle, CUBLAS_OP_T, CUBLAS_OP_N, m_i, n_i, k_i, &one_i32, bp, CUDA_R_8I, k_i, sb, ap,
        CUDA_R_8I, k_i, sa, &zero_i32, cp, CUDA_R_32I, m_i, mat_sc, chunk_i, CUBLAS_COMPUTE_32I,
        CUBLAS_GEMM_DEFAULT);
    if (st != CUBLAS_STATUS_SUCCESS) return st;
    stats.int8_gemms += chunk;
  }
  return CUBLAS_STATUS_SUCCESS;
}

/** Exact native cuBLAS FP64 fallback for 2-mode `Y_b = alpha * (A_b * X_b * B_b^T) + beta * Y_b`,
 *  respecting `max_workspace_bytes` via batch chunking. */
inline cublasStatus_t fallback_mode2_strided_rm(
    cublasHandle_t handle, ozaki::Workspace& workspace, const ozaki::Config& cfg, std::size_t m1,
    std::size_t m2, std::size_t k1, std::size_t k2, double alpha, const double* a, std::size_t lda,
    long long stride_a, const double* x, std::size_t ldx, long long stride_x, const double* b,
    std::size_t ldb, long long stride_b, double beta, double* y, std::size_t ldy,
    long long stride_y, std::size_t batch) noexcept {
  const std::size_t item_bytes = m1 * k2 * sizeof(double);
  if (item_bytes == 0) return CUBLAS_STATUS_SUCCESS;
  const std::size_t req = std::min(item_bytes * batch, cfg.max_workspace_bytes);
  std::size_t cap = 0;
  std::byte* const slab = workspace.acquire(std::max(req, item_bytes),
                                            std::max(cfg.max_workspace_bytes, item_bytes), &cap);
  if (slab == nullptr || cap < item_bytes) return CUBLAS_STATUS_ALLOC_FAILED;

  auto* const z_buf = reinterpret_cast<double*>(slab);
  const std::size_t chunk =
      std::min<std::size_t>(batch, std::max<std::size_t>(1, cap / item_bytes));
  const double one = 1.0;
  const double zero = 0.0;
  const long long stride_z = static_cast<long long>(m1 * k2);

  for (std::size_t b0 = 0; b0 < batch; b0 += chunk) {
    const std::size_t cur = std::min(chunk, batch - b0);
    const double* const ap = (stride_a == 0) ? a : (a + static_cast<std::ptrdiff_t>(b0) * stride_a);
    const double* const xp = x + static_cast<std::ptrdiff_t>(b0) * stride_x;
    const double* const bp = (stride_b == 0) ? b : (b + static_cast<std::ptrdiff_t>(b0) * stride_b);
    double* const yp = y + static_cast<std::ptrdiff_t>(b0) * stride_y;

    // Row-major Z[m1, k2] = A[m1, k1] * X[k1, k2] <=> CM Z[k2, m1] = X_cm[k2, k1] * A_cm[k1, m1]
    cublasStatus_t st = cublasDgemmStridedBatched(
        handle, CUBLAS_OP_N, CUBLAS_OP_N, static_cast<int>(k2), static_cast<int>(m1),
        static_cast<int>(k1), &one, xp, static_cast<int>(ldx), stride_x, ap, static_cast<int>(lda),
        stride_a, &zero, z_buf, static_cast<int>(k2), stride_z, static_cast<int>(cur));
    if (st != CUBLAS_STATUS_SUCCESS) return st;

    // Row-major Y[m1, m2] = alpha * Z[m1, k2] * B[m2, k2]^T + beta * Y
    // <=> CM Y[m2, m1] = alpha * B_cm[k2, m2]^T * Z_cm[k2, m1] + beta * Y_cm
    st = cublasDgemmStridedBatched(handle, CUBLAS_OP_T, CUBLAS_OP_N, static_cast<int>(m2),
                                   static_cast<int>(m1), static_cast<int>(k2), &alpha, bp,
                                   static_cast<int>(ldb), stride_b, z_buf, static_cast<int>(k2),
                                   stride_z, &beta, yp, static_cast<int>(ldy), stride_y,
                                   static_cast<int>(cur));
    if (st != CUBLAS_STATUS_SUCCESS) return st;
  }
  return CUBLAS_STATUS_SUCCESS;
}

/** Exact native cuBLAS FP64 fallback for 3-mode Tucker `Y_b = alpha * (X_b x1 A x2 B x3 C) + beta *
 * Y_b`. Uses fast 3-leg batched cuBLAS when `Z1+Z2` fits in `max_workspace_bytes`, or k1-slice
 * streaming when workspace cap is ultra-tight! */
inline cublasStatus_t fallback_mode3_strided_rm(
    cublasHandle_t handle, ozaki::Workspace& workspace, const ozaki::Config& cfg, std::size_t m1,
    std::size_t m2, std::size_t m3, std::size_t k1, std::size_t k2, std::size_t k3, double alpha,
    const double* x, long long stride_x, const double* a, std::size_t lda, long long stride_a,
    const double* b, std::size_t ldb, long long stride_b, const double* c, std::size_t ldc,
    long long stride_c, double beta, double* y, long long stride_y, std::size_t batch) noexcept {
  const std::size_t z1_bytes = align_up(k1 * k2 * m3 * sizeof(double), kSlabAlign);
  const std::size_t z2_bytes = align_up(k1 * m2 * m3 * sizeof(double), kSlabAlign);
  const std::size_t full_item_bytes = z1_bytes + z2_bytes;
  const std::size_t slice_bytes = align_up(k2 * m3 * sizeof(double), kSlabAlign) +
                                  align_up(m2 * m3 * sizeof(double), kSlabAlign);

  const std::size_t req = std::min(full_item_bytes * batch, cfg.max_workspace_bytes);
  std::size_t cap = 0;
  std::byte* const slab = workspace.acquire(std::max(req, slice_bytes),
                                            std::max(cfg.max_workspace_bytes, slice_bytes), &cap);
  if (slab == nullptr || cap < slice_bytes) return CUBLAS_STATUS_ALLOC_FAILED;

  const double one = 1.0;
  const double zero = 0.0;

  if (cap >= full_item_bytes) {
    const std::size_t chunk = std::min<std::size_t>(batch, cap / full_item_bytes);
    const std::size_t z1_total = align_up(chunk * k1 * k2 * m3 * sizeof(double), kSlabAlign);
    auto* const z1 = reinterpret_cast<double*>(slab);
    auto* const z2 = reinterpret_cast<double*>(slab + z1_total);

    for (std::size_t b0 = 0; b0 < batch; b0 += chunk) {
      const std::size_t cur = std::min(chunk, batch - b0);
      const double* const xp = x + static_cast<std::ptrdiff_t>(b0) * stride_x;
      const double* const ap =
          (stride_a == 0) ? a : (a + static_cast<std::ptrdiff_t>(b0) * stride_a);
      const double* const bp =
          (stride_b == 0) ? b : (b + static_cast<std::ptrdiff_t>(b0) * stride_b);
      const double* const cp =
          (stride_c == 0) ? c : (c + static_cast<std::ptrdiff_t>(b0) * stride_c);
      double* const yp = y + static_cast<std::ptrdiff_t>(b0) * stride_y;

      // Leg 1: Z1[k1*k2, m3] = X[k1*k2, k3] * C[m3, k3]^T
      cublasStatus_t st = cublasDgemmStridedBatched(
          handle, CUBLAS_OP_T, CUBLAS_OP_N, static_cast<int>(m3), static_cast<int>(k1 * k2),
          static_cast<int>(k3), &one, cp, static_cast<int>(ldc), stride_c, xp, static_cast<int>(k3),
          stride_x, &zero, z1, static_cast<int>(m3), static_cast<long long>(k1 * k2 * m3),
          static_cast<int>(cur));
      if (st != CUBLAS_STATUS_SUCCESS) return st;

      // Leg 2: for each item b_i and j1, Z2[j1, m2, m3] = B[m2, k2] * Z1[j1, k2, m3]
      for (std::size_t bi = 0; bi < cur; ++bi) {
        const double* const b_item =
            (stride_b == 0) ? bp : (bp + static_cast<std::ptrdiff_t>(bi) * stride_b);
        const double* const z1_item = z1 + bi * k1 * k2 * m3;
        double* const z2_item = z2 + bi * k1 * m2 * m3;
        st = cublasDgemmStridedBatched(
            handle, CUBLAS_OP_N, CUBLAS_OP_N, static_cast<int>(m3), static_cast<int>(m2),
            static_cast<int>(k2), &one, z1_item, static_cast<int>(m3),
            static_cast<long long>(k2 * m3), b_item, static_cast<int>(ldb), 0LL, &zero, z2_item,
            static_cast<int>(m3), static_cast<long long>(m2 * m3), static_cast<int>(k1));
        if (st != CUBLAS_STATUS_SUCCESS) return st;
      }

      // Leg 3: Y[m1, m2*m3] = alpha * A[m1, k1] * Z2[k1, m2*m3] + beta * Y
      st = cublasDgemmStridedBatched(
          handle, CUBLAS_OP_N, CUBLAS_OP_N, static_cast<int>(m2 * m3), static_cast<int>(m1),
          static_cast<int>(k1), &alpha, z2, static_cast<int>(m2 * m3),
          static_cast<long long>(k1 * m2 * m3), ap, static_cast<int>(lda), stride_a, &beta, yp,
          static_cast<int>(m2 * m3), stride_y, static_cast<int>(cur));
      if (st != CUBLAS_STATUS_SUCCESS) return st;
    }
    return CUBLAS_STATUS_SUCCESS;
  }

  // Ultra-tight workspace streaming fallback: process one j1 slice at a time (`slice_bytes` only!).
  auto* const t1 = reinterpret_cast<double*>(slab);
  auto* const t2 = reinterpret_cast<double*>(slab + align_up(k2 * m3 * sizeof(double), kSlabAlign));
  for (std::size_t bi = 0; bi < batch; ++bi) {
    const double* const x_item = x + static_cast<std::ptrdiff_t>(bi) * stride_x;
    const double* const a_item =
        (stride_a == 0) ? a : (a + static_cast<std::ptrdiff_t>(bi) * stride_a);
    const double* const b_item =
        (stride_b == 0) ? b : (b + static_cast<std::ptrdiff_t>(bi) * stride_b);
    const double* const c_item =
        (stride_c == 0) ? c : (c + static_cast<std::ptrdiff_t>(bi) * stride_c);
    double* const y_item = y + static_cast<std::ptrdiff_t>(bi) * stride_y;

    for (std::size_t j1 = 0; j1 < k1; ++j1) {
      const double* const x_slice = x_item + j1 * k2 * k3;
      cublasStatus_t st =
          cublasDgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N, static_cast<int>(m3), static_cast<int>(k2),
                      static_cast<int>(k3), &one, c_item, static_cast<int>(ldc), x_slice,
                      static_cast<int>(k3), &zero, t1, static_cast<int>(m3));
      if (st != CUBLAS_STATUS_SUCCESS) return st;

      st = cublasDgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, static_cast<int>(m3), static_cast<int>(m2),
                       static_cast<int>(k2), &one, t1, static_cast<int>(m3), b_item,
                       static_cast<int>(ldb), &zero, t2, static_cast<int>(m3));
      if (st != CUBLAS_STATUS_SUCCESS) return st;

      const double cur_beta = (j1 == 0) ? beta : 1.0;
      st = cublasDgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, static_cast<int>(m2 * m3),
                       static_cast<int>(m1), 1, &alpha, t2, static_cast<int>(m2 * m3), a_item + j1,
                       static_cast<int>(lda), &cur_beta, y_item, static_cast<int>(m2 * m3));
      if (st != CUBLAS_STATUS_SUCCESS) return st;
    }
  }
  return CUBLAS_STATUS_SUCCESS;
}

struct Mode2Layout {
  std::size_t m1p{0}, m2p{0}, k1p{0}, k2p{0};
  std::size_t a_batches{0}, b_batches{0};
  std::size_t plane_a{0}, plane_x{0}, plane_b{0}, plane_z{0}, plane_y{0};
  std::size_t off_a{0}, off_x{0}, off_b{0}, off_z_rns{0}, off_i32{0};
  std::size_t off_mu_a{0}, off_ea{0}, off_mu_b{0}, off_eb{0}, off_mu_x{0}, off_ex{0};
  std::size_t off_bits_x{0}, off_sq_x{0}, off_anomaly{0};
  std::size_t total_bytes{0};
};

[[nodiscard]] inline Mode2Layout compute_mode2_layout(std::size_t m1, std::size_t m2,
                                                      std::size_t k1, std::size_t k2,
                                                      std::size_t chunk, int s, bool bcast_a,
                                                      bool bcast_b) noexcept {
  Mode2Layout l{};
  l.m1p = align_up(m1, kPadAlign);
  l.m2p = align_up(m2, kPadAlign);
  l.k1p = align_up(k1, kPadAlign);
  l.k2p = align_up(k2, kPadAlign);
  l.a_batches = bcast_a ? 1 : chunk;
  l.b_batches = bcast_b ? 1 : chunk;

  const auto mul_safe = [](std::size_t x, std::size_t y) noexcept -> std::size_t {
    if (x == 0 || y == 0) return 0;
    if (x > (std::numeric_limits<std::size_t>::max() / y))
      return std::numeric_limits<std::size_t>::max();
    return x * y;
  };
  const auto add_safe = [](std::size_t x, std::size_t y) noexcept -> std::size_t {
    if (x > std::numeric_limits<std::size_t>::max() - y)
      return std::numeric_limits<std::size_t>::max();
    return x + y;
  };

  l.plane_a = mul_safe(l.a_batches, mul_safe(l.m1p, l.k1p));
  l.plane_x = mul_safe(chunk, mul_safe(l.k2p, l.k1p));
  l.plane_b = mul_safe(l.b_batches, mul_safe(l.m2p, l.k2p));
  l.plane_z = mul_safe(chunk, mul_safe(l.m1p, l.k2p));
  l.plane_y = mul_safe(chunk, mul_safe(l.m1p, l.m2p));

  const auto s_sz = static_cast<std::size_t>(s);
  const std::size_t a_bytes = align_up(mul_safe(s_sz, l.plane_a), kSlabAlign);
  const std::size_t x_bytes = align_up(mul_safe(s_sz, l.plane_x), kSlabAlign);
  const std::size_t b_bytes = align_up(mul_safe(s_sz, l.plane_b), kSlabAlign);
  const std::size_t z_bytes = align_up(mul_safe(s_sz, l.plane_z), kSlabAlign);
  // Reuse single INT32 buffer across Leg 1 (`plane_z`) and Leg 2 (`plane_y`).
  const std::size_t i32_bytes = align_up(
      mul_safe(s_sz, mul_safe(std::max(l.plane_z, l.plane_y), sizeof(std::int32_t))), kSlabAlign);

  const std::size_t mu_a_bytes =
      align_up(mul_safe(mul_safe(l.a_batches, m1), sizeof(int)), kSlabAlign);
  const std::size_t mu_b_bytes =
      align_up(mul_safe(mul_safe(l.b_batches, m2), sizeof(int)), kSlabAlign);
  const std::size_t mu_x_bytes = align_up(mul_safe(chunk, sizeof(int)), kSlabAlign);
  const std::size_t bits_x_bytes =
      align_up(mul_safe(chunk, sizeof(unsigned long long)), kSlabAlign);
  const std::size_t sq_x_bytes = align_up(mul_safe(chunk, sizeof(double)), kSlabAlign);

  std::size_t cur = 0;
  l.off_a = cur;
  cur = add_safe(cur, a_bytes);
  l.off_x = cur;
  cur = add_safe(cur, x_bytes);
  l.off_b = cur;
  cur = add_safe(cur, b_bytes);
  l.off_z_rns = cur;
  cur = add_safe(cur, z_bytes);
  l.off_i32 = cur;
  cur = add_safe(cur, i32_bytes);
  l.off_mu_a = cur;
  cur = add_safe(cur, mu_a_bytes);
  l.off_ea = cur;
  cur = add_safe(cur, mu_a_bytes);
  l.off_mu_b = cur;
  cur = add_safe(cur, mu_b_bytes);
  l.off_eb = cur;
  cur = add_safe(cur, mu_b_bytes);
  l.off_mu_x = cur;
  cur = add_safe(cur, mu_x_bytes);
  l.off_ex = cur;
  cur = add_safe(cur, mu_x_bytes);
  l.off_bits_x = cur;
  cur = add_safe(cur, bits_x_bytes);
  l.off_sq_x = cur;
  cur = add_safe(cur, sq_x_bytes);
  l.off_anomaly = cur;
  cur = add_safe(cur, kSlabAlign);
  l.total_bytes = cur;
  return l;
}

struct Mode3Layout {
  std::size_t m1p{0}, m2p{0}, m3p{0}, k1p{0}, k2p{0}, k3p{0};
  std::size_t m12_pad{0}, m13_pad{0}, m23_pad{0};
  std::size_t a_batches{0}, b_batches{0}, c_batches{0};
  std::size_t plane_a{0}, plane_b{0}, plane_c{0};
  std::size_t plane_x{0}, plane_z1_rns{0}, plane_z2_rns{0};
  std::size_t plane_z1_i32{0}, plane_z2_i32{0}, plane_y_i32{0};
  std::size_t off_a{0}, off_b{0}, off_c{0}, off_buf_rns{0}, off_buf_i32{0};
  std::size_t off_mu_a{0}, off_ea{0}, off_mu_b{0}, off_eb{0}, off_mu_c{0}, off_ec{0};
  std::size_t off_mu_x{0}, off_ex{0}, off_bits_x{0}, off_sq_x{0}, off_anomaly{0};
  std::size_t total_bytes{0};
};

[[nodiscard]] inline Mode3Layout compute_mode3_layout(std::size_t m1, std::size_t m2,
                                                      std::size_t m3, std::size_t k1,
                                                      std::size_t k2, std::size_t k3,
                                                      std::size_t chunk, int s, bool bcast_a,
                                                      bool bcast_b, bool bcast_c) noexcept {
  Mode3Layout l{};
  l.m1p = align_up(m1, kPadAlign);
  l.m2p = align_up(m2, kPadAlign);
  l.m3p = align_up(m3, kPadAlign);
  l.k1p = align_up(k1, kPadAlign);
  l.k2p = align_up(k2, kPadAlign);
  l.k3p = align_up(k3, kPadAlign);
  l.m12_pad = align_up(k1 * k2, kPadAlign);
  l.m13_pad = align_up(k1 * m3, kPadAlign);
  l.m23_pad = align_up(m2 * m3, kPadAlign);
  l.a_batches = bcast_a ? 1 : chunk;
  l.b_batches = bcast_b ? 1 : chunk;
  l.c_batches = bcast_c ? 1 : chunk;

  const auto mul_safe = [](std::size_t x, std::size_t y) noexcept -> std::size_t {
    if (x == 0 || y == 0) return 0;
    if (x > (std::numeric_limits<std::size_t>::max() / y))
      return std::numeric_limits<std::size_t>::max();
    return x * y;
  };
  const auto add_safe = [](std::size_t x, std::size_t y) noexcept -> std::size_t {
    if (x > std::numeric_limits<std::size_t>::max() - y)
      return std::numeric_limits<std::size_t>::max();
    return x + y;
  };

  l.plane_a = mul_safe(l.a_batches, mul_safe(l.m1p, l.k1p));
  l.plane_b = mul_safe(l.b_batches, mul_safe(l.m2p, l.k2p));
  l.plane_c = mul_safe(l.c_batches, mul_safe(l.m3p, l.k3p));
  l.plane_x = mul_safe(chunk, mul_safe(l.m12_pad, l.k3p));
  l.plane_z1_rns = mul_safe(chunk, mul_safe(l.m13_pad, l.k2p));
  l.plane_z2_rns = mul_safe(chunk, mul_safe(l.m23_pad, l.k1p));
  l.plane_z1_i32 = mul_safe(chunk, mul_safe(l.m12_pad, l.m3p));
  l.plane_z2_i32 = mul_safe(chunk, mul_safe(l.m13_pad, l.m2p));
  l.plane_y_i32 = mul_safe(chunk, mul_safe(l.m1p, l.m23_pad));

  const auto s_sz = static_cast<std::size_t>(s);
  const std::size_t a_bytes = align_up(mul_safe(s_sz, l.plane_a), kSlabAlign);
  const std::size_t b_bytes = align_up(mul_safe(s_sz, l.plane_b), kSlabAlign);
  const std::size_t c_bytes = align_up(mul_safe(s_sz, l.plane_c), kSlabAlign);
  // Ping-pong reuse: buf_rns holds X_rns -> Z1_rns -> Z2_rns; buf_i32 holds Z1_i32 -> Z2_i32 ->
  // Y_i32.
  const std::size_t max_rns_plane = std::max({l.plane_x, l.plane_z1_rns, l.plane_z2_rns});
  const std::size_t max_i32_plane = std::max({l.plane_z1_i32, l.plane_z2_i32, l.plane_y_i32});
  const std::size_t rns_bytes = align_up(mul_safe(s_sz, max_rns_plane), kSlabAlign);
  const std::size_t i32_bytes =
      align_up(mul_safe(s_sz, mul_safe(max_i32_plane, sizeof(std::int32_t))), kSlabAlign);

  const std::size_t mu_a_bytes =
      align_up(mul_safe(mul_safe(l.a_batches, m1), sizeof(int)), kSlabAlign);
  const std::size_t mu_b_bytes =
      align_up(mul_safe(mul_safe(l.b_batches, m2), sizeof(int)), kSlabAlign);
  const std::size_t mu_c_bytes =
      align_up(mul_safe(mul_safe(l.c_batches, m3), sizeof(int)), kSlabAlign);
  const std::size_t mu_x_bytes = align_up(mul_safe(chunk, sizeof(int)), kSlabAlign);
  const std::size_t bits_x_bytes =
      align_up(mul_safe(chunk, sizeof(unsigned long long)), kSlabAlign);
  const std::size_t sq_x_bytes = align_up(mul_safe(chunk, sizeof(double)), kSlabAlign);

  std::size_t cur = 0;
  l.off_a = cur;
  cur = add_safe(cur, a_bytes);
  l.off_b = cur;
  cur = add_safe(cur, b_bytes);
  l.off_c = cur;
  cur = add_safe(cur, c_bytes);
  l.off_buf_rns = cur;
  cur = add_safe(cur, rns_bytes);
  l.off_buf_i32 = cur;
  cur = add_safe(cur, i32_bytes);
  l.off_mu_a = cur;
  cur = add_safe(cur, mu_a_bytes);
  l.off_ea = cur;
  cur = add_safe(cur, mu_a_bytes);
  l.off_mu_b = cur;
  cur = add_safe(cur, mu_b_bytes);
  l.off_eb = cur;
  cur = add_safe(cur, mu_b_bytes);
  l.off_mu_c = cur;
  cur = add_safe(cur, mu_c_bytes);
  l.off_ec = cur;
  cur = add_safe(cur, mu_c_bytes);
  l.off_mu_x = cur;
  cur = add_safe(cur, mu_x_bytes);
  l.off_ex = cur;
  cur = add_safe(cur, mu_x_bytes);
  l.off_bits_x = cur;
  cur = add_safe(cur, bits_x_bytes);
  l.off_sq_x = cur;
  cur = add_safe(cur, sq_x_bytes);
  l.off_anomaly = cur;
  cur = add_safe(cur, kSlabAlign);
  l.total_bytes = cur;
  return l;
}

}  // namespace detail

/** Strided-batched OzII-RescaleBE 2-mode chained product (PNO/TNO `S * T * S^T` primitive):
 *  `Y_b[m1, m2] = alpha * (A_b[m1, k1] * X_b[k1, k2] * B_b[m2, k2]^T) + beta * Y_b[m1, m2]`.
 *  Encodes A, X, B ONCE into centered INT8 residues, executes Leg 1 -> exact RNS RescaleBE -> Leg 2
 *  100% in INT8/INT32 space, and performs ONE final 128-bit CRT decode into FP64 Y. */
inline cublasStatus_t mode2_product_strided_batched_rm(
    cublasHandle_t handle, cudaStream_t stream, ozaki::Workspace& workspace,
    const ozaki::Config& cfg, std::size_t m1, std::size_t m2, std::size_t k1, std::size_t k2,
    double alpha, const double* a, std::size_t lda, long long stride_a, const double* x,
    std::size_t ldx, long long stride_x, const double* b, std::size_t ldb, long long stride_b,
    double beta, double* y, std::size_t ldy, long long stride_y, std::size_t batch) noexcept {
  if (m1 == 0 || m2 == 0 || k1 == 0 || k2 == 0 || batch == 0) return CUBLAS_STATUS_SUCCESS;
  const std::size_t min_d = std::min({m1, m2, k1, k2});
  const std::size_t max_k = std::max(k1, k2);
  if (!std::isfinite(alpha) || !std::isfinite(beta) || alpha == 0.0 ||
      !should_use_rescale_be(cfg, min_d, max_k)) {
    ++workspace.stats().fallback_calls;
    return detail::fallback_mode2_strided_rm(handle, workspace, cfg, m1, m2, k1, k2, alpha, a, lda,
                                             stride_a, x, ldx, stride_x, b, ldb, stride_b, beta, y,
                                             ldy, stride_y, batch);
  }

  const CrtTable& tbl = table_for_moduli(cfg.crt_moduli);
  const RescaleBeTable& rtbl = rescale_be_table_for_moduli(cfg.crt_moduli);
  const int s = tbl.s;
  const bool bcast_a = (stride_a == 0);
  const bool bcast_b = (stride_b == 0);
  const std::size_t max_chunk = std::min<std::size_t>(batch, 65535);
  const auto ideal = detail::compute_mode2_layout(m1, m2, k1, k2, max_chunk, s, bcast_a, bcast_b);
  const std::size_t req_bytes = std::min(ideal.total_bytes, cfg.max_workspace_bytes);
  std::size_t cap = 0;
  std::byte* slab = workspace.acquire(req_bytes, cfg.max_workspace_bytes, &cap);
  if (slab == nullptr || cap == 0) {
    ++workspace.stats().fallback_calls;
    return detail::fallback_mode2_strided_rm(handle, workspace, cfg, m1, m2, k1, k2, alpha, a, lda,
                                             stride_a, x, ldx, stride_x, b, ldb, stride_b, beta, y,
                                             ldy, stride_y, batch);
  }

  std::size_t chunk = max_chunk;
  auto lay = detail::compute_mode2_layout(m1, m2, k1, k2, chunk, s, bcast_a, bcast_b);
  while (lay.total_bytes > cap) {
    if (chunk > 1) {
      chunk = std::max<std::size_t>(1, chunk / 2);
      lay = detail::compute_mode2_layout(m1, m2, k1, k2, chunk, s, bcast_a, bcast_b);
    } else {
      ++workspace.stats().fallback_calls;
      return detail::fallback_mode2_strided_rm(handle, workspace, cfg, m1, m2, k1, k2, alpha, a,
                                               lda, stride_a, x, ldx, stride_x, b, ldb, stride_b,
                                               beta, y, ldy, stride_y, batch);
    }
  }

  const double l_bud_a = rtbl.L_a_2 - 0.5 * std::sqrt(static_cast<double>(k1));
  const double l_bud_b = rtbl.L_b_2 - 0.5 * std::sqrt(static_cast<double>(k2));
  const double l_bud_x = rtbl.L_x_2 - 0.5 * std::sqrt(static_cast<double>(k1 * k2));

  for (std::size_t b0 = 0; b0 < batch; b0 += chunk) {
    const std::size_t cur = std::min(chunk, batch - b0);
    const auto l = detail::compute_mode2_layout(m1, m2, k1, k2, cur, s, bcast_a, bcast_b);

    auto* const a_rns = reinterpret_cast<signed char*>(slab + l.off_a);
    auto* const x_rns = reinterpret_cast<signed char*>(slab + l.off_x);
    auto* const b_rns = reinterpret_cast<signed char*>(slab + l.off_b);
    auto* const z_rns = reinterpret_cast<signed char*>(slab + l.off_z_rns);
    auto* const buf_i32 = reinterpret_cast<std::int32_t*>(slab + l.off_i32);
    auto* const mu_a = reinterpret_cast<int*>(slab + l.off_mu_a);
    auto* const ea_raw = reinterpret_cast<int*>(slab + l.off_ea);
    auto* const mu_b = reinterpret_cast<int*>(slab + l.off_mu_b);
    auto* const eb_raw = reinterpret_cast<int*>(slab + l.off_eb);
    auto* const mu_x = reinterpret_cast<int*>(slab + l.off_mu_x);
    auto* const ex_raw = reinterpret_cast<int*>(slab + l.off_ex);
    auto* const bits_x = reinterpret_cast<unsigned long long*>(slab + l.off_bits_x);
    auto* const sq_x = reinterpret_cast<double*>(slab + l.off_sq_x);
    auto* const d_anomaly = reinterpret_cast<int*>(slab + l.off_anomaly);

    if (cudaMemsetAsync(d_anomaly, 0, sizeof(int), stream) != cudaSuccess) {
      return CUBLAS_STATUS_EXECUTION_FAILED;
    }

    // 1) Encode A, B, X ONCE into centered INT8 CRT residues.
    const detail::StridedSource src_a{
        bcast_a ? a : (a + static_cast<std::ptrdiff_t>(b0) * stride_a),
        lda,
        bcast_a ? 0LL : stride_a,
        0,
        0,
        false};
    if (detail::launch_crt_encode(src_a, true, a_rns, mu_a, ea_raw, nullptr, nullptr, d_anomaly, m1,
                                  l.m1p, k1, l.k1p, l.a_batches, l.plane_a, 0, s, l_bud_a, true,
                                  stream) != cudaSuccess) {
      return CUBLAS_STATUS_EXECUTION_FAILED;
    }
    const detail::StridedSource src_b{
        bcast_b ? b : (b + static_cast<std::ptrdiff_t>(b0) * stride_b),
        ldb,
        bcast_b ? 0LL : stride_b,
        0,
        0,
        false};
    if (detail::launch_crt_encode(src_b, true, b_rns, mu_b, eb_raw, nullptr, nullptr, d_anomaly, m2,
                                  l.m2p, k2, l.k2p, l.b_batches, l.plane_b, 0, s, l_bud_b, true,
                                  stream) != cudaSuccess) {
      return CUBLAS_STATUS_EXECUTION_FAILED;
    }

    const double* const a_chunk = bcast_a ? a : (a + static_cast<std::ptrdiff_t>(b0) * stride_a);
    const double* const b_chunk = bcast_b ? b : (b + static_cast<std::ptrdiff_t>(b0) * stride_b);
    const double* const x_ptr = x + static_cast<std::ptrdiff_t>(b0) * stride_x;
    double* const y_ptr = y + static_cast<std::ptrdiff_t>(b0) * stride_y;
    if (detail::launch_scalar_tensor_stats(x_ptr, k1, k2, ldx, stride_x, mu_x, ex_raw, bits_x, sq_x,
                                           d_anomaly, cur, l_bud_x, stream) != cudaSuccess) {
      return CUBLAS_STATUS_EXECUTION_FAILED;
    }
    if (detail::launch_crt_esc_check(mu_a, ea_raw, l.a_batches * m1, d_anomaly,
                                     cfg.min_effective_bits, stream) != cudaSuccess ||
        detail::launch_crt_esc_check(mu_b, eb_raw, l.b_batches * m2, d_anomaly,
                                     cfg.min_effective_bits, stream) != cudaSuccess ||
        detail::launch_crt_esc_check(mu_x, ex_raw, cur, d_anomaly, cfg.min_effective_bits,
                                     stream) != cudaSuccess) {
      return CUBLAS_STATUS_EXECUTION_FAILED;
    }
    auto run_local_mode2_fb = [&]() noexcept -> cublasStatus_t {
      detail::record_local_fallback(workspace.stats());
      const cublasStatus_t fb_st = detail::fallback_mode2_strided_rm(
          handle, workspace, cfg, m1, m2, k1, k2, alpha, a_chunk, lda, bcast_a ? 0LL : stride_a,
          x_ptr, ldx, stride_x, b_chunk, ldb, bcast_b ? 0LL : stride_b, beta, y_ptr, ldy, stride_y,
          cur);
      if (fb_st != CUBLAS_STATUS_SUCCESS) return fb_st;
      slab = workspace.acquire(lay.total_bytes, cfg.max_workspace_bytes, &cap);
      return (slab != nullptr && cap >= lay.total_bytes) ? CUBLAS_STATUS_SUCCESS
                                                         : CUBLAS_STATUS_ALLOC_FAILED;
    };
    if (detail::has_device_anomaly(d_anomaly, stream, cfg)) {
      const cublasStatus_t fb_st = run_local_mode2_fb();
      if (fb_st != CUBLAS_STATUS_SUCCESS) return fb_st;
      continue;
    }

    const dim3 xgrid(static_cast<unsigned>((l.k2p + 31) / 32),
                     static_cast<unsigned>((l.k1p + 31) / 32), static_cast<unsigned>(cur));
    detail::k_crt_encode_scalar_transpose_32x32<<<xgrid, dim3(32, 8), 0, stream>>>(
        x_ptr, k1, k2, ldx, stride_x, mu_x, ex_raw, x_rns, l.k1p, l.k2p, cur, l.plane_x, s);
    if (cudaGetLastError() != cudaSuccess) return CUBLAS_STATUS_EXECUTION_FAILED;

    // 2) Leg 1: Z_i32[s, cur, m1p, k2p] = A_rns * X_rns_T^T (pure INT8 -> INT32).
    cublasStatus_t st = detail::run_rns_batched_gemm(handle, a_rns, l.plane_a, x_rns, l.plane_x,
                                                     buf_i32, l.plane_z, l.m1p, l.k2p, l.k1p, cur,
                                                     s, bcast_a, false, workspace.stats());
    if (st != CUBLAS_STATUS_SUCCESS) {
      const cublasStatus_t fb_st = run_local_mode2_fb();
      if (fb_st != CUBLAS_STATUS_SUCCESS) return fb_st;
      continue;
    }

    // 3) Exact RNS RescaleBE (divide by P + base extension -> centered INT8 Z_rns, ZERO FP64!).
    const dim3 rb_grid(static_cast<unsigned>((l.k2p + 31) / 32),
                       static_cast<unsigned>(std::min<std::size_t>((l.m1p + 7) / 8, 65535)),
                       static_cast<unsigned>(cur));
    detail::k_rescale_be_2d<<<rb_grid, dim3(32, 8), 0, stream>>>(
        buf_i32, z_rns, mu_a, mu_x, m1, l.m1p, k2, l.k2p, cur, bcast_a, l.plane_z, rtbl);
    if (cudaGetLastError() != cudaSuccess) return CUBLAS_STATUS_EXECUTION_FAILED;

    // 4) Leg 2: Y_i32[s, cur, m1p, m2p] = Z_rns * B_rns^T (pure INT8 -> INT32).
    st = detail::run_rns_batched_gemm(handle, z_rns, l.plane_z, b_rns, l.plane_b, buf_i32,
                                      l.plane_y, l.m1p, l.m2p, l.k2p, cur, s, false, bcast_b,
                                      workspace.stats());
    if (st != CUBLAS_STATUS_SUCCESS) {
      const cublasStatus_t fb_st = run_local_mode2_fb();
      if (fb_st != CUBLAS_STATUS_SUCCESS) return fb_st;
      continue;
    }

    // 5) Single final 128-bit CRT decode -> FP64 Y!
    const dim3 dec_grid(static_cast<unsigned>((m2 + 31) / 32),
                        static_cast<unsigned>(std::min<std::size_t>((m1 + 7) / 8, 65535)),
                        static_cast<unsigned>(cur));
    detail::k_crt_reconstruct_mode2<<<dec_grid, dim3(32, 8), 0, stream>>>(
        buf_i32, l.plane_y, mu_a, mu_b, mu_x, y_ptr, m1, l.m1p, m2, l.m2p, ldy, stride_y, cur,
        bcast_a, bcast_b, tbl, rtbl, alpha, beta);
    if (cudaGetLastError() != cudaSuccess) return CUBLAS_STATUS_EXECUTION_FAILED;
  }

  ++workspace.stats().calls;
  if (batch > 1) ++workspace.stats().batched_calls;
  ++workspace.stats().crt_calls;
  workspace.stats().emulated_flops +=
      2ULL * static_cast<std::uint64_t>(batch) *
      (static_cast<std::uint64_t>(m1) * static_cast<std::uint64_t>(k2) *
           static_cast<std::uint64_t>(k1) +
       static_cast<std::uint64_t>(m1) * static_cast<std::uint64_t>(m2) *
           static_cast<std::uint64_t>(k2));
  return CUBLAS_STATUS_SUCCESS;
}

inline cublasStatus_t mode2_product_rm(cublasHandle_t handle, cudaStream_t stream,
                                       ozaki::Workspace& workspace, const ozaki::Config& cfg,
                                       std::size_t m1, std::size_t m2, std::size_t k1,
                                       std::size_t k2, double alpha, const double* a,
                                       std::size_t lda, const double* x, std::size_t ldx,
                                       const double* b, std::size_t ldb, double beta, double* y,
                                       std::size_t ldy) noexcept {
  return mode2_product_strided_batched_rm(handle, stream, workspace, cfg, m1, m2, k1, k2, alpha, a,
                                          lda, 0LL, x, ldx, 0LL, b, ldb, 0LL, beta, y, ldy, 0LL, 1);
}

/** Strided-batched OzII-RescaleBE 3-mode Tucker/TNO chained product:
 *  `Y_b[m1, m2, m3] = alpha * (X_b[k1, k2, k3] x1 A_b[m1, k1] x2 B_b[m2, k2] x3 C_b[m3, k3]) + beta
 * * Y_b`. Encodes X, A, B, C ONCE into centered INT8 residues -> 3 INT8 Tensor Core legs connected
 * by 2 exact RNS RescaleBE + fused-permutation kernels (ZERO intermediate FP64 decode!) -> single
 * final 128-bit CRT decode into FP64 Y. */
inline cublasStatus_t mode3_tucker_strided_batched_rm(
    cublasHandle_t handle, cudaStream_t stream, ozaki::Workspace& workspace,
    const ozaki::Config& cfg, std::size_t m1, std::size_t m2, std::size_t m3, std::size_t k1,
    std::size_t k2, std::size_t k3, double alpha, const double* x, long long stride_x,
    const double* a, std::size_t lda, long long stride_a, const double* b, std::size_t ldb,
    long long stride_b, const double* c, std::size_t ldc, long long stride_c, double beta,
    double* y, long long stride_y, std::size_t batch) noexcept {
  if (m1 == 0 || m2 == 0 || m3 == 0 || k1 == 0 || k2 == 0 || k3 == 0 || batch == 0) {
    return CUBLAS_STATUS_SUCCESS;
  }
  const std::size_t min_d = std::min({m1, m2, m3, k1, k2, k3});
  const std::size_t max_k = std::max({k1, k2, k3});
  if (!std::isfinite(alpha) || !std::isfinite(beta) || alpha == 0.0 ||
      !should_use_rescale_be(cfg, min_d, max_k)) {
    ++workspace.stats().fallback_calls;
    return detail::fallback_mode3_strided_rm(handle, workspace, cfg, m1, m2, m3, k1, k2, k3, alpha,
                                             x, stride_x, a, lda, stride_a, b, ldb, stride_b, c,
                                             ldc, stride_c, beta, y, stride_y, batch);
  }

  const CrtTable& tbl = table_for_moduli(cfg.crt_moduli);
  const RescaleBeTable& rtbl = rescale_be_table_for_moduli(cfg.crt_moduli);
  const int s = tbl.s;
  const bool bcast_a = (stride_a == 0);
  const bool bcast_b = (stride_b == 0);
  const bool bcast_c = (stride_c == 0);
  const std::size_t max_chunk = std::min<std::size_t>(batch, 65535);
  const auto ideal =
      detail::compute_mode3_layout(m1, m2, m3, k1, k2, k3, max_chunk, s, bcast_a, bcast_b, bcast_c);
  const std::size_t req_bytes = std::min(ideal.total_bytes, cfg.max_workspace_bytes);
  std::size_t cap = 0;
  std::byte* slab = workspace.acquire(req_bytes, cfg.max_workspace_bytes, &cap);
  if (slab == nullptr || cap == 0) {
    ++workspace.stats().fallback_calls;
    return detail::fallback_mode3_strided_rm(handle, workspace, cfg, m1, m2, m3, k1, k2, k3, alpha,
                                             x, stride_x, a, lda, stride_a, b, ldb, stride_b, c,
                                             ldc, stride_c, beta, y, stride_y, batch);
  }

  std::size_t chunk = max_chunk;
  auto lay =
      detail::compute_mode3_layout(m1, m2, m3, k1, k2, k3, chunk, s, bcast_a, bcast_b, bcast_c);
  while (lay.total_bytes > cap) {
    if (chunk > 1) {
      chunk = std::max<std::size_t>(1, chunk / 2);
      lay =
          detail::compute_mode3_layout(m1, m2, m3, k1, k2, k3, chunk, s, bcast_a, bcast_b, bcast_c);
    } else {
      ++workspace.stats().fallback_calls;
      return detail::fallback_mode3_strided_rm(
          handle, workspace, cfg, m1, m2, m3, k1, k2, k3, alpha, x, stride_x, a, lda, stride_a, b,
          ldb, stride_b, c, ldc, stride_c, beta, y, stride_y, batch);
    }
  }

  const double l_bud_c = rtbl.L_c_3 - 0.5 * std::sqrt(static_cast<double>(k3));
  const double l_bud_b = rtbl.L_ba_3 - 0.5 * std::sqrt(static_cast<double>(k2));
  const double l_bud_a = rtbl.L_ba_3 - 0.5 * std::sqrt(static_cast<double>(k1));
  const double l_bud_x = rtbl.L_x_3 - 0.5 * std::sqrt(static_cast<double>(k1 * k2 * k3));

  for (std::size_t b0 = 0; b0 < batch; b0 += chunk) {
    const std::size_t cur = std::min(chunk, batch - b0);
    const auto l =
        detail::compute_mode3_layout(m1, m2, m3, k1, k2, k3, cur, s, bcast_a, bcast_b, bcast_c);

    auto* const a_rns = reinterpret_cast<signed char*>(slab + l.off_a);
    auto* const b_rns = reinterpret_cast<signed char*>(slab + l.off_b);
    auto* const c_rns = reinterpret_cast<signed char*>(slab + l.off_c);
    auto* const buf_rns = reinterpret_cast<signed char*>(slab + l.off_buf_rns);
    auto* const buf_i32 = reinterpret_cast<std::int32_t*>(slab + l.off_buf_i32);
    auto* const mu_a = reinterpret_cast<int*>(slab + l.off_mu_a);
    auto* const ea_raw = reinterpret_cast<int*>(slab + l.off_ea);
    auto* const mu_b = reinterpret_cast<int*>(slab + l.off_mu_b);
    auto* const eb_raw = reinterpret_cast<int*>(slab + l.off_eb);
    auto* const mu_c = reinterpret_cast<int*>(slab + l.off_mu_c);
    auto* const ec_raw = reinterpret_cast<int*>(slab + l.off_ec);
    auto* const mu_x = reinterpret_cast<int*>(slab + l.off_mu_x);
    auto* const ex_raw = reinterpret_cast<int*>(slab + l.off_ex);
    auto* const bits_x = reinterpret_cast<unsigned long long*>(slab + l.off_bits_x);
    auto* const sq_x = reinterpret_cast<double*>(slab + l.off_sq_x);
    auto* const d_anomaly = reinterpret_cast<int*>(slab + l.off_anomaly);

    if (cudaMemsetAsync(d_anomaly, 0, sizeof(int), stream) != cudaSuccess) {
      return CUBLAS_STATUS_EXECUTION_FAILED;
    }

    // 1) Encode A, B, C, X ONCE into centered INT8 residues.
    const detail::StridedSource src_a{
        bcast_a ? a : (a + static_cast<std::ptrdiff_t>(b0) * stride_a),
        lda,
        bcast_a ? 0LL : stride_a,
        0,
        0,
        false};
    if (detail::launch_crt_encode(src_a, true, a_rns, mu_a, ea_raw, nullptr, nullptr, d_anomaly, m1,
                                  l.m1p, k1, l.k1p, l.a_batches, l.plane_a, 0, s, l_bud_a, true,
                                  stream) != cudaSuccess) {
      return CUBLAS_STATUS_EXECUTION_FAILED;
    }
    const detail::StridedSource src_b{
        bcast_b ? b : (b + static_cast<std::ptrdiff_t>(b0) * stride_b),
        ldb,
        bcast_b ? 0LL : stride_b,
        0,
        0,
        false};
    if (detail::launch_crt_encode(src_b, true, b_rns, mu_b, eb_raw, nullptr, nullptr, d_anomaly, m2,
                                  l.m2p, k2, l.k2p, l.b_batches, l.plane_b, 0, s, l_bud_b, true,
                                  stream) != cudaSuccess) {
      return CUBLAS_STATUS_EXECUTION_FAILED;
    }
    const detail::StridedSource src_c{
        bcast_c ? c : (c + static_cast<std::ptrdiff_t>(b0) * stride_c),
        ldc,
        bcast_c ? 0LL : stride_c,
        0,
        0,
        false};
    if (detail::launch_crt_encode(src_c, true, c_rns, mu_c, ec_raw, nullptr, nullptr, d_anomaly, m3,
                                  l.m3p, k3, l.k3p, l.c_batches, l.plane_c, 0, s, l_bud_c, true,
                                  stream) != cudaSuccess) {
      return CUBLAS_STATUS_EXECUTION_FAILED;
    }

    const double* const a_chunk = bcast_a ? a : (a + static_cast<std::ptrdiff_t>(b0) * stride_a);
    const double* const b_chunk = bcast_b ? b : (b + static_cast<std::ptrdiff_t>(b0) * stride_b);
    const double* const c_chunk = bcast_c ? c : (c + static_cast<std::ptrdiff_t>(b0) * stride_c);
    const double* const x_ptr = x + static_cast<std::ptrdiff_t>(b0) * stride_x;
    double* const y_ptr = y + static_cast<std::ptrdiff_t>(b0) * stride_y;
    if (detail::launch_scalar_tensor_stats(x_ptr, k1 * k2, k3, k3, stride_x, mu_x, ex_raw, bits_x,
                                           sq_x, d_anomaly, cur, l_bud_x, stream) != cudaSuccess) {
      return CUBLAS_STATUS_EXECUTION_FAILED;
    }
    if (detail::launch_crt_esc_check(mu_a, ea_raw, l.a_batches * m1, d_anomaly,
                                     cfg.min_effective_bits, stream) != cudaSuccess ||
        detail::launch_crt_esc_check(mu_b, eb_raw, l.b_batches * m2, d_anomaly,
                                     cfg.min_effective_bits, stream) != cudaSuccess ||
        detail::launch_crt_esc_check(mu_c, ec_raw, l.c_batches * m3, d_anomaly,
                                     cfg.min_effective_bits, stream) != cudaSuccess ||
        detail::launch_crt_esc_check(mu_x, ex_raw, cur, d_anomaly, cfg.min_effective_bits,
                                     stream) != cudaSuccess) {
      return CUBLAS_STATUS_EXECUTION_FAILED;
    }

    auto run_local_mode3_fb = [&]() noexcept -> cublasStatus_t {
      detail::record_local_fallback(workspace.stats());
      const cublasStatus_t fb_st = detail::fallback_mode3_strided_rm(
          handle, workspace, cfg, m1, m2, m3, k1, k2, k3, alpha, x_ptr, stride_x, a_chunk, lda,
          bcast_a ? 0LL : stride_a, b_chunk, ldb, bcast_b ? 0LL : stride_b, c_chunk, ldc,
          bcast_c ? 0LL : stride_c, beta, y_ptr, stride_y, cur);
      if (fb_st != CUBLAS_STATUS_SUCCESS) return fb_st;
      slab = workspace.acquire(lay.total_bytes, cfg.max_workspace_bytes, &cap);
      return (slab != nullptr && cap >= lay.total_bytes) ? CUBLAS_STATUS_SUCCESS
                                                         : CUBLAS_STATUS_ALLOC_FAILED;
    };
    if (detail::has_device_anomaly(d_anomaly, stream, cfg)) {
      const cublasStatus_t fb_st = run_local_mode3_fb();
      if (fb_st != CUBLAS_STATUS_SUCCESS) return fb_st;
      continue;
    }

    const dim3 xgrid(static_cast<unsigned>((l.k3p + 31) / 32),
                     static_cast<unsigned>(std::min<std::size_t>((l.m12_pad + 7) / 8, 65535)),
                     static_cast<unsigned>(cur));
    detail::k_crt_encode_scalar_direct<<<xgrid, dim3(32, 8), 0, stream>>>(
        x_ptr, k1 * k2, k3, stride_x, mu_x, ex_raw, buf_rns, l.m12_pad, l.k3p, cur, l.plane_x, s);
    if (cudaGetLastError() != cudaSuccess) return CUBLAS_STATUS_EXECUTION_FAILED;

    // 2) Leg 1 (Mode 3): Z1_i32[m12_pad, m3p] = X_rns[m12_pad, k3p] * C_rns[m3p, k3p]^T
    cublasStatus_t st = detail::run_rns_batched_gemm(
        handle, buf_rns, l.plane_x, c_rns, l.plane_c, buf_i32, l.plane_z1_i32, l.m12_pad, l.m3p,
        l.k3p, cur, s, false, bcast_c, workspace.stats());
    if (st != CUBLAS_STATUS_SUCCESS) {
      const cublasStatus_t fb_st = run_local_mode3_fb();
      if (fb_st != CUBLAS_STATUS_SUCCESS) return fb_st;
      continue;
    }

    // 3) RescaleBE #1 + fused mode-(2,3) permutation -> Z1_rns[m13_pad, k2p] (reuses buf_rns!).
    const dim3 rb1_grid(static_cast<unsigned>((l.k2p + 31) / 32),
                        static_cast<unsigned>(std::min<std::size_t>((l.m13_pad + 7) / 8, 65535)),
                        static_cast<unsigned>(cur));
    detail::k_rescale_be_permute_3d_m23<<<rb1_grid, dim3(32, 8), 0, stream>>>(
        buf_i32, buf_rns, mu_c, mu_x, k1, k2, m3, l.m12_pad, l.m3p, l.m13_pad, l.k2p, cur, bcast_c,
        l.plane_z1_i32, l.plane_z1_rns, rtbl);
    if (cudaGetLastError() != cudaSuccess) return CUBLAS_STATUS_EXECUTION_FAILED;

    // 4) Leg 2 (Mode 2): Z2_i32[m13_pad, m2p] = Z1_rns[m13_pad, k2p] * B_rns[m2p, k2p]^T
    st = detail::run_rns_batched_gemm(handle, buf_rns, l.plane_z1_rns, b_rns, l.plane_b, buf_i32,
                                      l.plane_z2_i32, l.m13_pad, l.m2p, l.k2p, cur, s, false,
                                      bcast_b, workspace.stats());
    if (st != CUBLAS_STATUS_SUCCESS) {
      const cublasStatus_t fb_st = run_local_mode3_fb();
      if (fb_st != CUBLAS_STATUS_SUCCESS) return fb_st;
      continue;
    }

    // 5) RescaleBE #2 + fused mode-(1,2,3) permutation -> Z2_rns[m23_pad, k1p] (reuses buf_rns!).
    const dim3 rb2_grid(static_cast<unsigned>((l.k1p + 31) / 32),
                        static_cast<unsigned>(std::min<std::size_t>((l.m23_pad + 7) / 8, 65535)),
                        static_cast<unsigned>(cur));
    detail::k_rescale_be_permute_3d_m123<<<rb2_grid, dim3(32, 8), 0, stream>>>(
        buf_i32, buf_rns, mu_b, mu_c, mu_x, k1, m2, m3, l.m13_pad, l.m2p, l.m23_pad, l.k1p, cur,
        bcast_b, bcast_c, l.plane_z2_i32, l.plane_z2_rns, rtbl);
    if (cudaGetLastError() != cudaSuccess) return CUBLAS_STATUS_EXECUTION_FAILED;

    // 6) Leg 3 (Mode 1): Y_i32[m1p, m23_pad] = A_rns[m1p, k1p] * Z2_rns[m23_pad, k1p]^T
    st = detail::run_rns_batched_gemm(handle, a_rns, l.plane_a, buf_rns, l.plane_z2_rns, buf_i32,
                                      l.plane_y_i32, l.m1p, l.m23_pad, l.k1p, cur, s, bcast_a,
                                      false, workspace.stats());
    if (st != CUBLAS_STATUS_SUCCESS) {
      const cublasStatus_t fb_st = run_local_mode3_fb();
      if (fb_st != CUBLAS_STATUS_SUCCESS) return fb_st;
      continue;
    }

    // 7) Single final 128-bit CRT decode -> FP64 Y[m1, m2, m3]!
    const dim3 dec_grid(static_cast<unsigned>((m2 * m3 + 31) / 32),
                        static_cast<unsigned>(std::min<std::size_t>((m1 + 7) / 8, 65535)),
                        static_cast<unsigned>(cur));
    detail::k_crt_reconstruct_mode3<<<dec_grid, dim3(32, 8), 0, stream>>>(
        buf_i32, l.plane_y_i32, mu_a, mu_b, mu_c, mu_x, y_ptr, m1, m2, m3, l.m1p, l.m23_pad,
        stride_y, cur, bcast_a, bcast_b, bcast_c, tbl, rtbl, alpha, beta);
    if (cudaGetLastError() != cudaSuccess) return CUBLAS_STATUS_EXECUTION_FAILED;
  }

  ++workspace.stats().calls;
  if (batch > 1) ++workspace.stats().batched_calls;
  ++workspace.stats().crt_calls;
  workspace.stats().emulated_flops +=
      2ULL * static_cast<std::uint64_t>(batch) *
      (static_cast<std::uint64_t>(k1) * static_cast<std::uint64_t>(k2) *
           static_cast<std::uint64_t>(m3) * static_cast<std::uint64_t>(k3) +
       static_cast<std::uint64_t>(k1) * static_cast<std::uint64_t>(m3) *
           static_cast<std::uint64_t>(m2) * static_cast<std::uint64_t>(k2) +
       static_cast<std::uint64_t>(m1) * static_cast<std::uint64_t>(m2) *
           static_cast<std::uint64_t>(m3) * static_cast<std::uint64_t>(k1));
  return CUBLAS_STATUS_SUCCESS;
}

inline cublasStatus_t mode3_tucker_rm(cublasHandle_t handle, cudaStream_t stream,
                                      ozaki::Workspace& workspace, const ozaki::Config& cfg,
                                      std::size_t m1, std::size_t m2, std::size_t m3,
                                      std::size_t k1, std::size_t k2, std::size_t k3, double alpha,
                                      const double* x, const double* a, std::size_t lda,
                                      const double* b, std::size_t ldb, const double* c,
                                      std::size_t ldc, double beta, double* y) noexcept {
  return mode3_tucker_strided_batched_rm(handle, stream, workspace, cfg, m1, m2, m3, k1, k2, k3,
                                         alpha, x, 0LL, a, lda, 0LL, b, ldb, 0LL, c, ldc, 0LL, beta,
                                         y, 0LL, 1);
}

// ============================================================================
// Mode 2: 32-bit Fixed-Mantissa Ozaki-II CRT SGEMM (s = 6..8, single uint64 CRT)
// ============================================================================

namespace detail {

inline cublasStatus_t fallback_sgemm_rm(cublasHandle_t handle, bool trans_a, bool trans_b,
                                        std::size_t m, std::size_t n, std::size_t k, float alpha,
                                        const float* a, std::size_t lda, const float* b,
                                        std::size_t ldb, float beta, float* c,
                                        std::size_t ldc) noexcept {
  const cublasOperation_t op_b = trans_b ? CUBLAS_OP_T : CUBLAS_OP_N;
  const cublasOperation_t op_a = trans_a ? CUBLAS_OP_T : CUBLAS_OP_N;
  return cublasSgemm(handle, op_b, op_a, static_cast<int>(n), static_cast<int>(m),
                     static_cast<int>(k), &alpha, b, static_cast<int>(ldb), a,
                     static_cast<int>(lda), &beta, c, static_cast<int>(ldc));
}

/** Encode one row-major (or transposed) FP32 tile into s centered INT8 CRT planes (`s = 6..8`).
 *  Grid: `(r_pad)`, Block: `256`. */
static __global__ void k_crt_f32_encode(const float* __restrict__ src, std::size_t ld,
                                        std::size_t row_off, std::size_t col_off, bool transpose,
                                        std::size_t r_tile, std::size_t r_pad, std::size_t k_tile,
                                        std::size_t k_pad, std::size_t plane_stride, int s,
                                        double l_budget, signed char* __restrict__ dst,
                                        int* __restrict__ mu_out, int* __restrict__ anomaly_flag) {
  const std::size_t row = blockIdx.x;
  if (row >= r_pad) return;
  const unsigned tid = threadIdx.x;
  const unsigned lane = tid & 31U;
  const unsigned warp = tid >> 5;
  const std::size_t row_cell = row * k_pad;

  if (row >= r_tile || k_tile == 0) {
    for (int p = 0; p < s; ++p) {
      signed char* plane = dst + static_cast<std::size_t>(p) * plane_stride + row_cell;
      for (std::size_t kk = tid; kk < k_pad; kk += 256) plane[kk] = 0;
    }
    return;
  }

  __shared__ double s_val[8];
  __shared__ int s_bad[8];
  __shared__ int s_e;
  __shared__ int s_phi;

  double lmax = 0.0;
  int lbad = 0;
  for (std::size_t kk = tid; kk < k_tile; kk += 256) {
    const float fv = transpose ? src[(col_off + kk) * ld + (row_off + row)]
                               : src[(row_off + row) * ld + (col_off + kk)];
    if (!isfinite(fv)) {
      lbad = 1;
    } else {
      lmax = fmax(lmax, fabs(static_cast<double>(fv)));
    }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    lmax = fmax(lmax, __shfl_xor_sync(0xffffffffU, lmax, off));
    lbad |= __shfl_xor_sync(0xffffffffU, lbad, off);
  }
  if (lane == 0) {
    s_val[warp] = lmax;
    s_bad[warp] = lbad;
  }
  __syncthreads();
  if (tid == 0) {
    double gmax = 0.0;
    int gbad = 0;
    for (int w = 0; w < 8; ++w) {
      gmax = fmax(gmax, s_val[w]);
      gbad |= s_bad[w];
    }
    if (gbad != 0) {
      s_e = kNonFiniteExp;
      mu_out[row] = kNonFiniteExp;
      if (anomaly_flag != nullptr) atomicOr(anomaly_flag, 1);
    } else if (gmax == 0.0) {
      s_e = kZeroExp;
      mu_out[row] = kZeroExp;
    } else {
      const int e = ilogb(gmax);
      s_e = e;
      if ((e > kExtremeF32ExpLimit || e < -kExtremeF32ExpLimit) && anomaly_flag != nullptr) {
        atomicOr(anomaly_flag, 2);
      }
    }
  }
  __syncthreads();

  if (s_e == kZeroExp || s_e == kNonFiniteExp) {
    for (int p = 0; p < s; ++p) {
      signed char* plane = dst + static_cast<std::size_t>(p) * plane_stride + row_cell;
      for (std::size_t kk = tid; kk < k_pad; kk += 256) plane[kk] = 0;
    }
    return;
  }

  const int e = s_e;
  bool fast_inv = false;
  const double inv_scale = make_inv_pow2_scale(e, fast_inv);
  double lsq = 0.0;
  for (std::size_t kk = tid; kk < k_tile; kk += 256) {
    const float fv = transpose ? src[(col_off + kk) * ld + (row_off + row)]
                               : src[(row_off + row) * ld + (col_off + kk)];
    const double u = scale_extract_pow2(static_cast<double>(fv), e, fast_inv, inv_scale);
    lsq = __fma_rn(u, u, lsq);
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) lsq += __shfl_xor_sync(0xffffffffU, lsq, off);
  if (lane == 0) s_val[warp] = lsq;
  __syncthreads();
  if (tid == 0) {
    double gsq = 0.0;
    for (int w = 0; w < 8; ++w) gsq += s_val[w];
    const int phi = static_cast<int>(floor(log2(l_budget / sqrt(gsq))));
    s_phi = phi;
    mu_out[row] = phi - e;
  }
  __syncthreads();

  const int phi = s_phi;
  bool fast_phi = false;
  const double phi_scale = make_pos_pow2_scale(phi, fast_phi);
  for (std::size_t kk = tid; kk < k_pad; kk += 256) {
    if (kk >= k_tile) {
      for (int p = 0; p < s; ++p)
        dst[static_cast<std::size_t>(p) * plane_stride + row_cell + kk] = 0;
    } else {
      const float fv = transpose ? src[(col_off + kk) * ld + (row_off + row)]
                                 : src[(row_off + row) * ld + (col_off + kk)];
      const double u = scale_extract_pow2(static_cast<double>(fv), e, fast_inv, inv_scale);
      const std::int64_t q = __double2ll_rn(scale_phi_pow2(u, phi, fast_phi, phi_scale));
      for (int p = 0; p < s; ++p) {
        dst[static_cast<std::size_t>(p) * plane_stride + row_cell + kk] = d_centered_mod_i64(q, p);
      }
    }
  }
}

/** Single-uint64 CRT decode for s = 6..8 -> FP32 destination matrix C. */
static __global__ void k_crt_f32_reconstruct_u64(
    const std::int32_t* __restrict__ c_i32, std::size_t plane_stride, const int* __restrict__ mu_a,
    const int* __restrict__ mu_b, float* __restrict__ c_dst, std::size_t ldc, std::size_t m_off,
    std::size_t n_off, std::size_t m_tile, std::size_t n_tile, std::size_t n_pad, CrtTableU64 tbl,
    float alpha, float beta, bool first_k_tile) {
  const std::size_t j = static_cast<std::size_t>(blockIdx.x) * 32 + threadIdx.x;
  if (j >= n_tile) return;
  const int nb = mu_b[j];
  const std::size_t i_step = static_cast<std::size_t>(gridDim.y) * 8;
  std::int32_t res[kMaxF32Moduli];
  for (std::size_t i = static_cast<std::size_t>(blockIdx.y) * 8 + threadIdx.y; i < m_tile;
       i += i_step) {
    const int ma = mu_a[i];
    float& out = c_dst[(m_off + i) * ldc + (n_off + j)];
    if (ma == kNonFiniteExp || nb == kNonFiniteExp) {
      out = nanf("");
      continue;
    }
    double term = 0.0;
    if (ma != kZeroExp && nb != kZeroExp) {
      const std::size_t cell = i * n_pad + j;
      for (int p = 0; p < tbl.s; ++p) {
        res[p] = c_i32[static_cast<std::size_t>(p) * plane_stride + cell];
      }
      const std::int64_t ci = crt_reconstruct_i64_with_table(res, tbl);
      if (ci != 0) term = scale_f64_pow2(static_cast<double>(ci), -(ma + nb));
    }
    const double a_d = static_cast<double>(alpha);
    if (first_k_tile) {
      out = static_cast<float>(
          (beta == 0.0f)
              ? (a_d * term)
              : __fma_rn(a_d, term, static_cast<double>(beta) * static_cast<double>(out)));
    } else {
      out = static_cast<float>(__fma_rn(a_d, term, static_cast<double>(out)));
    }
  }
}

// ============================================================================
// Mode 3: 112-bit Double-Double Ozaki-II CRT (s = 30, U256 -> (hi, lo) DD)
// ============================================================================

/** Encode one FP64 tile into s = 30 centered INT8 CRT planes via exact IEEE-754 bit unpacking
 *  (zero quantization error up to ~2^56 intra-row dynamic range; sets anomaly bit 1 on NaN/Inf/
 *  extreme exp, bit 2 on significant truncation |val| >= 2^{e - 108}). */
static __global__ void k_crt_dd30_encode(const double* __restrict__ src, std::size_t ld,
                                         std::size_t row_off, std::size_t col_off, bool transpose,
                                         std::size_t r_tile, std::size_t r_pad, std::size_t k_tile,
                                         std::size_t k_pad, std::size_t plane_stride,
                                         double l_budget, signed char* __restrict__ dst,
                                         int* __restrict__ mu_out, int* __restrict__ e_raw_out,
                                         int* __restrict__ status_flag) {
  const std::size_t row = blockIdx.x;
  if (row >= r_pad) return;
  const unsigned tid = threadIdx.x;
  const unsigned lane = tid & 31U;
  const unsigned warp = tid >> 5;
  const std::size_t row_cell = row * k_pad;

  if (row >= r_tile || k_tile == 0) {
    for (int p = 0; p < kDDModuli; ++p) {
      signed char* plane = dst + static_cast<std::size_t>(p) * plane_stride + row_cell;
      for (std::size_t kk = tid; kk < k_pad; kk += 256) plane[kk] = 0;
    }
    return;
  }

  __shared__ double s_val[8];
  __shared__ int s_bad[8];
  __shared__ int s_e;
  __shared__ int s_phi;

  double lmax = 0.0;
  int lbad = 0;
  for (std::size_t kk = tid; kk < k_tile; kk += 256) {
    const double v = transpose ? src[(col_off + kk) * ld + (row_off + row)]
                               : src[(row_off + row) * ld + (col_off + kk)];
    if (!isfinite(v)) {
      lbad = 1;
    } else {
      lmax = fmax(lmax, fabs(v));
    }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    lmax = fmax(lmax, __shfl_xor_sync(0xffffffffU, lmax, off));
    lbad |= __shfl_xor_sync(0xffffffffU, lbad, off);
  }
  if (lane == 0) {
    s_val[warp] = lmax;
    s_bad[warp] = lbad;
  }
  __syncthreads();
  if (tid == 0) {
    double gmax = 0.0;
    int gbad = 0;
    for (int w = 0; w < 8; ++w) {
      gmax = fmax(gmax, s_val[w]);
      gbad |= s_bad[w];
    }
    if (gbad != 0) {
      s_e = kNonFiniteExp;
      mu_out[row] = kNonFiniteExp;
      e_raw_out[row] = kNonFiniteExp;
      if (status_flag != nullptr) atomicOr(status_flag, 1);
    } else if (gmax == 0.0) {
      s_e = kZeroExp;
      mu_out[row] = kZeroExp;
      e_raw_out[row] = kZeroExp;
    } else {
      const int e = ilogb(gmax);
      s_e = e;
      e_raw_out[row] = e;
      if ((e > kExtremeExpLimit || e < -kExtremeExpLimit) && status_flag != nullptr) {
        atomicOr(status_flag, 1);
      }
    }
  }
  __syncthreads();

  if (s_e == kZeroExp || s_e == kNonFiniteExp) {
    for (int p = 0; p < kDDModuli; ++p) {
      signed char* plane = dst + static_cast<std::size_t>(p) * plane_stride + row_cell;
      for (std::size_t kk = tid; kk < k_pad; kk += 256) plane[kk] = 0;
    }
    return;
  }

  const int e = s_e;
  bool fast_inv = false;
  const double inv_scale = make_inv_pow2_scale(e, fast_inv);
  double lsq = 0.0;
  for (std::size_t kk = tid; kk < k_tile; kk += 256) {
    const double v = transpose ? src[(col_off + kk) * ld + (row_off + row)]
                               : src[(row_off + row) * ld + (col_off + kk)];
    const double u = scale_extract_pow2(v, e, fast_inv, inv_scale);
    lsq = __fma_rn(u, u, lsq);
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) lsq += __shfl_xor_sync(0xffffffffU, lsq, off);
  if (lane == 0) s_val[warp] = lsq;
  __syncthreads();
  if (tid == 0) {
    double gsq = 0.0;
    for (int w = 0; w < 8; ++w) gsq += s_val[w];
    int phi = static_cast<int>(floor(log2(l_budget / sqrt(gsq))));
    if (phi > 112) phi = 112;
    s_phi = phi;
    mu_out[row] = phi - e;
    if (phi < 104 && status_flag != nullptr) atomicOr(status_flag, 1);
  }
  __syncthreads();

  const int phi = s_phi;
  const double min_sig = ldexp(1.0, e - 108);
  int local_trunc = 0;
  for (std::size_t kk = tid; kk < k_pad; kk += 256) {
    if (kk >= k_tile) {
      for (int p = 0; p < kDDModuli; ++p) {
        dst[static_cast<std::size_t>(p) * plane_stride + row_cell + kk] = 0;
      }
    } else {
      const double v = transpose ? src[(col_off + kk) * ld + (row_off + row)]
                                 : src[(row_off + row) * ld + (col_off + kk)];
      U128 mag{0ULL, 0ULL};
      bool neg = false;
      bool trunc = false;
      fp64_to_scaled_u128(v, e, phi, mag, neg, trunc);
      if (trunc && v != 0.0 && fabs(v) >= min_sig) local_trunc = 1;
      for (int p = 0; p < kDDModuli; ++p) {
        dst[static_cast<std::size_t>(p) * plane_stride + row_cell + kk] =
            centered_mod30_u128(mag, neg, p);
      }
    }
  }
  if (local_trunc != 0 && status_flag != nullptr) atomicOr(status_flag, 2);
}

/** Exact U256 CRT decode for s = 30 -> TwoSum 106-bit (c_hi, c_lo) accumulator across K tiles. */
static __global__ void k_crt_dd30_reconstruct(
    const std::int32_t* __restrict__ c_i32, std::size_t plane_stride, const int* __restrict__ mu_a,
    const int* __restrict__ mu_b, double* __restrict__ c_hi, double* __restrict__ c_lo,
    std::size_t m_tile, std::size_t n_tile, std::size_t n_pad, bool first_k_tile) {
  const std::size_t j = static_cast<std::size_t>(blockIdx.x) * 32 + threadIdx.x;
  if (j >= n_tile) return;
  const int nb = mu_b[j];
  const std::size_t i_step = static_cast<std::size_t>(gridDim.y) * 8;
  std::int32_t res[kDDModuli];
  for (std::size_t i = static_cast<std::size_t>(blockIdx.y) * 8 + threadIdx.y; i < m_tile;
       i += i_step) {
    const int ma = mu_a[i];
    const std::size_t out_idx = i * n_tile + j;
    double hi = 0.0, lo = 0.0;
    if (ma != kZeroExp && nb != kZeroExp && ma != kNonFiniteExp && nb != kNonFiniteExp) {
      const std::size_t cell = i * n_pad + j;
      for (int p = 0; p < kDDModuli; ++p) {
        res[p] = c_i32[static_cast<std::size_t>(p) * plane_stride + cell];
      }
      crt_reconstruct_dd_s30(res, kDevCrtTableDD30, hi, lo);
      const int exp_shift = -(ma + nb);
      if (hi != 0.0) hi = scale_f64_pow2(hi, exp_shift);
      if (lo != 0.0) lo = scale_f64_pow2(lo, exp_shift);
    }
    if (first_k_tile) {
      c_hi[out_idx] = hi;
      c_lo[out_idx] = lo;
    } else {
      double s1 = 0.0, e1 = 0.0;
      oz2_two_sum(c_hi[out_idx], hi, s1, e1);
      const double lo_sum = __dadd_rn(__dadd_rn(c_lo[out_idx], lo), e1);
      oz2_two_sum(s1, lo_sum, c_hi[out_idx], c_lo[out_idx]);
    }
  }
}

/** Check whether dynamic-range truncation (bit 2) actually suffered catastrophic cancellation
 *  (|C_hi| < 2^{-58} * 2^{ea + eb}) -> sets bit 4 so caller falls back cleanly to scalar DD. */
static __global__ void k_crt_dd30_check_cancel(std::size_t m_tile, std::size_t n_tile,
                                               const int* __restrict__ ea_raw,
                                               const int* __restrict__ eb_raw,
                                               const double* __restrict__ c_hi,
                                               int* __restrict__ status_flag) {
  if ((*status_flag & 2) == 0) return;
  const std::size_t total = m_tile * n_tile;
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const std::size_t i = idx / n_tile;
  const std::size_t j = idx - i * n_tile;
  const int ea = ea_raw[i];
  const int eb = eb_raw[j];
  if (ea == kZeroExp || eb == kZeroExp || ea == kNonFiniteExp || eb == kNonFiniteExp) return;
  const double scale = scale_f64_pow2(1.0, ea + eb - 58);
  if (fabs(c_hi[idx]) < scale) atomicOr(status_flag, 4);
}

static __global__ void k_crt_dd30_finalize(
    std::size_t m_tile, std::size_t n_tile, std::size_t m_off, std::size_t n_off, std::size_t ldc,
    double alpha, double beta, const double* __restrict__ c_hi, const double* __restrict__ c_lo,
    double* __restrict__ c_dst, double* __restrict__ c_hi_out, double* __restrict__ c_lo_out) {
  const std::size_t total = m_tile * n_tile;
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const std::size_t i = idx / n_tile;
  const std::size_t j = idx - i * n_tile;
  const std::size_t dst_idx = (m_off + i) * ldc + (n_off + j);
  const double p_hi = __dmul_rn(alpha, c_hi[idx]);
  const double p_lo = __fma_rn(alpha, c_hi[idx], -p_hi);
  const double t_lo = __fma_rn(alpha, c_lo[idx], p_lo);
  double r_hi = 0.0, r_lo = 0.0;
  oz2_two_sum(p_hi, t_lo, r_hi, r_lo);
  if (beta != 0.0) {
    const double b_hi = __dmul_rn(beta, c_dst[dst_idx]);
    const double b_lo = __fma_rn(beta, c_dst[dst_idx], -b_hi);
    double s1 = 0.0, e1 = 0.0;
    oz2_two_sum(r_hi, b_hi, s1, e1);
    const double lo_sum = __dadd_rn(__dadd_rn(r_lo, b_lo), e1);
    oz2_two_sum(s1, lo_sum, r_hi, r_lo);
  }
  c_dst[dst_idx] = __dadd_rn(r_hi, r_lo);
  if (c_hi_out != nullptr) c_hi_out[dst_idx] = r_hi;
  if (c_lo_out != nullptr) c_lo_out[dst_idx] = r_lo;
}

}  // namespace detail

/** Mode 2: 32-bit fixed-mantissa Ozaki-II CRT row-major SGEMM (`s = 6, 7, 8`). */
inline cublasStatus_t sgemm_rm(cublasHandle_t handle, cudaStream_t stream,
                               ozaki::Workspace& workspace, const ozaki::Config& cfg, bool trans_a,
                               bool trans_b, std::size_t m, std::size_t n, std::size_t k,
                               float alpha, const float* a, std::size_t lda, const float* b,
                               std::size_t ldb, float beta, float* c, std::size_t ldc) noexcept {
  if (m == 0 || n == 0 || k == 0) return CUBLAS_STATUS_SUCCESS;
  if (!std::isfinite(alpha) || !std::isfinite(beta) || alpha == 0.0f ||
      cfg.f32_crt_moduli < kMinF32Moduli || cfg.f32_crt_moduli > kMaxF32Moduli || !cfg.enabled) {
    ++workspace.stats().fallback_calls;
    return detail::fallback_sgemm_rm(handle, trans_a, trans_b, m, n, k, alpha, a, lda, b, ldb, beta,
                                     c, ldc);
  }
  const CrtTableU64& tbl = table_for_f32_moduli(cfg.f32_crt_moduli);
  const int s = tbl.s;
  const std::size_t max_k = std::min<std::size_t>(cfg.max_k_tile, kHardMaxKTile);

  auto need_bytes = [&](std::size_t mt, std::size_t nt, std::size_t kt) -> std::size_t {
    const std::size_t mp = detail::align_up(mt, detail::kPadAlign);
    const std::size_t np = detail::align_up(nt, detail::kPadAlign);
    const std::size_t kp = detail::align_up(kt, detail::kPadAlign);
    std::size_t cur = 0;
    cur = detail::align_up(cur + static_cast<std::size_t>(s) * mp * kp, detail::kSlabAlign);
    cur = detail::align_up(cur + static_cast<std::size_t>(s) * np * kp, detail::kSlabAlign);
    cur = detail::align_up(cur + static_cast<std::size_t>(s) * mp * np * sizeof(std::int32_t),
                           detail::kSlabAlign);
    cur = detail::align_up(cur + (mt + nt + 4) * sizeof(int), detail::kSlabAlign);
    return cur;
  };

  std::size_t mt = m, nt = n, kt = std::min(k, max_k);
  const std::size_t req = std::min(need_bytes(mt, nt, kt), cfg.max_workspace_bytes);
  std::size_t cap = 0;
  std::byte* const slab = workspace.acquire(req, cfg.max_workspace_bytes, &cap);
  if (slab == nullptr || cap == 0) {
    ++workspace.stats().fallback_calls;
    return detail::fallback_sgemm_rm(handle, trans_a, trans_b, m, n, k, alpha, a, lda, b, ldb, beta,
                                     c, ldc);
  }
  while (need_bytes(mt, nt, kt) > cap) {
    if (kt > 256)
      kt = std::max<std::size_t>(256, kt / 2);
    else if (mt >= nt && mt > 64)
      mt = std::max<std::size_t>(64, mt / 2);
    else if (nt > 64)
      nt = std::max<std::size_t>(64, nt / 2);
    else {
      ++workspace.stats().fallback_calls;
      return detail::fallback_sgemm_rm(handle, trans_a, trans_b, m, n, k, alpha, a, lda, b, ldb,
                                       beta, c, ldc);
    }
  }

  const std::int32_t one_i = 1, zero_i = 0;
  for (std::size_t k0 = 0; k0 < k; k0 += kt) {
    const std::size_t cur_k = std::min(kt, k - k0);
    const std::size_t kp = detail::align_up(cur_k, detail::kPadAlign);
    const bool first_k = (k0 == 0);
    const double l_budget = tbl.L_gemm - 0.5 * std::sqrt(static_cast<double>(cur_k));
    for (std::size_t m0 = 0; m0 < m; m0 += mt) {
      const std::size_t cur_m = std::min(mt, m - m0);
      const std::size_t mp = detail::align_up(cur_m, detail::kPadAlign);
      for (std::size_t n0 = 0; n0 < n; n0 += nt) {
        const std::size_t cur_n = std::min(nt, n - n0);
        const std::size_t np = detail::align_up(cur_n, detail::kPadAlign);
        const std::size_t ps_a = mp * kp, ps_b = np * kp, ps_c = mp * np;
        std::size_t cur = 0;
        auto* const a_rns = reinterpret_cast<signed char*>(slab + cur);
        cur = detail::align_up(cur + static_cast<std::size_t>(s) * ps_a, detail::kSlabAlign);
        auto* const b_rns = reinterpret_cast<signed char*>(slab + cur);
        cur = detail::align_up(cur + static_cast<std::size_t>(s) * ps_b, detail::kSlabAlign);
        auto* const c_i32 = reinterpret_cast<std::int32_t*>(slab + cur);
        cur = detail::align_up(cur + static_cast<std::size_t>(s) * ps_c * sizeof(std::int32_t),
                               detail::kSlabAlign);
        auto* const mu_a = reinterpret_cast<int*>(slab + cur);
        auto* const mu_b = mu_a + cur_m;
        auto* const d_anom = mu_b + cur_n;

        if (cudaMemsetAsync(d_anom, 0, sizeof(int), stream) != cudaSuccess) {
          return CUBLAS_STATUS_EXECUTION_FAILED;
        }
        detail::k_crt_f32_encode<<<static_cast<unsigned>(mp), 256, 0, stream>>>(
            a, lda, m0, k0, trans_a, cur_m, mp, cur_k, kp, ps_a, s, l_budget, a_rns, mu_a, d_anom);
        detail::k_crt_f32_encode<<<static_cast<unsigned>(np), 256, 0, stream>>>(
            b, ldb, n0, k0, !trans_b, cur_n, np, cur_k, kp, ps_b, s, l_budget, b_rns, mu_b, d_anom);
        if (cudaGetLastError() != cudaSuccess) return CUBLAS_STATUS_EXECUTION_FAILED;

        const float beta_eff = first_k ? beta : 1.0f;
        const float* const a_tile = trans_a ? (a + k0 * lda + m0) : (a + m0 * lda + k0);
        const float* const b_tile = trans_b ? (b + n0 * ldb + k0) : (b + k0 * ldb + n0);
        float* const c_tile = c + m0 * ldc + n0;
        if (detail::has_device_anomaly(d_anom, stream, cfg)) {
          detail::record_local_fallback(workspace.stats());
          const cublasStatus_t fb_st =
              detail::fallback_sgemm_rm(handle, trans_a, trans_b, cur_m, cur_n, cur_k, alpha,
                                        a_tile, lda, b_tile, ldb, beta_eff, c_tile, ldc);
          if (fb_st != CUBLAS_STATUS_SUCCESS) return fb_st;
          continue;
        }

        const cublasStatus_t st = cublasGemmStridedBatchedEx(
            handle, CUBLAS_OP_T, CUBLAS_OP_N, static_cast<int>(np), static_cast<int>(mp),
            static_cast<int>(kp), &one_i, b_rns, CUDA_R_8I, static_cast<int>(kp),
            static_cast<long long>(ps_b), a_rns, CUDA_R_8I, static_cast<int>(kp),
            static_cast<long long>(ps_a), &zero_i, c_i32, CUDA_R_32I, static_cast<int>(np),
            static_cast<long long>(ps_c), s, CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT);
        if (st != CUBLAS_STATUS_SUCCESS) {
          detail::record_local_fallback(workspace.stats());
          const cublasStatus_t fb_st =
              detail::fallback_sgemm_rm(handle, trans_a, trans_b, cur_m, cur_n, cur_k, alpha,
                                        a_tile, lda, b_tile, ldb, beta_eff, c_tile, ldc);
          if (fb_st != CUBLAS_STATUS_SUCCESS) return fb_st;
          continue;
        }
        workspace.stats().int8_gemms += static_cast<std::uint64_t>(s);

        const unsigned gx = static_cast<unsigned>((cur_n + 31) / 32);
        const unsigned gy = static_cast<unsigned>(std::min<std::size_t>((cur_m + 7) / 8, 65535));
        detail::k_crt_f32_reconstruct_u64<<<dim3(gx, gy, 1U), dim3(32, 8), 0, stream>>>(
            c_i32, ps_c, mu_a, mu_b, c, ldc, m0, n0, cur_m, cur_n, np, tbl, alpha, beta, first_k);
        if (cudaGetLastError() != cudaSuccess) return CUBLAS_STATUS_EXECUTION_FAILED;
      }
    }
  }
  ++workspace.stats().calls;
  ++workspace.stats().crt_calls;
  workspace.stats().emulated_flops += 2ULL * static_cast<std::uint64_t>(m) *
                                      static_cast<std::uint64_t>(n) * static_cast<std::uint64_t>(k);
  return CUBLAS_STATUS_SUCCESS;
}

/** Mode 3: 112-bit Double-Double Ozaki-II CRT row-major GEMM (`s = 30`, 30 INT8 GEMMs vs 136).
 *  Returns CUBLAS_STATUS_NOT_SUPPORTED (leaving `c` untouched) if dynamic range / cancellation
 *  exceeds 112-bit fixed-point bounds or VRAM cannot satisfy tiling. */
inline cublasStatus_t dd_gemm_rm(cublasHandle_t handle, cudaStream_t stream,
                                 ozaki::Workspace& workspace, const ozaki::Config& cfg,
                                 bool trans_a, bool trans_b, std::size_t m, std::size_t n,
                                 std::size_t k, double alpha, const double* a, std::size_t lda,
                                 const double* b, std::size_t ldb, double beta, double* c,
                                 std::size_t ldc, double* c_hi_out = nullptr,
                                 double* c_lo_out = nullptr) noexcept {
  if (m == 0 || n == 0) return CUBLAS_STATUS_SUCCESS;
  if (k == 0 || alpha == 0.0 || !std::isfinite(alpha) || !std::isfinite(beta) || !cfg.enabled) {
    return CUBLAS_STATUS_NOT_SUPPORTED;
  }
  const std::size_t max_k = std::min<std::size_t>(cfg.max_k_tile, kHardMaxKTile);

  auto need_bytes = [&](std::size_t mt, std::size_t nt, std::size_t kt) -> std::size_t {
    const std::size_t mp = detail::align_up(mt, detail::kPadAlign);
    const std::size_t np = detail::align_up(nt, detail::kPadAlign);
    const std::size_t kp = detail::align_up(kt, detail::kPadAlign);
    std::size_t cur = 0;
    cur = detail::align_up(cur + static_cast<std::size_t>(kDDModuli) * mp * kp, detail::kSlabAlign);
    cur = detail::align_up(cur + static_cast<std::size_t>(kDDModuli) * np * kp, detail::kSlabAlign);
    cur =
        detail::align_up(cur + static_cast<std::size_t>(kDDModuli) * mp * np * sizeof(std::int32_t),
                         detail::kSlabAlign);
    cur = detail::align_up(cur + 2ULL * mt * nt * sizeof(double), detail::kSlabAlign);
    cur = detail::align_up(cur + (2ULL * (mt + nt) + 4) * sizeof(int), detail::kSlabAlign);
    return cur;
  };

  std::size_t mt = m, nt = n, kt = std::min(k, max_k);
  const std::size_t req = std::min(need_bytes(mt, nt, kt), cfg.max_workspace_bytes);
  std::size_t cap = 0;
  std::byte* const slab = workspace.acquire(req, cfg.max_workspace_bytes, &cap);
  if (slab == nullptr || cap == 0) return CUBLAS_STATUS_ALLOC_FAILED;
  while (need_bytes(mt, nt, kt) > cap) {
    if (kt > 256)
      kt = std::max<std::size_t>(256, kt / 2);
    else if (mt >= nt && mt > 64)
      mt = std::max<std::size_t>(64, mt / 2);
    else if (nt > 64)
      nt = std::max<std::size_t>(64, nt / 2);
    else
      return CUBLAS_STATUS_ALLOC_FAILED;
  }

  const std::int32_t one_i = 1, zero_i = 0;
  const bool single_k = (k <= kt);

  for (std::size_t m0 = 0; m0 < m; m0 += mt) {
    const std::size_t cur_m = std::min(mt, m - m0);
    const std::size_t mp = detail::align_up(cur_m, detail::kPadAlign);
    for (std::size_t n0 = 0; n0 < n; n0 += nt) {
      const std::size_t cur_n = std::min(nt, n - n0);
      const std::size_t np = detail::align_up(cur_n, detail::kPadAlign);
      const std::size_t ps_c = mp * np;

      // Layout c_hi / c_lo / status at stable offsets across K-tiles for this (m0, n0) tile.
      const std::size_t kp_max = detail::align_up(std::min(kt, k), detail::kPadAlign);
      std::size_t cur = 0;
      auto* const a_rns = reinterpret_cast<signed char*>(slab + cur);
      cur = detail::align_up(cur + static_cast<std::size_t>(kDDModuli) * mp * kp_max,
                             detail::kSlabAlign);
      auto* const b_rns = reinterpret_cast<signed char*>(slab + cur);
      cur = detail::align_up(cur + static_cast<std::size_t>(kDDModuli) * np * kp_max,
                             detail::kSlabAlign);
      auto* const c_i32 = reinterpret_cast<std::int32_t*>(slab + cur);
      cur =
          detail::align_up(cur + static_cast<std::size_t>(kDDModuli) * ps_c * sizeof(std::int32_t),
                           detail::kSlabAlign);
      auto* const d_c_hi = reinterpret_cast<double*>(slab + cur);
      auto* const d_c_lo = d_c_hi + cur_m * cur_n;
      cur = detail::align_up(cur + 2ULL * cur_m * cur_n * sizeof(double), detail::kSlabAlign);
      auto* const mu_a = reinterpret_cast<int*>(slab + cur);
      auto* const mu_b = mu_a + cur_m;
      auto* const ea_raw = mu_b + cur_n;
      auto* const eb_raw = ea_raw + cur_m;
      auto* const d_status = eb_raw + cur_n;

      if (cudaMemsetAsync(d_status, 0, sizeof(int), stream) != cudaSuccess) {
        return CUBLAS_STATUS_EXECUTION_FAILED;
      }

      for (std::size_t k0 = 0; k0 < k; k0 += kt) {
        const std::size_t cur_k = std::min(kt, k - k0);
        const std::size_t kp = detail::align_up(cur_k, detail::kPadAlign);
        const std::size_t ps_a = mp * kp, ps_b = np * kp;
        const bool first_k = (k0 == 0);
        const double l_budget = kCrtTableDD30.L_gemm - 0.5 * std::sqrt(static_cast<double>(cur_k));

        detail::k_crt_dd30_encode<<<static_cast<unsigned>(mp), 256, 0, stream>>>(
            a, lda, m0, k0, trans_a, cur_m, mp, cur_k, kp, ps_a, l_budget, a_rns, mu_a, ea_raw,
            d_status);
        detail::k_crt_dd30_encode<<<static_cast<unsigned>(np), 256, 0, stream>>>(
            b, ldb, n0, k0, !trans_b, cur_n, np, cur_k, kp, ps_b, l_budget, b_rns, mu_b, eb_raw,
            d_status);
        if (cudaGetLastError() != cudaSuccess) return CUBLAS_STATUS_EXECUTION_FAILED;

        const cublasStatus_t st = cublasGemmStridedBatchedEx(
            handle, CUBLAS_OP_T, CUBLAS_OP_N, static_cast<int>(np), static_cast<int>(mp),
            static_cast<int>(kp), &one_i, b_rns, CUDA_R_8I, static_cast<int>(kp),
            static_cast<long long>(ps_b), a_rns, CUDA_R_8I, static_cast<int>(kp),
            static_cast<long long>(ps_a), &zero_i, c_i32, CUDA_R_32I, static_cast<int>(np),
            static_cast<long long>(ps_c), kDDModuli, CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT);
        if (st != CUBLAS_STATUS_SUCCESS) return st;
        workspace.stats().int8_gemms += static_cast<std::uint64_t>(kDDModuli);

        const unsigned gx = static_cast<unsigned>((cur_n + 31) / 32);
        const unsigned gy = static_cast<unsigned>(std::min<std::size_t>((cur_m + 7) / 8, 65535));
        detail::k_crt_dd30_reconstruct<<<dim3(gx, gy, 1U), dim3(32, 8), 0, stream>>>(
            c_i32, ps_c, mu_a, mu_b, d_c_hi, d_c_lo, cur_m, cur_n, np, first_k);
        if (cudaGetLastError() != cudaSuccess) return CUBLAS_STATUS_EXECUTION_FAILED;
      }

      const std::size_t elems = cur_m * cur_n;
      const unsigned blocks = static_cast<unsigned>((elems + 255) / 256);
      if (single_k) {
        detail::k_crt_dd30_check_cancel<<<blocks, 256, 0, stream>>>(cur_m, cur_n, ea_raw, eb_raw,
                                                                    d_c_hi, d_status);
        if (cudaGetLastError() != cudaSuccess) return CUBLAS_STATUS_EXECUTION_FAILED;
      }
      cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
      const cudaError_t cap_err = cudaStreamIsCapturing(stream, &cap_status);
      if (cap_err != cudaSuccess) {
        (void)cudaGetLastError();
        return CUBLAS_STATUS_EXECUTION_FAILED;
      }
      if (cap_status != cudaStreamCaptureStatusNone) {
        ++workspace.stats().fallback_calls;
        return CUBLAS_STATUS_NOT_SUPPORTED;
      }
      int h_status = 0;
      // Drain the stream on early return so the async D2H write never outlives stack local
      // `h_status`.
      runtime::CudaStreamDrainGuard drain(stream);
      drain.arm();
      if (cudaMemcpyAsync(&h_status, d_status, sizeof(int), cudaMemcpyDeviceToHost, stream) !=
              cudaSuccess ||
          cudaStreamSynchronize(stream) != cudaSuccess) {
        return CUBLAS_STATUS_EXECUTION_FAILED;
      }
      drain.disarm();
      if ((h_status & (1 | 4)) != 0 || (!single_k && (h_status & 2) != 0)) {
        ++workspace.stats().fallback_calls;
        return CUBLAS_STATUS_NOT_SUPPORTED;
      }

      detail::k_crt_dd30_finalize<<<blocks, 256, 0, stream>>>(
          cur_m, cur_n, m0, n0, ldc, alpha, beta, d_c_hi, d_c_lo, c, c_hi_out, c_lo_out);
      if (cudaGetLastError() != cudaSuccess) return CUBLAS_STATUS_EXECUTION_FAILED;
    }
  }
  ++workspace.stats().calls;
  ++workspace.stats().crt_calls;
  workspace.stats().emulated_flops += 2ULL * static_cast<std::uint64_t>(m) *
                                      static_cast<std::uint64_t>(n) * static_cast<std::uint64_t>(k);
  return CUBLAS_STATUS_SUCCESS;
}

}  // namespace generativeqc::tensor::ozaki_ii

#endif  // GENERATIVEQC_TENSOR_CUDA_OZAKI_II_CUH
