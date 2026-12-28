#include <cublas_v2.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "core/finite_reductions.hpp"
#include "f12/generated_f12_cabs_singles_cuda.cuh"
#include "f12/generated_f12_mp2_molecular_pair_cuda.cuh"
#include "f12/generated_f12_mp2_opp_spin_cuda.cuh"
#include "f12/generated_f12_mp2_same_spin_cuda.cuh"
#include "posthf/f12_molecular.hpp"
#include "posthf/f12_runtime.hpp"
#include "runtime/cuda_device_scope.hpp"
#include "runtime/cuda_stack_lease.hpp"
#include "runtime/f12_profile.hpp"
#include "tensor/cuda_contraction.cuh"
#include "tensor/cuda_dense_operations.hpp"

namespace generativeqc::f12 {
namespace {

void check_cuda(cudaError_t status, const char* context) {
  if (status != cudaSuccess) {
    throw std::runtime_error(std::string(context) + ": " + cudaGetErrorString(status));
  }
}

void check_cublas(cublasStatus_t status, const char* context) {
  if (status != CUBLAS_STATUS_SUCCESS) {
    throw std::runtime_error(std::string(context) + ": cuBLAS error " +
                             std::to_string(static_cast<int>(status)));
  }
}

template <typename T>
class DeviceBuffer {
 public:
  DeviceBuffer() = default;
  explicit DeviceBuffer(std::size_t count) : count_(count) {
    if (count_ == 0) {
      return;
    }
    if (count_ > std::numeric_limits<std::size_t>::max() / sizeof(T)) {
      throw std::length_error("DeviceBuffer byte size overflow");
    }
    check_cuda(cudaMalloc(&ptr_, count_ * sizeof(T)), "cudaMalloc");
  }
  ~DeviceBuffer() noexcept {
    if (ptr_ != nullptr) {
      cudaFree(ptr_);
    }
  }
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;
  DeviceBuffer(DeviceBuffer&& other) noexcept
      : ptr_(std::exchange(other.ptr_, nullptr)), count_(std::exchange(other.count_, 0)) {}
  DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
    if (this != &other) {
      if (ptr_ != nullptr) {
        cudaFree(ptr_);
      }
      ptr_ = std::exchange(other.ptr_, nullptr);
      count_ = std::exchange(other.count_, 0);
    }
    return *this;
  }

  T* data() noexcept { return ptr_; }
  const T* data() const noexcept { return ptr_; }
  std::size_t size() const noexcept { return count_; }

 private:
  T* ptr_{nullptr};
  std::size_t count_{0};
};

DeviceBuffer<double> make_zero_device_buffer(std::size_t count, cudaStream_t stream) {
  DeviceBuffer<double> dev(count);
  if (count > 0) {
    check_cuda(cudaMemsetAsync(dev.data(), 0, count * sizeof(double), stream),
               "cudaMemsetAsync zero");
  }
  return dev;
}

DeviceBuffer<double> upload_vec(const std::vector<double>& host, cudaStream_t stream) {
  DeviceBuffer<double> dev(host.size());
  if (!host.empty()) {
    check_cuda(cudaMemcpyAsync(dev.data(), host.data(), host.size() * sizeof(double),
                               cudaMemcpyHostToDevice, stream),
               "cudaMemcpyAsync H2D");
  }
  return dev;
}

class StreamSyncOnExit {
 public:
  explicit StreamSyncOnExit(cudaStream_t stream) noexcept : stream_(stream) {}
  ~StreamSyncOnExit() noexcept {
    if (armed_) {
      (void)cudaStreamSynchronize(stream_);
    }
  }
  StreamSyncOnExit(const StreamSyncOnExit&) = delete;
  StreamSyncOnExit& operator=(const StreamSyncOnExit&) = delete;
  void disarm() noexcept { armed_ = false; }

 private:
  cudaStream_t stream_;
  bool armed_{true};
};

void enqueue_download(std::vector<double>& host, const double* dev_ptr, cudaStream_t stream) {
  if (!host.empty()) {
    check_cuda(cudaMemcpyAsync(host.data(), dev_ptr, host.size() * sizeof(double),
                               cudaMemcpyDeviceToHost, stream),
               "cudaMemcpyAsync D2H");
  }
}

// ---------------------------------------------------------------------------
// Async device accumulation kernels: eliminate per-pair D2H downloads and
// cudaStreamSynchronize stalls inside RHF and UHF MP2-F12 pair loops (#3602 §4).
// ---------------------------------------------------------------------------

__device__ inline double warp_sum_f64(double value) {
  for (unsigned offset = 16u; offset > 0u; offset >>= 1u) {
    value += __shfl_down_sync(0xffffffffu, value, offset);
  }
  return value;
}

__global__ void k_accum_scalar_pair_add(double* dst0, const double* src0, double* dst1,
                                        const double* src1) {
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    *dst0 += *src0;
    *dst1 += *src1;
  }
}

__global__ void k_accum_f12_diag_energy(double* d_total, double* d_orb_i, const double* src) {
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    const double e = *src;
    *d_total += e;
    *d_orb_i += e;
  }
}

__global__ void k_accum_f12_offdiag_energy(double* d_total, double* d_orb_i, double* d_orb_j,
                                           const double* src) {
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    const double e = *src;
    *d_total += e;
    *d_orb_i += 0.5 * e;
    *d_orb_j += 0.5 * e;
  }
}

__global__ void k_accum_vec2_add(double* dst0, const double* src0, double* dst1, const double* src1,
                                 std::size_t n) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + static_cast<std::size_t>(threadIdx.x);
  if (idx < n) {
    dst0[idx] += src0[idx];
    dst1[idx] += src1[idx];
  }
}

__global__ void k_accum_vec4_add(double* dst0, const double* src0, double* dst1, const double* src1,
                                 double* dst2, const double* src2, double* dst3, const double* src3,
                                 std::size_t n) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + static_cast<std::size_t>(threadIdx.x);
  if (idx < n) {
    dst0[idx] += src0[idx];
    dst1[idx] += src1[idx];
    dst2[idx] += src2[idx];
    dst3[idx] += src3[idx];
  }
}

__global__ void k_accum_vec5_add(double* dst0, const double* src0, double* dst1, const double* src1,
                                 double* dst2, const double* src2, double* dst3, const double* src3,
                                 double* dst4, const double* src4, std::size_t n) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + static_cast<std::size_t>(threadIdx.x);
  if (idx < n) {
    dst0[idx] += src0[idx];
    dst1[idx] += src1[idx];
    dst2[idx] += src2[idx];
    dst3[idx] += src3[idx];
    dst4[idx] += src4[idx];
  }
}

__global__ void k_accum_occ_slice5_add(double* dst0, const double* src0, double* dst1,
                                       const double* src1, double* dst2, const double* src2,
                                       double* dst3, const double* src3, double* dst4,
                                       const double* src4, std::size_t n_aux, std::size_t n_occ_s,
                                       std::size_t n_ri, std::size_t occ_idx) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + static_cast<std::size_t>(threadIdx.x);
  const std::size_t total = n_aux * n_ri;
  if (idx < total) {
    const std::size_t a = idx / n_ri;
    const std::size_t p = idx - a * n_ri;
    const std::size_t dst_off = (a * n_occ_s + occ_idx) * n_ri + p;
    dst0[dst_off] += src0[idx];
    dst1[dst_off] += src1[idx];
    dst2[dst_off] += src2[idx];
    dst3[dst_off] += src3[idx];
    dst4[dst_off] += src4[idx];
  }
}

__global__ void k_accum_occ_slice6_add(double* dst0, const double* src0, double* dst1,
                                       const double* src1, double* dst2, const double* src2,
                                       double* dst3, const double* src3, double* dst4,
                                       const double* src4, double* dst5, const double* src5,
                                       std::size_t n_aux, std::size_t n_occ_s, std::size_t n_ri,
                                       std::size_t occ_idx) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + static_cast<std::size_t>(threadIdx.x);
  const std::size_t total = n_aux * n_ri;
  if (idx < total) {
    const std::size_t a = idx / n_ri;
    const std::size_t p = idx - a * n_ri;
    const std::size_t dst_off = (a * n_occ_s + occ_idx) * n_ri + p;
    dst0[dst_off] += src0[idx];
    dst1[dst_off] += src1[idx];
    dst2[dst_off] += src2[idx];
    dst3[dst_off] += src3[idx];
    dst4[dst_off] += src4[idx];
    dst5[dst_off] += src5[idx];
  }
}

// Compute RHF ordinary MP2 diagonal pair (i, i) energy and optional cotangents (bar_g, bar_fock)
// using 32x32 tiled multi-block execution across all SMs with warp/block reductions (32x fewer
// FP64 atomics on d_mp2_bar_fock and 100% coalesced reads/writes).
__global__ void k_rhf_mp2_ord_pair_diag(const double* __restrict__ g,
                                        const double* __restrict__ inv_gap, std::size_t n_vir,
                                        std::size_t n_occ, std::size_t n_ri, std::size_t i_occ,
                                        bool compute_forces, double* d_mp2_energy, double* d_bar_g,
                                        double* d_mp2_bar_fock) {
  __shared__ double sh_col[8][32];
  __shared__ double sh_warp_e[8];
  __shared__ double sh_warp_fi[8];

  const std::size_t tile_b = static_cast<std::size_t>(blockIdx.x) * 32u;
  const std::size_t tile_a = static_cast<std::size_t>(blockIdx.y) * 32u;
  const unsigned tx = threadIdx.x;
  const unsigned ty = threadIdx.y;
  const std::size_t b = tile_b + tx;
  const bool b_valid = b < n_vir;

  double local_e = 0.0;
  double local_fi = 0.0;
  double col_sum = 0.0;

#pragma unroll
  for (unsigned row_off = 0; row_off < 32u; row_off += 8u) {
    const std::size_t a = tile_a + ty + row_off;
    double row_bar_gap = 0.0;
    if (a < n_vir && b_valid) {
      const std::size_t ab = a * n_vir + b;
      const double gab = g[ab];
      const double inv_g = inv_gap[ab];
      const double e_term = gab * gab * inv_g;
      local_e -= e_term;
      if (compute_forces) {
        d_bar_g[ab] = -2.0 * gab * inv_g;
        const double bar_gap = e_term * inv_g;
        row_bar_gap = bar_gap;
        col_sum += bar_gap;
        local_fi -= 2.0 * bar_gap;
      }
    }
    if (compute_forces) {
      row_bar_gap = warp_sum_f64(row_bar_gap);
      if (tx == 0u && a < n_vir && row_bar_gap != 0.0) {
        atomicAdd(&d_mp2_bar_fock[(n_occ + a) * n_ri + (n_occ + a)], row_bar_gap);
      }
    }
  }

  if (compute_forces) sh_col[ty][tx] = col_sum;
  const double we = warp_sum_f64(local_e);
  const double wfi = warp_sum_f64(local_fi);
  if (tx == 0u) {
    sh_warp_e[ty] = we;
    sh_warp_fi[ty] = wfi;
  }
  __syncthreads();

  if (compute_forces && ty == 0u && b_valid) {
    double csum = 0.0;
#pragma unroll
    for (unsigned r = 0; r < 8u; ++r) csum += sh_col[r][tx];
    if (csum != 0.0) {
      atomicAdd(&d_mp2_bar_fock[(n_occ + b) * n_ri + (n_occ + b)], csum);
    }
  }
  if (ty == 0u && tx < 8u) {
    double te = sh_warp_e[tx];
    double tfi = sh_warp_fi[tx];
    for (unsigned off = 4u; off > 0u; off >>= 1u) {
      te += __shfl_down_sync(0x000000ffu, te, off);
      tfi += __shfl_down_sync(0x000000ffu, tfi, off);
    }
    if (tx == 0u) {
      atomicAdd(d_mp2_energy, te);
      if (compute_forces) {
        atomicAdd(&d_mp2_bar_fock[i_occ * n_ri + i_occ], tfi);
      }
    }
  }
}

// Compute RHF ordinary MP2 off-diagonal pair (i < j) energy and optional cotangents on device
// using paired 32x32 shared-memory triangular tiles so both g[a, b] and g[b, a] are loaded
// 100% coalesced without bank conflicts and FP64 atomics on bar_fock are reduced 64x.
__global__ void k_rhf_mp2_ord_pair_offdiag(const double* __restrict__ g,
                                           const double* __restrict__ inv_gap, std::size_t n_vir,
                                           std::size_t n_occ, std::size_t n_ri, std::size_t i_occ,
                                           std::size_t j_occ, bool compute_forces,
                                           double* d_mp2_energy, double* d_bar_g,
                                           double* d_mp2_bar_fock) {
  __shared__ double sh_ab[32][33];
  __shared__ double sh_ba[32][33];
  __shared__ double sh_col_a[8][32];
  __shared__ double sh_col_b[8][32];
  __shared__ double sh_warp_e[8];
  __shared__ double sh_warp_fij[8];

  const std::size_t pair_tile = static_cast<std::size_t>(blockIdx.x);
  std::size_t ta = static_cast<std::size_t>(
      floor(0.5 * (sqrt(8.0 * static_cast<double>(pair_tile) + 1.0) - 1.0)));
  while ((ta + 1u) * (ta + 2u) / 2u <= pair_tile) ++ta;
  while (ta * (ta + 1u) / 2u > pair_tile) --ta;
  const std::size_t tb = pair_tile - ta * (ta + 1u) / 2u;

  const std::size_t a0 = ta * 32u;
  const std::size_t b0 = tb * 32u;
  const unsigned tx = threadIdx.x;
  const unsigned ty = threadIdx.y;
  const bool is_diag_tile = (ta == tb);

#pragma unroll
  for (unsigned r = 0; r < 32u; r += 8u) {
    const unsigned la = ty + r;
    const std::size_t ga = a0 + la;
    const std::size_t gb = b0 + tx;
    sh_ab[la][tx] = (ga < n_vir && gb < n_vir) ? g[ga * n_vir + gb] : 0.0;
    if (!is_diag_tile) {
      const std::size_t ga2 = b0 + la;
      const std::size_t gb2 = a0 + tx;
      sh_ba[la][tx] = (ga2 < n_vir && gb2 < n_vir) ? g[ga2 * n_vir + gb2] : 0.0;
    }
  }
  __syncthreads();

  double local_e = 0.0;
  double local_fij = 0.0;
  double col_sum_b = 0.0;
  double col_sum_a = 0.0;

#pragma unroll
  for (unsigned r = 0; r < 32u; r += 8u) {
    const unsigned la = ty + r;
    const std::size_t ga = a0 + la;
    const std::size_t gb = b0 + tx;
    double row_bar_gap = 0.0;
    if (ga < n_vir && gb < n_vir) {
      const double gab = sh_ab[la][tx];
      const double gba = is_diag_tile ? sh_ab[tx][la] : sh_ba[tx][la];
      const std::size_t ab = ga * n_vir + gb;
      const double d = inv_gap[ab];
      const double two_gab_m_gba = 2.0 * gab - gba;
      local_e -= 2.0 * two_gab_m_gba * gab * d;
      if (compute_forces) {
        d_bar_g[ab] = -2.0 * (4.0 * gab - 2.0 * gba) * d;
        const double bar_gap = 2.0 * two_gab_m_gba * gab * d * d;
        row_bar_gap = bar_gap;
        col_sum_b += bar_gap;
        local_fij -= bar_gap;
      }
    }
    if (compute_forces) {
      row_bar_gap = warp_sum_f64(row_bar_gap);
      if (tx == 0u && ga < n_vir && row_bar_gap != 0.0) {
        atomicAdd(&d_mp2_bar_fock[(n_occ + ga) * n_ri + (n_occ + ga)], row_bar_gap);
      }
    }
  }

  if (!is_diag_tile) {
#pragma unroll
    for (unsigned r = 0; r < 32u; r += 8u) {
      const unsigned la = ty + r;
      const std::size_t ga = b0 + la;
      const std::size_t gb = a0 + tx;
      double row_bar_gap = 0.0;
      if (ga < n_vir && gb < n_vir) {
        const double gab = sh_ba[la][tx];
        const double gba = sh_ab[tx][la];
        const std::size_t ab = ga * n_vir + gb;
        const double d = inv_gap[ab];
        const double two_gab_m_gba = 2.0 * gab - gba;
        local_e -= 2.0 * two_gab_m_gba * gab * d;
        if (compute_forces) {
          d_bar_g[ab] = -2.0 * (4.0 * gab - 2.0 * gba) * d;
          const double bar_gap = 2.0 * two_gab_m_gba * gab * d * d;
          row_bar_gap = bar_gap;
          col_sum_a += bar_gap;
          local_fij -= bar_gap;
        }
      }
      if (compute_forces) {
        row_bar_gap = warp_sum_f64(row_bar_gap);
        if (tx == 0u && ga < n_vir && row_bar_gap != 0.0) {
          atomicAdd(&d_mp2_bar_fock[(n_occ + ga) * n_ri + (n_occ + ga)], row_bar_gap);
        }
      }
    }
  }

  if (compute_forces) {
    sh_col_b[ty][tx] = col_sum_b;
    if (!is_diag_tile) sh_col_a[ty][tx] = col_sum_a;
  }
  const double we = warp_sum_f64(local_e);
  const double wfij = warp_sum_f64(local_fij);
  if (tx == 0u) {
    sh_warp_e[ty] = we;
    sh_warp_fij[ty] = wfij;
  }
  __syncthreads();

  if (compute_forces && ty == 0u) {
    const std::size_t gb = b0 + tx;
    if (gb < n_vir) {
      double csum = 0.0;
#pragma unroll
      for (unsigned r = 0; r < 8u; ++r) csum += sh_col_b[r][tx];
      if (csum != 0.0) {
        atomicAdd(&d_mp2_bar_fock[(n_occ + gb) * n_ri + (n_occ + gb)], csum);
      }
    }
    if (!is_diag_tile) {
      const std::size_t ga = a0 + tx;
      if (ga < n_vir) {
        double csum = 0.0;
#pragma unroll
        for (unsigned r = 0; r < 8u; ++r) csum += sh_col_a[r][tx];
        if (csum != 0.0) {
          atomicAdd(&d_mp2_bar_fock[(n_occ + ga) * n_ri + (n_occ + ga)], csum);
        }
      }
    }
  }
  if (ty == 0u && tx < 8u) {
    double te = sh_warp_e[tx];
    double tfij = sh_warp_fij[tx];
    for (unsigned off = 4u; off > 0u; off >>= 1u) {
      te += __shfl_down_sync(0x000000ffu, te, off);
      tfij += __shfl_down_sync(0x000000ffu, tfij, off);
    }
    if (tx == 0u) {
      atomicAdd(d_mp2_energy, te);
      if (compute_forces) {
        atomicAdd(&d_mp2_bar_fock[i_occ * n_ri + i_occ], tfij);
        atomicAdd(&d_mp2_bar_fock[j_occ * n_ri + j_occ], tfij);
      }
    }
  }
}

void launch_accum_vec2(double* dst0, const double* src0, double* dst1, const double* src1,
                       std::size_t n, cudaStream_t stream) {
  if (n == 0) return;
  constexpr unsigned int kThreads = 256;
  const unsigned int blocks = static_cast<unsigned int>((n + kThreads - 1) / kThreads);
  k_accum_vec2_add<<<blocks, kThreads, 0, stream>>>(dst0, src0, dst1, src1, n);
}

void launch_accum_vec4(double* dst0, const double* src0, double* dst1, const double* src1,
                       double* dst2, const double* src2, double* dst3, const double* src3,
                       std::size_t n, cudaStream_t stream) {
  if (n == 0) return;
  constexpr unsigned int kThreads = 256;
  const unsigned int blocks = static_cast<unsigned int>((n + kThreads - 1) / kThreads);
  k_accum_vec4_add<<<blocks, kThreads, 0, stream>>>(dst0, src0, dst1, src1, dst2, src2, dst3, src3,
                                                    n);
}

void launch_accum_vec5(double* dst0, const double* src0, double* dst1, const double* src1,
                       double* dst2, const double* src2, double* dst3, const double* src3,
                       double* dst4, const double* src4, std::size_t n, cudaStream_t stream) {
  if (n == 0) return;
  constexpr unsigned int kThreads = 256;
  const unsigned int blocks = static_cast<unsigned int>((n + kThreads - 1) / kThreads);
  k_accum_vec5_add<<<blocks, kThreads, 0, stream>>>(dst0, src0, dst1, src1, dst2, src2, dst3, src3,
                                                    dst4, src4, n);
}

void launch_accum_occ_slice5(double* dst0, const double* src0, double* dst1, const double* src1,
                             double* dst2, const double* src2, double* dst3, const double* src3,
                             double* dst4, const double* src4, std::size_t n_aux,
                             std::size_t n_occ_s, std::size_t n_ri, std::size_t occ_idx,
                             cudaStream_t stream) {
  const std::size_t total = n_aux * n_ri;
  if (total == 0) return;
  constexpr unsigned int kThreads = 256;
  const unsigned int blocks = static_cast<unsigned int>((total + kThreads - 1) / kThreads);
  k_accum_occ_slice5_add<<<blocks, kThreads, 0, stream>>>(
      dst0, src0, dst1, src1, dst2, src2, dst3, src3, dst4, src4, n_aux, n_occ_s, n_ri, occ_idx);
}

void launch_accum_occ_slice6(double* dst0, const double* src0, double* dst1, const double* src1,
                             double* dst2, const double* src2, double* dst3, const double* src3,
                             double* dst4, const double* src4, double* dst5, const double* src5,
                             std::size_t n_aux, std::size_t n_occ_s, std::size_t n_ri,
                             std::size_t occ_idx, cudaStream_t stream) {
  const std::size_t total = n_aux * n_ri;
  if (total == 0) return;
  constexpr unsigned int kThreads = 256;
  const unsigned int blocks = static_cast<unsigned int>((total + kThreads - 1) / kThreads);
  k_accum_occ_slice6_add<<<blocks, kThreads, 0, stream>>>(dst0, src0, dst1, src1, dst2, src2, dst3,
                                                          src3, dst4, src4, dst5, src5, n_aux,
                                                          n_occ_s, n_ri, occ_idx);
}

void launch_rhf_mp2_ord_pair_diag(const double* g, const double* inv_gap, std::size_t n_vir,
                                  std::size_t n_occ, std::size_t n_ri, std::size_t i_occ,
                                  bool compute_forces, double* d_mp2_energy, double* d_bar_g,
                                  double* d_mp2_bar_fock, cudaStream_t stream) {
  if (n_vir == 0) return;
  const unsigned int ntiles = static_cast<unsigned int>((n_vir + 31u) / 32u);
  k_rhf_mp2_ord_pair_diag<<<dim3(ntiles, ntiles), dim3(32, 8), 0, stream>>>(
      g, inv_gap, n_vir, n_occ, n_ri, i_occ, compute_forces, d_mp2_energy, d_bar_g, d_mp2_bar_fock);
}

void launch_rhf_mp2_ord_pair_offdiag(const double* g, const double* inv_gap, std::size_t n_vir,
                                     std::size_t n_occ, std::size_t n_ri, std::size_t i_occ,
                                     std::size_t j_occ, bool compute_forces, double* d_mp2_energy,
                                     double* d_bar_g, double* d_mp2_bar_fock, cudaStream_t stream) {
  if (n_vir == 0) return;
  const std::size_t ntiles = (n_vir + 31u) / 32u;
  const unsigned int pair_tiles = static_cast<unsigned int>(ntiles * (ntiles + 1u) / 2u);
  k_rhf_mp2_ord_pair_offdiag<<<pair_tiles, dim3(32, 8), 0, stream>>>(
      g, inv_gap, n_vir, n_occ, n_ri, i_occ, j_occ, compute_forces, d_mp2_energy, d_bar_g,
      d_mp2_bar_fock);
}

// Device-resident accumulator for MolecularF12UhfRiCotangents (zero per-pair D2H syncs).
struct DeviceUhfRiCotangents {
  DeviceBuffer<double> bar_cross_overlap;
  DeviceBuffer<double> bar_fock_alpha, bar_fock_beta;
  DeviceBuffer<double> bar_exchange_alpha, bar_exchange_beta;
  DeviceBuffer<double> bar_fit_corr_alpha, bar_fit_corr_beta;
  DeviceBuffer<double> bar_raw_coul_corr_alpha, bar_raw_coul_corr_beta;
  DeviceBuffer<double> bar_raw_f12_alpha, bar_raw_f12_beta;
  DeviceBuffer<double> bar_raw_f12_sq_alpha, bar_raw_f12_sq_beta;
  DeviceBuffer<double> bar_raw_f12_over_r_alpha, bar_raw_f12_over_r_beta;
  DeviceBuffer<double> bar_raw_comm_alpha, bar_raw_comm_beta;
  DeviceBuffer<double> bar_metric_f12, bar_metric_f12_sq, bar_metric_f12_over_r, bar_metric_comm;

  DeviceUhfRiCotangents(std::size_t na, std::size_t nb, std::size_t n_ri, std::size_t n_aux,
                        cudaStream_t stream)
      : bar_cross_overlap(make_zero_device_buffer(n_ri * n_ri, stream)),
        bar_fock_alpha(make_zero_device_buffer(n_ri * n_ri, stream)),
        bar_fock_beta(make_zero_device_buffer(n_ri * n_ri, stream)),
        bar_exchange_alpha(make_zero_device_buffer(n_ri * n_ri, stream)),
        bar_exchange_beta(make_zero_device_buffer(n_ri * n_ri, stream)),
        bar_fit_corr_alpha(make_zero_device_buffer(n_aux * na * n_ri, stream)),
        bar_fit_corr_beta(make_zero_device_buffer(n_aux * nb * n_ri, stream)),
        bar_raw_coul_corr_alpha(make_zero_device_buffer(n_aux * na * n_ri, stream)),
        bar_raw_coul_corr_beta(make_zero_device_buffer(n_aux * nb * n_ri, stream)),
        bar_raw_f12_alpha(make_zero_device_buffer(n_aux * na * n_ri, stream)),
        bar_raw_f12_beta(make_zero_device_buffer(n_aux * nb * n_ri, stream)),
        bar_raw_f12_sq_alpha(make_zero_device_buffer(n_aux * na * n_ri, stream)),
        bar_raw_f12_sq_beta(make_zero_device_buffer(n_aux * nb * n_ri, stream)),
        bar_raw_f12_over_r_alpha(make_zero_device_buffer(n_aux * na * n_ri, stream)),
        bar_raw_f12_over_r_beta(make_zero_device_buffer(n_aux * nb * n_ri, stream)),
        bar_raw_comm_alpha(make_zero_device_buffer(n_aux * na * n_ri, stream)),
        bar_raw_comm_beta(make_zero_device_buffer(n_aux * nb * n_ri, stream)),
        bar_metric_f12(make_zero_device_buffer(n_aux * n_aux, stream)),
        bar_metric_f12_sq(make_zero_device_buffer(n_aux * n_aux, stream)),
        bar_metric_f12_over_r(make_zero_device_buffer(n_aux * n_aux, stream)),
        bar_metric_comm(make_zero_device_buffer(n_aux * n_aux, stream)) {}

  void enqueue_download_into(MolecularF12UhfRiCotangents& host, cudaStream_t stream) const {
    enqueue_download(host.bar_cross_overlap, bar_cross_overlap.data(), stream);
    enqueue_download(host.bar_fock_alpha, bar_fock_alpha.data(), stream);
    enqueue_download(host.bar_fock_beta, bar_fock_beta.data(), stream);
    enqueue_download(host.bar_exchange_alpha, bar_exchange_alpha.data(), stream);
    enqueue_download(host.bar_exchange_beta, bar_exchange_beta.data(), stream);
    enqueue_download(host.bar_fit_corr_alpha, bar_fit_corr_alpha.data(), stream);
    enqueue_download(host.bar_fit_corr_beta, bar_fit_corr_beta.data(), stream);
    enqueue_download(host.bar_raw_coul_corr_alpha, bar_raw_coul_corr_alpha.data(), stream);
    enqueue_download(host.bar_raw_coul_corr_beta, bar_raw_coul_corr_beta.data(), stream);
    enqueue_download(host.bar_raw_f12_alpha, bar_raw_f12_alpha.data(), stream);
    enqueue_download(host.bar_raw_f12_beta, bar_raw_f12_beta.data(), stream);
    enqueue_download(host.bar_raw_f12_sq_alpha, bar_raw_f12_sq_alpha.data(), stream);
    enqueue_download(host.bar_raw_f12_sq_beta, bar_raw_f12_sq_beta.data(), stream);
    enqueue_download(host.bar_raw_f12_over_r_alpha, bar_raw_f12_over_r_alpha.data(), stream);
    enqueue_download(host.bar_raw_f12_over_r_beta, bar_raw_f12_over_r_beta.data(), stream);
    enqueue_download(host.bar_raw_comm_alpha, bar_raw_comm_alpha.data(), stream);
    enqueue_download(host.bar_raw_comm_beta, bar_raw_comm_beta.data(), stream);
    enqueue_download(host.bar_metric_f12, bar_metric_f12.data(), stream);
    enqueue_download(host.bar_metric_f12_sq, bar_metric_f12_sq.data(), stream);
    enqueue_download(host.bar_metric_f12_over_r, bar_metric_f12_over_r.data(), stream);
    enqueue_download(host.bar_metric_comm, bar_metric_comm.data(), stream);
  }
};

// Device-resident accumulator for closed-shell MolecularF12RiCotangents.
struct DeviceRhfRiCotangents {
  DeviceBuffer<double> bar_fock;
  DeviceBuffer<double> bar_exchange;
  DeviceBuffer<double> bar_fit_corr;
  DeviceBuffer<double> bar_raw_coul_corr;
  DeviceBuffer<double> bar_raw_f12;
  DeviceBuffer<double> bar_raw_f12_sq;
  DeviceBuffer<double> bar_raw_f12_over_r;
  DeviceBuffer<double> bar_raw_comm;
  DeviceBuffer<double> bar_metric_f12;
  DeviceBuffer<double> bar_metric_f12_sq;
  DeviceBuffer<double> bar_metric_f12_over_r;
  DeviceBuffer<double> bar_metric_comm;

  DeviceRhfRiCotangents(std::size_t n_occ, std::size_t n_ri, std::size_t n_aux, bool f12_fields,
                        cudaStream_t stream)
      : bar_fock(make_zero_device_buffer(n_ri * n_ri, stream)),
        bar_exchange(make_zero_device_buffer(f12_fields ? n_ri * n_ri : 0, stream)),
        bar_fit_corr(make_zero_device_buffer(n_aux * n_occ * n_ri, stream)),
        bar_raw_coul_corr(make_zero_device_buffer(n_aux * n_occ * n_ri, stream)),
        bar_raw_f12(make_zero_device_buffer(f12_fields ? n_aux * n_occ * n_ri : 0, stream)),
        bar_raw_f12_sq(make_zero_device_buffer(f12_fields ? n_aux * n_occ * n_ri : 0, stream)),
        bar_raw_f12_over_r(make_zero_device_buffer(f12_fields ? n_aux * n_occ * n_ri : 0, stream)),
        bar_raw_comm(make_zero_device_buffer(f12_fields ? n_aux * n_occ * n_ri : 0, stream)),
        bar_metric_f12(make_zero_device_buffer(f12_fields ? n_aux * n_aux : 0, stream)),
        bar_metric_f12_sq(make_zero_device_buffer(f12_fields ? n_aux * n_aux : 0, stream)),
        bar_metric_f12_over_r(make_zero_device_buffer(f12_fields ? n_aux * n_aux : 0, stream)),
        bar_metric_comm(make_zero_device_buffer(f12_fields ? n_aux * n_aux : 0, stream)) {}

  void enqueue_download_into(MolecularF12RiCotangents& host, bool f12_fields,
                             cudaStream_t stream) const {
    enqueue_download(host.bar_fock, bar_fock.data(), stream);
    enqueue_download(host.bar_fit_corr, bar_fit_corr.data(), stream);
    enqueue_download(host.bar_raw_coul_corr, bar_raw_coul_corr.data(), stream);
    if (f12_fields) {
      enqueue_download(host.bar_exchange, bar_exchange.data(), stream);
      enqueue_download(host.bar_raw_f12, bar_raw_f12.data(), stream);
      enqueue_download(host.bar_raw_f12_sq, bar_raw_f12_sq.data(), stream);
      enqueue_download(host.bar_raw_f12_over_r, bar_raw_f12_over_r.data(), stream);
      enqueue_download(host.bar_raw_comm, bar_raw_comm.data(), stream);
      enqueue_download(host.bar_metric_f12, bar_metric_f12.data(), stream);
      enqueue_download(host.bar_metric_f12_sq, bar_metric_f12_sq.data(), stream);
      enqueue_download(host.bar_metric_f12_over_r, bar_metric_f12_over_r.data(), stream);
      enqueue_download(host.bar_metric_comm, bar_metric_comm.data(), stream);
    }
  }
};

// Execute open-shell UHF (including frozen-core) DF-MP2-F12/3C(FIX) energy and optional
// analytic forces on CUDA via build-time AOT same-spin and opposite-spin kernels (#3588 2.3, #3602
// §4) with zero per-pair D2H downloads or cudaStreamSynchronize stalls.
MolecularDfMp2F12Result compute_molecular_df_mp2_f12_uhf_cuda(
    const core::System& obs_system, const core::System& cabs_system,
    const core::System& df_aux_system, cublasHandle_t handle, cudaStream_t stream,
    const MolecularDfMp2F12Options& options) {
  int cur_dev = 0;
  check_cuda(cudaGetDevice(&cur_dev), "cudaGetDevice(uhf mp2-f12)");
  auto session = MolecularUhfF12ForceSession::prepare(obs_system, cabs_system, df_aux_system,
                                                      options.compute_forces, options, cur_dev,
                                                      /*build_obs_corr_df=*/false);
  const auto& st = session.state();
  const std::size_t na = st.n_occ_alpha;
  const std::size_t nb = st.n_occ_beta;
  const std::size_t va = st.n_vir_alpha;
  const std::size_t vb = st.n_vir_beta;
  const std::size_t n_mo_obs = st.n_mo_obs;
  const std::size_t n_cabs = st.n_cabs;
  const std::size_t n_ri = st.n_ri;
  const std::size_t n_aux = st.n_aux;
  const std::size_t n_ri_sq = n_ri * n_ri;
  const std::size_t aux_sq = n_aux * n_aux;
  const std::size_t aux_ri = n_aux * n_ri;

  if (options.device_memory_budget_bytes > 0) {
    std::size_t req_elems = 4 * aux_sq + 2 * n_ri_sq + 6 * (na + nb) * aux_ri;
    if (options.compute_forces) {
      namespace ss_aot_b = generativeqc::f12::same_spin_cuda_generated;
      namespace os_aot_b = generativeqc::f12::opp_spin_cuda_generated;
      // Two DeviceUhfRiCotangents (d_mp2_cot + d_f12_cot) plus peak pair VJP arena.
      const std::size_t cot_elems = 2 * (5 * n_ri_sq + 6 * (na + nb) * aux_ri + 4 * aux_sq);
      std::size_t pair_arena = 0;
      if (na >= 2) {
        pair_arena = std::max(
            pair_arena, ss_aot_b::mp2_f12_same_spin_vjp_arena_elements(na, va, n_cabs, n_aux));
      }
      if (nb >= 2) {
        pair_arena = std::max(
            pair_arena, ss_aot_b::mp2_f12_same_spin_vjp_arena_elements(nb, vb, n_cabs, n_aux));
      }
      if (na > 0 && nb > 0) {
        pair_arena = std::max(pair_arena, os_aot_b::mp2_f12_opp_spin_vjp_arena_elements(
                                              na, nb, n_mo_obs, n_ri, n_aux));
      }
      req_elems += cot_elems + pair_arena;
    }
    const std::size_t req_device_bytes = sizeof(double) * req_elems;
    if (req_device_bytes > options.device_memory_budget_bytes) {
      throw generativeqc::Error(GENERATIVEQC_STATUS_OUT_OF_MEMORY,
                                "CUDA UHF DF-MP2-F12 device memory budget exceeded: required " +
                                    std::to_string(req_device_bytes) + " bytes > budget " +
                                    std::to_string(options.device_memory_budget_bytes) + " bytes");
    }
  }

  DeviceBuffer<int> d_nonfinite(1);
  check_cuda(cudaMemsetAsync(d_nonfinite.data(), 0, sizeof(int), stream), "cudaMemsetAsync flag");

  std::size_t total_work = 0;
  double cabs_energy = 0.0;
  double cabs_max_res = 0.0;
  std::optional<MolecularF12UhfRiCotangents> cabs_cot_opt;
  std::optional<MolecularF12UhfRiCotangents> mp2_cot_opt;
  std::optional<MolecularF12UhfRiCotangents> f12_cot_opt;
  if (options.compute_forces) {
    cabs_cot_opt.emplace(na, nb, n_ri, n_aux);
    mp2_cot_opt.emplace(na, nb, n_ri, n_aux);
    f12_cot_opt.emplace(na, nb, n_ri, n_aux);
  }

  // 1. Alpha and beta CABS singles (and optional Fock VJPs) on GPU.
  if (na > 0) {
    const auto ca = solve_cabs_singles_cuda(na, n_ri, st.fock_ri_alpha, handle, stream,
                                            options.compute_forces, options.linalg_plan);
    cabs_energy += 0.5 * ca.energy;
    total_work += ca.contraction_work;
    for (double r : ca.residual) (void)core::update_finite_max_abs(cabs_max_res, r);
    if (options.compute_forces) {
      for (std::size_t k = 0; k < ca.bar_fock.size(); ++k) {
        cabs_cot_opt->bar_fock_alpha[k] += 0.5 * ca.bar_fock[k];
      }
    }
  }
  if (nb > 0) {
    const auto cb = solve_cabs_singles_cuda(nb, n_ri, st.fock_ri_beta, handle, stream,
                                            options.compute_forces, options.linalg_plan);
    cabs_energy += 0.5 * cb.energy;
    total_work += cb.contraction_work;
    for (double r : cb.residual) (void)core::update_finite_max_abs(cabs_max_res, r);
    if (options.compute_forces) {
      for (std::size_t k = 0; k < cb.bar_fock.size(); ++k) {
        cabs_cot_opt->bar_fock_beta[k] += 0.5 * cb.bar_fock[k];
      }
    }
  }

  // 2. Resolve active occupied indices per spin channel (matching CPU UHF exactly).
  const auto& frozen_b = options.frozen_occupied_indices_beta.empty()
                             ? options.frozen_occupied_indices
                             : options.frozen_occupied_indices_beta;
  const auto occ_space_a = resolve_molecular_occupied_space_cpu(
      obs_system, st.obs_overlap, st.mo_coefficients_obs_alpha, st.orbital_energies_obs_alpha, na,
      options.n_frozen_core, options.frozen_occupied_indices, options.frozen_core_policy,
      options.use_shell_character_frozen_core, options.frozen_core_min_shell_gap_eh,
      options.linalg_plan, "compute_molecular_df_mp2_f12_uhf_cuda(alpha)", /*allow_empty=*/true,
      "alpha");
  const auto occ_space_b = resolve_molecular_occupied_space_cpu(
      obs_system, st.obs_overlap, st.mo_coefficients_obs_beta, st.orbital_energies_obs_beta, nb,
      options.n_frozen_core, frozen_b, options.frozen_core_policy,
      options.use_shell_character_frozen_core, options.frozen_core_min_shell_gap_eh,
      options.linalg_plan, "compute_molecular_df_mp2_f12_uhf_cuda(beta)", /*allow_empty=*/true,
      "beta");
  const auto& active_occ_a = occ_space_a.active_indices;
  const auto& active_occ_b = occ_space_b.active_indices;
  if (active_occ_a.empty() && active_occ_b.empty()) {
    throw std::invalid_argument(
        "compute_molecular_df_mp2_f12_uhf_cuda: frozen-core selection leaves zero active occupied "
        "orbitals");
  }
  validate_frozen_core_orbital_gap(na, active_occ_a, st.fock_ri_alpha, n_ri,
                                   "compute_molecular_df_mp2_f12_uhf_cuda(alpha)");
  validate_frozen_core_orbital_gap(nb, active_occ_b, st.fock_ri_beta, n_ri,
                                   "compute_molecular_df_mp2_f12_uhf_cuda(beta)");

  // 3. Upload spin-resolved RI matrices, shared F12 metrics, and per-occupied slices once.
  const auto d_fock_a = upload_vec(st.fock_ri_alpha, stream);
  const auto d_fock_b = upload_vec(st.fock_ri_beta, stream);
  const auto d_ex_a = upload_vec(st.exchange_ri_alpha, stream);
  const auto d_ex_b = upload_vec(st.exchange_ri_beta, stream);
  const auto d_cross = upload_vec(st.cross_overlap_ri, stream);
  const auto d_metric_f12 = upload_vec(st.metric_f12, stream);
  const auto d_metric_f12_sq = upload_vec(st.metric_f12_squared, stream);
  const auto d_metric_f12_over_r = upload_vec(st.metric_f12_over_coulomb, stream);
  const auto d_metric_comm = upload_vec(st.metric_double_commutator, stream);
  // Keep scalar upload sources alive until stream synchronization completes (avoid
  // destroying temporary std::vector<double> while async H2D DMA is still in flight).
  const std::vector<double> h_one{1.0};
  const std::vector<double> h_zero{0.0};
  StreamSyncOnExit host_drain(stream);
  const auto d_one = upload_vec(h_one, stream);
  const auto d_zero = upload_vec(h_zero, stream);

  struct SpinDeviceSlices {
    std::vector<DeviceBuffer<double>> fit;
    std::vector<DeviceBuffer<double>> raw_coul;
    std::vector<DeviceBuffer<double>> raw_f12;
    std::vector<DeviceBuffer<double>> raw_f12_sq;
    std::vector<DeviceBuffer<double>> raw_fg;
    std::vector<DeviceBuffer<double>> raw_uf;
    std::vector<DeviceBuffer<double>> sel_occ;
    std::vector<DeviceBuffer<double>> sel_ri;
  };
  auto upload_spin = [&](std::size_t n_occ_s, const std::vector<std::vector<double>>& fit_s,
                         const std::vector<std::vector<double>>& raw_coul_s,
                         const std::vector<std::vector<double>>& raw_f12_s,
                         const std::vector<std::vector<double>>& raw_f12_sq_s,
                         const std::vector<std::vector<double>>& raw_fg_s,
                         const std::vector<std::vector<double>>& raw_uf_s) {
    SpinDeviceSlices dev;
    dev.fit.reserve(n_occ_s);
    dev.raw_coul.reserve(n_occ_s);
    dev.raw_f12.reserve(n_occ_s);
    dev.raw_f12_sq.reserve(n_occ_s);
    dev.raw_fg.reserve(n_occ_s);
    dev.raw_uf.reserve(n_occ_s);
    dev.sel_occ.reserve(n_occ_s);
    dev.sel_ri.reserve(n_occ_s);
    // Keep per-orbital selector vectors distinct and alive until stream sync so async H2D
    // transfers never race with in-place overwrites or lambda-return destruction.
    std::vector<std::vector<double>> sel_occ_host(n_occ_s, std::vector<double>(n_occ_s, 0.0));
    std::vector<std::vector<double>> sel_ri_host(n_occ_s, std::vector<double>(n_ri, 0.0));
    StreamSyncOnExit upload_sync(stream);
    for (std::size_t i = 0; i < n_occ_s; ++i) {
      dev.fit.push_back(upload_vec(fit_s[i], stream));
      dev.raw_coul.push_back(upload_vec(raw_coul_s[i], stream));
      dev.raw_f12.push_back(upload_vec(raw_f12_s[i], stream));
      dev.raw_f12_sq.push_back(upload_vec(raw_f12_sq_s[i], stream));
      dev.raw_fg.push_back(upload_vec(raw_fg_s[i], stream));
      dev.raw_uf.push_back(upload_vec(raw_uf_s[i], stream));
      sel_occ_host[i][i] = 1.0;
      dev.sel_occ.push_back(upload_vec(sel_occ_host[i], stream));
      sel_ri_host[i][i] = 1.0;
      dev.sel_ri.push_back(upload_vec(sel_ri_host[i], stream));
    }
    check_cuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize upload_spin");
    upload_sync.disarm();
    return dev;
  };
  const auto dev_a =
      upload_spin(na, st.fit_by_occ_alpha, st.raw_coulomb_by_occ_alpha, st.raw_f12_by_occ_alpha,
                  st.raw_f12_squared_by_occ_alpha, st.raw_f12_over_coulomb_by_occ_alpha,
                  st.raw_double_commutator_by_occ_alpha);
  const auto dev_b =
      upload_spin(nb, st.fit_by_occ_beta, st.raw_coulomb_by_occ_beta, st.raw_f12_by_occ_beta,
                  st.raw_f12_squared_by_occ_beta, st.raw_f12_over_coulomb_by_occ_beta,
                  st.raw_double_commutator_by_occ_beta);

  // Device-resident scalar & RI-cotangent accumulators (single sync at end of all pairs).
  auto d_mp2_energy = make_zero_device_buffer(1, stream);
  auto d_f12_energy = make_zero_device_buffer(1, stream);
  std::optional<DeviceUhfRiCotangents> d_mp2_cot;
  std::optional<DeviceUhfRiCotangents> d_f12_cot;
  if (options.compute_forces) {
    d_mp2_cot.emplace(na, nb, n_ri, n_aux, stream);
    d_f12_cot.emplace(na, nb, n_ri, n_aux, stream);
  }

  namespace ss_aot = generativeqc::f12::same_spin_cuda_generated;
  namespace os_aot = generativeqc::f12::opp_spin_cuda_generated;

  // 4a. Same-spin triplet pairs (alpha-alpha and beta-beta) on GPU — ZERO per-pair syncs.
  auto eval_same_spin_gpu = [&](std::size_t n_occ_s, std::size_t n_vir_s,
                                const std::vector<std::size_t>& active_s,
                                const DeviceBuffer<double>& d_fock_s,
                                const DeviceBuffer<double>& d_ex_s, const SpinDeviceSlices& dev_s,
                                bool is_alpha) {
    if (active_s.size() < 2) return;
    std::size_t arena_sz =
        ss_aot::mp2_f12_same_spin_arena_elements(n_occ_s, n_vir_s, n_cabs, n_aux);
    if (options.compute_forces) {
      arena_sz = std::max(
          arena_sz, ss_aot::mp2_f12_same_spin_vjp_arena_elements(n_occ_s, n_vir_s, n_cabs, n_aux));
    }
    DeviceBuffer<double> d_arena(arena_sz);

    for (std::size_t ia = 0; ia < active_s.size(); ++ia) {
      const std::size_t i = active_s[ia];
      for (std::size_t ja = ia + 1; ja < active_s.size(); ++ja) {
        const std::size_t j = active_s[ja];
        ss_aot::mp2_f12_same_spin_Inputs in{};
        in.exchange = d_ex_s.data();
        in.fit_i = dev_s.fit[i].data();
        in.fit_j = dev_s.fit[j].data();
        in.fock = d_fock_s.data();
        in.metric_double_commutator = d_metric_comm.data();
        in.metric_f12 = d_metric_f12.data();
        in.metric_f12_over_coulomb = d_metric_f12_over_r.data();
        in.metric_f12_squared = d_metric_f12_sq.data();
        in.raw_coulomb_j = dev_s.raw_coul[j].data();
        in.raw_double_commutator_i = dev_s.raw_uf[i].data();
        in.raw_double_commutator_j = dev_s.raw_uf[j].data();
        in.raw_f12_i = dev_s.raw_f12[i].data();
        in.raw_f12_j = dev_s.raw_f12[j].data();
        in.raw_f12_over_coulomb_i = dev_s.raw_fg[i].data();
        in.raw_f12_over_coulomb_j = dev_s.raw_fg[j].data();
        in.raw_f12_squared_i = dev_s.raw_f12_sq[i].data();
        in.raw_f12_squared_j = dev_s.raw_f12_sq[j].data();
        in.select_i = dev_s.sel_occ[i].data();
        in.select_j = dev_s.sel_occ[j].data();

        const auto out =
            ss_aot::run_mp2_f12_same_spin_cuda(n_occ_s, n_vir_s, n_cabs, n_aux, in, d_arena.data(),
                                               d_arena.size(), handle, stream, d_nonfinite.data());
        k_accum_scalar_pair_add<<<1, 1, 0, stream>>>(d_mp2_energy.data(), out.ordinary_pair_energy,
                                                     d_f12_energy.data(), out.pair_energy);
        total_work += ss_aot::mp2_f12_same_spin_contraction_work(n_occ_s, n_vir_s, n_cabs, n_aux);

        if (options.compute_forces) {
          auto run_ss_vjp_gpu = [&](const double* d_b_ord, const double* d_b_f12,
                                    DeviceUhfRiCotangents& cot) {
            ss_aot::mp2_f12_same_spin_vjp_Inputs vin{};
            vin.bar_ordinary_pair_energy = d_b_ord;
            vin.bar_pair_energy = d_b_f12;
            vin.exchange = in.exchange;
            vin.fit_i = in.fit_i;
            vin.fit_j = in.fit_j;
            vin.fock = in.fock;
            vin.metric_double_commutator = in.metric_double_commutator;
            vin.metric_f12 = in.metric_f12;
            vin.metric_f12_over_coulomb = in.metric_f12_over_coulomb;
            vin.metric_f12_squared = in.metric_f12_squared;
            vin.raw_coulomb_j = in.raw_coulomb_j;
            vin.raw_double_commutator_i = in.raw_double_commutator_i;
            vin.raw_double_commutator_j = in.raw_double_commutator_j;
            vin.raw_f12_i = in.raw_f12_i;
            vin.raw_f12_j = in.raw_f12_j;
            vin.raw_f12_over_coulomb_i = in.raw_f12_over_coulomb_i;
            vin.raw_f12_over_coulomb_j = in.raw_f12_over_coulomb_j;
            vin.raw_f12_squared_i = in.raw_f12_squared_i;
            vin.raw_f12_squared_j = in.raw_f12_squared_j;
            vin.select_i = in.select_i;
            vin.select_j = in.select_j;
            const auto vo = ss_aot::run_mp2_f12_same_spin_vjp_cuda(
                n_occ_s, n_vir_s, n_cabs, n_aux, vin, d_arena.data(), d_arena.size(), handle,
                stream, d_nonfinite.data());
            total_work +=
                ss_aot::mp2_f12_same_spin_vjp_contraction_work(n_occ_s, n_vir_s, n_cabs, n_aux);
            auto& bfock = is_alpha ? cot.bar_fock_alpha : cot.bar_fock_beta;
            auto& bex = is_alpha ? cot.bar_exchange_alpha : cot.bar_exchange_beta;
            auto& bfit = is_alpha ? cot.bar_fit_corr_alpha : cot.bar_fit_corr_beta;
            auto& bcoul = is_alpha ? cot.bar_raw_coul_corr_alpha : cot.bar_raw_coul_corr_beta;
            auto& bf12 = is_alpha ? cot.bar_raw_f12_alpha : cot.bar_raw_f12_beta;
            auto& bf12sq = is_alpha ? cot.bar_raw_f12_sq_alpha : cot.bar_raw_f12_sq_beta;
            auto& bfg = is_alpha ? cot.bar_raw_f12_over_r_alpha : cot.bar_raw_f12_over_r_beta;
            auto& buf = is_alpha ? cot.bar_raw_comm_alpha : cot.bar_raw_comm_beta;
            launch_accum_vec2(bfock.data(), vo.bar_fock, bex.data(), vo.bar_exchange, n_ri_sq,
                              stream);
            launch_accum_occ_slice5(
                bfit.data(), vo.bar_fit_i, bf12.data(), vo.bar_raw_f12_i, bf12sq.data(),
                vo.bar_raw_f12_squared_i, bfg.data(), vo.bar_raw_f12_over_coulomb_i, buf.data(),
                vo.bar_raw_double_commutator_i, n_aux, n_occ_s, n_ri, i, stream);
            launch_accum_occ_slice6(
                bfit.data(), vo.bar_fit_j, bcoul.data(), vo.bar_raw_coulomb_j, bf12.data(),
                vo.bar_raw_f12_j, bf12sq.data(), vo.bar_raw_f12_squared_j, bfg.data(),
                vo.bar_raw_f12_over_coulomb_j, buf.data(), vo.bar_raw_double_commutator_j, n_aux,
                n_occ_s, n_ri, j, stream);
            launch_accum_vec4(cot.bar_metric_f12.data(), vo.bar_metric_f12,
                              cot.bar_metric_f12_sq.data(), vo.bar_metric_f12_squared,
                              cot.bar_metric_f12_over_r.data(), vo.bar_metric_f12_over_coulomb,
                              cot.bar_metric_comm.data(), vo.bar_metric_double_commutator, aux_sq,
                              stream);
          };
          run_ss_vjp_gpu(d_one.data(), d_zero.data(), *d_mp2_cot);
          run_ss_vjp_gpu(d_zero.data(), d_one.data(), *d_f12_cot);
        }
      }
    }
  };
  eval_same_spin_gpu(na, va, active_occ_a, d_fock_a, d_ex_a, dev_a, true);
  eval_same_spin_gpu(nb, vb, active_occ_b, d_fock_b, d_ex_b, dev_b, false);

  // 4b. Opposite-spin alpha-beta pairs on GPU — ZERO per-pair syncs.
  if (!active_occ_a.empty() && !active_occ_b.empty()) {
    std::size_t arena_sz = os_aot::mp2_f12_opp_spin_arena_elements(na, nb, n_mo_obs, n_ri, n_aux);
    if (options.compute_forces) {
      arena_sz = std::max(
          arena_sz, os_aot::mp2_f12_opp_spin_vjp_arena_elements(na, nb, n_mo_obs, n_ri, n_aux));
    }
    DeviceBuffer<double> d_arena(arena_sz);

    for (std::size_t i : active_occ_a) {
      for (std::size_t j : active_occ_b) {
        os_aot::mp2_f12_opp_spin_Inputs in{};
        in.cross_overlap = d_cross.data();
        in.exchange_alpha = d_ex_a.data();
        in.exchange_beta = d_ex_b.data();
        in.fit_i_alpha = dev_a.fit[i].data();
        in.fit_j_beta = dev_b.fit[j].data();
        in.fock_alpha = d_fock_a.data();
        in.fock_beta = d_fock_b.data();
        in.metric_double_commutator = d_metric_comm.data();
        in.metric_geminal = d_metric_f12.data();
        in.metric_geminal_coulomb = d_metric_f12_over_r.data();
        in.metric_squared_geminal = d_metric_f12_sq.data();
        in.raw_coulomb_j_beta = dev_b.raw_coul[j].data();
        in.raw_double_commutator_i_alpha = dev_a.raw_uf[i].data();
        in.raw_double_commutator_j_beta = dev_b.raw_uf[j].data();
        in.raw_geminal_coulomb_i_alpha = dev_a.raw_fg[i].data();
        in.raw_geminal_coulomb_j_beta = dev_b.raw_fg[j].data();
        in.raw_geminal_i_alpha = dev_a.raw_f12[i].data();
        in.raw_geminal_j_beta = dev_b.raw_f12[j].data();
        in.raw_squared_geminal_i_alpha = dev_a.raw_f12_sq[i].data();
        in.raw_squared_geminal_j_beta = dev_b.raw_f12_sq[j].data();
        in.select_i = dev_a.sel_ri[i].data();
        in.select_j = dev_b.sel_ri[j].data();

        const auto out =
            os_aot::run_mp2_f12_opp_spin_cuda(na, nb, n_mo_obs, n_ri, n_aux, in, d_arena.data(),
                                              d_arena.size(), handle, stream, d_nonfinite.data());
        k_accum_scalar_pair_add<<<1, 1, 0, stream>>>(d_mp2_energy.data(), out.ordinary_pair_energy,
                                                     d_f12_energy.data(), out.pair_energy);
        total_work += os_aot::mp2_f12_opp_spin_contraction_work(na, nb, n_mo_obs, n_ri, n_aux);

        if (options.compute_forces) {
          auto run_os_vjp_gpu = [&](const double* d_b_ord, const double* d_b_f12,
                                    DeviceUhfRiCotangents& cot) {
            os_aot::mp2_f12_opp_spin_vjp_Inputs vin{};
            vin.bar_ordinary_pair_energy = d_b_ord;
            vin.bar_pair_energy = d_b_f12;
            vin.cross_overlap = in.cross_overlap;
            vin.exchange_alpha = in.exchange_alpha;
            vin.exchange_beta = in.exchange_beta;
            vin.fit_i_alpha = in.fit_i_alpha;
            vin.fit_j_beta = in.fit_j_beta;
            vin.fock_alpha = in.fock_alpha;
            vin.fock_beta = in.fock_beta;
            vin.metric_double_commutator = in.metric_double_commutator;
            vin.metric_geminal = in.metric_geminal;
            vin.metric_geminal_coulomb = in.metric_geminal_coulomb;
            vin.metric_squared_geminal = in.metric_squared_geminal;
            vin.raw_coulomb_j_beta = in.raw_coulomb_j_beta;
            vin.raw_double_commutator_i_alpha = in.raw_double_commutator_i_alpha;
            vin.raw_double_commutator_j_beta = in.raw_double_commutator_j_beta;
            vin.raw_geminal_coulomb_i_alpha = in.raw_geminal_coulomb_i_alpha;
            vin.raw_geminal_coulomb_j_beta = in.raw_geminal_coulomb_j_beta;
            vin.raw_geminal_i_alpha = in.raw_geminal_i_alpha;
            vin.raw_geminal_j_beta = in.raw_geminal_j_beta;
            vin.raw_squared_geminal_i_alpha = in.raw_squared_geminal_i_alpha;
            vin.raw_squared_geminal_j_beta = in.raw_squared_geminal_j_beta;
            vin.select_i = in.select_i;
            vin.select_j = in.select_j;
            const auto vo = os_aot::run_mp2_f12_opp_spin_vjp_cuda(
                na, nb, n_mo_obs, n_ri, n_aux, vin, d_arena.data(), d_arena.size(), handle, stream,
                d_nonfinite.data());
            total_work +=
                os_aot::mp2_f12_opp_spin_vjp_contraction_work(na, nb, n_mo_obs, n_ri, n_aux);
            launch_accum_vec5(cot.bar_cross_overlap.data(), vo.bar_cross_overlap,
                              cot.bar_fock_alpha.data(), vo.bar_fock_alpha,
                              cot.bar_fock_beta.data(), vo.bar_fock_beta,
                              cot.bar_exchange_alpha.data(), vo.bar_exchange_alpha,
                              cot.bar_exchange_beta.data(), vo.bar_exchange_beta, n_ri_sq, stream);
            launch_accum_occ_slice5(
                cot.bar_fit_corr_alpha.data(), vo.bar_fit_i_alpha, cot.bar_raw_f12_alpha.data(),
                vo.bar_raw_geminal_i_alpha, cot.bar_raw_f12_sq_alpha.data(),
                vo.bar_raw_squared_geminal_i_alpha, cot.bar_raw_f12_over_r_alpha.data(),
                vo.bar_raw_geminal_coulomb_i_alpha, cot.bar_raw_comm_alpha.data(),
                vo.bar_raw_double_commutator_i_alpha, n_aux, na, n_ri, i, stream);
            launch_accum_occ_slice6(
                cot.bar_fit_corr_beta.data(), vo.bar_fit_j_beta, cot.bar_raw_coul_corr_beta.data(),
                vo.bar_raw_coulomb_j_beta, cot.bar_raw_f12_beta.data(), vo.bar_raw_geminal_j_beta,
                cot.bar_raw_f12_sq_beta.data(), vo.bar_raw_squared_geminal_j_beta,
                cot.bar_raw_f12_over_r_beta.data(), vo.bar_raw_geminal_coulomb_j_beta,
                cot.bar_raw_comm_beta.data(), vo.bar_raw_double_commutator_j_beta, n_aux, nb, n_ri,
                j, stream);
            launch_accum_vec4(cot.bar_metric_f12.data(), vo.bar_metric_geminal,
                              cot.bar_metric_f12_sq.data(), vo.bar_metric_squared_geminal,
                              cot.bar_metric_f12_over_r.data(), vo.bar_metric_geminal_coulomb,
                              cot.bar_metric_comm.data(), vo.bar_metric_double_commutator, aux_sq,
                              stream);
          };
          run_os_vjp_gpu(d_one.data(), d_zero.data(), *d_mp2_cot);
          run_os_vjp_gpu(d_zero.data(), d_one.data(), *d_f12_cot);
        }
      }
    }
  }

  // Single D2H batch + single stream synchronization after all UHF pairs complete!
  std::vector<double> mp2_e_host(1, 0.0), f12_e_host(1, 0.0);
  int host_nonfinite = 0;
  {
    StreamSyncOnExit sync_guard(stream);
    enqueue_download(mp2_e_host, d_mp2_energy.data(), stream);
    enqueue_download(f12_e_host, d_f12_energy.data(), stream);
    if (options.compute_forces) {
      d_mp2_cot->enqueue_download_into(*mp2_cot_opt, stream);
      d_f12_cot->enqueue_download_into(*f12_cot_opt, stream);
    }
    check_cuda(cudaMemcpyAsync(&host_nonfinite, d_nonfinite.data(), sizeof(int),
                               cudaMemcpyDeviceToHost, stream),
               "cudaMemcpyAsync nonfinite");
    check_cuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize uhf final");
    sync_guard.disarm();
    host_drain.disarm();
  }
  if (host_nonfinite != 0) {
    throw std::runtime_error(
        "compute_molecular_df_mp2_f12_uhf_cuda produced non-finite device values");
  }

  MolecularDfMp2F12Result result;
  result.is_unrestricted = true;
  result.hf_energy = st.hf_energy;
  result.cabs_singles_energy = cabs_energy;
  result.mp2_ordinary_energy = mp2_e_host[0];
  result.f12_correction_energy = f12_e_host[0];
  result.total_energy = result.hf_energy + result.cabs_singles_energy + result.mp2_ordinary_energy +
                        result.f12_correction_energy;
  result.n_occ = na;
  result.n_vir = va;
  result.n_occ_alpha = na;
  result.n_occ_beta = nb;
  result.n_vir_alpha = va;
  result.n_vir_beta = vb;
  result.n_cabs = n_cabs;
  result.n_aux = n_aux;
  result.n_aux_jk = st.n_aux_jk;
  result.n_obs_ao = st.n_obs_ao;
  result.n_frozen_core = occ_space_a.frozen_indices.size();
  result.frozen_occupied_indices = occ_space_a.frozen_indices;
  result.frozen_occupied_indices_beta = occ_space_b.frozen_indices;
  if (occ_space_a.has_boundary_shell_gap && occ_space_b.has_boundary_shell_gap) {
    result.has_boundary_shell_gap = true;
    result.boundary_shell_gap_eh =
        std::min(occ_space_a.boundary_shell_gap_eh, occ_space_b.boundary_shell_gap_eh);
  } else if (occ_space_a.has_boundary_shell_gap) {
    result.has_boundary_shell_gap = true;
    result.boundary_shell_gap_eh = occ_space_a.boundary_shell_gap_eh;
  } else if (occ_space_b.has_boundary_shell_gap) {
    result.has_boundary_shell_gap = true;
    result.boundary_shell_gap_eh = occ_space_b.boundary_shell_gap_eh;
  }
  result.scf_iterations = st.scf_iterations;
  result.cabs_max_residual = cabs_max_res;
  result.orbital_energies_obs = st.orbital_energies_obs_alpha;
  result.homo_energy = st.homo_energy;
  result.lumo_energy = st.lumo_energy;
  result.homo_energy_alpha = st.homo_energy_alpha;
  result.homo_energy_beta = st.homo_energy_beta;
  result.has_spin_resolved_homo = st.has_spin_resolved_homo;
  result.s_squared = st.s_squared;
  result.spin_contamination = st.spin_contamination;
  result.stability_restarts = st.stability_restarts;
  result.internal_stability = st.internal_stability;
  result.mo_coefficients_obs = st.mo_coefficients_obs_alpha;
  result.mo_coefficients_obs_beta = st.mo_coefficients_obs_beta;
  result.obs_overlap = st.obs_overlap;
  result.aux_tile_count_jk = st.aux_tile_count_jk;
  result.aux_tile_count_corr = st.aux_tile_count_corr;

  if (options.compute_forces) {
    const std::size_t ncoord = session.ncoord();
    if (options.fused_force_weights.has_value()) {
      const auto& fw = *options.fused_force_weights;
      if (fw.w_hf != 0.0) {
        result.hf_forces = session.hf_forces();
      } else {
        result.hf_forces.assign(ncoord, 0.0);
      }
      MolecularF12UhfRiCotangents fused_cot = std::move(*f12_cot_opt);
      f12_cot_opt.reset();
      scale_uhf_ri_cotangents(fused_cot, fw.w_mp2_f12);
      if (fw.w_mp2_ord != 0.0) axpy_uhf_ri_cotangents(fused_cot, fw.w_mp2_ord, *mp2_cot_opt);
      mp2_cot_opt.reset();
      if (fw.w_cabs != 0.0) axpy_uhf_ri_cotangents(fused_cot, fw.w_cabs, *cabs_cot_opt);
      cabs_cot_opt.reset();
      const auto fused_corr_forces = is_zero_uhf_ri_cotangents(fused_cot)
                                         ? std::vector<double>(ncoord, 0.0)
                                         : session.pullback_subspace_forces(fused_cot, total_work);
      result.cabs_singles_forces.assign(ncoord, 0.0);
      result.mp2_ordinary_forces.assign(ncoord, 0.0);
      result.f12_correction_forces.assign(ncoord, 0.0);
      result.total_forces.assign(ncoord, 0.0);
      for (std::size_t c = 0; c < ncoord; ++c) {
        result.total_forces[c] = fw.w_hf * result.hf_forces[c] + fused_corr_forces[c];
      }
    } else {
      result.hf_forces = session.hf_forces();
      result.cabs_singles_forces = session.pullback_subspace_forces(*cabs_cot_opt, total_work);
      detail::finish_mp2_force_components(
          result, ncoord, options.combine_correlation_forces, mp2_cot_opt, f12_cot_opt,
          axpy_uhf_ri_cotangents,
          [&](const auto& cot) { return session.pullback_subspace_forces(cot, total_work); });
    }
    result.execution_backends =
        F12ExecutionBackends{core::kHybridCudaBackend, core::kCudaBackend, core::kHybridCudaBackend,
                             core::kHybridCudaBackend};
  } else {
    result.execution_backends = F12ExecutionBackends{
        core::kCudaBackend, core::kCudaBackend, core::kCudaBackend, core::kCpuReferenceBackend};
  }
  result.contraction_work = total_work;
  return result;
}

}  // namespace

MolecularDfMp2F12Result compute_molecular_df_mp2_f12_cuda(const core::System& obs_system,
                                                          const core::System& cabs_system,
                                                          const core::System& df_aux_system,
                                                          cublasHandle_t handle,
                                                          cudaStream_t stream,
                                                          const MolecularDfMp2F12Options& options) {
  if (handle == nullptr) {
    throw std::invalid_argument("compute_molecular_df_mp2_f12_cuda requires a non-null handle");
  }
  if (!options.active_occupied_rotation.empty() || !options.reference_active_occ_mo.empty() ||
      static_cast<bool>(options.f12_orbital_weight_callback)) {
    throw std::invalid_argument(
        "compute_molecular_df_mp2_f12_cuda does not support "
        "active_occupied_rotation, reference_active_occ_mo, or f12_orbital_weight_callback");
  }
  if (options.unrestricted || obs_system.multiplicity != 1) {
    return compute_molecular_df_mp2_f12_uhf_cuda(obs_system, cabs_system, df_aux_system, handle,
                                                 stream, options);
  }

  int cur_dev = 0;
  check_cuda(cudaGetDevice(&cur_dev), "cudaGetDevice(rhf mp2-f12)");
  std::optional<MolecularF12ForceSession> session_opt;
  session_opt.emplace(MolecularF12ForceSession::prepare(
      obs_system, cabs_system, df_aux_system,
      /*with_derivatives=*/options.compute_forces, options, /*build_obs_corr_df=*/false,
      /*retain_local_f12_domain_data=*/false, cur_dev));
  const PreparedMolecularF12State& state = session_opt->state();

  const std::size_t n_occ = state.n_occ;
  const auto occ_space = resolve_molecular_occupied_space_cpu(
      obs_system, state.obs_overlap, state.mo_coefficients_obs, state.orbital_energies_obs, n_occ,
      options.n_frozen_core, options.frozen_occupied_indices, options.frozen_core_policy,
      options.use_shell_character_frozen_core, options.frozen_core_min_shell_gap_eh,
      options.linalg_plan, "compute_molecular_df_mp2_f12_cuda", false, "rhf");
  const auto& active_occ = occ_space.active_indices;
  validate_frozen_core_orbital_gap(n_occ, active_occ, state.orbital_energies_obs, 1,
                                   "compute_molecular_df_mp2_f12_cuda");
  const std::size_t n_act = active_occ.size();
  const std::size_t n_frz = occ_space.frozen_indices.size();
  const std::size_t n_vir = state.n_vir;
  const std::size_t n_cabs = state.n_cabs;
  const std::size_t n_ext = n_vir + n_cabs;
  const std::size_t n_ri = state.n_ri;
  const std::size_t n_aux = state.n_aux;
  const std::size_t n_aux_jk = state.n_aux_jk;
  const std::size_t n_ri_sq = n_ri * n_ri;
  const std::size_t aux_sq = n_aux * n_aux;
  const std::size_t aux_ri = n_aux * n_ri;

  if (options.device_memory_budget_bytes > 0) {
    std::size_t req_elems = 2 * n_ri_sq + 4 * aux_sq + 6 * n_occ * aux_ri;
    if (options.compute_forces) {
      namespace pair_aot_b = generativeqc::f12::mp2_pair_cuda_generated;
      // DeviceRhfRiCotangents(false) + DeviceRhfRiCotangents(true) + d_bar_g + peak pair VJP arena.
      const std::size_t cot_elems = 3 * n_ri_sq + 8 * n_occ * aux_ri + 4 * aux_sq + n_vir * n_vir;
      std::size_t pair_arena =
          pair_aot_b::mp2_f12_diag_vjp_arena_elements(n_occ, n_vir, n_cabs, n_aux);
      if (n_occ > 1) {
        pair_arena = std::max(pair_arena, pair_aot_b::mp2_f12_offdiag_vjp_arena_elements(
                                              n_occ, n_vir, n_cabs, n_aux));
      }
      req_elems += cot_elems + pair_arena;
    }
    const std::size_t req_device_bytes = sizeof(double) * req_elems;
    if (req_device_bytes > options.device_memory_budget_bytes) {
      throw generativeqc::Error(GENERATIVEQC_STATUS_OUT_OF_MEMORY,
                                "CUDA RHF DF-MP2-F12 device memory budget exceeded: required " +
                                    std::to_string(req_device_bytes) + " bytes > budget " +
                                    std::to_string(options.device_memory_budget_bytes) + " bytes");
    }
  }

  DeviceBuffer<int> d_nonfinite(1);
  check_cuda(cudaMemsetAsync(d_nonfinite.data(), 0, sizeof(int), stream), "cudaMemsetAsync flag");

  // 1. Extended DF Fock and exchange in RI space (already assembled without O(Q*N^3)
  // raw_coulomb_all).
  std::vector<double> fock_ri_host = state.fock_ri;
  validate_and_symmetrize_extended_df_fock_cpu(
      fock_ri_host, n_ri, n_occ, state.orbital_energies_obs, state.jk_metric_condition_number);
  (void)n_ext;
  (void)n_aux_jk;

  std::size_t total_work = 0;

  // 2. Solve CABS singles (and optional Fock VJP) on GPU (#3199, #3588 2.3).
  const auto cabs = solve_cabs_singles_cuda(n_occ, n_ri, fock_ri_host, handle, stream,
                                            options.compute_forces, options.linalg_plan);
  total_work += cabs.contraction_work;
  double cabs_max_res = 0.0;
  (void)core::finite_max_abs(cabs.residual, cabs_max_res);

  std::optional<MolecularF12RiCotangents> cabs_cot_opt;
  std::optional<MolecularF12RiCotangents> mp2_cot_opt;
  std::optional<MolecularF12RiCotangents> f12_cot_opt;
  if (options.compute_forces) {
    cabs_cot_opt.emplace(n_occ, n_ri, n_aux);
    mp2_cot_opt.emplace(n_occ, n_ri, n_aux);
    f12_cot_opt.emplace(n_occ, n_ri, n_aux);
    cabs_cot_opt->bar_fock = cabs.bar_fock;
  }

  // 3. Evaluate all i <= j MP2-F12/3C(FIX) and ordinary DF-MP2 pair energies + optional VJPs.
  //    Under ill-conditioned inverse-Cholesky correlation metrics (cond(J_corr) > 1e9), use
  //    106-bit GPU double-double GEMM (dd_gemm_cuda) to eliminate O(1e-10 Eh) cancellation noise.
  std::vector<double> mp2_e_host(1, 0.0), f12_e_host(1, 0.0);
  std::vector<double> orbital_f12_energies(n_act, 0.0);
  if (state.needs_compensated_corr_pairs()) {
    F12ProfileScope prof_dd_pairs("mp2_f12_pairs_dd_cuda", /*gpu_sync=*/true);
    int cur_dev_dd = 0;
    check_cuda(cudaGetDevice(&cur_dev_dd), "cudaGetDevice mp2_f12_pairs_dd");
    detail::eval_rhf_mp2_f12_pairs_dd_cuda(
        cur_dev_dd, state, fock_ri_host, state.exchange_ri, active_occ, options.compute_forces,
        mp2_e_host[0], f12_e_host[0], orbital_f12_energies,
        options.compute_forces ? &(*mp2_cot_opt) : nullptr,
        options.compute_forces ? &(*f12_cot_opt) : nullptr, options.linalg_plan, total_work);
  } else {
    // Upload shared F12 metrics and per-occupied-orbital slices once, then run all i <= j pairs
    // on device with ZERO per-pair D2H downloads or cudaStreamSynchronize stalls (#3602 §4).
    // Declare host staging buffers before DeviceBuffers and guard with StreamSyncOnExit so
    // async H2D transfers complete before host memory is ever freed (normal or exception path).
    const std::vector<double> h_bar_one{1.0};
    std::vector<std::vector<double>> select_host(n_occ, std::vector<double>(n_occ, 0.0));
    StreamSyncOnExit host_drain(stream);
    const auto d_fock_ri = upload_vec(fock_ri_host, stream);
    const auto d_exchange_ri = upload_vec(state.exchange_ri, stream);
    const auto d_metric_f12 = upload_vec(state.metric_f12, stream);
    const auto d_metric_f12_sq = upload_vec(state.metric_f12_squared, stream);
    const auto d_metric_f12_over_r = upload_vec(state.metric_f12_over_coulomb, stream);
    const auto d_metric_comm = upload_vec(state.metric_double_commutator, stream);
    const auto d_bar_one = upload_vec(h_bar_one, stream);

    std::vector<DeviceBuffer<double>> d_fit_by_occ;
    std::vector<DeviceBuffer<double>> d_raw_coul_by_occ;
    std::vector<DeviceBuffer<double>> d_raw_f12_by_occ;
    std::vector<DeviceBuffer<double>> d_raw_f12_sq_by_occ;
    std::vector<DeviceBuffer<double>> d_raw_f12_over_r_by_occ;
    std::vector<DeviceBuffer<double>> d_raw_comm_by_occ;
    std::vector<DeviceBuffer<double>> d_select;
    d_fit_by_occ.reserve(n_occ);
    d_raw_coul_by_occ.reserve(n_occ);
    d_raw_f12_by_occ.reserve(n_occ);
    d_raw_f12_sq_by_occ.reserve(n_occ);
    d_raw_f12_over_r_by_occ.reserve(n_occ);
    d_raw_comm_by_occ.reserve(n_occ);
    d_select.reserve(n_occ);
    for (std::size_t i = 0; i < n_occ; ++i) {
      d_fit_by_occ.push_back(upload_vec(state.fit_by_occ[i], stream));
      d_raw_coul_by_occ.push_back(upload_vec(state.raw_coulomb_by_occ[i], stream));
      d_raw_f12_by_occ.push_back(upload_vec(state.raw_f12_by_occ[i], stream));
      d_raw_f12_sq_by_occ.push_back(upload_vec(state.raw_f12_squared_by_occ[i], stream));
      d_raw_f12_over_r_by_occ.push_back(upload_vec(state.raw_f12_over_coulomb_by_occ[i], stream));
      d_raw_comm_by_occ.push_back(upload_vec(state.raw_double_commutator_by_occ[i], stream));
      select_host[i][i] = 1.0;
      d_select.push_back(upload_vec(select_host[i], stream));
    }

    namespace pair_aot = generativeqc::f12::mp2_pair_cuda_generated;
    std::size_t pair_arena_sz = pair_aot::mp2_f12_diag_arena_elements(n_occ, n_vir, n_cabs, n_aux);
    if (n_occ > 1) {
      pair_arena_sz = std::max(
          pair_arena_sz, pair_aot::mp2_f12_offdiag_arena_elements(n_occ, n_vir, n_cabs, n_aux));
    }
    if (options.compute_forces) {
      pair_arena_sz = std::max(
          pair_arena_sz, pair_aot::mp2_f12_diag_vjp_arena_elements(n_occ, n_vir, n_cabs, n_aux));
      if (n_occ > 1) {
        pair_arena_sz = std::max(pair_arena_sz, pair_aot::mp2_f12_offdiag_vjp_arena_elements(
                                                    n_occ, n_vir, n_cabs, n_aux));
      }
    }
    DeviceBuffer<double> d_pair_arena(pair_arena_sz);

    const std::size_t vir_sq = n_vir * n_vir;
    auto d_mp2_energy = make_zero_device_buffer(1, stream);
    auto d_f12_energy = make_zero_device_buffer(1, stream);
    auto d_orb_f12_energies = make_zero_device_buffer(n_act, stream);
    DeviceBuffer<double> d_bar_g(options.compute_forces ? vir_sq : 0);
    std::optional<DeviceRhfRiCotangents> d_mp2_cot;
    std::optional<DeviceRhfRiCotangents> d_f12_cot;
    if (options.compute_forces) {
      d_mp2_cot.emplace(n_occ, n_ri, n_aux, /*f12_fields=*/false, stream);
      d_f12_cot.emplace(n_occ, n_ri, n_aux, /*f12_fields=*/true, stream);
    }

    // Device-side ordinary MP2 pair gradient pullback through CudaDenseOperations:
    //   bar_fit_corr[p, i, n_occ+a]     += sum_b bar_g[a, b] * raw_j[p, n_occ+b]
    //   bar_raw_coul_corr[p, j, n_occ+b] += sum_a fit_i[p, n_occ+a] * bar_g[a, b]
    const double one = 1.0;
    auto accum_rhf_mp2_ord_3c_grad_gpu = [&](std::size_t i, std::size_t j) {
      if (n_vir == 0 || n_aux == 0) return;
      tensor::CudaDenseOperations ops;
      ops.attach_borrowed(handle);
      const cublasStatus_t st_fit = ops.product(
          true, false, static_cast<int>(n_vir), static_cast<int>(n_aux), static_cast<int>(n_vir),
          &one, d_bar_g.data(), static_cast<int>(n_vir), d_raw_coul_by_occ[j].data() + n_occ,
          static_cast<int>(n_ri), &one, d_mp2_cot->bar_fit_corr.data() + i * n_ri + n_occ,
          static_cast<int>(n_occ * n_ri));
      const cublasStatus_t st_raw = ops.product(
          false, false, static_cast<int>(n_vir), static_cast<int>(n_aux), static_cast<int>(n_vir),
          &one, d_bar_g.data(), static_cast<int>(n_vir), d_fit_by_occ[i].data() + n_occ,
          static_cast<int>(n_ri), &one, d_mp2_cot->bar_raw_coul_corr.data() + j * n_ri + n_occ,
          static_cast<int>(n_occ * n_ri));
      ops.detach_borrowed();
      check_cublas(st_fit, "CudaDenseOperations::product mp2_ord bar_fit_corr");
      check_cublas(st_raw, "CudaDenseOperations::product mp2_ord bar_raw_coul_corr");
    };

    for (std::size_t ia = 0; ia < n_act; ++ia) {
      const std::size_t i = active_occ[ia];
      pair_aot::mp2_f12_diag_Inputs din{};
      din.exchange = d_exchange_ri.data();
      din.fit_i = d_fit_by_occ[i].data();
      din.fock = d_fock_ri.data();
      din.metric_double_commutator = d_metric_comm.data();
      din.metric_f12 = d_metric_f12.data();
      din.metric_f12_over_coulomb = d_metric_f12_over_r.data();
      din.metric_f12_squared = d_metric_f12_sq.data();
      din.raw_coulomb_i = d_raw_coul_by_occ[i].data();
      din.raw_double_commutator_i = d_raw_comm_by_occ[i].data();
      din.raw_f12_i = d_raw_f12_by_occ[i].data();
      din.raw_f12_over_coulomb_i = d_raw_f12_over_r_by_occ[i].data();
      din.raw_f12_squared_i = d_raw_f12_sq_by_occ[i].data();
      din.select_i = d_select[i].data();

      const auto dout =
          pair_aot::run_mp2_f12_diag_cuda(n_occ, n_vir, n_cabs, n_aux, din, d_pair_arena.data(),
                                          d_pair_arena.size(), handle, stream, d_nonfinite.data());
      k_accum_f12_diag_energy<<<1, 1, 0, stream>>>(
          d_f12_energy.data(), d_orb_f12_energies.data() + ia, dout.pair_energy);
      check_cuda(cudaGetLastError(), "k_accum_f12_diag_energy");
      total_work += pair_aot::mp2_f12_diag_contraction_work(n_occ, n_vir, n_cabs, n_aux);

      launch_rhf_mp2_ord_pair_diag(
          dout.g, dout.inverse_gap, n_vir, n_occ, n_ri, i, options.compute_forces,
          d_mp2_energy.data(), options.compute_forces ? d_bar_g.data() : nullptr,
          options.compute_forces ? d_mp2_cot->bar_fock.data() : nullptr, stream);

      if (options.compute_forces) {
        accum_rhf_mp2_ord_3c_grad_gpu(i, i);

        // Compiler-generated MP2-F12/3C(FIX) diagonal pair VJP on GPU (accumulated on device!).
        pair_aot::mp2_f12_diag_vjp_Inputs dv{};
        dv.bar_pair_energy = d_bar_one.data();
        dv.exchange = din.exchange;
        dv.fit_i = din.fit_i;
        dv.fock = din.fock;
        dv.metric_double_commutator = din.metric_double_commutator;
        dv.metric_f12 = din.metric_f12;
        dv.metric_f12_over_coulomb = din.metric_f12_over_coulomb;
        dv.metric_f12_squared = din.metric_f12_squared;
        dv.raw_coulomb_i = din.raw_coulomb_i;
        dv.raw_double_commutator_i = din.raw_double_commutator_i;
        dv.raw_f12_i = din.raw_f12_i;
        dv.raw_f12_over_coulomb_i = din.raw_f12_over_coulomb_i;
        dv.raw_f12_squared_i = din.raw_f12_squared_i;
        dv.select_i = din.select_i;
        const auto dv_out = pair_aot::run_mp2_f12_diag_vjp_cuda(
            n_occ, n_vir, n_cabs, n_aux, dv, d_pair_arena.data(), d_pair_arena.size(), handle,
            stream, d_nonfinite.data());
        total_work += pair_aot::mp2_f12_diag_vjp_contraction_work(n_occ, n_vir, n_cabs, n_aux);

        launch_accum_vec2(d_f12_cot->bar_fock.data(), dv_out.bar_fock,
                          d_f12_cot->bar_exchange.data(), dv_out.bar_exchange, n_ri_sq, stream);
        launch_accum_occ_slice6(d_f12_cot->bar_fit_corr.data(), dv_out.bar_fit_i,
                                d_f12_cot->bar_raw_coul_corr.data(), dv_out.bar_raw_coulomb_i,
                                d_f12_cot->bar_raw_f12.data(), dv_out.bar_raw_f12_i,
                                d_f12_cot->bar_raw_f12_sq.data(), dv_out.bar_raw_f12_squared_i,
                                d_f12_cot->bar_raw_f12_over_r.data(),
                                dv_out.bar_raw_f12_over_coulomb_i, d_f12_cot->bar_raw_comm.data(),
                                dv_out.bar_raw_double_commutator_i, n_aux, n_occ, n_ri, i, stream);
        launch_accum_vec4(d_f12_cot->bar_metric_f12.data(), dv_out.bar_metric_f12,
                          d_f12_cot->bar_metric_f12_sq.data(), dv_out.bar_metric_f12_squared,
                          d_f12_cot->bar_metric_f12_over_r.data(),
                          dv_out.bar_metric_f12_over_coulomb, d_f12_cot->bar_metric_comm.data(),
                          dv_out.bar_metric_double_commutator, aux_sq, stream);
      }

      for (std::size_t ja = ia + 1; ja < n_act; ++ja) {
        const std::size_t j = active_occ[ja];
        pair_aot::mp2_f12_offdiag_Inputs oin{};
        oin.exchange = d_exchange_ri.data();
        oin.fit_i = d_fit_by_occ[i].data();
        oin.fit_j = d_fit_by_occ[j].data();
        oin.fock = d_fock_ri.data();
        oin.metric_double_commutator = d_metric_comm.data();
        oin.metric_f12 = d_metric_f12.data();
        oin.metric_f12_over_coulomb = d_metric_f12_over_r.data();
        oin.metric_f12_squared = d_metric_f12_sq.data();
        oin.raw_coulomb_j = d_raw_coul_by_occ[j].data();
        oin.raw_double_commutator_i = d_raw_comm_by_occ[i].data();
        oin.raw_double_commutator_j = d_raw_comm_by_occ[j].data();
        oin.raw_f12_i = d_raw_f12_by_occ[i].data();
        oin.raw_f12_j = d_raw_f12_by_occ[j].data();
        oin.raw_f12_over_coulomb_i = d_raw_f12_over_r_by_occ[i].data();
        oin.raw_f12_over_coulomb_j = d_raw_f12_over_r_by_occ[j].data();
        oin.raw_f12_squared_i = d_raw_f12_sq_by_occ[i].data();
        oin.raw_f12_squared_j = d_raw_f12_sq_by_occ[j].data();
        oin.select_i = d_select[i].data();
        oin.select_j = d_select[j].data();

        const auto oout = pair_aot::run_mp2_f12_offdiag_cuda(
            n_occ, n_vir, n_cabs, n_aux, oin, d_pair_arena.data(), d_pair_arena.size(), handle,
            stream, d_nonfinite.data());
        k_accum_f12_offdiag_energy<<<1, 1, 0, stream>>>(
            d_f12_energy.data(), d_orb_f12_energies.data() + ia, d_orb_f12_energies.data() + ja,
            oout.pair_energy);
        check_cuda(cudaGetLastError(), "k_accum_f12_offdiag_energy");
        total_work += pair_aot::mp2_f12_offdiag_contraction_work(n_occ, n_vir, n_cabs, n_aux);

        launch_rhf_mp2_ord_pair_offdiag(
            oout.g, oout.inverse_gap, n_vir, n_occ, n_ri, i, j, options.compute_forces,
            d_mp2_energy.data(), options.compute_forces ? d_bar_g.data() : nullptr,
            options.compute_forces ? d_mp2_cot->bar_fock.data() : nullptr, stream);

        if (options.compute_forces) {
          accum_rhf_mp2_ord_3c_grad_gpu(i, j);

          // Compiler-generated MP2-F12/3C(FIX) off-diagonal pair VJP on GPU (accumulated on
          // device!).
          pair_aot::mp2_f12_offdiag_vjp_Inputs ov{};
          ov.bar_pair_energy = d_bar_one.data();
          ov.exchange = oin.exchange;
          ov.fit_i = oin.fit_i;
          ov.fit_j = oin.fit_j;
          ov.fock = oin.fock;
          ov.metric_double_commutator = oin.metric_double_commutator;
          ov.metric_f12 = oin.metric_f12;
          ov.metric_f12_over_coulomb = oin.metric_f12_over_coulomb;
          ov.metric_f12_squared = oin.metric_f12_squared;
          ov.raw_coulomb_j = oin.raw_coulomb_j;
          ov.raw_double_commutator_i = oin.raw_double_commutator_i;
          ov.raw_double_commutator_j = oin.raw_double_commutator_j;
          ov.raw_f12_i = oin.raw_f12_i;
          ov.raw_f12_j = oin.raw_f12_j;
          ov.raw_f12_over_coulomb_i = oin.raw_f12_over_coulomb_i;
          ov.raw_f12_over_coulomb_j = oin.raw_f12_over_coulomb_j;
          ov.raw_f12_squared_i = oin.raw_f12_squared_i;
          ov.raw_f12_squared_j = oin.raw_f12_squared_j;
          ov.select_i = oin.select_i;
          ov.select_j = oin.select_j;
          const auto ov_out = pair_aot::run_mp2_f12_offdiag_vjp_cuda(
              n_occ, n_vir, n_cabs, n_aux, ov, d_pair_arena.data(), d_pair_arena.size(), handle,
              stream, d_nonfinite.data());
          total_work += pair_aot::mp2_f12_offdiag_vjp_contraction_work(n_occ, n_vir, n_cabs, n_aux);

          launch_accum_vec2(d_f12_cot->bar_fock.data(), ov_out.bar_fock,
                            d_f12_cot->bar_exchange.data(), ov_out.bar_exchange, n_ri_sq, stream);
          launch_accum_occ_slice5(
              d_f12_cot->bar_fit_corr.data(), ov_out.bar_fit_i, d_f12_cot->bar_raw_f12.data(),
              ov_out.bar_raw_f12_i, d_f12_cot->bar_raw_f12_sq.data(), ov_out.bar_raw_f12_squared_i,
              d_f12_cot->bar_raw_f12_over_r.data(), ov_out.bar_raw_f12_over_coulomb_i,
              d_f12_cot->bar_raw_comm.data(), ov_out.bar_raw_double_commutator_i, n_aux, n_occ,
              n_ri, i, stream);
          launch_accum_occ_slice6(
              d_f12_cot->bar_fit_corr.data(), ov_out.bar_fit_j, d_f12_cot->bar_raw_coul_corr.data(),
              ov_out.bar_raw_coulomb_j, d_f12_cot->bar_raw_f12.data(), ov_out.bar_raw_f12_j,
              d_f12_cot->bar_raw_f12_sq.data(), ov_out.bar_raw_f12_squared_j,
              d_f12_cot->bar_raw_f12_over_r.data(), ov_out.bar_raw_f12_over_coulomb_j,
              d_f12_cot->bar_raw_comm.data(), ov_out.bar_raw_double_commutator_j, n_aux, n_occ,
              n_ri, j, stream);
          launch_accum_vec4(d_f12_cot->bar_metric_f12.data(), ov_out.bar_metric_f12,
                            d_f12_cot->bar_metric_f12_sq.data(), ov_out.bar_metric_f12_squared,
                            d_f12_cot->bar_metric_f12_over_r.data(),
                            ov_out.bar_metric_f12_over_coulomb, d_f12_cot->bar_metric_comm.data(),
                            ov_out.bar_metric_double_commutator, aux_sq, stream);
        }
      }
    }

    // Single D2H batch + single stream synchronization after all RHF pairs complete!
    int host_nonfinite = 0;
    {
      StreamSyncOnExit sync_guard(stream);
      enqueue_download(mp2_e_host, d_mp2_energy.data(), stream);
      enqueue_download(f12_e_host, d_f12_energy.data(), stream);
      enqueue_download(orbital_f12_energies, d_orb_f12_energies.data(), stream);
      if (options.compute_forces) {
        d_mp2_cot->enqueue_download_into(*mp2_cot_opt, /*f12_fields=*/false, stream);
        d_f12_cot->enqueue_download_into(*f12_cot_opt, /*f12_fields=*/true, stream);
      }
      check_cuda(cudaMemcpyAsync(&host_nonfinite, d_nonfinite.data(), sizeof(int),
                                 cudaMemcpyDeviceToHost, stream),
                 "cudaMemcpyAsync nonfinite");
      check_cuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize final");
      sync_guard.disarm();
      host_drain.disarm();
    }
    if (host_nonfinite != 0) {
      throw std::runtime_error(
          "compute_molecular_df_mp2_f12_cuda produced non-finite device values");
    }
  }  // end else (!state.corr_used_inverse_cholesky)

  MolecularDfMp2F12Result result;
  result.hf_energy = state.hf_energy;
  result.cabs_singles_energy = cabs.energy;
  result.mp2_ordinary_energy = mp2_e_host[0];
  result.f12_correction_energy = f12_e_host[0];
  result.total_energy = result.hf_energy + result.cabs_singles_energy + result.mp2_ordinary_energy +
                        result.f12_correction_energy;
  result.n_occ = n_occ;
  result.n_vir = n_vir;
  result.n_occ_alpha = n_occ;
  result.n_occ_beta = n_occ;
  result.n_vir_alpha = n_vir;
  result.n_vir_beta = n_vir;
  result.n_cabs = n_cabs;
  result.n_aux = n_aux;
  result.n_aux_jk = n_aux_jk;
  result.n_obs_ao = state.n_obs_ao;
  result.n_frozen_core = n_frz;
  result.frozen_occupied_indices = occ_space.frozen_indices;
  result.has_boundary_shell_gap = occ_space.has_boundary_shell_gap;
  result.boundary_shell_gap_eh = occ_space.boundary_shell_gap_eh;
  result.orbital_f12_energies = std::move(orbital_f12_energies);
  result.scf_iterations = state.scf_iterations;
  result.cabs_max_residual = cabs_max_res;
  result.mo_coefficients_obs = state.mo_coefficients_obs;
  result.obs_overlap = state.obs_overlap;
  result.aux_tile_count_jk = state.aux_tile_count_jk;
  result.aux_tile_count_corr = state.aux_tile_count_corr;
  result.orbital_energies_obs = state.orbital_energies_obs;
  result.homo_energy = state.homo_energy;
  result.lumo_energy = state.lumo_energy;
  result.stability_restarts = state.stability_restarts;
  result.internal_stability = state.internal_stability;
  result.external_stability = state.external_stability;
  if (options.compute_forces) {
    bool used_ozaki = false;
    const std::size_t ncoord = session_opt->ncoord();
    if (options.fused_force_weights.has_value()) {
      const auto& fw = *options.fused_force_weights;
      if (fw.w_hf != 0.0) {
        result.hf_forces = session_opt->hf_forces();
      } else {
        result.hf_forces.assign(ncoord, 0.0);
      }
      MolecularF12RiCotangents fused_cot = std::move(*f12_cot_opt);
      f12_cot_opt.reset();
      scale_ri_cotangents(fused_cot, fw.w_mp2_f12);
      if (fw.w_mp2_ord != 0.0) axpy_ri_cotangents(fused_cot, fw.w_mp2_ord, *mp2_cot_opt);
      mp2_cot_opt.reset();
      if (fw.w_cabs != 0.0) axpy_ri_cotangents(fused_cot, fw.w_cabs, *cabs_cot_opt);
      cabs_cot_opt.reset();
      const auto fused_corr_forces =
          is_zero_ri_cotangents(fused_cot)
              ? std::vector<double>(ncoord, 0.0)
              : session_opt->pullback_subspace_forces(fused_cot, total_work, &used_ozaki);
      result.used_ozaki_cabs_cotangent = used_ozaki;
      result.cabs_singles_forces.assign(ncoord, 0.0);
      result.mp2_ordinary_forces.assign(ncoord, 0.0);
      result.f12_correction_forces.assign(ncoord, 0.0);
      result.total_forces.assign(ncoord, 0.0);
      for (std::size_t c = 0; c < ncoord; ++c) {
        result.total_forces[c] = fw.w_hf * result.hf_forces[c] + fused_corr_forces[c];
      }
    } else {
      result.hf_forces = session_opt->hf_forces();
      result.cabs_singles_forces =
          session_opt->pullback_subspace_forces(*cabs_cot_opt, total_work, &used_ozaki);
      detail::finish_mp2_force_components(
          result, ncoord, options.combine_correlation_forces, mp2_cot_opt, f12_cot_opt,
          axpy_ri_cotangents, [&](const auto& cot) {
            return session_opt->pullback_subspace_forces(cot, total_work, &used_ozaki);
          });
      result.used_ozaki_cabs_cotangent = used_ozaki;
    }
    result.execution_backends =
        F12ExecutionBackends{core::kHybridCudaBackend, core::kCudaBackend, core::kHybridCudaBackend,
                             core::kHybridCudaBackend};
  } else {
    result.execution_backends = F12ExecutionBackends{
        core::kCudaBackend, core::kCudaBackend, core::kCudaBackend, core::kCpuReferenceBackend};
  }
  result.contraction_work = total_work;
  return result;
}

MolecularDfMp2F12Result compute_molecular_df_mp2_f12_cuda_device(
    const core::System& obs_system, const core::System& cabs_system,
    const core::System& df_aux_system, int device_id, const MolecularDfMp2F12Options& options) {
  auto cuda_throw = [](cudaError_t err) { check_cuda(err, "CUDA device scope"); };
  runtime::CudaDeviceScope device_scope(device_id, cuda_throw);
  if (F12Profiler::enabled()) {
    F12Profiler::instance().set_sync_fn([]() { static_cast<void>(cudaDeviceSynchronize()); });
  }
  // Reclaim any launch-time per-thread CUDA stack growth above entry/lease floors
  // after all F12 device work drains on this device (#3531).
  runtime::CudaStackGrowthScope stack_growth;
  static_cast<void>(stack_growth.begin());

  cudaStream_t stream = nullptr;
  check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
             "cudaStreamCreateWithFlags");
  try {
    tensor::CudaContractionContext blas_ctx;
    // Bind a budgeted 4 MiB cuBLAS workspace pool (with automatic 0-byte fallback
    // on allocation pressure) to avoid split-K serialization (#3531).
    if (!blas_ctx.prepare(stream, tensor::CudaContractionContext::kOptionalWorkspaceBytes) ||
        blas_ctx.handle() == nullptr) {
      throw std::runtime_error("failed to prepare CUDA contraction context for DF-MP2-F12");
    }
    const auto result = compute_molecular_df_mp2_f12_cuda(obs_system, cabs_system, df_aux_system,
                                                          blas_ctx.handle(), stream, options);
    blas_ctx.reset();
    cudaStreamDestroy(stream);
    return result;
  } catch (...) {
    cudaStreamSynchronize(stream);
    cudaStreamDestroy(stream);
    throw;
  }
}

}  // namespace generativeqc::f12
