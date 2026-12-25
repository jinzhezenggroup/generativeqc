#include <cuComplex.h>
#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include "dft/periodic_response_cuda.hpp"
#include "runtime/resource_cuda.cuh"

namespace generativeqc::dft {
namespace {

constexpr int kThreadsPerBlock = 256;

// Portable host+device cuDoubleComplex constructor (NVIDIA nvcc and CuMetal).
__host__ __device__ inline cuDoubleComplex make_z64(double re, double im) noexcept {
  cuDoubleComplex z;
  z.x = re;
  z.y = im;
  return z;
}

class DeviceScope {
 public:
  explicit DeviceScope(int requested) {
    error_ = cudaGetDevice(&previous_);
    if (error_ == cudaSuccess && previous_ != requested) {
      error_ = cudaSetDevice(requested);
      restore_ = error_ == cudaSuccess;
    }
  }
  ~DeviceScope() {
    if (restore_) cudaSetDevice(previous_);
  }
  [[nodiscard]] cudaError_t error() const noexcept { return error_; }

 private:
  int previous_{-1};
  bool restore_{false};
  cudaError_t error_{cudaSuccess};
};

// Synchronizes a CUDA stream before scope exit unless explicitly dismissed after a verified sync,
// preventing asynchronous GPU reads/writes from racing with host/device buffer destruction on
// early error returns.
class StreamSyncGuard {
 public:
  explicit StreamSyncGuard(cudaStream_t stream) noexcept : stream_(stream) {}
  ~StreamSyncGuard() {
    if (stream_ != nullptr) {
      (void)cudaStreamSynchronize(stream_);
    }
  }
  StreamSyncGuard(const StreamSyncGuard&) = delete;
  StreamSyncGuard& operator=(const StreamSyncGuard&) = delete;
  void dismiss() noexcept { stream_ = nullptr; }

 private:
  cudaStream_t stream_{nullptr};
};

template <typename T>
class DeviceArray {
 public:
  DeviceArray() = default;
  ~DeviceArray() { reset(); }
  DeviceArray(const DeviceArray&) = delete;
  DeviceArray& operator=(const DeviceArray&) = delete;

  bool allocate(std::size_t n, std::string& error) {
    reset();
    if (n == 0u) return true;
    const auto st = runtime::resource_cuda_malloc(&ptr_, n * sizeof(T));
    if (st != cudaSuccess) {
      ptr_ = nullptr;
      error = std::string("periodic response CUDA allocation failed: ") + cudaGetErrorString(st);
      return false;
    }
    size_ = n;
    return true;
  }

  bool upload(const T* src, std::size_t n, cudaStream_t stream, std::string& error) {
    if (n > size_ && !allocate(n, error)) return false;
    if (n == 0u) return true;
    const auto st = cudaMemcpyAsync(ptr_, src, n * sizeof(T), cudaMemcpyHostToDevice, stream);
    if (st != cudaSuccess) {
      error = std::string("periodic response CUDA H2D failed: ") + cudaGetErrorString(st);
      return false;
    }
    return true;
  }

  bool zero(cudaStream_t stream, std::string& error) {
    if (size_ == 0u || ptr_ == nullptr) return true;
    const auto st = cudaMemsetAsync(ptr_, 0, size_ * sizeof(T), stream);
    if (st != cudaSuccess) {
      error = std::string("periodic response CUDA memset failed: ") + cudaGetErrorString(st);
      return false;
    }
    return true;
  }

  void reset() noexcept {
    if (ptr_ != nullptr) {
      runtime::resource_cuda_free(ptr_);
      ptr_ = nullptr;
    }
    size_ = 0u;
  }

  [[nodiscard]] T* get() const noexcept { return ptr_; }
  [[nodiscard]] std::size_t size() const noexcept { return size_; }

 private:
  T* ptr_{nullptr};
  std::size_t size_{0u};
};

inline bool check_cuda(cudaError_t st, const char* what, std::string& error) {
  if (st == cudaSuccess) return true;
  error = std::string(what) + ": " + cudaGetErrorString(st);
  return false;
}

inline bool check_cublas(cublasStatus_t st, const char* what, std::string& error) {
  if (st == CUBLAS_STATUS_SUCCESS) return true;
  error = std::string(what) + ": cuBLAS status " + std::to_string(static_cast<int>(st));
  return false;
}

inline bool fits_cublas_int(std::size_t v) noexcept {
  return v <= static_cast<std::size_t>(std::numeric_limits<int>::max());
}

// Complex FP64 GEMM via cublasGemmEx (pinned NVIDIA wheel host ABI and CuMetal).
inline cublasStatus_t zgemm_cuda(cublasHandle_t handle, cublasOperation_t transa,
                                 cublasOperation_t transb, int m, int n, int k,
                                 const cuDoubleComplex* alpha, const cuDoubleComplex* a, int lda,
                                 const cuDoubleComplex* b, int ldb, const cuDoubleComplex* beta,
                                 cuDoubleComplex* c, int ldc) {
  return cublasGemmEx(handle, transa, transb, m, n, k, alpha, a, CUDA_C_64F, lda, b, CUDA_C_64F,
                      ldb, beta, c, CUDA_C_64F, ldc, CUBLAS_COMPUTE_64F, CUBLAS_GEMM_DEFAULT);
}

// Real FP64 GEMM via cublasGemmEx (pinned NVIDIA wheel host ABI and CuMetal).
inline cublasStatus_t dgemm_cuda(cublasHandle_t handle, cublasOperation_t transa,
                                 cublasOperation_t transb, int m, int n, int k, const double* alpha,
                                 const double* a, int lda, const double* b, int ldb,
                                 const double* beta, double* c, int ldc) {
  return cublasGemmEx(handle, transa, transb, m, n, k, alpha, a, CUDA_R_64F, lda, b, CUDA_R_64F,
                      ldb, beta, c, CUDA_R_64F, ldc, CUBLAS_COMPUTE_64F, CUBLAS_GEMM_DEFAULT);
}

inline unsigned grid_blocks(std::size_t count) noexcept {
  return static_cast<unsigned>((count + static_cast<std::size_t>(kThreadsPerBlock) - 1u) /
                               static_cast<std::size_t>(kThreadsPerBlock));
}

__device__ inline cuDoubleComplex c_add(cuDoubleComplex a, cuDoubleComplex b) {
  return make_z64(a.x + b.x, a.y + b.y);
}

__device__ inline cuDoubleComplex c_mul(cuDoubleComplex a, cuDoubleComplex b) {
  return make_z64(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

__device__ inline cuDoubleComplex c_mul_conj_a(cuDoubleComplex a, cuDoubleComplex b) {
  return make_z64(a.x * b.x + a.y * b.y, a.x * b.y - a.y * b.x);
}

__device__ inline cuDoubleComplex c_mul_conj_b(cuDoubleComplex a, cuDoubleComplex b) {
  return make_z64(a.x * b.x + a.y * b.y, a.y * b.x - a.x * b.y);
}

__device__ inline cuDoubleComplex c_scale(double s, cuDoubleComplex a) {
  return make_z64(s * a.x, s * a.y);
}

// z[p] = sum_{m=0}^{nk-1} w_m * sum_{idx=0}^{nbf2-1} conj(L_m[p * nbf2 + idx]) * dD_m[idx].
__global__ void q_gdf_contract_kernel(std::size_t nk, std::size_t nbf2, std::size_t rank,
                                      const double* k_weights, const cuDoubleComplex* l_kq,
                                      const cuDoubleComplex* dd_q, cuDoubleComplex* z_q) {
  const std::size_t p = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (p >= rank) return;
  const std::size_t block = rank * nbf2;
  cuDoubleComplex acc = make_z64(0.0, 0.0);
  for (std::size_t m = 0; m < nk; ++m) {
    const double wk = k_weights[m];
    const cuDoubleComplex* l_col = l_kq + m * block + p * nbf2;
    const cuDoubleComplex* dd_m = dd_q + m * nbf2;
    cuDoubleComplex loc = make_z64(0.0, 0.0);
    for (std::size_t idx = 0; idx < nbf2; ++idx) {
      loc = c_add(loc, c_mul_conj_a(l_col[idx], dd_m[idx]));
    }
    acc = c_add(acc, c_scale(wk, loc));
  }
  z_q[p] = acc;
}

// dJ_m[idx] = sum_{p=0}^{rank-1} L_m[p * nbf2 + idx] * z[p].
__global__ void q_gdf_scatter_kernel(std::size_t nk, std::size_t nbf2, std::size_t rank,
                                     const cuDoubleComplex* l_kq, const cuDoubleComplex* z_q,
                                     cuDoubleComplex* dj_q) {
  const std::size_t gid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (gid >= nk * nbf2) return;
  const std::size_t m = gid / nbf2;
  const std::size_t idx = gid - m * nbf2;
  const cuDoubleComplex* l_m = l_kq + m * rank * nbf2 + idx;
  cuDoubleComplex acc = make_z64(0.0, 0.0);
  for (std::size_t p = 0; p < rank; ++p) {
    acc = c_add(acc, c_mul(l_m[p * nbf2], z_q[p]));
  }
  dj_q[gid] = acc;
}

// Pack Hermitian nbf x nbf complex matrix D_k into lower-triangular real/imag vectors:
//   d_re_packed[mu*(mu+1)/2 + nu] = wk * (mu == nu ? Re(D[mu,mu]) : 2 * Re(D[mu,nu]))
//   d_im_packed[mu*(mu+1)/2 + nu] = wk * (mu == nu ? 0.0          : +2 * Im(D[mu,nu]))
// matching PeriodicRsGdfKPoints::build_coulomb_j convention
// (Re(D_{mu,nu}^* B_{P,mu,nu}) = Re(D)*Re(B) + Im(D)*Im(B)).
__global__ void pack_hermitian_k0_density_kernel(const cuDoubleComplex* d_mat, std::size_t nbf,
                                                 double wk, double* d_re_packed,
                                                 double* d_im_packed) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t nbf_pair = (nbf * (nbf + 1u)) / 2u;
  if (idx >= nbf_pair) return;
  std::size_t mu =
      static_cast<std::size_t>((sqrt(8.0 * static_cast<double>(idx) + 1.0) - 1.0) * 0.5);
  while ((mu + 1u) * (mu + 2u) / 2u <= idx) ++mu;
  while (mu * (mu + 1u) / 2u > idx) --mu;
  const std::size_t nu = idx - (mu * (mu + 1u)) / 2u;
  const cuDoubleComplex val = d_mat[mu * nbf + nu];
  if (mu == nu) {
    d_re_packed[idx] = wk * val.x;
    d_im_packed[idx] = 0.0;
  } else {
    d_re_packed[idx] = 2.0 * wk * val.x;
    d_im_packed[idx] = 2.0 * wk * val.y;
  }
}

// q[p] += sum_{pair=0}^{nbf_pair-1} (L_re[pair * rank + p] * d_re[pair]
//                                  + L_im[pair * rank + p] * d_im[pair]).
__global__ void k0_gdf_contract_kernel(std::size_t nbf_pair, std::size_t rank, const double* l_re,
                                       const double* l_im, const double* d_re, const double* d_im,
                                       double* q_vec) {
  const std::size_t p = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (p >= rank) return;
  double acc = 0.0;
  for (std::size_t pair = 0; pair < nbf_pair; ++pair) {
    const std::size_t off = pair * rank + p;
    acc += l_re[off] * d_re[pair] + l_im[off] * d_im[pair];
  }
  q_vec[p] += acc;
}

// j_re[pair] = sum_p L_re[pair * rank + p] * q[p], j_im[pair] = sum_p L_im[pair * rank + p] * q[p].
__global__ void k0_gdf_scatter_kernel(std::size_t nbf_pair, std::size_t rank, const double* l_re,
                                      const double* l_im, const double* q_vec, double* j_re,
                                      double* j_im) {
  const std::size_t pair = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (pair >= nbf_pair) return;
  const double* lr = l_re + pair * rank;
  const double* li = l_im + pair * rank;
  double re = 0.0;
  double im = 0.0;
  for (std::size_t p = 0; p < rank; ++p) {
    const double qp = q_vec[p];
    re += lr[p] * qp;
    im += li[p] * qp;
  }
  j_re[pair] = re;
  j_im[pair] = im;
}

__global__ void unpack_hermitian_k0_j_kernel(const double* j_re_packed, const double* j_im_packed,
                                             std::size_t nbf, cuDoubleComplex* j_mat) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t nbf_pair = (nbf * (nbf + 1u)) / 2u;
  if (idx >= nbf_pair) return;
  std::size_t mu =
      static_cast<std::size_t>((sqrt(8.0 * static_cast<double>(idx) + 1.0) - 1.0) * 0.5);
  while ((mu + 1u) * (mu + 2u) / 2u <= idx) ++mu;
  while (mu * (mu + 1u) / 2u > idx) --mu;
  const std::size_t nu = idx - (mu * (mu + 1u)) / 2u;
  const double re = j_re_packed[idx];
  const double im = j_im_packed[idx];
  if (mu == nu) {
    j_mat[mu * nbf + mu] = make_z64(re, 0.0);
  } else {
    j_mat[mu * nbf + nu] = make_z64(re, im);
    j_mat[nu * nbf + mu] = make_z64(re, -im);
  }
}

// Fused T_c[m, g, row] = sum_{k=0}^{nbf-1} conj(D_m[row * nbf + k]) * ket_c[m, g, k]
// for c in {val, gx, gy, gz}, matching column-major D_m^H * ket_c[m].
__global__ void xc_t_contract_kernel(std::size_t nk, std::size_t nbf, std::size_t tile_n,
                                     const cuDoubleComplex* dd_all, const cuDoubleComplex* val_ket,
                                     const cuDoubleComplex* gx_ket, const cuDoubleComplex* gy_ket,
                                     const cuDoubleComplex* gz_ket, cuDoubleComplex* t0_all,
                                     cuDoubleComplex* tx_all, cuDoubleComplex* ty_all,
                                     cuDoubleComplex* tz_all) {
  const std::size_t gid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = nk * tile_n * nbf;
  if (gid >= total) return;
  const std::size_t row = gid % nbf;
  const std::size_t tmp = gid / nbf;
  const std::size_t lg = tmp % tile_n;
  const std::size_t m = tmp / tile_n;

  const cuDoubleComplex* d_row = dd_all + (m * nbf + row) * nbf;
  const std::size_t ket_base = (m * tile_n + lg) * nbf;
  const cuDoubleComplex* pk = val_ket + ket_base;
  const cuDoubleComplex* gxk = gx_ket + ket_base;
  const cuDoubleComplex* gyk = gy_ket + ket_base;
  const cuDoubleComplex* gzk = gz_ket + ket_base;

  cuDoubleComplex a0 = make_z64(0.0, 0.0);
  cuDoubleComplex ax = make_z64(0.0, 0.0);
  cuDoubleComplex ay = make_z64(0.0, 0.0);
  cuDoubleComplex az = make_z64(0.0, 0.0);
  for (std::size_t k = 0; k < nbf; ++k) {
    const cuDoubleComplex dk = d_row[k];
    a0 = c_add(a0, c_mul_conj_a(dk, pk[k]));
    ax = c_add(ax, c_mul_conj_a(dk, gxk[k]));
    ay = c_add(ay, c_mul_conj_a(dk, gyk[k]));
    az = c_add(az, c_mul_conj_a(dk, gzk[k]));
  }
  t0_all[gid] = a0;
  tx_all[gid] = ax;
  ty_all[gid] = ay;
  tz_all[gid] = az;
}

// Compute per-grid-point density perturbation dx[0..4] from pre-multiplied
// T0 = D^H * pk, Tx = D^H * gxk, Ty = D^H * gyk, Tz = D^H * gzk (so conj(T) = D * conj(ket)),
// contract with the 5x5 local XC Hessian h5, and write weighted ket vectors W0, Wx, Wy, Wz.
// One 32-lane warp owns each grid point lg so loads/stores across mu/nu = lane, lane+32, ...
// are 100% coalesced and dx[0..4] reduces via warp shuffles with zero shared memory or atomics.
// `ao_k_stride` and `ao_g_offset` allow reading sub-tiles directly from full-grid cached AO banks
// without allocating temporary slices or performing D2D copies.
__global__ void periodic_xc_kernel_point_and_weight_kernel(
    std::size_t nk, std::size_t nbf, std::size_t tile_n, std::size_t g0, std::size_t ao_k_stride,
    std::size_t ao_g_offset, bool needs_tau, const double* k_weights, const double* hess_w,
    const cuDoubleComplex* val_bra, const cuDoubleComplex* gx_bra, const cuDoubleComplex* gy_bra,
    const cuDoubleComplex* gz_bra, const cuDoubleComplex* val_ket, const cuDoubleComplex* gx_ket,
    const cuDoubleComplex* gy_ket, const cuDoubleComplex* gz_ket, const cuDoubleComplex* t0_all,
    const cuDoubleComplex* tx_all, const cuDoubleComplex* ty_all, const cuDoubleComplex* tz_all,
    cuDoubleComplex* w0_all, cuDoubleComplex* wx_all, cuDoubleComplex* wy_all,
    cuDoubleComplex* wz_all) {
  constexpr unsigned kWarpMask = 0xffffffffu;
  const unsigned lane = threadIdx.x & 31u;
  const std::size_t warp_in_block = static_cast<std::size_t>(threadIdx.x >> 5);
  const std::size_t warps_per_block = static_cast<std::size_t>(blockDim.x >> 5);
  const std::size_t lg = static_cast<std::size_t>(blockIdx.x) * warps_per_block + warp_in_block;
  if (lg >= tile_n) return;
  const std::size_t g = g0 + lg;
  const double* h5 = hess_w + 25u * g;
  const int ndim = needs_tau ? 5 : 4;

  // Check if local XC Hessian is identically zero (vacuum point) in one warp vote.
  const bool lane_nz = (lane < 25u) && (h5[lane] != 0.0);
  const std::size_t tile_k_stride = tile_n * nbf;
  if (!__any_sync(kWarpMask, lane_nz)) {
    const cuDoubleComplex zero = make_z64(0.0, 0.0);
    for (std::size_t m = 0; m < nk; ++m) {
      const std::size_t base = m * tile_k_stride + lg * nbf;
      for (std::size_t nu = lane; nu < nbf; nu += 32u) {
        w0_all[base + nu] = zero;
        wx_all[base + nu] = zero;
        wy_all[base + nu] = zero;
        wz_all[base + nu] = zero;
      }
    }
    return;
  }

  cuDoubleComplex dx[5];
  for (int i = 0; i < 5; ++i) dx[i] = make_z64(0.0, 0.0);

  for (std::size_t m = 0; m < nk; ++m) {
    const double wk = k_weights[m];
    const std::size_t ao_base = m * ao_k_stride + (ao_g_offset + lg) * nbf;
    const std::size_t t_base = m * tile_k_stride + lg * nbf;
    const cuDoubleComplex* pb = val_bra + ao_base;
    const cuDoubleComplex* gxb = gx_bra + ao_base;
    const cuDoubleComplex* gyb = gy_bra + ao_base;
    const cuDoubleComplex* gzb = gz_bra + ao_base;
    const cuDoubleComplex* t0 = t0_all + t_base;
    const cuDoubleComplex* tx = tx_all + t_base;
    const cuDoubleComplex* ty = ty_all + t_base;
    const cuDoubleComplex* tz = tz_all + t_base;

    cuDoubleComplex r_k = make_z64(0.0, 0.0);
    cuDoubleComplex gx_k = make_z64(0.0, 0.0);
    cuDoubleComplex gy_k = make_z64(0.0, 0.0);
    cuDoubleComplex gz_k = make_z64(0.0, 0.0);
    cuDoubleComplex t_k = make_z64(0.0, 0.0);
    for (std::size_t mu = lane; mu < nbf; mu += 32u) {
      const cuDoubleComplex pbm = pb[mu];
      const cuDoubleComplex gxbm = gxb[mu];
      const cuDoubleComplex gybm = gyb[mu];
      const cuDoubleComplex gzbm = gzb[mu];
      const cuDoubleComplex t0m = t0[mu];
      const cuDoubleComplex txm = tx[mu];
      const cuDoubleComplex tym = ty[mu];
      const cuDoubleComplex tzm = tz[mu];
      r_k = c_add(r_k, c_mul_conj_b(pbm, t0m));
      gx_k = c_add(gx_k, c_add(c_mul_conj_b(gxbm, t0m), c_mul_conj_b(pbm, txm)));
      gy_k = c_add(gy_k, c_add(c_mul_conj_b(gybm, t0m), c_mul_conj_b(pbm, tym)));
      gz_k = c_add(gz_k, c_add(c_mul_conj_b(gzbm, t0m), c_mul_conj_b(pbm, tzm)));
      if (needs_tau) {
        t_k = c_add(t_k, c_add(c_mul_conj_b(gxbm, txm),
                               c_add(c_mul_conj_b(gybm, tym), c_mul_conj_b(gzbm, tzm))));
      }
    }
    dx[0] = c_add(dx[0], c_scale(wk, r_k));
    dx[1] = c_add(dx[1], c_scale(wk, gx_k));
    dx[2] = c_add(dx[2], c_scale(wk, gy_k));
    dx[3] = c_add(dx[3], c_scale(wk, gz_k));
    if (needs_tau) dx[4] = c_add(dx[4], c_scale(wk, t_k));
  }

  // Warp-reduce dx[0..ndim-1] to lane 0.
  for (int i = 0; i < ndim; ++i) {
    double re = dx[i].x;
    double im = dx[i].y;
    for (unsigned offset = 16u; offset > 0u; offset >>= 1u) {
      re += __shfl_down_sync(kWarpMask, re, offset);
      im += __shfl_down_sync(kWarpMask, im, offset);
    }
    dx[i] = make_z64(re, im);
  }

  cuDoubleComplex dv[5];
  for (int i = 0; i < 5; ++i) dv[i] = make_z64(0.0, 0.0);
  if (lane == 0u) {
    for (int i = 0; i < ndim; ++i) {
      cuDoubleComplex acc = make_z64(0.0, 0.0);
      for (int j = 0; j < ndim; ++j) {
        acc = c_add(acc, c_scale(h5[5 * i + j], dx[j]));
      }
      dv[i] = acc;
    }
  }
  for (int i = 0; i < ndim; ++i) {
    dv[i].x = __shfl_sync(kWarpMask, dv[i].x, 0);
    dv[i].y = __shfl_sync(kWarpMask, dv[i].y, 0);
  }

  for (std::size_t m = 0; m < nk; ++m) {
    const std::size_t ao_base = m * ao_k_stride + (ao_g_offset + lg) * nbf;
    const std::size_t w_base = m * tile_k_stride + lg * nbf;
    const cuDoubleComplex* pk = val_ket + ao_base;
    const cuDoubleComplex* gxk = gx_ket + ao_base;
    const cuDoubleComplex* gyk = gy_ket + ao_base;
    const cuDoubleComplex* gzk = gz_ket + ao_base;
    cuDoubleComplex* w0 = w0_all + w_base;
    cuDoubleComplex* wx = wx_all + w_base;
    cuDoubleComplex* wy = wy_all + w_base;
    cuDoubleComplex* wz = wz_all + w_base;
    for (std::size_t nu = lane; nu < nbf; nu += 32u) {
      const cuDoubleComplex pkn = pk[nu];
      const cuDoubleComplex gxkn = gxk[nu];
      const cuDoubleComplex gykn = gyk[nu];
      const cuDoubleComplex gzkn = gzk[nu];
      w0[nu] = c_add(c_mul(dv[0], pkn),
                     c_add(c_mul(dv[1], gxkn), c_add(c_mul(dv[2], gykn), c_mul(dv[3], gzkn))));
      if (needs_tau) {
        wx[nu] = c_add(c_mul(dv[1], pkn), c_mul(dv[4], gxkn));
        wy[nu] = c_add(c_mul(dv[2], pkn), c_mul(dv[4], gykn));
        wz[nu] = c_add(c_mul(dv[3], pkn), c_mul(dv[4], gzkn));
      } else {
        wx[nu] = c_mul(dv[1], pkn);
        wy[nu] = c_mul(dv[2], pkn);
        wz[nu] = c_mul(dv[3], pkn);
      }
    }
  }
}

// Fused dV_xc[m, col * nbf + row] += sum_{g=0}^{tile_n-1} (W0*pb^H + Wx*gxb^H + Wy*gyb^H +
// Wz*gzb^H) matching column-major W * bra^H accumulation into row-major dV_xc[m, col, row].
__global__ void xc_v_accum_kernel(std::size_t nk, std::size_t nbf, std::size_t tile_n,
                                  const cuDoubleComplex* w0_all, const cuDoubleComplex* wx_all,
                                  const cuDoubleComplex* wy_all, const cuDoubleComplex* wz_all,
                                  const cuDoubleComplex* val_bra, const cuDoubleComplex* gx_bra,
                                  const cuDoubleComplex* gy_bra, const cuDoubleComplex* gz_bra,
                                  cuDoubleComplex* dvxc_all) {
  const std::size_t gid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t nbf2 = nbf * nbf;
  if (gid >= nk * nbf2) return;
  const std::size_t m = gid / nbf2;
  const std::size_t rem = gid - m * nbf2;
  const std::size_t col = rem / nbf;
  const std::size_t row = rem - col * nbf;

  const std::size_t k_base = m * tile_n * nbf;
  const cuDoubleComplex* w0_m = w0_all + k_base;
  const cuDoubleComplex* wx_m = wx_all + k_base;
  const cuDoubleComplex* wy_m = wy_all + k_base;
  const cuDoubleComplex* wz_m = wz_all + k_base;
  const cuDoubleComplex* pb_m = val_bra + k_base;
  const cuDoubleComplex* gxb_m = gx_bra + k_base;
  const cuDoubleComplex* gyb_m = gy_bra + k_base;
  const cuDoubleComplex* gzb_m = gz_bra + k_base;

  cuDoubleComplex acc = dvxc_all[gid];
  for (std::size_t lg = 0; lg < tile_n; ++lg) {
    const std::size_t r_idx = lg * nbf + row;
    const std::size_t c_idx = lg * nbf + col;
    acc = c_add(acc, c_mul_conj_b(w0_m[r_idx], pb_m[c_idx]));
    acc = c_add(acc, c_mul_conj_b(wx_m[r_idx], gxb_m[c_idx]));
    acc = c_add(acc, c_mul_conj_b(wy_m[r_idx], gyb_m[c_idx]));
    acc = c_add(acc, c_mul_conj_b(wz_m[r_idx], gzb_m[c_idx]));
  }
  dvxc_all[gid] = acc;
}

}  // namespace

struct PeriodicResponseCudaEngine::Impl {
  int device_id{0};
  bool initialized{false};
  cudaStream_t stream{nullptr};
  cublasHandle_t cublas{nullptr};

  // Single-q RS-GDF state
  std::size_t q_nk{0u};
  std::size_t q_nbf{0u};
  std::size_t q_rank{0u};
  std::vector<double> q_kweights;
  DeviceArray<double> d_q_kweights;
  DeviceArray<cuDoubleComplex> d_l_kq;
  DeviceArray<cuDoubleComplex> d_dd_q;
  DeviceArray<cuDoubleComplex> d_dj_q;
  DeviceArray<cuDoubleComplex> d_z_q;

  // q = 0 Hermitian-packed RS-GDF state
  std::size_t k0_nk{0u};
  std::size_t k0_nbf{0u};
  std::size_t k0_nbf_pair{0u};
  std::size_t k0_rank{0u};
  std::vector<double> k0_kweights;
  DeviceArray<double> d_l_re_k0;
  DeviceArray<double> d_l_im_k0;
  DeviceArray<cuDoubleComplex> d_dd_k0;
  DeviceArray<cuDoubleComplex> d_dj_k0;
  DeviceArray<double> d_d_re_pack;
  DeviceArray<double> d_d_im_pack;
  DeviceArray<double> d_j_re_pack;
  DeviceArray<double> d_j_im_pack;
  DeviceArray<double> d_q_k0;

  // Periodic f_xc kernel state
  std::size_t xc_nk{0u};
  std::size_t xc_nbf{0u};
  std::size_t xc_npts{0u};
  std::size_t xc_max_tile{0u};
  bool xc_needs_tau{false};
  bool xc_ao_cached{false};
  bool xc_same_bra_ket{true};
  DeviceArray<double> d_xc_kweights;
  DeviceArray<double> d_hess_w;
  DeviceArray<cuDoubleComplex> d_val_bra, d_gx_bra, d_gy_bra, d_gz_bra;
  DeviceArray<cuDoubleComplex> d_val_ket, d_gx_ket, d_gy_ket, d_gz_ket;
  DeviceArray<cuDoubleComplex> d_xc_dd;
  DeviceArray<cuDoubleComplex> d_xc_dvxc;
  DeviceArray<cuDoubleComplex> d_t0, d_tx, d_ty, d_tz;
  DeviceArray<cuDoubleComplex> d_w0, d_wx, d_wy, d_wz;

  ~Impl() {
    if (!initialized && stream == nullptr) return;
    DeviceScope scope(device_id);
    if (stream != nullptr) (void)cudaStreamSynchronize(stream);
    d_q_kweights.reset();
    d_l_kq.reset();
    d_dd_q.reset();
    d_dj_q.reset();
    d_z_q.reset();
    d_l_re_k0.reset();
    d_l_im_k0.reset();
    d_dd_k0.reset();
    d_dj_k0.reset();
    d_d_re_pack.reset();
    d_d_im_pack.reset();
    d_j_re_pack.reset();
    d_j_im_pack.reset();
    d_q_k0.reset();
    d_xc_kweights.reset();
    d_hess_w.reset();
    d_val_bra.reset();
    d_gx_bra.reset();
    d_gy_bra.reset();
    d_gz_bra.reset();
    d_val_ket.reset();
    d_gx_ket.reset();
    d_gy_ket.reset();
    d_gz_ket.reset();
    d_xc_dd.reset();
    d_xc_dvxc.reset();
    d_t0.reset();
    d_tx.reset();
    d_ty.reset();
    d_tz.reset();
    d_w0.reset();
    d_wx.reset();
    d_wy.reset();
    d_wz.reset();
    if (cublas != nullptr) {
      (void)cublasDestroy(cublas);
      cublas = nullptr;
    }
    if (stream != nullptr) {
      (void)cudaStreamDestroy(stream);
      stream = nullptr;
    }
  }

  bool run_xc_tile_device(std::size_t g0, std::size_t tile_n, std::size_t ao_k_stride,
                          std::size_t ao_g_offset, bool same_bra_ket,
                          const cuDoubleComplex* val_bra_ptr, const cuDoubleComplex* gx_bra_ptr,
                          const cuDoubleComplex* gy_bra_ptr, const cuDoubleComplex* gz_bra_ptr,
                          const cuDoubleComplex* val_ket_ptr, const cuDoubleComplex* gx_ket_ptr,
                          const cuDoubleComplex* gy_ket_ptr, const cuDoubleComplex* gz_ket_ptr,
                          std::string& error) {
    (void)same_bra_ket;
    const std::size_t t_total = xc_nk * tile_n * xc_nbf;
    if (t_total == 0u) return true;

    const bool fits_gemm_bounds =
        cublas != nullptr && fits_cublas_int(xc_nbf) && fits_cublas_int(tile_n);
    const std::size_t nbf2 = xc_nbf * xc_nbf;
    const std::size_t tile_k_stride = tile_n * xc_nbf;

    // 1. T_c[m] = D[m]^H * ket_c[m] (in column-major layout: D_col^H * K_col).
    if (fits_gemm_bounds) {
      const int nbf_i = static_cast<int>(xc_nbf);
      const int tile_i = static_cast<int>(tile_n);
      const cuDoubleComplex one = make_z64(1.0, 0.0);
      const cuDoubleComplex zero = make_z64(0.0, 0.0);
      const cuDoubleComplex* kets[4] = {val_ket_ptr, gx_ket_ptr, gy_ket_ptr, gz_ket_ptr};
      cuDoubleComplex* ts[4] = {d_t0.get(), d_tx.get(), d_ty.get(), d_tz.get()};
      for (std::size_t m = 0; m < xc_nk; ++m) {
        const cuDoubleComplex* dd_m = d_xc_dd.get() + m * nbf2;
        const std::size_t ao_off = m * ao_k_stride + ao_g_offset * xc_nbf;
        const std::size_t t_off = m * tile_k_stride;
        for (int c = 0; c < 4; ++c) {
          if (!check_cublas(
                  zgemm_cuda(cublas, CUBLAS_OP_C, CUBLAS_OP_N, nbf_i, tile_i, nbf_i, &one, dd_m,
                             nbf_i, kets[c] + ao_off, nbf_i, &zero, ts[c] + t_off, nbf_i),
                  "periodic XC response T cuBLAS zgemm", error)) {
            return false;
          }
        }
      }
    } else {
      xc_t_contract_kernel<<<grid_blocks(t_total), kThreadsPerBlock, 0, stream>>>(
          xc_nk, xc_nbf, tile_n, d_xc_dd.get(), val_ket_ptr, gx_ket_ptr, gy_ket_ptr, gz_ket_ptr,
          d_t0.get(), d_tx.get(), d_ty.get(), d_tz.get());
      if (!check_cuda(cudaGetLastError(), "periodic XC response T contract kernel", error)) {
        return false;
      }
    }

    // 2. Pointwise dx[5] -> h5 * dx -> dv[5] -> weighted ket vectors W0, Wx, Wy, Wz.
    // Launch one 32-lane warp per grid point lg (8 warps per 256-thread block).
    const unsigned point_blocks = grid_blocks(tile_n * 32u);
    periodic_xc_kernel_point_and_weight_kernel<<<point_blocks, kThreadsPerBlock, 0, stream>>>(
        xc_nk, xc_nbf, tile_n, g0, ao_k_stride, ao_g_offset, xc_needs_tau, d_xc_kweights.get(),
        d_hess_w.get(), val_bra_ptr, gx_bra_ptr, gy_bra_ptr, gz_bra_ptr, val_ket_ptr, gx_ket_ptr,
        gy_ket_ptr, gz_ket_ptr, d_t0.get(), d_tx.get(), d_ty.get(), d_tz.get(), d_w0.get(),
        d_wx.get(), d_wy.get(), d_wz.get());
    if (!check_cuda(cudaGetLastError(), "periodic XC response point kernel", error)) return false;

    // 3. Accumulate dV_xc[m] += W0 * pb^H + Wx * gxb^H + Wy * gyb^H + Wz * gzb^H.
    if (fits_gemm_bounds) {
      const int nbf_i = static_cast<int>(xc_nbf);
      const int tile_i = static_cast<int>(tile_n);
      const cuDoubleComplex one = make_z64(1.0, 0.0);
      const cuDoubleComplex* ws[4] = {d_w0.get(), d_wx.get(), d_wy.get(), d_wz.get()};
      const cuDoubleComplex* bras[4] = {val_bra_ptr, gx_bra_ptr, gy_bra_ptr, gz_bra_ptr};
      for (std::size_t m = 0; m < xc_nk; ++m) {
        cuDoubleComplex* dv_m = d_xc_dvxc.get() + m * nbf2;
        const std::size_t w_off = m * tile_k_stride;
        const std::size_t ao_off = m * ao_k_stride + ao_g_offset * xc_nbf;
        for (int c = 0; c < 4; ++c) {
          if (!check_cublas(
                  zgemm_cuda(cublas, CUBLAS_OP_N, CUBLAS_OP_C, nbf_i, nbf_i, tile_i, &one,
                             ws[c] + w_off, nbf_i, bras[c] + ao_off, nbf_i, &one, dv_m, nbf_i),
                  "periodic XC response V cuBLAS zgemm", error)) {
            return false;
          }
        }
      }
      return true;
    }
    const std::size_t v_total = xc_nk * xc_nbf * xc_nbf;
    xc_v_accum_kernel<<<grid_blocks(v_total), kThreadsPerBlock, 0, stream>>>(
        xc_nk, xc_nbf, tile_n, d_w0.get(), d_wx.get(), d_wy.get(), d_wz.get(), val_bra_ptr,
        gx_bra_ptr, gy_bra_ptr, gz_bra_ptr, d_xc_dvxc.get());
    return check_cuda(cudaGetLastError(), "periodic XC response V accum kernel", error);
  }
};

PeriodicResponseCudaEngine::PeriodicResponseCudaEngine() : impl_(std::make_unique<Impl>()) {}
PeriodicResponseCudaEngine::~PeriodicResponseCudaEngine() = default;

bool PeriodicResponseCudaEngine::init(int device_id, std::string& error) {
  impl_->device_id = device_id;
  DeviceScope scope(device_id);
  if (!check_cuda(scope.error(), "select periodic response CUDA device", error)) return false;
  if (!check_cuda(cudaStreamCreateWithFlags(&impl_->stream, cudaStreamNonBlocking),
                  "create periodic response CUDA stream", error)) {
    impl_->stream = nullptr;
    return false;
  }
  if (!check_cublas(cublasCreate(&impl_->cublas), "create periodic response cuBLAS handle",
                    error) ||
      !check_cublas(cublasSetStream(impl_->cublas, impl_->stream),
                    "bind periodic response cuBLAS stream", error)) {
    if (impl_->cublas != nullptr) {
      (void)cublasDestroy(impl_->cublas);
      impl_->cublas = nullptr;
    }
    (void)cudaStreamDestroy(impl_->stream);
    impl_->stream = nullptr;
    return false;
  }
  impl_->initialized = true;
  return true;
}

bool PeriodicResponseCudaEngine::upload_q_gdf(
    std::size_t nbf, std::size_t rank, const std::vector<core::PeriodicKPoint>& kpoints,
    const std::vector<std::vector<std::complex<double>>>& l_kq, std::string& error) {
  DeviceScope scope(impl_->device_id);
  if (!check_cuda(scope.error(), "select CUDA device for q-GDF upload", error)) return false;
  const std::size_t nk = kpoints.size();
  const std::size_t nbf2 = nbf * nbf;
  const std::size_t block = rank * nbf2;
  if (l_kq.size() != nk) {
    error = "periodic response CUDA q-GDF k-point count mismatch";
    return false;
  }
  for (std::size_t m = 0; m < nk; ++m) {
    if (l_kq[m].size() != block) {
      error = "periodic response CUDA q-GDF L_kq block size mismatch";
      return false;
    }
  }
  impl_->q_nk = nk;
  impl_->q_nbf = nbf;
  impl_->q_rank = rank;
  impl_->q_kweights.resize(nk);
  for (std::size_t m = 0; m < nk; ++m) impl_->q_kweights[m] = kpoints[m].weight;
  StreamSyncGuard sync_guard(impl_->stream);

  if (!impl_->d_q_kweights.upload(impl_->q_kweights.data(), nk, impl_->stream, error) ||
      !impl_->d_l_kq.allocate(nk * block, error) || !impl_->d_dd_q.allocate(nk * nbf2, error) ||
      !impl_->d_dj_q.allocate(nk * nbf2, error) || !impl_->d_z_q.allocate(rank, error)) {
    return false;
  }
  for (std::size_t m = 0; m < nk; ++m) {
    if (block > 0u) {
      if (!check_cuda(cudaMemcpyAsync(impl_->d_l_kq.get() + m * block, l_kq[m].data(),
                                      block * sizeof(cuDoubleComplex), cudaMemcpyHostToDevice,
                                      impl_->stream),
                      "upload periodic q-GDF L_kq", error)) {
        return false;
      }
    }
  }
  if (!check_cuda(cudaStreamSynchronize(impl_->stream), "sync periodic q-GDF upload", error)) {
    return false;
  }
  sync_guard.dismiss();
  return true;
}

bool PeriodicResponseCudaEngine::apply_coulomb_j_q(
    const std::vector<std::vector<std::complex<double>>>& delta_d_kq,
    std::vector<std::vector<std::complex<double>>>& delta_j_kq, std::string& error) {
  DeviceScope scope(impl_->device_id);
  if (!check_cuda(scope.error(), "select CUDA device for q-GDF apply", error)) return false;
  StreamSyncGuard sync_guard(impl_->stream);
  const std::size_t nk = impl_->q_nk;
  const std::size_t nbf2 = impl_->q_nbf * impl_->q_nbf;
  const std::size_t rank = impl_->q_rank;
  if (delta_d_kq.size() != nk) {
    error = "periodic response CUDA q-GDF k-point count mismatch";
    return false;
  }
  for (std::size_t m = 0; m < nk; ++m) {
    if (delta_d_kq[m].size() != nbf2) {
      error = "periodic response CUDA q-GDF delta_d block size mismatch";
      return false;
    }
  }
  delta_j_kq.assign(nk, std::vector<std::complex<double>>(nbf2, {0.0, 0.0}));
  if (rank == 0u || nbf2 == 0u || nk == 0u) {
    sync_guard.dismiss();
    return true;
  }

  for (std::size_t m = 0; m < nk; ++m) {
    if (!check_cuda(
            cudaMemcpyAsync(impl_->d_dd_q.get() + m * nbf2, delta_d_kq[m].data(),
                            nbf2 * sizeof(cuDoubleComplex), cudaMemcpyHostToDevice, impl_->stream),
            "upload q-GDF delta_d_kq", error)) {
      return false;
    }
  }

  if (impl_->cublas != nullptr && fits_cublas_int(rank) && fits_cublas_int(nbf2)) {
    const int rank_i = static_cast<int>(rank);
    const int nbf2_i = static_cast<int>(nbf2);
    const cuDoubleComplex one = make_z64(1.0, 0.0);
    const cuDoubleComplex zero = make_z64(0.0, 0.0);
    const std::size_t block = rank * nbf2;
    // z[p] = sum_m w_m * (L_m^H * dD_m)[p], where L_m is stored (nbf2 x rank) col-major.
    for (std::size_t m = 0; m < nk; ++m) {
      const cuDoubleComplex alpha = make_z64(impl_->q_kweights[m], 0.0);
      const cuDoubleComplex beta = (m == 0u) ? zero : one;
      if (!check_cublas(
              zgemm_cuda(impl_->cublas, CUBLAS_OP_C, CUBLAS_OP_N, rank_i, 1, nbf2_i, &alpha,
                         impl_->d_l_kq.get() + m * block, nbf2_i, impl_->d_dd_q.get() + m * nbf2,
                         nbf2_i, &beta, impl_->d_z_q.get(), rank_i),
              "periodic q-GDF contract cuBLAS zgemm", error)) {
        return false;
      }
    }
    // dJ_m = L_m * z.
    for (std::size_t m = 0; m < nk; ++m) {
      if (!check_cublas(zgemm_cuda(impl_->cublas, CUBLAS_OP_N, CUBLAS_OP_N, nbf2_i, 1, rank_i, &one,
                                   impl_->d_l_kq.get() + m * block, nbf2_i, impl_->d_z_q.get(),
                                   rank_i, &zero, impl_->d_dj_q.get() + m * nbf2, nbf2_i),
                        "periodic q-GDF scatter cuBLAS zgemm", error)) {
        return false;
      }
    }
  } else {
    q_gdf_contract_kernel<<<grid_blocks(rank), kThreadsPerBlock, 0, impl_->stream>>>(
        nk, nbf2, rank, impl_->d_q_kweights.get(), impl_->d_l_kq.get(), impl_->d_dd_q.get(),
        impl_->d_z_q.get());
    if (!check_cuda(cudaGetLastError(), "periodic q-GDF contract kernel", error)) return false;

    q_gdf_scatter_kernel<<<grid_blocks(nk * nbf2), kThreadsPerBlock, 0, impl_->stream>>>(
        nk, nbf2, rank, impl_->d_l_kq.get(), impl_->d_z_q.get(), impl_->d_dj_q.get());
    if (!check_cuda(cudaGetLastError(), "periodic q-GDF scatter kernel", error)) return false;
  }

  for (std::size_t m = 0; m < nk; ++m) {
    if (!check_cuda(
            cudaMemcpyAsync(delta_j_kq[m].data(), impl_->d_dj_q.get() + m * nbf2,
                            nbf2 * sizeof(cuDoubleComplex), cudaMemcpyDeviceToHost, impl_->stream),
            "download q-GDF delta_j_kq", error)) {
      return false;
    }
  }
  if (!check_cuda(cudaStreamSynchronize(impl_->stream), "sync q-GDF apply", error)) {
    return false;
  }
  sync_guard.dismiss();
  return true;
}

bool PeriodicResponseCudaEngine::upload_k0_gdf(std::size_t nbf, std::size_t nbf_pair,
                                               std::size_t rank,
                                               const std::vector<core::PeriodicKPoint>& kpoints,
                                               const std::vector<std::vector<double>>& l_re_k,
                                               const std::vector<std::vector<double>>& l_im_k,
                                               std::string& error) {
  DeviceScope scope(impl_->device_id);
  if (!check_cuda(scope.error(), "select CUDA device for k0-GDF upload", error)) return false;
  StreamSyncGuard sync_guard(impl_->stream);
  const std::size_t nk = kpoints.size();
  const std::size_t nbf2 = nbf * nbf;
  const std::size_t block = nbf_pair * rank;
  if (l_re_k.size() != nk || l_im_k.size() != nk) {
    error = "periodic response CUDA k0-GDF k-point count mismatch";
    return false;
  }
  for (std::size_t m = 0; m < nk; ++m) {
    if (l_re_k[m].size() != block || l_im_k[m].size() != block) {
      error = "periodic response CUDA k0-GDF L block size mismatch";
      return false;
    }
  }
  impl_->k0_nk = nk;
  impl_->k0_nbf = nbf;
  impl_->k0_nbf_pair = nbf_pair;
  impl_->k0_rank = rank;
  impl_->k0_kweights.resize(nk);
  for (std::size_t m = 0; m < nk; ++m) impl_->k0_kweights[m] = kpoints[m].weight;

  if (!impl_->d_l_re_k0.allocate(nk * block, error) ||
      !impl_->d_l_im_k0.allocate(nk * block, error) || !impl_->d_dd_k0.allocate(nk * nbf2, error) ||
      !impl_->d_dj_k0.allocate(nk * nbf2, error) || !impl_->d_d_re_pack.allocate(nbf_pair, error) ||
      !impl_->d_d_im_pack.allocate(nbf_pair, error) ||
      !impl_->d_j_re_pack.allocate(nbf_pair, error) ||
      !impl_->d_j_im_pack.allocate(nbf_pair, error) || !impl_->d_q_k0.allocate(rank, error)) {
    return false;
  }
  for (std::size_t m = 0; m < nk; ++m) {
    if (block > 0u) {
      if (!check_cuda(
              cudaMemcpyAsync(impl_->d_l_re_k0.get() + m * block, l_re_k[m].data(),
                              block * sizeof(double), cudaMemcpyHostToDevice, impl_->stream),
              "upload k0-GDF L_re", error) ||
          !check_cuda(
              cudaMemcpyAsync(impl_->d_l_im_k0.get() + m * block, l_im_k[m].data(),
                              block * sizeof(double), cudaMemcpyHostToDevice, impl_->stream),
              "upload k0-GDF L_im", error)) {
        return false;
      }
    }
  }
  if (!check_cuda(cudaStreamSynchronize(impl_->stream), "sync k0-GDF upload", error)) {
    return false;
  }
  sync_guard.dismiss();
  return true;
}

bool PeriodicResponseCudaEngine::apply_coulomb_j_k0(
    const std::vector<std::vector<std::complex<double>>>& delta_d_k,
    std::vector<std::vector<std::complex<double>>>& delta_j_k, std::string& error) {
  DeviceScope scope(impl_->device_id);
  if (!check_cuda(scope.error(), "select CUDA device for k0-GDF apply", error)) return false;
  StreamSyncGuard sync_guard(impl_->stream);
  const std::size_t nk = impl_->k0_nk;
  const std::size_t nbf = impl_->k0_nbf;
  const std::size_t nbf2 = nbf * nbf;
  const std::size_t nbf_pair = impl_->k0_nbf_pair;
  const std::size_t rank = impl_->k0_rank;
  if (delta_d_k.size() != nk) {
    error = "periodic response CUDA k0-GDF k-point count mismatch";
    return false;
  }
  for (std::size_t m = 0; m < nk; ++m) {
    if (delta_d_k[m].size() != nbf2) {
      error = "periodic response CUDA k0-GDF delta_d block size mismatch";
      return false;
    }
  }
  delta_j_k.assign(nk, std::vector<std::complex<double>>(nbf2, {0.0, 0.0}));
  if (rank == 0u || nbf_pair == 0u || nk == 0u) {
    sync_guard.dismiss();
    return true;
  }

  for (std::size_t m = 0; m < nk; ++m) {
    if (!check_cuda(
            cudaMemcpyAsync(impl_->d_dd_k0.get() + m * nbf2, delta_d_k[m].data(),
                            nbf2 * sizeof(cuDoubleComplex), cudaMemcpyHostToDevice, impl_->stream),
            "upload k0-GDF delta_d", error)) {
      return false;
    }
  }
  if (!impl_->d_q_k0.zero(impl_->stream, error)) return false;

  const unsigned pair_blocks = grid_blocks(nbf_pair);
  const unsigned rank_blocks = grid_blocks(rank);
  const std::size_t block = nbf_pair * rank;
  const bool fits_gemm_bounds =
      impl_->cublas != nullptr && fits_cublas_int(rank) && fits_cublas_int(nbf_pair);
  const int rank_i = fits_gemm_bounds ? static_cast<int>(rank) : 0;
  const int pair_i = fits_gemm_bounds ? static_cast<int>(nbf_pair) : 0;
  const double one = 1.0;
  const double zero = 0.0;

  // q = sum_m (L_re_m^T * d_re_m + L_im_m^T * d_im_m)
  // L_{re,im} is stored (rank x nbf_pair) in column-major order.
  for (std::size_t m = 0; m < nk; ++m) {
    pack_hermitian_k0_density_kernel<<<pair_blocks, kThreadsPerBlock, 0, impl_->stream>>>(
        impl_->d_dd_k0.get() + m * nbf2, nbf, impl_->k0_kweights[m], impl_->d_d_re_pack.get(),
        impl_->d_d_im_pack.get());
    if (!check_cuda(cudaGetLastError(), "pack k0-GDF density kernel", error)) return false;
    if (fits_gemm_bounds) {
      if (!check_cublas(
              dgemm_cuda(impl_->cublas, CUBLAS_OP_N, CUBLAS_OP_N, rank_i, 1, pair_i, &one,
                         impl_->d_l_re_k0.get() + m * block, rank_i, impl_->d_d_re_pack.get(),
                         pair_i, &one, impl_->d_q_k0.get(), rank_i),
              "k0-GDF contract re cuBLAS dgemm", error) ||
          !check_cublas(
              dgemm_cuda(impl_->cublas, CUBLAS_OP_N, CUBLAS_OP_N, rank_i, 1, pair_i, &one,
                         impl_->d_l_im_k0.get() + m * block, rank_i, impl_->d_d_im_pack.get(),
                         pair_i, &one, impl_->d_q_k0.get(), rank_i),
              "k0-GDF contract im cuBLAS dgemm", error)) {
        return false;
      }
    } else {
      k0_gdf_contract_kernel<<<rank_blocks, kThreadsPerBlock, 0, impl_->stream>>>(
          nbf_pair, rank, impl_->d_l_re_k0.get() + m * block, impl_->d_l_im_k0.get() + m * block,
          impl_->d_d_re_pack.get(), impl_->d_d_im_pack.get(), impl_->d_q_k0.get());
      if (!check_cuda(cudaGetLastError(), "k0-GDF contract kernel", error)) return false;
    }
  }
  // j_re_m = L_re_m * q, j_im_m = L_im_m * q
  for (std::size_t m = 0; m < nk; ++m) {
    if (fits_gemm_bounds) {
      if (!check_cublas(dgemm_cuda(impl_->cublas, CUBLAS_OP_T, CUBLAS_OP_N, pair_i, 1, rank_i, &one,
                                   impl_->d_l_re_k0.get() + m * block, rank_i, impl_->d_q_k0.get(),
                                   rank_i, &zero, impl_->d_j_re_pack.get(), pair_i),
                        "k0-GDF scatter re cuBLAS dgemm", error) ||
          !check_cublas(dgemm_cuda(impl_->cublas, CUBLAS_OP_T, CUBLAS_OP_N, pair_i, 1, rank_i, &one,
                                   impl_->d_l_im_k0.get() + m * block, rank_i, impl_->d_q_k0.get(),
                                   rank_i, &zero, impl_->d_j_im_pack.get(), pair_i),
                        "k0-GDF scatter im cuBLAS dgemm", error)) {
        return false;
      }
    } else {
      k0_gdf_scatter_kernel<<<pair_blocks, kThreadsPerBlock, 0, impl_->stream>>>(
          nbf_pair, rank, impl_->d_l_re_k0.get() + m * block, impl_->d_l_im_k0.get() + m * block,
          impl_->d_q_k0.get(), impl_->d_j_re_pack.get(), impl_->d_j_im_pack.get());
      if (!check_cuda(cudaGetLastError(), "k0-GDF scatter kernel", error)) return false;
    }
    unpack_hermitian_k0_j_kernel<<<pair_blocks, kThreadsPerBlock, 0, impl_->stream>>>(
        impl_->d_j_re_pack.get(), impl_->d_j_im_pack.get(), nbf, impl_->d_dj_k0.get() + m * nbf2);
    if (!check_cuda(cudaGetLastError(), "unpack k0-GDF J kernel", error) ||
        !check_cuda(
            cudaMemcpyAsync(delta_j_k[m].data(), impl_->d_dj_k0.get() + m * nbf2,
                            nbf2 * sizeof(cuDoubleComplex), cudaMemcpyDeviceToHost, impl_->stream),
            "download k0-GDF delta_j", error)) {
      return false;
    }
  }
  if (!check_cuda(cudaStreamSynchronize(impl_->stream), "sync k0-GDF apply", error)) {
    return false;
  }
  sync_guard.dismiss();
  return true;
}

bool PeriodicResponseCudaEngine::init_xc_kernel(std::size_t nk, std::size_t nbf, std::size_t npts,
                                                std::size_t max_tile_points, bool needs_tau,
                                                const std::vector<core::PeriodicKPoint>& kpoints,
                                                const std::vector<double>& hess_w,
                                                std::string& error) {
  DeviceScope scope(impl_->device_id);
  if (!check_cuda(scope.error(), "select CUDA device for XC response init", error)) return false;
  if (kpoints.size() != nk) {
    error = "periodic response CUDA XC init k-point count mismatch";
    return false;
  }
  if (hess_w.size() != 25u * npts) {
    error = "periodic response CUDA XC init Hessian size mismatch";
    return false;
  }
  impl_->xc_nk = nk;
  impl_->xc_nbf = nbf;
  impl_->xc_npts = npts;
  impl_->xc_max_tile =
      (npts == 0u) ? 0u : std::max<std::size_t>(1u, std::min(npts, max_tile_points));
  impl_->xc_needs_tau = needs_tau;
  impl_->xc_ao_cached = false;

  std::vector<double> kw(nk);
  for (std::size_t m = 0; m < nk; ++m) kw[m] = kpoints[m].weight;
  StreamSyncGuard sync_guard(impl_->stream);
  const std::size_t tile_elems = nk * impl_->xc_max_tile * nbf;
  const std::size_t nbf2 = nbf * nbf;

  if (!impl_->d_xc_kweights.upload(kw.data(), nk, impl_->stream, error) ||
      !impl_->d_hess_w.upload(hess_w.data(), hess_w.size(), impl_->stream, error) ||
      !impl_->d_xc_dd.allocate(nk * nbf2, error) || !impl_->d_xc_dvxc.allocate(nk * nbf2, error) ||
      !impl_->d_t0.allocate(tile_elems, error) || !impl_->d_tx.allocate(tile_elems, error) ||
      !impl_->d_ty.allocate(tile_elems, error) || !impl_->d_tz.allocate(tile_elems, error) ||
      !impl_->d_w0.allocate(tile_elems, error) || !impl_->d_wx.allocate(tile_elems, error) ||
      !impl_->d_wy.allocate(tile_elems, error) || !impl_->d_wz.allocate(tile_elems, error)) {
    return false;
  }
  if (!check_cuda(cudaStreamSynchronize(impl_->stream), "sync XC response init", error)) {
    return false;
  }
  sync_guard.dismiss();
  return true;
}

bool PeriodicResponseCudaEngine::upload_xc_ao_cached(
    bool same_bra_ket, const std::vector<std::vector<std::complex<double>>>& val_bra,
    const std::vector<std::vector<std::complex<double>>>& gx_bra,
    const std::vector<std::vector<std::complex<double>>>& gy_bra,
    const std::vector<std::vector<std::complex<double>>>& gz_bra,
    const std::vector<std::vector<std::complex<double>>>& val_ket,
    const std::vector<std::vector<std::complex<double>>>& gx_ket,
    const std::vector<std::vector<std::complex<double>>>& gy_ket,
    const std::vector<std::vector<std::complex<double>>>& gz_ket, std::string& error) {
  DeviceScope scope(impl_->device_id);
  if (!check_cuda(scope.error(), "select CUDA device for XC AO upload", error)) return false;
  StreamSyncGuard sync_guard(impl_->stream);
  const std::size_t nk = impl_->xc_nk;
  const std::size_t k_stride = impl_->xc_npts * impl_->xc_nbf;
  const std::size_t total = nk * k_stride;
  auto upload_bank = [&](const std::vector<std::vector<std::complex<double>>>& src,
                         DeviceArray<cuDoubleComplex>& dst, const char* label) -> bool {
    if (src.size() != nk) {
      error = "periodic response CUDA XC AO k-point count mismatch";
      return false;
    }
    for (std::size_t m = 0; m < nk; ++m) {
      if (src[m].size() != k_stride) {
        error = "periodic response CUDA XC AO block size mismatch";
        return false;
      }
    }
    if (!dst.allocate(total, error)) return false;
    if (k_stride == 0u) return true;
    for (std::size_t m = 0; m < nk; ++m) {
      if (!check_cuda(cudaMemcpyAsync(dst.get() + m * k_stride, src[m].data(),
                                      k_stride * sizeof(cuDoubleComplex), cudaMemcpyHostToDevice,
                                      impl_->stream),
                      label, error)) {
        return false;
      }
    }
    return true;
  };
  if (!upload_bank(val_bra, impl_->d_val_bra, "upload XC val_bra") ||
      !upload_bank(gx_bra, impl_->d_gx_bra, "upload XC gx_bra") ||
      !upload_bank(gy_bra, impl_->d_gy_bra, "upload XC gy_bra") ||
      !upload_bank(gz_bra, impl_->d_gz_bra, "upload XC gz_bra")) {
    return false;
  }
  impl_->xc_same_bra_ket = same_bra_ket;
  if (!same_bra_ket) {
    if (!upload_bank(val_ket, impl_->d_val_ket, "upload XC val_ket") ||
        !upload_bank(gx_ket, impl_->d_gx_ket, "upload XC gx_ket") ||
        !upload_bank(gy_ket, impl_->d_gy_ket, "upload XC gy_ket") ||
        !upload_bank(gz_ket, impl_->d_gz_ket, "upload XC gz_ket")) {
      return false;
    }
  }
  if (!check_cuda(cudaStreamSynchronize(impl_->stream), "sync XC AO upload", error)) {
    return false;
  }
  sync_guard.dismiss();
  impl_->xc_ao_cached = true;
  return true;
}

bool PeriodicResponseCudaEngine::apply_xc_kernel_kq_cached(
    const std::vector<std::vector<std::complex<double>>>& delta_d_kq,
    std::vector<std::vector<std::complex<double>>>& delta_vxc_kq, std::string& error) {
  if (!impl_->xc_ao_cached) {
    error = "periodic response CUDA cached XC AO tables were not uploaded";
    return false;
  }
  if (!begin_xc_tiles(delta_d_kq, error)) return false;
  if (impl_->xc_npts == 0u || impl_->xc_nbf == 0u) {
    return finish_xc_tiles(delta_vxc_kq, error);
  }
  DeviceScope scope(impl_->device_id);
  if (!check_cuda(scope.error(), "select CUDA device for cached XC apply", error)) return false;
  StreamSyncGuard sync_guard(impl_->stream);

  const cuDoubleComplex* val_ket_ptr =
      impl_->xc_same_bra_ket ? impl_->d_val_bra.get() : impl_->d_val_ket.get();
  const cuDoubleComplex* gx_ket_ptr =
      impl_->xc_same_bra_ket ? impl_->d_gx_bra.get() : impl_->d_gx_ket.get();
  const cuDoubleComplex* gy_ket_ptr =
      impl_->xc_same_bra_ket ? impl_->d_gy_bra.get() : impl_->d_gy_ket.get();
  const cuDoubleComplex* gz_ket_ptr =
      impl_->xc_same_bra_ket ? impl_->d_gz_bra.get() : impl_->d_gz_ket.get();

  const std::size_t full_k_stride = impl_->xc_npts * impl_->xc_nbf;
  // When cuBLAS is active (all practical dimensions), sub-tiling indexes directly into the
  // full-grid device AO banks via (full_k_stride, g0) with zero temporary allocations or D2D
  // copies.
  const bool direct_subtile = impl_->xc_max_tile >= impl_->xc_npts ||
                              (impl_->cublas != nullptr && fits_cublas_int(impl_->xc_nbf) &&
                               fits_cublas_int(impl_->xc_max_tile));
  if (direct_subtile) {
    for (std::size_t g0 = 0; g0 < impl_->xc_npts; g0 += impl_->xc_max_tile) {
      const std::size_t tile_n = std::min(impl_->xc_max_tile, impl_->xc_npts - g0);
      if (!impl_->run_xc_tile_device(g0, tile_n, full_k_stride, g0, impl_->xc_same_bra_ket,
                                     impl_->d_val_bra.get(), impl_->d_gx_bra.get(),
                                     impl_->d_gy_bra.get(), impl_->d_gz_bra.get(), val_ket_ptr,
                                     gx_ket_ptr, gy_ket_ptr, gz_ket_ptr, error)) {
        return false;
      }
    }
  } else {
    // Fallback sub-tile slice when cuBLAS is bypassed (dimensions > INT_MAX).
    const std::size_t nk = impl_->xc_nk;
    const std::size_t nbf = impl_->xc_nbf;
    DeviceArray<cuDoubleComplex> tvb, tgxb, tgyb, tgzb, tvk, tgxk, tgyk, tgzk;
    StreamSyncGuard tile_sync_guard(impl_->stream);
    const std::size_t max_elems = nk * impl_->xc_max_tile * nbf;
    if (!tvb.allocate(max_elems, error) || !tgxb.allocate(max_elems, error) ||
        !tgyb.allocate(max_elems, error) || !tgzb.allocate(max_elems, error)) {
      return false;
    }
    if (!impl_->xc_same_bra_ket) {
      if (!tvk.allocate(max_elems, error) || !tgxk.allocate(max_elems, error) ||
          !tgyk.allocate(max_elems, error) || !tgzk.allocate(max_elems, error)) {
        return false;
      }
    }
    for (std::size_t g0 = 0; g0 < impl_->xc_npts; g0 += impl_->xc_max_tile) {
      const std::size_t tile_n = std::min(impl_->xc_max_tile, impl_->xc_npts - g0);
      const std::size_t tile_k_stride = tile_n * nbf;
      auto copy_slice = [&](const cuDoubleComplex* src, cuDoubleComplex* dst) -> bool {
        for (std::size_t m = 0; m < nk; ++m) {
          if (!check_cuda(
                  cudaMemcpyAsync(dst + m * tile_k_stride, src + m * full_k_stride + g0 * nbf,
                                  tile_k_stride * sizeof(cuDoubleComplex), cudaMemcpyDeviceToDevice,
                                  impl_->stream),
                  "slice cached XC AO tile", error)) {
            return false;
          }
        }
        return true;
      };
      if (!copy_slice(impl_->d_val_bra.get(), tvb.get()) ||
          !copy_slice(impl_->d_gx_bra.get(), tgxb.get()) ||
          !copy_slice(impl_->d_gy_bra.get(), tgyb.get()) ||
          !copy_slice(impl_->d_gz_bra.get(), tgzb.get())) {
        return false;
      }
      if (!impl_->xc_same_bra_ket) {
        if (!copy_slice(val_ket_ptr, tvk.get()) || !copy_slice(gx_ket_ptr, tgxk.get()) ||
            !copy_slice(gy_ket_ptr, tgyk.get()) || !copy_slice(gz_ket_ptr, tgzk.get())) {
          return false;
        }
      }
      if (!impl_->run_xc_tile_device(g0, tile_n, tile_k_stride, 0u, impl_->xc_same_bra_ket,
                                     tvb.get(), tgxb.get(), tgyb.get(), tgzb.get(),
                                     impl_->xc_same_bra_ket ? tvb.get() : tvk.get(),
                                     impl_->xc_same_bra_ket ? tgxb.get() : tgxk.get(),
                                     impl_->xc_same_bra_ket ? tgyb.get() : tgyk.get(),
                                     impl_->xc_same_bra_ket ? tgzb.get() : tgzk.get(), error)) {
        return false;
      }
    }
    if (!check_cuda(cudaStreamSynchronize(impl_->stream), "sync cached XC sub-tile", error)) {
      return false;
    }
    tile_sync_guard.dismiss();
  }
  sync_guard.dismiss();
  return finish_xc_tiles(delta_vxc_kq, error);
}

bool PeriodicResponseCudaEngine::begin_xc_tiles(
    const std::vector<std::vector<std::complex<double>>>& delta_d_kq, std::string& error) {
  DeviceScope scope(impl_->device_id);
  if (!check_cuda(scope.error(), "select CUDA device for XC begin", error)) return false;
  StreamSyncGuard sync_guard(impl_->stream);
  const std::size_t nk = impl_->xc_nk;
  const std::size_t nbf2 = impl_->xc_nbf * impl_->xc_nbf;
  if (delta_d_kq.size() != nk) {
    error = "periodic response CUDA XC k-point count mismatch";
    return false;
  }
  for (std::size_t m = 0; m < nk; ++m) {
    if (delta_d_kq[m].size() != nbf2) {
      error = "periodic response CUDA XC delta_d block size mismatch";
      return false;
    }
  }
  for (std::size_t m = 0; m < nk; ++m) {
    if (nbf2 > 0u) {
      if (!check_cuda(cudaMemcpyAsync(impl_->d_xc_dd.get() + m * nbf2, delta_d_kq[m].data(),
                                      nbf2 * sizeof(cuDoubleComplex), cudaMemcpyHostToDevice,
                                      impl_->stream),
                      "upload XC delta_d_kq", error)) {
        return false;
      }
    }
  }
  if (!impl_->d_xc_dvxc.zero(impl_->stream, error)) return false;
  if (!check_cuda(cudaStreamSynchronize(impl_->stream), "sync XC begin", error)) return false;
  sync_guard.dismiss();
  return true;
}

bool PeriodicResponseCudaEngine::accumulate_xc_tile(
    std::size_t g0, std::size_t tile_n, bool same_bra_ket,
    const std::vector<std::vector<std::complex<double>>>& val_bra,
    const std::vector<std::vector<std::complex<double>>>& gx_bra,
    const std::vector<std::vector<std::complex<double>>>& gy_bra,
    const std::vector<std::vector<std::complex<double>>>& gz_bra,
    const std::vector<std::vector<std::complex<double>>>& val_ket,
    const std::vector<std::vector<std::complex<double>>>& gx_ket,
    const std::vector<std::vector<std::complex<double>>>& gy_ket,
    const std::vector<std::vector<std::complex<double>>>& gz_ket, std::string& error) {
  if (tile_n == 0u || impl_->xc_nbf == 0u) return true;
  if (tile_n > impl_->xc_max_tile || g0 > impl_->xc_npts || tile_n > impl_->xc_npts - g0) {
    error = "periodic response CUDA XC tile exceeds initialized grid/tile bounds";
    return false;
  }
  DeviceScope scope(impl_->device_id);
  if (!check_cuda(scope.error(), "select CUDA device for XC tile", error)) return false;
  StreamSyncGuard sync_guard(impl_->stream);
  const std::size_t nk = impl_->xc_nk;
  const std::size_t k_stride = tile_n * impl_->xc_nbf;
  const std::size_t total = nk * k_stride;
  auto upload_tile = [&](const std::vector<std::vector<std::complex<double>>>& src,
                         DeviceArray<cuDoubleComplex>& dst, const char* label) -> bool {
    if (src.size() != nk) {
      error = "periodic response CUDA XC tile k-point count mismatch";
      return false;
    }
    for (std::size_t m = 0; m < nk; ++m) {
      if (src[m].size() != k_stride) {
        error = "periodic response CUDA XC tile block size mismatch";
        return false;
      }
    }
    if (dst.size() < total && !dst.allocate(total, error)) return false;
    for (std::size_t m = 0; m < nk; ++m) {
      if (!check_cuda(cudaMemcpyAsync(dst.get() + m * k_stride, src[m].data(),
                                      k_stride * sizeof(cuDoubleComplex), cudaMemcpyHostToDevice,
                                      impl_->stream),
                      label, error)) {
        return false;
      }
    }
    return true;
  };
  if (!upload_tile(val_bra, impl_->d_val_bra, "upload tile val_bra") ||
      !upload_tile(gx_bra, impl_->d_gx_bra, "upload tile gx_bra") ||
      !upload_tile(gy_bra, impl_->d_gy_bra, "upload tile gy_bra") ||
      !upload_tile(gz_bra, impl_->d_gz_bra, "upload tile gz_bra")) {
    return false;
  }
  if (!same_bra_ket) {
    if (!upload_tile(val_ket, impl_->d_val_ket, "upload tile val_ket") ||
        !upload_tile(gx_ket, impl_->d_gx_ket, "upload tile gx_ket") ||
        !upload_tile(gy_ket, impl_->d_gy_ket, "upload tile gy_ket") ||
        !upload_tile(gz_ket, impl_->d_gz_ket, "upload tile gz_ket")) {
      return false;
    }
  }
  const cuDoubleComplex* val_ket_ptr =
      same_bra_ket ? impl_->d_val_bra.get() : impl_->d_val_ket.get();
  const cuDoubleComplex* gx_ket_ptr = same_bra_ket ? impl_->d_gx_bra.get() : impl_->d_gx_ket.get();
  const cuDoubleComplex* gy_ket_ptr = same_bra_ket ? impl_->d_gy_bra.get() : impl_->d_gy_ket.get();
  const cuDoubleComplex* gz_ket_ptr = same_bra_ket ? impl_->d_gz_bra.get() : impl_->d_gz_ket.get();
  if (!impl_->run_xc_tile_device(g0, tile_n, k_stride, 0u, same_bra_ket, impl_->d_val_bra.get(),
                                 impl_->d_gx_bra.get(), impl_->d_gy_bra.get(),
                                 impl_->d_gz_bra.get(), val_ket_ptr, gx_ket_ptr, gy_ket_ptr,
                                 gz_ket_ptr, error)) {
    return false;
  }
  // Sync before returning because host tile buffers may be overwritten by the caller's next tile.
  if (!check_cuda(cudaStreamSynchronize(impl_->stream), "sync XC tile", error)) return false;
  sync_guard.dismiss();
  return true;
}

bool PeriodicResponseCudaEngine::finish_xc_tiles(
    std::vector<std::vector<std::complex<double>>>& delta_vxc_kq, std::string& error) {
  DeviceScope scope(impl_->device_id);
  if (!check_cuda(scope.error(), "select CUDA device for XC finish", error)) return false;
  StreamSyncGuard sync_guard(impl_->stream);
  const std::size_t nk = impl_->xc_nk;
  const std::size_t nbf2 = impl_->xc_nbf * impl_->xc_nbf;
  delta_vxc_kq.assign(nk, std::vector<std::complex<double>>(nbf2, {0.0, 0.0}));
  for (std::size_t m = 0; m < nk; ++m) {
    if (nbf2 > 0u) {
      if (!check_cuda(cudaMemcpyAsync(delta_vxc_kq[m].data(), impl_->d_xc_dvxc.get() + m * nbf2,
                                      nbf2 * sizeof(cuDoubleComplex), cudaMemcpyDeviceToHost,
                                      impl_->stream),
                      "download XC delta_vxc_kq", error)) {
        return false;
      }
    }
  }
  if (!check_cuda(cudaStreamSynchronize(impl_->stream), "sync XC finish", error)) return false;
  sync_guard.dismiss();
  return true;
}

}  // namespace generativeqc::dft
