#include <cuComplex.h>
#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "dft/periodic_response_cuda.hpp"
#include "runtime/resource_cuda.cuh"

namespace generativeqc::dft {
namespace {

constexpr int kThreadsPerBlock = 256;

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
  error = std::string(what) + ": cuBLAS error " + std::to_string(static_cast<int>(st));
  return false;
}

__device__ inline cuDoubleComplex c_add(cuDoubleComplex a, cuDoubleComplex b) {
  return make_cuDoubleComplex(a.x + b.x, a.y + b.y);
}

__device__ inline cuDoubleComplex c_mul(cuDoubleComplex a, cuDoubleComplex b) {
  return make_cuDoubleComplex(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

__device__ inline cuDoubleComplex c_mul_conj_b(cuDoubleComplex a, cuDoubleComplex b) {
  return make_cuDoubleComplex(a.x * b.x + a.y * b.y, a.y * b.x - a.x * b.y);
}

__device__ inline cuDoubleComplex c_scale(double s, cuDoubleComplex a) {
  return make_cuDoubleComplex(s * a.x, s * a.y);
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
    j_mat[mu * nbf + mu] = make_cuDoubleComplex(re, 0.0);
  } else {
    j_mat[mu * nbf + nu] = make_cuDoubleComplex(re, im);
    j_mat[nu * nbf + mu] = make_cuDoubleComplex(re, -im);
  }
}

// Compute per-grid-point density perturbation dx[0..4] from pre-multiplied
// T0 = D^H * pk, Tx = D^H * gxk, Ty = D^H * gyk, Tz = D^H * gzk (so conj(T) = D * conj(ket)),
// contract with the 5x5 local XC Hessian h5, and write weighted ket vectors W0, Wx, Wy, Wz.
__global__ void periodic_xc_kernel_point_and_weight_kernel(
    std::size_t nk, std::size_t nbf, std::size_t tile_n, std::size_t g0, bool needs_tau,
    const double* k_weights, const double* hess_w, const cuDoubleComplex* val_bra,
    const cuDoubleComplex* gx_bra, const cuDoubleComplex* gy_bra, const cuDoubleComplex* gz_bra,
    const cuDoubleComplex* val_ket, const cuDoubleComplex* gx_ket, const cuDoubleComplex* gy_ket,
    const cuDoubleComplex* gz_ket, const cuDoubleComplex* t0_all, const cuDoubleComplex* tx_all,
    const cuDoubleComplex* ty_all, const cuDoubleComplex* tz_all, cuDoubleComplex* w0_all,
    cuDoubleComplex* wx_all, cuDoubleComplex* wy_all, cuDoubleComplex* wz_all) {
  const std::size_t lg = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (lg >= tile_n) return;
  const std::size_t g = g0 + lg;
  const double* h5 = hess_w + 25u * g;
  const int ndim = needs_tau ? 5 : 4;

  // Check if local XC Hessian is identically zero (vacuum point) to skip work cleanly.
  bool any_nz = false;
  for (int k = 0; k < 25; ++k) {
    if (h5[k] != 0.0) {
      any_nz = true;
      break;
    }
  }
  const std::size_t k_stride = tile_n * nbf;
  if (!any_nz) {
    const cuDoubleComplex zero = make_cuDoubleComplex(0.0, 0.0);
    for (std::size_t m = 0; m < nk; ++m) {
      const std::size_t base = m * k_stride + lg * nbf;
      for (std::size_t nu = 0; nu < nbf; ++nu) {
        w0_all[base + nu] = zero;
        wx_all[base + nu] = zero;
        wy_all[base + nu] = zero;
        wz_all[base + nu] = zero;
      }
    }
    return;
  }

  cuDoubleComplex dx[5];
  for (int i = 0; i < 5; ++i) dx[i] = make_cuDoubleComplex(0.0, 0.0);

  for (std::size_t m = 0; m < nk; ++m) {
    const double wk = k_weights[m];
    const std::size_t base = m * k_stride + lg * nbf;
    const cuDoubleComplex* pb = val_bra + base;
    const cuDoubleComplex* gxb = gx_bra + base;
    const cuDoubleComplex* gyb = gy_bra + base;
    const cuDoubleComplex* gzb = gz_bra + base;
    const cuDoubleComplex* t0 = t0_all + base;
    const cuDoubleComplex* tx = tx_all + base;
    const cuDoubleComplex* ty = ty_all + base;
    const cuDoubleComplex* tz = tz_all + base;

    cuDoubleComplex r_k = make_cuDoubleComplex(0.0, 0.0);
    cuDoubleComplex gx_k = make_cuDoubleComplex(0.0, 0.0);
    cuDoubleComplex gy_k = make_cuDoubleComplex(0.0, 0.0);
    cuDoubleComplex gz_k = make_cuDoubleComplex(0.0, 0.0);
    cuDoubleComplex t_k = make_cuDoubleComplex(0.0, 0.0);
    for (std::size_t mu = 0; mu < nbf; ++mu) {
      // s0 = conj(t0[mu]), sx = conj(tx[mu]), ...
      r_k = c_add(r_k, c_mul_conj_b(pb[mu], t0[mu]));
      gx_k = c_add(gx_k, c_add(c_mul_conj_b(gxb[mu], t0[mu]), c_mul_conj_b(pb[mu], tx[mu])));
      gy_k = c_add(gy_k, c_add(c_mul_conj_b(gyb[mu], t0[mu]), c_mul_conj_b(pb[mu], ty[mu])));
      gz_k = c_add(gz_k, c_add(c_mul_conj_b(gzb[mu], t0[mu]), c_mul_conj_b(pb[mu], tz[mu])));
      if (needs_tau) {
        t_k =
            c_add(t_k, c_add(c_mul_conj_b(gxb[mu], tx[mu]),
                             c_add(c_mul_conj_b(gyb[mu], ty[mu]), c_mul_conj_b(gzb[mu], tz[mu]))));
      }
    }
    dx[0] = c_add(dx[0], c_scale(wk, r_k));
    dx[1] = c_add(dx[1], c_scale(wk, gx_k));
    dx[2] = c_add(dx[2], c_scale(wk, gy_k));
    dx[3] = c_add(dx[3], c_scale(wk, gz_k));
    if (needs_tau) dx[4] = c_add(dx[4], c_scale(wk, t_k));
  }

  cuDoubleComplex dv[5];
  for (int i = 0; i < 5; ++i) dv[i] = make_cuDoubleComplex(0.0, 0.0);
  for (int i = 0; i < ndim; ++i) {
    cuDoubleComplex acc = make_cuDoubleComplex(0.0, 0.0);
    for (int j = 0; j < ndim; ++j) {
      acc = c_add(acc, c_scale(h5[5 * i + j], dx[j]));
    }
    dv[i] = acc;
  }

  for (std::size_t m = 0; m < nk; ++m) {
    const std::size_t base = m * k_stride + lg * nbf;
    const cuDoubleComplex* pk = val_ket + base;
    const cuDoubleComplex* gxk = gx_ket + base;
    const cuDoubleComplex* gyk = gy_ket + base;
    const cuDoubleComplex* gzk = gz_ket + base;
    cuDoubleComplex* w0 = w0_all + base;
    cuDoubleComplex* wx = wx_all + base;
    cuDoubleComplex* wy = wy_all + base;
    cuDoubleComplex* wz = wz_all + base;
    for (std::size_t nu = 0; nu < nbf; ++nu) {
      w0[nu] =
          c_add(c_mul(dv[0], pk[nu]),
                c_add(c_mul(dv[1], gxk[nu]), c_add(c_mul(dv[2], gyk[nu]), c_mul(dv[3], gzk[nu]))));
      if (needs_tau) {
        wx[nu] = c_add(c_mul(dv[1], pk[nu]), c_mul(dv[4], gxk[nu]));
        wy[nu] = c_add(c_mul(dv[2], pk[nu]), c_mul(dv[4], gyk[nu]));
        wz[nu] = c_add(c_mul(dv[3], pk[nu]), c_mul(dv[4], gzk[nu]));
      } else {
        wx[nu] = c_mul(dv[1], pk[nu]);
        wy[nu] = c_mul(dv[2], pk[nu]);
        wz[nu] = c_mul(dv[3], pk[nu]);
      }
    }
  }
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
    if (!initialized && stream == nullptr && cublas == nullptr) return;
    DeviceScope scope(device_id);
    if (stream != nullptr) (void)cudaStreamSynchronize(stream);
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

  bool run_xc_tile_device(std::size_t g0, std::size_t tile_n, bool same_bra_ket,
                          const cuDoubleComplex* val_bra_ptr, const cuDoubleComplex* gx_bra_ptr,
                          const cuDoubleComplex* gy_bra_ptr, const cuDoubleComplex* gz_bra_ptr,
                          const cuDoubleComplex* val_ket_ptr, const cuDoubleComplex* gx_ket_ptr,
                          const cuDoubleComplex* gy_ket_ptr, const cuDoubleComplex* gz_ket_ptr,
                          std::string& error) {
    const int nbf_i = static_cast<int>(xc_nbf);
    const int tile_i = static_cast<int>(tile_n);
    const std::size_t nbf2 = xc_nbf * xc_nbf;
    const std::size_t k_stride = tile_n * xc_nbf;
    const cuDoubleComplex one = make_cuDoubleComplex(1.0, 0.0);
    const cuDoubleComplex zero = make_cuDoubleComplex(0.0, 0.0);

    // 1. T_c[m] = D[m]^H * ket_c[m] via cublasZgemm (column-major nbf x tile_n).
    for (std::size_t m = 0; m < xc_nk; ++m) {
      const cuDoubleComplex* d_m = d_xc_dd.get() + m * nbf2;
      const std::size_t off = m * k_stride;
      if (!check_cublas(
              cublasZgemm(cublas, CUBLAS_OP_C, CUBLAS_OP_N, nbf_i, tile_i, nbf_i, &one, d_m, nbf_i,
                          val_ket_ptr + off, nbf_i, &zero, d_t0.get() + off, nbf_i),
              "periodic XC response ZGEMM T0", error) ||
          !check_cublas(
              cublasZgemm(cublas, CUBLAS_OP_C, CUBLAS_OP_N, nbf_i, tile_i, nbf_i, &one, d_m, nbf_i,
                          gx_ket_ptr + off, nbf_i, &zero, d_tx.get() + off, nbf_i),
              "periodic XC response ZGEMM Tx", error) ||
          !check_cublas(
              cublasZgemm(cublas, CUBLAS_OP_C, CUBLAS_OP_N, nbf_i, tile_i, nbf_i, &one, d_m, nbf_i,
                          gy_ket_ptr + off, nbf_i, &zero, d_ty.get() + off, nbf_i),
              "periodic XC response ZGEMM Ty", error) ||
          !check_cublas(
              cublasZgemm(cublas, CUBLAS_OP_C, CUBLAS_OP_N, nbf_i, tile_i, nbf_i, &one, d_m, nbf_i,
                          gz_ket_ptr + off, nbf_i, &zero, d_tz.get() + off, nbf_i),
              "periodic XC response ZGEMM Tz", error)) {
        return false;
      }
    }

    // 2. Pointwise dx[5] -> h5 * dx -> dv[5] -> weighted ket vectors W0, Wx, Wy, Wz.
    const unsigned blocks =
        static_cast<unsigned>((tile_n + kThreadsPerBlock - 1u) / kThreadsPerBlock);
    periodic_xc_kernel_point_and_weight_kernel<<<blocks, kThreadsPerBlock, 0, stream>>>(
        xc_nk, xc_nbf, tile_n, g0, xc_needs_tau, d_xc_kweights.get(), d_hess_w.get(), val_bra_ptr,
        gx_bra_ptr, gy_bra_ptr, gz_bra_ptr, val_ket_ptr, gx_ket_ptr, gy_ket_ptr, gz_ket_ptr,
        d_t0.get(), d_tx.get(), d_ty.get(), d_tz.get(), d_w0.get(), d_wx.get(), d_wy.get(),
        d_wz.get());
    if (!check_cuda(cudaGetLastError(), "periodic XC response point kernel", error)) return false;

    // 3. Accumulate dV_xc[m] += W0 * pb^H + Wx * gxb^H + Wy * gyb^H + Wz * gzb^H via cublasZgemm.
    (void)same_bra_ket;
    for (std::size_t m = 0; m < xc_nk; ++m) {
      cuDoubleComplex* v_m = d_xc_dvxc.get() + m * nbf2;
      const std::size_t off = m * k_stride;
      if (!check_cublas(
              cublasZgemm(cublas, CUBLAS_OP_N, CUBLAS_OP_C, nbf_i, nbf_i, tile_i, &one,
                          d_w0.get() + off, nbf_i, val_bra_ptr + off, nbf_i, &one, v_m, nbf_i),
              "periodic XC response ZGEMM V0", error) ||
          !check_cublas(
              cublasZgemm(cublas, CUBLAS_OP_N, CUBLAS_OP_C, nbf_i, nbf_i, tile_i, &one,
                          d_wx.get() + off, nbf_i, gx_bra_ptr + off, nbf_i, &one, v_m, nbf_i),
              "periodic XC response ZGEMM Vx", error) ||
          !check_cublas(
              cublasZgemm(cublas, CUBLAS_OP_N, CUBLAS_OP_C, nbf_i, nbf_i, tile_i, &one,
                          d_wy.get() + off, nbf_i, gy_bra_ptr + off, nbf_i, &one, v_m, nbf_i),
              "periodic XC response ZGEMM Vy", error) ||
          !check_cublas(
              cublasZgemm(cublas, CUBLAS_OP_N, CUBLAS_OP_C, nbf_i, nbf_i, tile_i, &one,
                          d_wz.get() + off, nbf_i, gz_bra_ptr + off, nbf_i, &one, v_m, nbf_i),
              "periodic XC response ZGEMM Vz", error)) {
        return false;
      }
    }
    return true;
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
    if (impl_->stream != nullptr) {
      (void)cudaStreamDestroy(impl_->stream);
      impl_->stream = nullptr;
    }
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
  StreamSyncGuard sync_guard(impl_->stream);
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

  if (!impl_->d_l_kq.allocate(nk * block, error) || !impl_->d_dd_q.allocate(nk * nbf2, error) ||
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
  if (rank == 0u || nbf2 == 0u) {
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
  if (!impl_->d_z_q.zero(impl_->stream, error)) return false;

  const int m_rows = static_cast<int>(nbf2);
  const int n_cols = static_cast<int>(rank);
  const std::size_t block = rank * nbf2;
  const cuDoubleComplex one = make_cuDoubleComplex(1.0, 0.0);
  const cuDoubleComplex zero = make_cuDoubleComplex(0.0, 0.0);

  // z = sum_m w_m * L_m^H * dD_m
  for (std::size_t m = 0; m < nk; ++m) {
    const cuDoubleComplex alpha = make_cuDoubleComplex(impl_->q_kweights[m], 0.0);
    if (!check_cublas(cublasZgemv(impl_->cublas, CUBLAS_OP_C, m_rows, n_cols, &alpha,
                                  impl_->d_l_kq.get() + m * block, m_rows,
                                  impl_->d_dd_q.get() + m * nbf2, 1, &one, impl_->d_z_q.get(), 1),
                      "periodic q-GDF ZGEMV contraction", error)) {
      return false;
    }
  }
  // dJ_m = L_m * z
  for (std::size_t m = 0; m < nk; ++m) {
    if (!check_cublas(cublasZgemv(impl_->cublas, CUBLAS_OP_N, m_rows, n_cols, &one,
                                  impl_->d_l_kq.get() + m * block, m_rows, impl_->d_z_q.get(), 1,
                                  &zero, impl_->d_dj_q.get() + m * nbf2, 1),
                      "periodic q-GDF ZGEMV scatter", error)) {
      return false;
    }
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
  if (rank == 0u || nbf_pair == 0u) {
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

  const unsigned blocks =
      static_cast<unsigned>((nbf_pair + kThreadsPerBlock - 1u) / kThreadsPerBlock);
  const int rank_i = static_cast<int>(rank);
  const int pair_i = static_cast<int>(nbf_pair);
  const std::size_t block = nbf_pair * rank;
  const double one = 1.0;
  const double zero = 0.0;

  // L_re/L_im are row-major [nbf_pair x rank] => column-major [rank x nbf_pair].
  // q = sum_m (L_re_m^T * d_re_m + L_im_m^T * d_im_m) => col-major A * d (CUBLAS_OP_N).
  for (std::size_t m = 0; m < nk; ++m) {
    pack_hermitian_k0_density_kernel<<<blocks, kThreadsPerBlock, 0, impl_->stream>>>(
        impl_->d_dd_k0.get() + m * nbf2, nbf, impl_->k0_kweights[m], impl_->d_d_re_pack.get(),
        impl_->d_d_im_pack.get());
    if (!check_cuda(cudaGetLastError(), "pack k0-GDF density kernel", error) ||
        !check_cublas(cublasDgemv(impl_->cublas, CUBLAS_OP_N, rank_i, pair_i, &one,
                                  impl_->d_l_re_k0.get() + m * block, rank_i,
                                  impl_->d_d_re_pack.get(), 1, &one, impl_->d_q_k0.get(), 1),
                      "k0-GDF DGEMV re contract", error) ||
        !check_cublas(cublasDgemv(impl_->cublas, CUBLAS_OP_N, rank_i, pair_i, &one,
                                  impl_->d_l_im_k0.get() + m * block, rank_i,
                                  impl_->d_d_im_pack.get(), 1, &one, impl_->d_q_k0.get(), 1),
                      "k0-GDF DGEMV im contract", error)) {
      return false;
    }
  }
  // j_re_m = L_re_m * q, j_im_m = L_im_m * q => col-major A^T * q (CUBLAS_OP_T).
  for (std::size_t m = 0; m < nk; ++m) {
    if (!check_cublas(cublasDgemv(impl_->cublas, CUBLAS_OP_T, rank_i, pair_i, &one,
                                  impl_->d_l_re_k0.get() + m * block, rank_i, impl_->d_q_k0.get(),
                                  1, &zero, impl_->d_j_re_pack.get(), 1),
                      "k0-GDF DGEMV re scatter", error) ||
        !check_cublas(cublasDgemv(impl_->cublas, CUBLAS_OP_T, rank_i, pair_i, &one,
                                  impl_->d_l_im_k0.get() + m * block, rank_i, impl_->d_q_k0.get(),
                                  1, &zero, impl_->d_j_im_pack.get(), 1),
                      "k0-GDF DGEMV im scatter", error)) {
      return false;
    }
    unpack_hermitian_k0_j_kernel<<<blocks, kThreadsPerBlock, 0, impl_->stream>>>(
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

  // When xc_max_tile == xc_npts, run the entire unit-cell grid in a single GPU pass.
  if (impl_->xc_max_tile >= impl_->xc_npts) {
    if (!impl_->run_xc_tile_device(0u, impl_->xc_npts, impl_->xc_same_bra_ket,
                                   impl_->d_val_bra.get(), impl_->d_gx_bra.get(),
                                   impl_->d_gy_bra.get(), impl_->d_gz_bra.get(), val_ket_ptr,
                                   gx_ket_ptr, gy_ket_ptr, gz_ket_ptr, error)) {
      return false;
    }
  } else {
    // Sub-tile over cached device arrays (slice each k-point cleanly via device scratch).
    const std::size_t nk = impl_->xc_nk;
    const std::size_t nbf = impl_->xc_nbf;
    const std::size_t full_k_stride = impl_->xc_npts * nbf;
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
      if (!impl_->run_xc_tile_device(g0, tile_n, impl_->xc_same_bra_ket, tvb.get(), tgxb.get(),
                                     tgyb.get(), tgzb.get(),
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
  if (!impl_->run_xc_tile_device(g0, tile_n, same_bra_ket, impl_->d_val_bra.get(),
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
