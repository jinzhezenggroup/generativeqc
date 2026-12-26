#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include "integrals/periodic_gaussian.hpp"
#include "runtime/resource_cuda.cuh"

namespace generativeqc::integrals {
namespace {

constexpr double kPi = 3.1415926535897932384626433832795;
constexpr double kSqrtPi = 1.7724538509055160272981674833411;
constexpr double kZeroDistEps = 1.0e-12;
constexpr int kThreadsPerBlock = 256;

struct DeviceVec3 {
  double x;
  double y;
  double z;
  double norm2;
};

struct DevicePairBase {
  std::uint32_t i;
  std::uint32_t j;
  double zij;
  double pair_fac;
  double bx;
  double by;
  double bz;
};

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

class ScopedStream {
 public:
  ScopedStream() = default;
  ~ScopedStream() {
    if (stream_) {
      (void)cudaStreamSynchronize(stream_);
      (void)cudaStreamDestroy(stream_);
    }
  }
  bool create(std::string& error) {
    const auto st = cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking);
    if (st != cudaSuccess) {
      error = std::string("periodic Ewald CUDA stream create failed: ") + cudaGetErrorString(st);
      return false;
    }
    return true;
  }
  [[nodiscard]] cudaStream_t get() const noexcept { return stream_; }

 private:
  cudaStream_t stream_{nullptr};
};

// Synchronizes the CUDA stream before local host/device buffers are destroyed on early returns.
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
class DeviceBuf {
 public:
  DeviceBuf() = default;
  ~DeviceBuf() { reset(); }
  DeviceBuf(const DeviceBuf&) = delete;
  DeviceBuf& operator=(const DeviceBuf&) = delete;

  bool allocate(std::size_t n, std::string& error) {
    reset();
    if (n == 0u) return true;
    const auto st = runtime::resource_cuda_malloc(&ptr_, n * sizeof(T));
    if (st != cudaSuccess) {
      ptr_ = nullptr;
      error = std::string("periodic Ewald CUDA allocation failed: ") + cudaGetErrorString(st);
      return false;
    }
    count_ = n;
    return true;
  }

  bool upload(const T* src, std::size_t n, cudaStream_t stream, std::string& error) {
    if (!allocate(n, error)) return false;
    if (n == 0u) return true;
    const auto st = cudaMemcpyAsync(ptr_, src, n * sizeof(T), cudaMemcpyHostToDevice, stream);
    if (st != cudaSuccess) {
      reset();
      error = std::string("periodic Ewald CUDA H2D failed: ") + cudaGetErrorString(st);
      return false;
    }
    return true;
  }

  bool zero(cudaStream_t stream, std::string& error) {
    if (count_ == 0u || ptr_ == nullptr) return true;
    const auto st = cudaMemsetAsync(ptr_, 0, count_ * sizeof(T), stream);
    if (st != cudaSuccess) {
      error = std::string("periodic Ewald CUDA memset failed: ") + cudaGetErrorString(st);
      return false;
    }
    return true;
  }

  bool download(T* dst, std::size_t n, cudaStream_t stream, std::string& error) const {
    if (n == 0u) return true;
    const auto st = cudaMemcpyAsync(dst, ptr_, n * sizeof(T), cudaMemcpyDeviceToHost, stream);
    if (st != cudaSuccess) {
      error = std::string("periodic Ewald CUDA D2H failed: ") + cudaGetErrorString(st);
      return false;
    }
    return true;
  }

  void reset() noexcept {
    if (ptr_ != nullptr) {
      runtime::resource_cuda_free(ptr_);
      ptr_ = nullptr;
    }
    count_ = 0u;
  }

  [[nodiscard]] T* get() const noexcept { return ptr_; }

 private:
  T* ptr_{nullptr};
  std::size_t count_{0u};
};

__device__ inline double atomic_add_f64(double* addr, double val) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 600
  return atomicAdd(addr, val);
#else
  auto* bits = reinterpret_cast<unsigned long long*>(addr);
  unsigned long long old = *bits;
  while (true) {
    const unsigned long long assumed = old;
    const double cur = __longlong_as_double(static_cast<long long>(assumed));
    old =
        atomicCAS(bits, assumed, static_cast<unsigned long long>(__double_as_longlong(cur + val)));
    if (old == assumed) return cur;
  }
#endif
}

double select_default_ewald_eta(const core::PeriodicCell& cell) noexcept {
  const double vol = cell.volume();
  const double raw = 2.0 / std::cbrt(std::max(vol, 1.0));
  return std::clamp(raw, 0.18, 0.85);
}

double search_erfc_cutoff(double eff_alpha, double tol, unsigned lmax = 0u) noexcept {
  double lo = 0.0;
  double hi = 1.0;
  auto val = [eff_alpha, lmax](double r) {
    if (r <= 0.0) return std::numeric_limits<double>::infinity();
    const double poly =
        (lmax == 0u) ? 1.0 : std::pow(1.0 + eff_alpha * r, static_cast<double>(lmax));
    return poly * std::erfc(eff_alpha * r) / r;
  };
  while (val(hi) > tol && hi < 500.0) hi *= 2.0;
  for (int it = 0; it < 64; ++it) {
    const double mid = 0.5 * (lo + hi);
    if (val(mid) > tol) {
      lo = mid;
    } else {
      hi = mid;
    }
  }
  return hi;
}

double search_recip_ewald_cutoff(double alpha, double vol, double tol,
                                 unsigned lmax = 0u) noexcept {
  double lo = 0.0;
  double hi = 1.0;
  auto val = [alpha, vol, lmax](double g) {
    if (g <= 0.0) return std::numeric_limits<double>::infinity();
    const double poly = (lmax == 0u) ? 1.0 : std::pow(1.0 + g, static_cast<double>(lmax));
    return poly * (4.0 * kPi / vol) * std::exp(-0.25 * g * g / (alpha * alpha)) / (g * g);
  };
  while (val(hi) > tol && hi < 500.0) hi *= 2.0;
  for (int it = 0; it < 64; ++it) {
    const double mid = 0.5 * (lo + hi);
    if (val(mid) > tol) {
      lo = mid;
    } else {
      hi = mid;
    }
  }
  return hi;
}

__device__ inline double warp_reduce_sum(double val) {
  for (int offset = 16; offset > 0; offset >>= 1) {
    val += __shfl_down_sync(0xffffffffU, val, offset);
  }
  return val;
}

/** One CUDA block processes each atom pair (grid-strided over npairs) while threads
 * stride across sorted lattice translations. Accumulating pair forces and symmetric
 * Cauchy strain in registers and reducing once per block eliminates O(ntrans) global
 * double-precision atomic contention on grad_out and strain_out. */
__global__ void periodic_ion_ewald_direct_kernel(std::size_t npairs, const DevicePairBase* pairs,
                                                 std::size_t ntrans, const DeviceVec3* dtrans,
                                                 double eta, double dir_cut, double tr_break_sq,
                                                 double* grad_out, double* strain_out) {
  constexpr int kWarps = kThreadsPerBlock / 32;
  __shared__ double smem[6 * kWarps];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;

  const double two_eta_over_sqrtpi = 2.0 * eta / kSqrtPi;
  const double neg_eta2 = -eta * eta;
  const double dir_cut_sq = dir_cut * dir_cut;
  const double zero_eps_sq = kZeroDistEps * kZeroDistEps;

  double st00 = 0.0;
  double st01 = 0.0;
  double st02 = 0.0;
  double st11 = 0.0;
  double st12 = 0.0;
  double st22 = 0.0;

  for (std::size_t p_idx = blockIdx.x; p_idx < npairs; p_idx += gridDim.x) {
    const DevicePairBase pair = pairs[p_idx];
    const bool do_grad = (grad_out != nullptr && pair.i != pair.j);
    double gx = 0.0;
    double gy = 0.0;
    double gz = 0.0;

    // dtrans is sorted by ascending norm2 on host, so any translation past
    // tr_break_sq guarantees all subsequent translations also exceed dir_cut.
    for (std::size_t t_idx = threadIdx.x; t_idx < ntrans; t_idx += blockDim.x) {
      const DeviceVec3 tr = dtrans[t_idx];
      if (tr.norm2 > tr_break_sq) break;
      const double dx = pair.bx + tr.x;
      const double dy = pair.by + tr.y;
      const double dz = pair.bz + tr.z;
      const double r2 = dx * dx + dy * dy + dz * dz;
      if (r2 < zero_eps_sq || r2 > dir_cut_sq) continue;
      const double r = sqrt(r2);
      const double f = -(erfc(eta * r) / r + two_eta_over_sqrtpi * exp(neg_eta2 * r2)) / r2;
      const double wf = pair.zij * f;
      if (do_grad) {
        gx += wf * dx;
        gy += wf * dy;
        gz += wf * dz;
      }
      if (strain_out != nullptr) {
        const double ws = pair.pair_fac * wf;
        st00 += ws * dx * dx;
        st01 += ws * dx * dy;
        st02 += ws * dx * dz;
        st11 += ws * dy * dy;
        st12 += ws * dy * dz;
        st22 += ws * dz * dz;
      }
    }

    if (do_grad) {
      gx = warp_reduce_sum(gx);
      gy = warp_reduce_sum(gy);
      gz = warp_reduce_sum(gz);
      if (lane == 0) {
        smem[0 * kWarps + warp] = gx;
        smem[1 * kWarps + warp] = gy;
        smem[2 * kWarps + warp] = gz;
      }
      __syncthreads();
      if (warp == 0 && lane < 3) {
        double sum = 0.0;
        for (int w = 0; w < kWarps; ++w) sum += smem[lane * kWarps + w];
        atomic_add_f64(grad_out + 3u * pair.i + static_cast<unsigned>(lane), sum);
        atomic_add_f64(grad_out + 3u * pair.j + static_cast<unsigned>(lane), -sum);
      }
      __syncthreads();
    }
  }

  if (strain_out != nullptr) {
    const double vals[6] = {warp_reduce_sum(st00), warp_reduce_sum(st01), warp_reduce_sum(st02),
                            warp_reduce_sum(st11), warp_reduce_sum(st12), warp_reduce_sum(st22)};
    if (lane == 0) {
      for (int c = 0; c < 6; ++c) smem[c * kWarps + warp] = vals[c];
    }
    __syncthreads();
    if (warp == 0 && lane < 6) {
      double sum = 0.0;
      for (int w = 0; w < kWarps; ++w) sum += smem[lane * kWarps + w];
      constexpr int kMapA[6] = {0, 0, 0, 1, 1, 2};
      constexpr int kMapB[6] = {0, 1, 2, 1, 2, 2};
      const int a = kMapA[lane];
      const int b = kMapB[lane];
      atomic_add_f64(strain_out + 3 * a + b, sum);
      if (a != b) atomic_add_f64(strain_out + 3 * b + a, sum);
    }
  }
}

/** Reciprocal-space Ewald derivatives using fused sincos(), warp-level force
 * reductions per atom (32x fewer global atomics on grad_out), and a single
 * block-level symmetric strain reduction (256x fewer global atomics on strain_out). */
__global__ void periodic_ion_ewald_recip_kernel(std::size_t ng, const DeviceVec3* gvecs,
                                                std::size_t nat, const double* xyz,
                                                const double* charges, double vol, double inv_4eta2,
                                                double* grad_out, double* strain_out) {
  constexpr int kWarps = kThreadsPerBlock / 32;
  __shared__ double smem[6 * kWarps];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;

  double st00 = 0.0;
  double st01 = 0.0;
  double st02 = 0.0;
  double st11 = 0.0;
  double st12 = 0.0;
  double st22 = 0.0;

  // Iterate in block-uniform tiles so all lanes in every warp participate in
  // warp_reduce_sum() and block-level strain reduction.
  for (std::size_t g_base = static_cast<std::size_t>(blockIdx.x) * blockDim.x; g_base < ng;
       g_base += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
    const std::size_t g_idx = g_base + threadIdx.x;
    const bool active = (g_idx < ng);
    DeviceVec3 gv{0.0, 0.0, 0.0, 1.0};
    double s_re = 0.0;
    double s_im = 0.0;
    double exp_g = 0.0;
    if (active) {
      gv = gvecs[g_idx];
      for (std::size_t i = 0; i < nat; ++i) {
        const double z = charges[i];
        const double gr =
            gv.x * xyz[3u * i + 0u] + gv.y * xyz[3u * i + 1u] + gv.z * xyz[3u * i + 2u];
        double sg = 0.0;
        double cg = 0.0;
        sincos(gr, &sg, &cg);
        s_re += z * cg;
        s_im += z * sg;
      }
      exp_g = exp(-gv.norm2 * inv_4eta2) / gv.norm2;
    }

    if (grad_out != nullptr) {
      const double coeff = active ? ((8.0 * kPi / vol) * exp_g) : 0.0;
      for (std::size_t i = 0; i < nat; ++i) {
        double gx = 0.0;
        double gy = 0.0;
        double gz = 0.0;
        if (active) {
          const double z = charges[i];
          const double gr =
              gv.x * xyz[3u * i + 0u] + gv.y * xyz[3u * i + 1u] + gv.z * xyz[3u * i + 2u];
          double sg = 0.0;
          double cg = 0.0;
          sincos(gr, &sg, &cg);
          const double fac = coeff * z * (-s_re * sg + s_im * cg);
          gx = fac * gv.x;
          gy = fac * gv.y;
          gz = fac * gv.z;
        }
        gx = warp_reduce_sum(gx);
        gy = warp_reduce_sum(gy);
        gz = warp_reduce_sum(gz);
        if (lane == 0) {
          atomic_add_f64(grad_out + 3u * i + 0u, gx);
          atomic_add_f64(grad_out + 3u * i + 1u, gy);
          atomic_add_f64(grad_out + 3u * i + 2u, gz);
        }
      }
    }

    if (strain_out != nullptr && active) {
      const double e_g = (4.0 * kPi / vol) * exp_g * (s_re * s_re + s_im * s_im);
      const double ek = e_g * 2.0 * (1.0 / gv.norm2 + inv_4eta2);
      st00 += ek * gv.x * gv.x - e_g;
      st01 += ek * gv.x * gv.y;
      st02 += ek * gv.x * gv.z;
      st11 += ek * gv.y * gv.y - e_g;
      st12 += ek * gv.y * gv.z;
      st22 += ek * gv.z * gv.z - e_g;
    }
  }

  if (strain_out != nullptr) {
    const double vals[6] = {warp_reduce_sum(st00), warp_reduce_sum(st01), warp_reduce_sum(st02),
                            warp_reduce_sum(st11), warp_reduce_sum(st12), warp_reduce_sum(st22)};
    if (lane == 0) {
      for (int c = 0; c < 6; ++c) smem[c * kWarps + warp] = vals[c];
    }
    __syncthreads();
    if (warp == 0 && lane < 6) {
      double sum = 0.0;
      for (int w = 0; w < kWarps; ++w) sum += smem[lane * kWarps + w];
      constexpr int kMapA[6] = {0, 0, 0, 1, 1, 2};
      constexpr int kMapB[6] = {0, 1, 2, 1, 2, 2};
      const int a = kMapA[lane];
      const int b = kMapB[lane];
      atomic_add_f64(strain_out + 3 * a + b, sum);
      if (a != b) atomic_add_f64(strain_out + 3 * b + a, sum);
    }
  }
}

}  // namespace

bool evaluate_periodic_ion_ewald_derivatives_cuda(const core::PeriodicCell& cell,
                                                  const std::vector<core::Atom>& atoms,
                                                  int device_id, double eta_override,
                                                  double tolerance, std::vector<double>* grad_out,
                                                  std::array<double, 9>* strain_grad_out,
                                                  std::string& error) {
  const std::size_t nat = atoms.size();
  if (nat == 0u) {
    error = "periodic ion Ewald CUDA derivatives require at least one atom";
    return false;
  }
  if (grad_out != nullptr) grad_out->assign(3u * nat, 0.0);
  if (strain_grad_out != nullptr) strain_grad_out->fill(0.0);
  if (grad_out == nullptr && strain_grad_out == nullptr) return true;

  DeviceScope scope(device_id);
  if (scope.error() != cudaSuccess) {
    error = std::string("select periodic Ewald CUDA device failed: ") +
            cudaGetErrorString(scope.error());
    return false;
  }
  ScopedStream stream;
  if (!stream.create(error)) return false;

  const double eta = (eta_override > 0.0 && std::isfinite(eta_override))
                         ? eta_override
                         : select_default_ewald_eta(cell);
  const double vol = cell.volume();
  const double tol = std::clamp(tolerance, 1.0e-15, 1.0e-8);

  double max_z = 0.0;
  double sum_z = 0.0;
  std::vector<double> h_xyz(3u * nat);
  std::vector<double> h_charges(nat);
  for (std::size_t i = 0; i < nat; ++i) {
    const double z = static_cast<double>(atoms[i].ionic_charge());
    max_z = std::max(max_z, std::abs(z));
    sum_z += z;
    h_charges[i] = z;
    h_xyz[3u * i + 0u] = atoms[i].position[0];
    h_xyz[3u * i + 1u] = atoms[i].position[1];
    h_xyz[3u * i + 2u] = atoms[i].position[2];
  }
  const double z2_scale = std::max(1.0, max_z * max_z);
  const double dir_cut = search_erfc_cutoff(eta, tol / z2_scale, 1u);
  const double rec_cut = search_recip_ewald_cutoff(eta, vol, tol / z2_scale, 1u);

  const auto& dnorms = cell.direct_norms();
  const double half_diag = 0.5 * (dnorms[0] + dnorms[1] + dnorms[2]);
  std::vector<core::LatticeTranslation> raw_dtrans;
  if (!cell.enumerate_lattice_translations(
          dir_cut + half_diag + 1.0e-6, core::kDefaultMaxLatticeImages, true, raw_dtrans, error)) {
    return false;
  }
  std::sort(raw_dtrans.begin(), raw_dtrans.end(),
            [](const core::LatticeTranslation& a, const core::LatticeTranslation& b) {
              return a.norm_squared < b.norm_squared;
            });
  std::vector<DeviceVec3> h_dtrans;
  h_dtrans.reserve(raw_dtrans.size());
  for (const auto& tr : raw_dtrans) {
    h_dtrans.push_back(DeviceVec3{tr.vector[0], tr.vector[1], tr.vector[2], tr.norm_squared});
  }

  std::vector<core::ReciprocalVector> raw_gvecs;
  if (!cell.enumerate_reciprocal_vectors(rec_cut + 1.0e-6, core::kDefaultMaxLatticeImages,
                                         raw_gvecs, error)) {
    return false;
  }
  std::vector<DeviceVec3> h_gvecs;
  h_gvecs.reserve(raw_gvecs.size() / 2u + 1u);
  for (const auto& gv : raw_gvecs) {
    const auto& m = gv.index;
    if (m[0] > 0 || (m[0] == 0 && (m[1] > 0 || (m[1] == 0 && m[2] > 0)))) {
      h_gvecs.push_back(DeviceVec3{gv.vector[0], gv.vector[1], gv.vector[2], gv.norm_squared});
    }
  }

  std::vector<DevicePairBase> h_pairs;
  h_pairs.reserve((nat * (nat + 1u)) / 2u);
  for (std::size_t i = 0; i < nat; ++i) {
    const std::size_t j_end = (strain_grad_out != nullptr) ? (i + 1u) : i;
    for (std::size_t j = 0; j < j_end; ++j) {
      const auto base = cell.fractional_to_cartesian(
          cell.minimum_image_fractional_difference(atoms[i].position, atoms[j].position));
      h_pairs.push_back(DevicePairBase{static_cast<std::uint32_t>(i), static_cast<std::uint32_t>(j),
                                       h_charges[i] * h_charges[j], (i == j) ? 0.5 : 1.0, base[0],
                                       base[1], base[2]});
    }
  }

  DeviceBuf<double> d_grad, d_strain, d_xyz, d_charges;
  DeviceBuf<DevicePairBase> d_pairs;
  DeviceBuf<DeviceVec3> d_dtrans, d_gvecs;
  StreamSyncGuard sync_guard(stream.get());
  if (grad_out != nullptr) {
    if (!d_grad.allocate(3u * nat, error) || !d_grad.zero(stream.get(), error)) return false;
  }
  if (strain_grad_out != nullptr) {
    if (!d_strain.allocate(9u, error) || !d_strain.zero(stream.get(), error)) return false;
  }
  if (!d_xyz.upload(h_xyz.data(), 3u * nat, stream.get(), error) ||
      !d_charges.upload(h_charges.data(), nat, stream.get(), error)) {
    return false;
  }

  const double tr_break_sq = (dir_cut + half_diag) * (dir_cut + half_diag);
  if (!h_pairs.empty() && !h_dtrans.empty()) {
    if (!d_pairs.upload(h_pairs.data(), h_pairs.size(), stream.get(), error) ||
        !d_dtrans.upload(h_dtrans.data(), h_dtrans.size(), stream.get(), error)) {
      return false;
    }
    const unsigned blocks = static_cast<unsigned>(std::min<std::size_t>(h_pairs.size(), 65535u));
    periodic_ion_ewald_direct_kernel<<<blocks, kThreadsPerBlock, 0, stream.get()>>>(
        h_pairs.size(), d_pairs.get(), h_dtrans.size(), d_dtrans.get(), eta, dir_cut, tr_break_sq,
        grad_out ? d_grad.get() : nullptr, strain_grad_out ? d_strain.get() : nullptr);
    const auto st = cudaGetLastError();
    if (st != cudaSuccess) {
      error = std::string("periodic Ewald direct CUDA kernel failed: ") + cudaGetErrorString(st);
      return false;
    }
  }

  if (!h_gvecs.empty()) {
    if (!d_gvecs.upload(h_gvecs.data(), h_gvecs.size(), stream.get(), error)) return false;
    const unsigned blocks = static_cast<unsigned>(
        std::min<std::size_t>((h_gvecs.size() + kThreadsPerBlock - 1u) / kThreadsPerBlock, 65535u));
    const double inv_4eta2 = 0.25 / (eta * eta);
    periodic_ion_ewald_recip_kernel<<<blocks, kThreadsPerBlock, 0, stream.get()>>>(
        h_gvecs.size(), d_gvecs.get(), nat, d_xyz.get(), d_charges.get(), vol, inv_4eta2,
        grad_out ? d_grad.get() : nullptr, strain_grad_out ? d_strain.get() : nullptr);
    const auto st = cudaGetLastError();
    if (st != cudaSuccess) {
      error = std::string("periodic Ewald recip CUDA kernel failed: ") + cudaGetErrorString(st);
      return false;
    }
  }

  if (grad_out != nullptr && !d_grad.download(grad_out->data(), 3u * nat, stream.get(), error)) {
    return false;
  }
  if (strain_grad_out != nullptr &&
      !d_strain.download(strain_grad_out->data(), 9u, stream.get(), error)) {
    return false;
  }
  const auto sync_st = cudaStreamSynchronize(stream.get());
  if (sync_st != cudaSuccess) {
    error = std::string("periodic Ewald CUDA sync failed: ") + cudaGetErrorString(sync_st);
    return false;
  }
  sync_guard.dismiss();

  // G = 0 neutralizing background -pi/(2 V eta^2) (sum Z)^2 strain derivative.
  if (strain_grad_out != nullptr) {
    const double bg_strain = (kPi / (2.0 * vol * eta * eta)) * sum_z * sum_z;
    (*strain_grad_out)[0] += bg_strain;
    (*strain_grad_out)[4] += bg_strain;
    (*strain_grad_out)[8] += bg_strain;
  }
  return true;
}

}  // namespace generativeqc::integrals
