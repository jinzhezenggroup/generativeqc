#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include "dft/dispersion/d3_atm.hpp"
#include "dft/dispersion/d3_bj.hpp"
#include "dft/dispersion/d3_zero.hpp"
#include "dft/dispersion/d4_eeq.hpp"
#include "dft/dispersion/d4_math.hpp"
#include "dft/dispersion/d4_reference.hpp"
#include "dft/dispersion/periodic_dispersion.hpp"
#include "runtime/resource_cuda.cuh"

namespace generativeqc::dft::dispersion {
namespace {

constexpr double kPi = 3.1415926535897932384626433832795;
constexpr double kTwoPi = 2.0 * kPi;
constexpr double kTwoOverSqrtPi = 1.1283791670955125738961589031215;

constexpr double kDefaultPeriodicCnCutoff = 40.0;
constexpr double kDefaultPeriodicPairCutoff = 60.0;
constexpr double kDefaultPeriodicAtmCutoff = 40.0;
constexpr int kThreadsPerBlock = 256;

struct DevicePeriodicNeighbor {
  std::uint32_t owner;
  std::uint32_t atom;
  double dx;
  double dy;
  double dz;
  double r2;
  double r;
};

struct DeviceRecipVec {
  double gx;
  double gy;
  double gz;
  double g2;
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
      error =
          std::string("periodic dispersion CUDA stream create failed: ") + cudaGetErrorString(st);
      return false;
    }
    return true;
  }
  [[nodiscard]] cudaStream_t get() const noexcept { return stream_; }

 private:
  cudaStream_t stream_{nullptr};
};

// Ensures all queued stream work completes before local host/device buffers are destroyed on
// early error returns or scope exit.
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

class DispersionMemoryTracker {
 public:
  DispersionMemoryTracker(std::uint64_t limit_bytes, bool* budget_exceeded,
                          std::string& error) noexcept
      : limit_(limit_bytes), budget_exceeded_(budget_exceeded), error_(error) {}

  bool reserve_bytes(std::uint64_t bytes) {
    if (limit_ == 0u) {
      used_ += bytes;
      return true;
    }
    if (bytes > limit_ || used_ > limit_ - bytes) {
      if (budget_exceeded_ != nullptr) *budget_exceeded_ = true;
      error_ = "periodic dispersion CUDA workspace exceeds configured maximum_bytes";
      return false;
    }
    used_ += bytes;
    return true;
  }

  bool reserve_array(std::size_t count, std::size_t elem_bytes, std::uint64_t* charged = nullptr) {
    if (count == 0u || elem_bytes == 0u) {
      if (charged != nullptr) *charged = 0u;
      return true;
    }
    if (count > std::numeric_limits<std::uint64_t>::max() / elem_bytes) {
      if (budget_exceeded_ != nullptr) *budget_exceeded_ = true;
      error_ = "periodic dispersion CUDA workspace byte count overflowed";
      return false;
    }
    const std::uint64_t bytes =
        static_cast<std::uint64_t>(count) * static_cast<std::uint64_t>(elem_bytes);
    if (!reserve_bytes(bytes)) return false;
    if (charged != nullptr) *charged = bytes;
    return true;
  }

  void release(std::uint64_t bytes) noexcept { used_ = (bytes >= used_) ? 0u : (used_ - bytes); }
  std::uint64_t remaining_bytes() const noexcept {
    if (limit_ == 0u) return std::numeric_limits<std::uint64_t>::max();
    return (used_ >= limit_) ? 0u : (limit_ - used_);
  }
  void mark_budget_exceeded() noexcept {
    if (budget_exceeded_ != nullptr) *budget_exceeded_ = true;
  }

 private:
  std::uint64_t limit_{0u};
  std::uint64_t used_{0u};
  bool* budget_exceeded_{nullptr};
  std::string& error_;
};

template <typename T>
class DeviceBuffer {
 public:
  DeviceBuffer() = default;
  ~DeviceBuffer() { reset(); }
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;

  bool allocate(std::size_t count, DispersionMemoryTracker& tracker, std::string& error) {
    reset();
    if (count == 0u) return true;
    std::uint64_t bytes = 0u;
    if (!tracker.reserve_array(count, sizeof(T), &bytes)) return false;
    const auto st = runtime::resource_cuda_malloc(&ptr_, static_cast<std::size_t>(bytes));
    if (st != cudaSuccess) {
      tracker.release(bytes);
      if (st == cudaErrorMemoryAllocation) tracker.mark_budget_exceeded();
      ptr_ = nullptr;
      error = std::string("periodic dispersion CUDA allocation failed: ") + cudaGetErrorString(st);
      return false;
    }
    tracker_ = &tracker;
    charged_ = bytes;
    count_ = count;
    return true;
  }

  bool upload(const T* src, std::size_t count, cudaStream_t stream,
              DispersionMemoryTracker& tracker, std::string& error) {
    if (!allocate(count, tracker, error)) return false;
    if (count == 0u) return true;
    const auto st = cudaMemcpyAsync(ptr_, src, count * sizeof(T), cudaMemcpyHostToDevice, stream);
    if (st != cudaSuccess) {
      reset();
      error = std::string("periodic dispersion CUDA H2D copy failed: ") + cudaGetErrorString(st);
      return false;
    }
    return true;
  }

  bool zero(cudaStream_t stream, std::string& error) {
    if (count_ == 0u || ptr_ == nullptr) return true;
    const auto st = cudaMemsetAsync(ptr_, 0, count_ * sizeof(T), stream);
    if (st != cudaSuccess) {
      error = std::string("periodic dispersion CUDA memset failed: ") + cudaGetErrorString(st);
      return false;
    }
    return true;
  }

  bool download(T* dst, std::size_t count, cudaStream_t stream, std::string& error) const {
    if (count == 0u) return true;
    const auto st = cudaMemcpyAsync(dst, ptr_, count * sizeof(T), cudaMemcpyDeviceToHost, stream);
    if (st != cudaSuccess) {
      error = std::string("periodic dispersion CUDA D2H copy failed: ") + cudaGetErrorString(st);
      return false;
    }
    return true;
  }

  void reset() noexcept {
    if (ptr_ != nullptr) {
      runtime::resource_cuda_free(ptr_);
      ptr_ = nullptr;
    }
    if (tracker_ != nullptr && charged_ > 0u) {
      tracker_->release(charged_);
    }
    tracker_ = nullptr;
    charged_ = 0u;
    count_ = 0u;
  }

  [[nodiscard]] T* get() const noexcept { return ptr_; }
  [[nodiscard]] std::size_t size() const noexcept { return count_; }

 private:
  T* ptr_{nullptr};
  std::size_t count_{0u};
  DispersionMemoryTracker* tracker_{nullptr};
  std::uint64_t charged_{0u};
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

__device__ inline double warp_reduce_sum(double val) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    val += __shfl_down_sync(0xffffffffu, val, offset);
  }
  return val;
}

// Warp-level owner reduction for CSR-sorted neighbor arrays: when all active
// lanes in a warp share the same owner atom (the common case in CSR order),
// collapse 32 global FP64 atomics into 1. Requires all 32 lanes converged.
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
// components: xx, xy, xz, yy, yz, zz), cutting global FP64 atomics by 256x.
// Requires all threads in the kThreadsPerBlock block to reach this call.
__device__ inline void block_reduce_add_energy_virial6(double local_e, const double local_vir[6],
                                                       double* energy_out, double* virial) {
  constexpr unsigned kWarps = kThreadsPerBlock / 32u;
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

__device__ inline void accumulate_pair_grad_and_local_virial(bool active, std::uint32_t i,
                                                             std::uint32_t j, double dx, double dy,
                                                             double dz, double scale, double* grad,
                                                             double local_vir[6]) {
  double gx = 0.0, gy = 0.0, gz = 0.0;
  // Self-image pairs (i == j) contribute +scale*d to i and -scale*d to j == i,
  // canceling to exact zero on grad while still contributing to the virial.
  const bool grad_active = active && (grad != nullptr) && (i != j) && (scale != 0.0);
  if (grad_active) {
    gx = scale * dx;
    gy = scale * dy;
    gz = scale * dz;
    atomic_add_f64(grad + 3u * j + 0u, -gx);
    atomic_add_f64(grad + 3u * j + 1u, -gy);
    atomic_add_f64(grad + 3u * j + 2u, -gz);
  }
  if (grad != nullptr) {
    warp_atomic_add_owner_vec3(grad_active, i, gx, gy, gz, grad);
  }
  if (active && scale != 0.0) {
    local_vir[0] += scale * dx * dx;
    local_vir[1] += scale * dx * dy;
    local_vir[2] += scale * dx * dz;
    local_vir[3] += scale * dy * dy;
    local_vir[4] += scale * dy * dz;
    local_vir[5] += scale * dz * dz;
  }
}

std::array<int, 3> lattice_bounds_for_cutoff(const core::PeriodicCell& cell, double cutoff) {
  std::array<int, 3> n_max{0, 0, 0};
  const auto& b_norms = cell.reciprocal_norms();
  for (int axis = 0; axis < 3; ++axis) {
    n_max[axis] = static_cast<int>(std::ceil(cutoff * b_norms[axis] / kTwoPi)) + 2;
  }
  return n_max;
}

bool build_csr_neighbors(const core::PeriodicCell& cell, const std::vector<double>& xyz,
                         std::size_t nat, double cutoff, DispersionMemoryTracker& tracker,
                         std::vector<std::uint32_t>& offsets,
                         std::vector<DevicePeriodicNeighbor>& nbrs, std::uint64_t& tracked_bytes,
                         std::string& error) {
  tracked_bytes = 0u;
  offsets.clear();
  nbrs.clear();
  if (nat > static_cast<std::size_t>(std::numeric_limits<std::uint32_t>::max())) {
    error = "periodic dispersion CUDA atom count exceeds uint32_t index range";
    return false;
  }
  std::uint64_t off_bytes = 0u;
  if (!tracker.reserve_array(nat + 1u, sizeof(std::uint32_t), &off_bytes)) return false;
  tracked_bytes += off_bytes;
  offsets.resize(nat + 1u, 0u);
  if (!(cutoff > 0.0)) return true;

  const double cutoff_sq = cutoff * cutoff;
  const auto n_max = lattice_bounds_for_cutoff(cell, cutoff);
  const auto& lat = cell.lattice();

  // Precompute fractional coordinates once in O(nat) instead of O(nat^2).
  std::vector<std::array<double, 3>> frac_pos(nat);
  for (std::size_t i = 0; i < nat; ++i) {
    frac_pos[i] =
        cell.cartesian_to_fractional({xyz[3u * i + 0u], xyz[3u * i + 1u], xyz[3u * i + 2u]});
  }
  const double a2x = lat[6];
  const double a2y = lat[7];
  const double a2z = lat[8];
  const double a2_norm2 = a2x * a2x + a2y * a2y + a2z * a2z;
  const double inv_a2_norm2 = (a2_norm2 > 0.0) ? (1.0 / a2_norm2) : 0.0;

  for (std::size_t i = 0; i < nat; ++i) {
    offsets[i] = static_cast<std::uint32_t>(nbrs.size());
    const double xi = xyz[3u * i + 0u];
    const double yi = xyz[3u * i + 1u];
    const double zi = xyz[3u * i + 2u];
    const auto fi = frac_pos[i];
    for (std::size_t j = 0; j < nat; ++j) {
      const double xij = xi - xyz[3u * j + 0u];
      const double yij = yi - xyz[3u * j + 1u];
      const double zij = zi - xyz[3u * j + 2u];
      const int c0 = static_cast<int>(std::llround(fi[0] - frac_pos[j][0]));
      const int c1 = static_cast<int>(std::llround(fi[1] - frac_pos[j][1]));
      const int c2 = static_cast<int>(std::llround(fi[2] - frac_pos[j][2]));
      const int n2_min_box = c2 - n_max[2];
      const int n2_max_box = c2 + n_max[2];
      for (int n0 = c0 - n_max[0]; n0 <= c0 + n_max[0]; ++n0) {
        const double b0x = xij - n0 * lat[0];
        const double b0y = yij - n0 * lat[1];
        const double b0z = zij - n0 * lat[2];
        for (int n1 = c1 - n_max[1]; n1 <= c1 + n_max[1]; ++n1) {
          const double bx = b0x - n1 * lat[3];
          const double by = b0y - n1 * lat[4];
          const double bz = b0z - n1 * lat[5];
          // Solve |b - n2 * a2|^2 <= cutoff_sq analytically to prune empty n2 lines
          // and restrict the innermost loop to the exact sphere chord.
          int n2_lo = n2_min_box;
          int n2_hi = n2_max_box;
          if (inv_a2_norm2 > 0.0) {
            const double b_dot_a2 = bx * a2x + by * a2y + bz * a2z;
            const double b2 = bx * bx + by * by + bz * bz;
            const double d_perp2 = b2 - (b_dot_a2 * b_dot_a2) * inv_a2_norm2;
            if (d_perp2 > cutoff_sq + 1.0e-9) continue;
            const double center_n2 = b_dot_a2 * inv_a2_norm2;
            const double half_span =
                std::sqrt(std::max(0.0, (cutoff_sq - d_perp2) * inv_a2_norm2)) + 1.0e-6;
            n2_lo = std::max(n2_min_box, static_cast<int>(std::floor(center_n2 - half_span)));
            n2_hi = std::min(n2_max_box, static_cast<int>(std::ceil(center_n2 + half_span)));
            if (n2_lo > n2_hi) continue;
          }
          for (int n2 = n2_lo; n2 <= n2_hi; ++n2) {
            if (i == j && n0 == 0 && n1 == 0 && n2 == 0) continue;
            const double dx = bx - n2 * a2x;
            const double dy = by - n2 * a2y;
            const double dz = bz - n2 * a2z;
            const double r2 = dx * dx + dy * dy + dz * dz;
            if (!std::isfinite(r2) || r2 < 1.0e-12) {
              error = "periodic dispersion encountered coincident atomic images";
              return false;
            }
            if (r2 > cutoff_sq) continue;
            if (nbrs.size() >=
                static_cast<std::size_t>(std::numeric_limits<std::uint32_t>::max())) {
              error = "periodic dispersion CUDA neighbor count exceeds uint32_t CSR index range";
              return false;
            }
            if (nbrs.size() == nbrs.capacity()) {
              const std::size_t old_cap = nbrs.capacity();
              const std::size_t new_cap = (old_cap == 0u) ? 32u : (old_cap * 2u);
              const std::uint64_t old_bytes =
                  static_cast<std::uint64_t>(old_cap) * sizeof(DevicePeriodicNeighbor);
              std::uint64_t new_bytes = 0u;
              if (!tracker.reserve_array(new_cap, sizeof(DevicePeriodicNeighbor), &new_bytes)) {
                return false;
              }
              nbrs.reserve(new_cap);
              tracker.release(old_bytes);
              tracked_bytes += (new_bytes - old_bytes);
            }
            nbrs.push_back(DevicePeriodicNeighbor{static_cast<std::uint32_t>(i),
                                                  static_cast<std::uint32_t>(j), dx, dy, dz, r2,
                                                  std::sqrt(r2)});
          }
        }
      }
    }
  }
  offsets[nat] = static_cast<std::uint32_t>(nbrs.size());
  return true;
}

bool build_recip_vectors(const core::PeriodicCell& cell, double g_cut,
                         DispersionMemoryTracker& tracker, std::vector<DeviceRecipVec>& gvecs,
                         std::uint64_t& tracked_bytes) {
  gvecs.clear();
  tracked_bytes = 0u;
  const auto& a_norms = cell.direct_norms();
  const auto& recip = cell.reciprocal_lattice();
  std::array<int, 3> m_max{0, 0, 0};
  for (int axis = 0; axis < 3; ++axis) {
    m_max[axis] = static_cast<int>(std::ceil(g_cut * a_norms[axis] / kTwoPi)) + 1;
  }
  const double g_cut2 = g_cut * g_cut;
  // Exploit inversion symmetry (G and -G give identical even contributions to both the
  // reciprocal EEQ matrix and its coordinate/strain derivatives) by enumerating only the
  // canonical positive half-space and doubling the reciprocal prefactor in the kernels.
  for (int m0 = 0; m0 <= m_max[0]; ++m0) {
    const int m1_min = (m0 == 0) ? 0 : -m_max[1];
    for (int m1 = m1_min; m1 <= m_max[1]; ++m1) {
      const int m2_min = (m0 == 0 && m1 == 0) ? 1 : -m_max[2];
      for (int m2 = m2_min; m2 <= m_max[2]; ++m2) {
        const double gx = m0 * recip[0] + m1 * recip[3] + m2 * recip[6];
        const double gy = m0 * recip[1] + m1 * recip[4] + m2 * recip[7];
        const double gz = m0 * recip[2] + m1 * recip[5] + m2 * recip[8];
        const double g2 = gx * gx + gy * gy + gz * gz;
        if (g2 <= g_cut2) {
          if (gvecs.size() == gvecs.capacity()) {
            const std::size_t old_cap = gvecs.capacity();
            const std::size_t new_cap = (old_cap == 0u) ? 32u : (old_cap * 2u);
            const std::uint64_t old_bytes =
                static_cast<std::uint64_t>(old_cap) * sizeof(DeviceRecipVec);
            std::uint64_t new_bytes = 0u;
            if (!tracker.reserve_array(new_cap, sizeof(DeviceRecipVec), &new_bytes)) return false;
            gvecs.reserve(new_cap);
            tracker.release(old_bytes);
            tracked_bytes += (new_bytes - old_bytes);
          }
          gvecs.push_back(DeviceRecipVec{gx, gy, gz, g2});
        }
      }
    }
  }
  return true;
}

void finalize_result(double energy, double volume, std::size_t nat, bool compute_forces,
                     bool compute_stress, const std::vector<double>& grad,
                     const std::array<double, 9>& virial, PeriodicDispersionResult& out) {
  out.energy = energy;
  out.has_forces = compute_forces;
  out.has_stress = compute_stress;
  if (compute_forces) {
    out.forces.resize(3u * nat);
    for (std::size_t i = 0; i < 3u * nat; ++i) out.forces[i] = -grad[i];
  } else {
    out.forces.clear();
  }
  if (compute_stress) {
    const double inv_vol = 1.0 / volume;
    for (int a = 0; a < 3; ++a) {
      for (int b = 0; b < 3; ++b) {
        const double sym = 0.5 * (virial[static_cast<std::size_t>(3 * a + b)] +
                                  virial[static_cast<std::size_t>(3 * b + a)]);
        out.stress[static_cast<std::size_t>(3 * a + b)] = sym * inv_vol;
      }
    }
  } else {
    out.stress.fill(0.0);
  }
}

// ============================================================================
// Periodic D3(BJ) / D3(0) CUDA kernels
// ============================================================================

__global__ void periodic_d3_cn_kernel(std::size_t nnz, const DevicePeriodicNeighbor* nbrs,
                                      const std::int32_t* z, D3Tables tables, double* cn) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const bool active = idx < nnz;
  std::uint32_t owner = 0u;
  double val = 0.0;
  if (active) {
    const DevicePeriodicNeighbor nbr = nbrs[idx];
    owner = nbr.owner;
    const double radius = tables.elements[z[nbr.owner] - 1].covalent_radius +
                          tables.elements[z[nbr.atom] - 1].covalent_radius;
    const double arg = 16.0 * (radius / nbr.r - 1.0);
    val = d3_detail::logistic(arg);
  }
  warp_atomic_add_owner(active, owner, val, cn);
}

__global__ void periodic_d3_weights_kernel(std::size_t nat, const std::int32_t* z, const double* cn,
                                           D3Tables tables, double* weights, double* dweights,
                                           int* fail_flag) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= nat) return;
  if (!d3_detail::prepare_atom_weights(i, z, cn, tables, weights, dweights)) {
    atomicExch(fail_flag, 1);
  }
}

__global__ void periodic_d3_pair_kernel(std::size_t nnz, const DevicePeriodicNeighbor* nbrs,
                                        const std::int32_t* z, D3Tables tables,
                                        const double* weights, const double* dweights, bool is_bj,
                                        double s6, double s8, double a1, double a2, double rs6,
                                        double rs8, double alpha6, double alpha8,
                                        double pair_cutoff, double pair_switch, bool need_deriv,
                                        double* energy_out, double* adjoints, double* grad,
                                        double* virial, int* fail_flag) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  bool active = idx < nnz;
  std::uint32_t i = 0u;
  std::uint32_t j = 0u;
  double dx = 0.0, dy = 0.0, dz = 0.0;
  double local_e = 0.0;
  double adj_i = 0.0;
  double scale = 0.0;
  double local_vir[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};

  if (active) {
    const DevicePeriodicNeighbor nbr = nbrs[idx];
    i = nbr.owner;
    j = nbr.atom;
    dx = nbr.dx;
    dy = nbr.dy;
    dz = nbr.dz;
    const auto c = d3_detail::coefficient(i, j, z, tables, weights, dweights);
    if (!d3_detail::finite(c.c6) || !d3_detail::finite(c.first_cn) ||
        !d3_detail::finite(c.second_cn)) {
      atomicExch(fail_flag, 2);
      active = false;
    } else {
      const double rr = 3.0 * tables.elements[z[i] - 1].r4r2 * tables.elements[z[j] - 1].r4r2;
      double phi = 0.0;
      double dphi_over_r = 0.0;
      if (is_bj) {
        const double rd = a1 * sqrt(rr) + a2;
        if (!(rr > 0.0) || !(rd > 0.0)) {
          atomicExch(fail_flag, 3);
          active = false;
        } else {
          double pair_val[2];
          ::generativeqc::generated::dispersion::bj_damping(nbr.r2, rr, rd, s6, s8, pair_val);
          phi = pair_val[0];
          dphi_over_r = pair_val[1];
        }
      } else {
        const double r0 = tables.pairs[d3_detail::pair_index(z[i], z[j])].vdw_radius;
        if (!(rr > 0.0) || !(r0 > 0.0) || !(rs6 > 0.0) || !(rs8 > 0.0)) {
          atomicExch(fail_flag, 3);
          active = false;
        } else {
          const auto t6 = d3_zero_detail::damped_inverse_power<6>(nbr.r, rs6 * r0, alpha6);
          const auto t8 = d3_zero_detail::damped_inverse_power<8>(nbr.r, rs8 * r0, alpha8);
          phi = s6 * t6.value + s8 * rr * t8.value;
          dphi_over_r = s6 * t6.derivative_over_distance + s8 * rr * t8.derivative_over_distance;
        }
      }
      if (active) {
        double dcut = 0.0;
        const double cut = d3_detail::smooth_cutoff(nbr.r, pair_cutoff, pair_switch, dcut);
        double projected[1];
        ::generativeqc::generated::dispersion::radial_scatter(nbr.r, dcut, projected);
        double damped[2];
        ::generativeqc::generated::dispersion::product_response(phi, cut, dphi_over_r, projected[0],
                                                                damped);
        local_e = -0.5 * c.c6 * damped[0];
        if (need_deriv) {
          adj_i = -0.5 * c.first_cn * damped[0];
          atomic_add_f64(adjoints + j, -0.5 * c.second_cn * damped[0]);
          scale = -0.5 * c.c6 * damped[1];
        }
      }
    }
  }
  if (need_deriv) {
    warp_atomic_add_owner(active, i, adj_i, adjoints);
    accumulate_pair_grad_and_local_virial(active, i, j, dx, dy, dz, scale, grad, local_vir);
  }
  block_reduce_add_energy_virial6(local_e, local_vir, energy_out, need_deriv ? virial : nullptr);
}

__global__ void periodic_d3_atm_kernel(std::size_t nnz, const std::uint32_t* offsets,
                                       const DevicePeriodicNeighbor* nbrs, const std::int32_t* z,
                                       D3Tables tables, const double* weights,
                                       const double* dweights, double s9, double atm_cutoff,
                                       double atm_switch, bool need_deriv, double* energy_out,
                                       double* adjoints, double* grad, double* virial) {
  const std::size_t p_global = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const unsigned lane = threadIdx.x & 31u;
  const bool valid = p_global < nnz;
  double local_e = 0.0;
  double local_vir[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};

  DevicePeriodicNeighbor nj{};
  std::uint32_t i = 0u;
  std::uint32_t j = 0u;
  std::size_t end_i = 0u;
  if (valid) {
    nj = nbrs[p_global];
    i = nj.owner;
    j = nj.atom;
    end_i = offsets[i + 1u];
  }

  const std::uint32_t i0 = __shfl_sync(0xffffffffu, i, 0);
  const bool uniform_warp = __all_sync(0xffffffffu, valid && i == i0);
  const double atm_cut2 = atm_cutoff * atm_cutoff;
  constexpr double kOneThird = 1.0 / 3.0;

  double local_adj_i = 0.0;
  double local_adj_j = 0.0;
  double sum_s0 = 0.0;
  double local_gi_x = 0.0, local_gi_y = 0.0, local_gi_z = 0.0;
  double local_gj_x = 0.0, local_gj_y = 0.0, local_gj_z = 0.0;

  if (uniform_warp) {
    // Lockstep warp traversal: all 32 lanes share owner i and iterate the same
    // q_global, broadcasting nk/cik/r0ik/sik and warp-reducing k-atom atomics 32x.
    double dsij = 0.0;
    const double sij = d3_detail::smooth_cutoff(nj.r, atm_cutoff, atm_switch, dsij);
    const auto cij = d3_detail::coefficient(i0, j, z, tables, weights, dweights);
    const double r0ij = kD3BjAtmRs9 * tables.pairs[d3_detail::pair_index(z[i0], z[j])].vdw_radius;
    const std::size_t p_base = p_global - lane;

    for (std::size_t q_global = p_base + 1u; q_global < end_i; ++q_global) {
      const DevicePeriodicNeighbor nk = nbrs[q_global];
      const std::uint32_t k = nk.atom;
      const double djk_x = nk.dx - nj.dx;
      const double djk_y = nk.dy - nj.dy;
      const double djk_z = nk.dz - nj.dz;
      const double c2 = djk_x * djk_x + djk_y * djk_y + djk_z * djk_z;
      const bool in_range = (q_global > p_global) && (c2 >= 1.0e-12) && (c2 <= atm_cut2);
      if (__ballot_sync(0xffffffffu, in_range) == 0u) continue;

      const auto cik = d3_detail::coefficient(i0, k, z, tables, weights, dweights);
      double dsik = 0.0;
      const double sik = d3_detail::smooth_cutoff(nk.r, atm_cutoff, atm_switch, dsik);
      const double r0ik = kD3BjAtmRs9 * tables.pairs[d3_detail::pair_index(z[i0], z[k])].vdw_radius;

      double adj_k = 0.0;
      double gk_x = 0.0, gk_y = 0.0, gk_z = 0.0;
      bool active = false;
      if (in_range && cij.c6 > 0.0 && cik.c6 > 0.0) {
        const auto cjk = d3_detail::coefficient(j, k, z, tables, weights, dweights);
        if (cjk.c6 > 0.0) {
          active = true;
          const double rjk = sqrt(c2);
          double dsjk = 0.0;
          const double sjk = d3_detail::smooth_cutoff(rjk, atm_cutoff, atm_switch, dsjk);
          const double sw = sij * sik * sjk;
          const double r0jk =
              kD3BjAtmRs9 * tables.pairs[d3_detail::pair_index(z[j], z[k])].vdw_radius;
          const double r0 = r0ij * r0ik * r0jk;

          double atm_val[7]{};
          if (need_deriv) {
            ::generativeqc::generated::dispersion::atm(nj.r2, nk.r2, c2, r0, cij.c6, cik.c6, cjk.c6,
                                                       s9, kD3BjAtmAlpha, atm_val);
          } else {
            ::generativeqc::generated::dispersion::atm<false>(nj.r2, nk.r2, c2, r0, cij.c6, cik.c6,
                                                              cjk.c6, s9, kD3BjAtmAlpha, atm_val);
          }
          local_e += kOneThird * atm_val[0] * sw;
          if (need_deriv) {
            local_adj_i += kOneThird * sw * (atm_val[4] * cij.first_cn + atm_val[5] * cik.first_cn);
            local_adj_j +=
                kOneThird * sw * (atm_val[4] * cij.second_cn + atm_val[6] * cjk.first_cn);
            adj_k = kOneThird * sw * (atm_val[5] * cik.second_cn + atm_val[6] * cjk.second_cn);
            double switched[4];
            ::generativeqc::generated::dispersion::atm_switch(atm_val[0], atm_val[1], atm_val[2],
                                                              atm_val[3], sij, sik, sjk, dsij, dsik,
                                                              dsjk, nj.r, nk.r, rjk, switched);
            const double s0 = kOneThird * switched[1];
            const double s1 = kOneThird * switched[2];
            const double s2 = kOneThird * switched[3];
            sum_s0 += s0;
            if (grad != nullptr) {
              local_gi_x += s1 * nk.dx;
              local_gi_y += s1 * nk.dy;
              local_gi_z += s1 * nk.dz;
              local_gj_x += s2 * djk_x;
              local_gj_y += s2 * djk_y;
              local_gj_z += s2 * djk_z;
              gk_x = -s1 * nk.dx - s2 * djk_x;
              gk_y = -s1 * nk.dy - s2 * djk_y;
              gk_z = -s1 * nk.dz - s2 * djk_z;
            }
            if (virial != nullptr) {
              local_vir[0] += s1 * nk.dx * nk.dx + s2 * djk_x * djk_x;
              local_vir[1] += s1 * nk.dx * nk.dy + s2 * djk_x * djk_y;
              local_vir[2] += s1 * nk.dx * nk.dz + s2 * djk_x * djk_z;
              local_vir[3] += s1 * nk.dy * nk.dy + s2 * djk_y * djk_y;
              local_vir[4] += s1 * nk.dy * nk.dz + s2 * djk_y * djk_z;
              local_vir[5] += s1 * nk.dz * nk.dz + s2 * djk_z * djk_z;
            }
          }
        }
      }
      if (need_deriv && __ballot_sync(0xffffffffu, active) != 0u) {
        const double sum_adj_k = warp_reduce_sum(adj_k);
        if (lane == 0u && sum_adj_k != 0.0) atomic_add_f64(adjoints + k, sum_adj_k);
        if (grad != nullptr) {
          const double sum_gk_x = warp_reduce_sum(gk_x);
          const double sum_gk_y = warp_reduce_sum(gk_y);
          const double sum_gk_z = warp_reduce_sum(gk_z);
          if (lane == 0u) {
            if (sum_gk_x != 0.0) atomic_add_f64(grad + 3u * k + 0u, sum_gk_x);
            if (sum_gk_y != 0.0) atomic_add_f64(grad + 3u * k + 1u, sum_gk_y);
            if (sum_gk_z != 0.0) atomic_add_f64(grad + 3u * k + 2u, sum_gk_z);
          }
        }
      }
    }
  } else if (valid) {
    double dsij = 0.0;
    const double sij = d3_detail::smooth_cutoff(nj.r, atm_cutoff, atm_switch, dsij);
    const auto cij = d3_detail::coefficient(i, j, z, tables, weights, dweights);
    const double r0ij = kD3BjAtmRs9 * tables.pairs[d3_detail::pair_index(z[i], z[j])].vdw_radius;

    for (std::size_t q_global = p_global + 1u; q_global < end_i; ++q_global) {
      const DevicePeriodicNeighbor nk = nbrs[q_global];
      const std::uint32_t k = nk.atom;
      const double djk_x = nk.dx - nj.dx;
      const double djk_y = nk.dy - nj.dy;
      const double djk_z = nk.dz - nj.dz;
      const double c2 = djk_x * djk_x + djk_y * djk_y + djk_z * djk_z;
      if (c2 < 1.0e-12 || c2 > atm_cut2) continue;

      const auto cik = d3_detail::coefficient(i, k, z, tables, weights, dweights);
      const auto cjk = d3_detail::coefficient(j, k, z, tables, weights, dweights);
      if (!(cij.c6 > 0.0 && cik.c6 > 0.0 && cjk.c6 > 0.0)) continue;

      const double rjk = sqrt(c2);
      double dsik = 0.0;
      double dsjk = 0.0;
      const double sik = d3_detail::smooth_cutoff(nk.r, atm_cutoff, atm_switch, dsik);
      const double sjk = d3_detail::smooth_cutoff(rjk, atm_cutoff, atm_switch, dsjk);
      const double sw = sij * sik * sjk;

      const double r0ik = kD3BjAtmRs9 * tables.pairs[d3_detail::pair_index(z[i], z[k])].vdw_radius;
      const double r0jk = kD3BjAtmRs9 * tables.pairs[d3_detail::pair_index(z[j], z[k])].vdw_radius;
      const double r0 = r0ij * r0ik * r0jk;

      double atm_val[7]{};
      if (need_deriv) {
        ::generativeqc::generated::dispersion::atm(nj.r2, nk.r2, c2, r0, cij.c6, cik.c6, cjk.c6, s9,
                                                   kD3BjAtmAlpha, atm_val);
      } else {
        ::generativeqc::generated::dispersion::atm<false>(nj.r2, nk.r2, c2, r0, cij.c6, cik.c6,
                                                          cjk.c6, s9, kD3BjAtmAlpha, atm_val);
      }
      local_e += kOneThird * atm_val[0] * sw;
      if (need_deriv) {
        local_adj_i += kOneThird * sw * (atm_val[4] * cij.first_cn + atm_val[5] * cik.first_cn);
        local_adj_j += kOneThird * sw * (atm_val[4] * cij.second_cn + atm_val[6] * cjk.first_cn);
        atomic_add_f64(adjoints + k,
                       kOneThird * sw * (atm_val[5] * cik.second_cn + atm_val[6] * cjk.second_cn));
        double switched[4];
        ::generativeqc::generated::dispersion::atm_switch(atm_val[0], atm_val[1], atm_val[2],
                                                          atm_val[3], sij, sik, sjk, dsij, dsik,
                                                          dsjk, nj.r, nk.r, rjk, switched);
        const double s0 = kOneThird * switched[1];
        const double s1 = kOneThird * switched[2];
        const double s2 = kOneThird * switched[3];
        sum_s0 += s0;
        if (grad != nullptr) {
          local_gi_x += s1 * nk.dx;
          local_gi_y += s1 * nk.dy;
          local_gi_z += s1 * nk.dz;
          local_gj_x += s2 * djk_x;
          local_gj_y += s2 * djk_y;
          local_gj_z += s2 * djk_z;
          atomic_add_f64(grad + 3u * k + 0u, -s1 * nk.dx - s2 * djk_x);
          atomic_add_f64(grad + 3u * k + 1u, -s1 * nk.dy - s2 * djk_y);
          atomic_add_f64(grad + 3u * k + 2u, -s1 * nk.dz - s2 * djk_z);
        }
        if (virial != nullptr) {
          local_vir[0] += s1 * nk.dx * nk.dx + s2 * djk_x * djk_x;
          local_vir[1] += s1 * nk.dx * nk.dy + s2 * djk_x * djk_y;
          local_vir[2] += s1 * nk.dx * nk.dz + s2 * djk_x * djk_z;
          local_vir[3] += s1 * nk.dy * nk.dy + s2 * djk_y * djk_y;
          local_vir[4] += s1 * nk.dy * nk.dz + s2 * djk_y * djk_z;
          local_vir[5] += s1 * nk.dz * nk.dz + s2 * djk_z * djk_z;
        }
      }
    }
  }

  if (need_deriv) {
    warp_atomic_add_owner(valid, i, local_adj_i, adjoints);
    if (valid && local_adj_j != 0.0) atomic_add_f64(adjoints + j, local_adj_j);
    if (grad != nullptr) {
      const double gi_x = valid ? (local_gi_x + sum_s0 * nj.dx) : 0.0;
      const double gi_y = valid ? (local_gi_y + sum_s0 * nj.dy) : 0.0;
      const double gi_z = valid ? (local_gi_z + sum_s0 * nj.dz) : 0.0;
      warp_atomic_add_owner_vec3(valid, i, gi_x, gi_y, gi_z, grad);
      if (valid) {
        const double gj_x = local_gj_x - sum_s0 * nj.dx;
        const double gj_y = local_gj_y - sum_s0 * nj.dy;
        const double gj_z = local_gj_z - sum_s0 * nj.dz;
        if (gj_x != 0.0) atomic_add_f64(grad + 3u * j + 0u, gj_x);
        if (gj_y != 0.0) atomic_add_f64(grad + 3u * j + 1u, gj_y);
        if (gj_z != 0.0) atomic_add_f64(grad + 3u * j + 2u, gj_z);
      }
    }
    if (valid && virial != nullptr && sum_s0 != 0.0) {
      local_vir[0] += sum_s0 * nj.dx * nj.dx;
      local_vir[1] += sum_s0 * nj.dx * nj.dy;
      local_vir[2] += sum_s0 * nj.dx * nj.dz;
      local_vir[3] += sum_s0 * nj.dy * nj.dy;
      local_vir[4] += sum_s0 * nj.dy * nj.dz;
      local_vir[5] += sum_s0 * nj.dz * nj.dz;
    }
  }

  block_reduce_add_energy_virial6(local_e, local_vir, energy_out, need_deriv ? virial : nullptr);
}

__global__ void periodic_d3_cn_backprop_kernel(std::size_t nnz, const DevicePeriodicNeighbor* nbrs,
                                               const std::int32_t* z, D3Tables tables,
                                               const double* adjoints, double* grad,
                                               double* virial) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  bool active = idx < nnz;
  std::uint32_t i = 0u, j = 0u;
  double dx = 0.0, dy = 0.0, dz = 0.0, scale = 0.0;
  double local_vir[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  if (active) {
    const DevicePeriodicNeighbor nbr = nbrs[idx];
    const double adj = adjoints[nbr.owner];
    if (adj == 0.0) {
      active = false;
    } else {
      i = nbr.owner;
      j = nbr.atom;
      dx = nbr.dx;
      dy = nbr.dy;
      dz = nbr.dz;
      const double radius =
          tables.elements[z[i] - 1].covalent_radius + tables.elements[z[j] - 1].covalent_radius;
      double coord[2];
      ::generativeqc::generated::dispersion::d3_coordination(nbr.r, radius, coord);
      scale = adj * coord[1];
    }
  }
  accumulate_pair_grad_and_local_virial(active, i, j, dx, dy, dz, scale, grad, local_vir);
  block_reduce_add_energy_virial6(0.0, local_vir, nullptr, virial);
}

// ============================================================================
// Periodic D4-EEQ CUDA kernels
// ============================================================================

__global__ void periodic_d4_eeq_cn_kernel(std::size_t nnz, const DevicePeriodicNeighbor* nbrs,
                                          const std::int32_t* z, EEQTables eeq_tables,
                                          double* eeq_raw_cn) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const bool active = idx < nnz;
  std::uint32_t owner = 0u;
  double count = 0.0;
  if (active) {
    const DevicePeriodicNeighbor nbr = nbrs[idx];
    owner = nbr.owner;
    double dcount = 0.0;
    eeq_detail::eeq_cn_pair(eeq_tables.elements[z[nbr.owner] - 1],
                            eeq_tables.elements[z[nbr.atom] - 1], nbr.r, count, dcount);
  }
  warp_atomic_add_owner(active, owner, count, eeq_raw_cn);
}

__global__ void periodic_d4_eeq_init_kernel(std::size_t nat, const std::int32_t* z,
                                            const double* eeq_raw_cn, EEQTables eeq_tables,
                                            double eta_ew, double bg_const, double total_charge,
                                            double* a_mat, double* rhs_vec, double* rhs_cn_slope) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t m = nat + 1u;
  if (i > nat) return;
  if (i == nat) {
    rhs_vec[nat] = total_charge;
    a_mat[nat * m + nat] = 0.0;
    return;
  }
  const auto qpar = eeq_tables.charge_elements[z[i] - 1];
  double rhs_pair[2];
  ::generativeqc::generated::dispersion::eeq_rhs(eeq_raw_cn[i], qpar.chi, qpar.kcnchi, rhs_pair);
  rhs_vec[i] = rhs_pair[0];
  rhs_cn_slope[i] = rhs_pair[1];
  for (std::size_t j = 0; j < nat; ++j) {
    a_mat[i * m + j] =
        (i == j) ? (qpar.eta + kSqrtTwoOverPi / qpar.radius - kTwoOverSqrtPi * eta_ew + bg_const)
                 : bg_const;
  }
  a_mat[i * m + nat] = 1.0;
  a_mat[nat * m + i] = 1.0;
}

__global__ void periodic_d4_eeq_real_kernel(std::size_t nnz, const DevicePeriodicNeighbor* nbrs,
                                            const std::int32_t* z, EEQTables eeq_tables,
                                            std::size_t m, double eta_ew, double* a_mat) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= nnz) return;
  const DevicePeriodicNeighbor nbr = nbrs[idx];
  const double ri = eeq_tables.charge_elements[z[nbr.owner] - 1].radius;
  const double rj = eeq_tables.charge_elements[z[nbr.atom] - 1].radius;
  const double gamma = 1.0 / sqrt(ri * ri + rj * rj);
  const double val = (erfc(eta_ew * nbr.r) - erfc(gamma * nbr.r)) / nbr.r;
  atomic_add_f64(a_mat + static_cast<std::size_t>(nbr.owner) * m + nbr.atom, val);
}

// Precompute weighted trig factors sqrt(2*coeff(G)) * {cos(G.r_i), sin(G.r_i)} for a tile
// of half-space reciprocal vectors, reducing trig evaluations from O(N_G * N^2) to O(N_G * N).
__global__ void periodic_d4_eeq_recip_cs_kernel(std::size_t tile_len, std::size_t g_offset,
                                                const DeviceRecipVec* gvecs, std::size_t nat,
                                                const double* xyz, double vol, double inv_4eta2,
                                                double* cos_buf, double* sin_buf) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = tile_len * nat;
  if (idx >= total) return;
  const std::size_t lt = idx / nat;
  const std::size_t i = idx - lt * nat;
  const DeviceRecipVec gv = gvecs[g_offset + lt];
  // Factor 2 accounts for the canonical half-space (+/-G inversion symmetry).
  const double coeff = (8.0 * kPi / vol) * exp(-gv.g2 * inv_4eta2) / gv.g2;
  const double w = sqrt(coeff);
  const double gr = gv.gx * xyz[3u * i + 0u] + gv.gy * xyz[3u * i + 1u] + gv.gz * xyz[3u * i + 2u];
  double s = 0.0;
  double c = 0.0;
  sincos(gr, &s, &c);
  cos_buf[idx] = w * c;
  sin_buf[idx] = w * s;
}

// Accumulate C^T C + S^T S into the symmetric EEQ matrix without FP64 atomics.
// Each thread owns one upper-triangular pair (i <= j) and writes both (i, j) and (j, i).
__global__ void periodic_d4_eeq_recip_accum_kernel(std::size_t tile_len, std::size_t nat,
                                                   std::size_t m, const double* cos_buf,
                                                   const double* sin_buf, double* a_mat) {
  const std::size_t j = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t i = static_cast<std::size_t>(blockIdx.y) * blockDim.y + threadIdx.y;
  if (i >= nat || j >= nat || j < i) return;
  double sum = 0.0;
  for (std::size_t lt = 0; lt < tile_len; ++lt) {
    const std::size_t row = lt * nat;
    sum += cos_buf[row + i] * cos_buf[row + j] + sin_buf[row + i] * sin_buf[row + j];
  }
  a_mat[i * m + j] += sum;
  if (i != j) {
    a_mat[j * m + i] += sum;
  }
}

// Zero-extra-memory atomic-free fallback when the configured memory budget cannot hold even
// a single-G trig tile (2 * nat doubles). Uses cos(G . (r_i - r_j)) over half-space G.
__global__ void periodic_d4_eeq_recip_direct_kernel(std::size_t ng, const DeviceRecipVec* gvecs,
                                                    std::size_t nat, std::size_t m,
                                                    const double* xyz, double vol, double inv_4eta2,
                                                    double* a_mat) {
  const std::size_t j = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t i = static_cast<std::size_t>(blockIdx.y) * blockDim.y + threadIdx.y;
  if (i >= nat || j >= nat || j < i) return;
  const double dx = xyz[3u * i + 0u] - xyz[3u * j + 0u];
  const double dy = xyz[3u * i + 1u] - xyz[3u * j + 1u];
  const double dz = xyz[3u * i + 2u] - xyz[3u * j + 2u];
  const double prefac = 8.0 * kPi / vol;
  double sum = 0.0;
  for (std::size_t g_idx = 0; g_idx < ng; ++g_idx) {
    const DeviceRecipVec gv = gvecs[g_idx];
    const double coeff = prefac * exp(-gv.g2 * inv_4eta2) / gv.g2;
    const double gr = gv.gx * dx + gv.gy * dy + gv.gz * dz;
    sum += coeff * cos(gr);
  }
  a_mat[i * m + j] += sum;
  if (i != j) {
    a_mat[j * m + i] += sum;
  }
}

// Cooperative single-block partial-pivot LU factorization + solve matching eeq_detail::lu_factor's
// exact pivot choice and singularity threshold (1.0e-15).
__global__ void periodic_d4_eeq_lu_solve_kernel(int m, double* a_mat, int* pivots, double* rhs_sol,
                                                bool do_factor, int* fail_flag) {
  if (blockIdx.x != 0) return;
  const unsigned lane = threadIdx.x;
  const unsigned width = blockDim.x;
  __shared__ int s_stop;
  __shared__ int s_pivot;

  if (lane == 0u) {
    s_stop = (*fail_flag != 0) ? 1 : 0;
  }
  __syncthreads();
  if (s_stop != 0) return;

  if (do_factor) {
    for (int k = 0; k < m; ++k) {
      if (lane == 0u) {
        int pivot = k;
        double maximum = fabs(a_mat[static_cast<std::size_t>(k) * m + k]);
        for (int i = k + 1; i < m; ++i) {
          const double value = fabs(a_mat[static_cast<std::size_t>(i) * m + k]);
          if (value > maximum) {
            maximum = value;
            pivot = i;
          }
        }
        if (!(maximum > 1.0e-15) || !eeq_detail::finite(maximum)) {
          *fail_flag = 1;
          s_stop = 1;
        } else {
          pivots[k] = pivot;
          s_pivot = pivot;
          s_stop = 0;
        }
      }
      __syncthreads();
      if (s_stop != 0) return;

      const int pivot = s_pivot;
      if (pivot != k) {
        for (int j = static_cast<int>(lane); j < m; j += static_cast<int>(width)) {
          const std::size_t p = static_cast<std::size_t>(pivot) * m + j;
          const std::size_t q = static_cast<std::size_t>(k) * m + j;
          const double tmp = a_mat[p];
          a_mat[p] = a_mat[q];
          a_mat[q] = tmp;
        }
        __syncthreads();
      }
      const double diagonal = a_mat[static_cast<std::size_t>(k) * m + k];
      for (int i = k + 1 + static_cast<int>(lane); i < m; i += static_cast<int>(width)) {
        a_mat[static_cast<std::size_t>(i) * m + k] /= diagonal;
      }
      __syncthreads();
      const std::size_t extent = static_cast<std::size_t>(m - k - 1);
      const std::size_t total = extent * extent;
      for (std::size_t e = lane; e < total; e += width) {
        const int i = k + 1 + static_cast<int>(e / extent);
        const int j = k + 1 + static_cast<int>(e % extent);
        const double factor = a_mat[static_cast<std::size_t>(i) * m + k];
        a_mat[static_cast<std::size_t>(i) * m + j] -=
            factor * a_mat[static_cast<std::size_t>(k) * m + j];
      }
      __syncthreads();
    }
  }
  if (lane == 0u) {
    if (!eeq_detail::lu_solve(a_mat, m, pivots, rhs_sol)) {
      *fail_flag = do_factor ? 1 : 2;
    }
  }
}

__global__ void periodic_d4_cn_kernel(std::size_t nnz, const DevicePeriodicNeighbor* nbrs,
                                      const std::int32_t* z, D4Tables d4_tables, double* d4_cn) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const bool active = idx < nnz;
  std::uint32_t owner = 0u;
  double cv = 0.0;
  if (active) {
    const DevicePeriodicNeighbor nbr = nbrs[idx];
    owner = nbr.owner;
    double dc = 0.0;
    d4_detail::cn_pair(static_cast<int>(nbr.owner), static_cast<int>(nbr.atom), z, d4_tables, nbr.r,
                       cv, dc);
  }
  warp_atomic_add_owner(active, owner, cv, d4_cn);
}

__global__ void periodic_d4_weights_kernel(std::size_t nat, const std::int32_t* z,
                                           const double* d4_cn, const double* charges,
                                           bool zero_charge, D4Parameters p, D4Tables d4_tables,
                                           double* w, double* wc, double* wq) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= nat) return;
  math::atom_weights(d4_tables.elements[z[i] - 1], d4_tables.references, d4_cn[i],
                     zero_charge ? 0.0 : charges[i], zero_charge, p.ga, p.gc, w + 7u * i,
                     wc + 7u * i, wq + 7u * i);
}

__global__ void periodic_d4_pair_kernel(std::size_t nnz, const DevicePeriodicNeighbor* nbrs,
                                        const std::int32_t* z, D4Tables d4_tables, const double* w,
                                        const double* wc, const double* wq, D4Parameters p,
                                        bool need_deriv, double* energy_out, double* q_adj,
                                        double* cn_adj, double* grad, double* virial) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const bool active = idx < nnz;
  std::uint32_t i = 0u, j = 0u;
  double dx = 0.0, dy = 0.0, dz = 0.0;
  double local_e = 0.0;
  double qi_val = 0.0, ci_val = 0.0, scale = 0.0;
  double local_vir[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  if (active) {
    const DevicePeriodicNeighbor nbr = nbrs[idx];
    i = nbr.owner;
    j = nbr.atom;
    dx = nbr.dx;
    dy = nbr.dy;
    dz = nbr.dz;
    const auto c =
        d4_detail::coefficient(static_cast<int>(i), static_cast<int>(j), z, d4_tables, w, wc, wq);
    const auto damping = math::pair_damping(
        d4_tables.elements[z[i] - 1], d4_tables.elements[z[j] - 1], nbr.r2, p.s6, p.s8, p.a1, p.a2);
    local_e = -0.5 * c.c6 * damping.value;
    if (need_deriv) {
      qi_val = -0.5 * c.qi * damping.value;
      ci_val = -0.5 * c.ci * damping.value;
      atomic_add_f64(q_adj + j, -0.5 * c.qj * damping.value);
      atomic_add_f64(cn_adj + j, -0.5 * c.cj * damping.value);
      scale = -0.5 * c.c6 * damping.derivative;
    }
  }
  if (need_deriv) {
    warp_atomic_add_owner(active, i, qi_val, q_adj);
    warp_atomic_add_owner(active, i, ci_val, cn_adj);
    accumulate_pair_grad_and_local_virial(active, i, j, dx, dy, dz, scale, grad, local_vir);
  }
  block_reduce_add_energy_virial6(local_e, local_vir, energy_out, need_deriv ? virial : nullptr);
}

__global__ void periodic_d4_atm_kernel(std::size_t nnz, const std::uint32_t* offsets,
                                       const DevicePeriodicNeighbor* nbrs, const std::int32_t* z,
                                       D4Tables d4_tables, const double* w0, const double* wc0,
                                       const double* wq0, D4Parameters p, bool need_deriv,
                                       double* energy_out, double* cn_adj, double* grad,
                                       double* virial) {
  const std::size_t p_global = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const unsigned lane = threadIdx.x & 31u;
  const bool valid = p_global < nnz;
  double local_e = 0.0;
  double local_vir[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};

  DevicePeriodicNeighbor nj{};
  std::uint32_t i = 0u;
  std::uint32_t j = 0u;
  std::size_t end_i = 0u;
  if (valid) {
    nj = nbrs[p_global];
    i = nj.owner;
    j = nj.atom;
    end_i = offsets[i + 1u];
  }

  const std::uint32_t i0 = __shfl_sync(0xffffffffu, i, 0);
  const bool uniform_warp = __all_sync(0xffffffffu, valid && i == i0);
  const double atm_cut2 = p.atm_cutoff * p.atm_cutoff;
  constexpr double kOneThird = 1.0 / 3.0;

  double local_cn_i = 0.0;
  double local_cn_j = 0.0;
  double sum_s0 = 0.0;
  double local_gi_x = 0.0, local_gi_y = 0.0, local_gi_z = 0.0;
  double local_gj_x = 0.0, local_gj_y = 0.0, local_gj_z = 0.0;

  if (uniform_warp) {
    // Lockstep warp traversal: all 32 lanes share owner i and iterate the same
    // q_global, broadcasting nk/cik/rik_rad and warp-reducing k-atom atomics 32x.
    const auto cij = d4_detail::coefficient(static_cast<int>(i0), static_cast<int>(j), z, d4_tables,
                                            w0, wc0, wq0);
    const double rij_rad =
        d4_detail::radius(static_cast<int>(i0), static_cast<int>(j), z, d4_tables, p);
    const std::size_t p_base = p_global - lane;

    for (std::size_t q_global = p_base + 1u; q_global < end_i; ++q_global) {
      const DevicePeriodicNeighbor nk = nbrs[q_global];
      const std::uint32_t k = nk.atom;
      const double djk_x = nk.dx - nj.dx;
      const double djk_y = nk.dy - nj.dy;
      const double djk_z = nk.dz - nj.dz;
      const double c2 = djk_x * djk_x + djk_y * djk_y + djk_z * djk_z;
      const bool in_range = (q_global > p_global) && (c2 >= 1.0e-12) && (c2 <= atm_cut2);
      if (__ballot_sync(0xffffffffu, in_range) == 0u) continue;

      const auto cik = d4_detail::coefficient(static_cast<int>(i0), static_cast<int>(k), z,
                                              d4_tables, w0, wc0, wq0);
      const double rik_rad =
          d4_detail::radius(static_cast<int>(i0), static_cast<int>(k), z, d4_tables, p);

      double cn_k = 0.0;
      double gk_x = 0.0, gk_y = 0.0, gk_z = 0.0;
      bool active = false;
      if (in_range && cij.c6 > 0.0 && cik.c6 > 0.0) {
        const auto cjk = d4_detail::coefficient(static_cast<int>(j), static_cast<int>(k), z,
                                                d4_tables, w0, wc0, wq0);
        if (cjk.c6 > 0.0) {
          active = true;
          const double rjk_rad =
              d4_detail::radius(static_cast<int>(j), static_cast<int>(k), z, d4_tables, p);
          const auto atm = math::atm_response(nj.r2, nk.r2, c2, rij_rad, rik_rad, rjk_rad, cij.c6,
                                              cik.c6, cjk.c6, p.s9);
          local_e += kOneThird * atm.energy;
          if (need_deriv) {
            const double s0 = kOneThird * atm.radial[0];
            const double s1 = kOneThird * atm.radial[1];
            const double s2 = kOneThird * atm.radial[2];
            sum_s0 += s0;
            if (grad != nullptr) {
              local_gi_x += s1 * nk.dx;
              local_gi_y += s1 * nk.dy;
              local_gi_z += s1 * nk.dz;
              local_gj_x += s2 * djk_x;
              local_gj_y += s2 * djk_y;
              local_gj_z += s2 * djk_z;
              gk_x = -s1 * nk.dx - s2 * djk_x;
              gk_y = -s1 * nk.dy - s2 * djk_y;
              gk_z = -s1 * nk.dz - s2 * djk_z;
            }
            if (virial != nullptr) {
              local_vir[0] += s1 * nk.dx * nk.dx + s2 * djk_x * djk_x;
              local_vir[1] += s1 * nk.dx * nk.dy + s2 * djk_x * djk_y;
              local_vir[2] += s1 * nk.dx * nk.dz + s2 * djk_x * djk_z;
              local_vir[3] += s1 * nk.dy * nk.dy + s2 * djk_y * djk_y;
              local_vir[4] += s1 * nk.dy * nk.dz + s2 * djk_y * djk_z;
              local_vir[5] += s1 * nk.dz * nk.dz + s2 * djk_z * djk_z;
            }
            local_cn_i += kOneThird * (atm.coefficient[0] * cij.ci + atm.coefficient[1] * cik.ci);
            local_cn_j += kOneThird * (atm.coefficient[0] * cij.cj + atm.coefficient[2] * cjk.ci);
            cn_k = kOneThird * (atm.coefficient[1] * cik.cj + atm.coefficient[2] * cjk.cj);
          }
        }
      }
      if (need_deriv && __ballot_sync(0xffffffffu, active) != 0u) {
        const double sum_cn_k = warp_reduce_sum(cn_k);
        if (lane == 0u && sum_cn_k != 0.0) atomic_add_f64(cn_adj + k, sum_cn_k);
        if (grad != nullptr) {
          const double sum_gk_x = warp_reduce_sum(gk_x);
          const double sum_gk_y = warp_reduce_sum(gk_y);
          const double sum_gk_z = warp_reduce_sum(gk_z);
          if (lane == 0u) {
            if (sum_gk_x != 0.0) atomic_add_f64(grad + 3u * k + 0u, sum_gk_x);
            if (sum_gk_y != 0.0) atomic_add_f64(grad + 3u * k + 1u, sum_gk_y);
            if (sum_gk_z != 0.0) atomic_add_f64(grad + 3u * k + 2u, sum_gk_z);
          }
        }
      }
    }
  } else if (valid) {
    const auto cij = d4_detail::coefficient(static_cast<int>(i), static_cast<int>(j), z, d4_tables,
                                            w0, wc0, wq0);
    const double rij_rad =
        d4_detail::radius(static_cast<int>(i), static_cast<int>(j), z, d4_tables, p);

    for (std::size_t q_global = p_global + 1u; q_global < end_i; ++q_global) {
      const DevicePeriodicNeighbor nk = nbrs[q_global];
      const std::uint32_t k = nk.atom;
      const double djk_x = nk.dx - nj.dx;
      const double djk_y = nk.dy - nj.dy;
      const double djk_z = nk.dz - nj.dz;
      const double c2 = djk_x * djk_x + djk_y * djk_y + djk_z * djk_z;
      if (c2 < 1.0e-12 || c2 > atm_cut2) continue;

      const auto cik = d4_detail::coefficient(static_cast<int>(i), static_cast<int>(k), z,
                                              d4_tables, w0, wc0, wq0);
      const auto cjk = d4_detail::coefficient(static_cast<int>(j), static_cast<int>(k), z,
                                              d4_tables, w0, wc0, wq0);
      if (!(cij.c6 > 0.0 && cik.c6 > 0.0 && cjk.c6 > 0.0)) continue;
      const double rik_rad =
          d4_detail::radius(static_cast<int>(i), static_cast<int>(k), z, d4_tables, p);
      const double rjk_rad =
          d4_detail::radius(static_cast<int>(j), static_cast<int>(k), z, d4_tables, p);
      const auto atm = math::atm_response(nj.r2, nk.r2, c2, rij_rad, rik_rad, rjk_rad, cij.c6,
                                          cik.c6, cjk.c6, p.s9);
      local_e += kOneThird * atm.energy;
      if (need_deriv) {
        const double s0 = kOneThird * atm.radial[0];
        const double s1 = kOneThird * atm.radial[1];
        const double s2 = kOneThird * atm.radial[2];
        sum_s0 += s0;
        if (grad != nullptr) {
          local_gi_x += s1 * nk.dx;
          local_gi_y += s1 * nk.dy;
          local_gi_z += s1 * nk.dz;
          local_gj_x += s2 * djk_x;
          local_gj_y += s2 * djk_y;
          local_gj_z += s2 * djk_z;
          atomic_add_f64(grad + 3u * k + 0u, -s1 * nk.dx - s2 * djk_x);
          atomic_add_f64(grad + 3u * k + 1u, -s1 * nk.dy - s2 * djk_y);
          atomic_add_f64(grad + 3u * k + 2u, -s1 * nk.dz - s2 * djk_z);
        }
        if (virial != nullptr) {
          local_vir[0] += s1 * nk.dx * nk.dx + s2 * djk_x * djk_x;
          local_vir[1] += s1 * nk.dx * nk.dy + s2 * djk_x * djk_y;
          local_vir[2] += s1 * nk.dx * nk.dz + s2 * djk_x * djk_z;
          local_vir[3] += s1 * nk.dy * nk.dy + s2 * djk_y * djk_y;
          local_vir[4] += s1 * nk.dy * nk.dz + s2 * djk_y * djk_z;
          local_vir[5] += s1 * nk.dz * nk.dz + s2 * djk_z * djk_z;
        }
        local_cn_i += kOneThird * (atm.coefficient[0] * cij.ci + atm.coefficient[1] * cik.ci);
        local_cn_j += kOneThird * (atm.coefficient[0] * cij.cj + atm.coefficient[2] * cjk.ci);
        atomic_add_f64(cn_adj + k,
                       kOneThird * (atm.coefficient[1] * cik.cj + atm.coefficient[2] * cjk.cj));
      }
    }
  }

  if (need_deriv) {
    warp_atomic_add_owner(valid, i, local_cn_i, cn_adj);
    if (valid && local_cn_j != 0.0) atomic_add_f64(cn_adj + j, local_cn_j);
    if (grad != nullptr) {
      const double gi_x = valid ? (local_gi_x + sum_s0 * nj.dx) : 0.0;
      const double gi_y = valid ? (local_gi_y + sum_s0 * nj.dy) : 0.0;
      const double gi_z = valid ? (local_gi_z + sum_s0 * nj.dz) : 0.0;
      warp_atomic_add_owner_vec3(valid, i, gi_x, gi_y, gi_z, grad);
      if (valid) {
        const double gj_x = local_gj_x - sum_s0 * nj.dx;
        const double gj_y = local_gj_y - sum_s0 * nj.dy;
        const double gj_z = local_gj_z - sum_s0 * nj.dz;
        if (gj_x != 0.0) atomic_add_f64(grad + 3u * j + 0u, gj_x);
        if (gj_y != 0.0) atomic_add_f64(grad + 3u * j + 1u, gj_y);
        if (gj_z != 0.0) atomic_add_f64(grad + 3u * j + 2u, gj_z);
      }
    }
    if (valid && virial != nullptr && sum_s0 != 0.0) {
      local_vir[0] += sum_s0 * nj.dx * nj.dx;
      local_vir[1] += sum_s0 * nj.dx * nj.dy;
      local_vir[2] += sum_s0 * nj.dx * nj.dz;
      local_vir[3] += sum_s0 * nj.dy * nj.dy;
      local_vir[4] += sum_s0 * nj.dy * nj.dz;
      local_vir[5] += sum_s0 * nj.dz * nj.dz;
    }
  }

  block_reduce_add_energy_virial6(local_e, local_vir, energy_out, need_deriv ? virial : nullptr);
}

__global__ void periodic_d4_cn_backprop_kernel(std::size_t nnz, const DevicePeriodicNeighbor* nbrs,
                                               const std::int32_t* z, D4Tables d4_tables,
                                               const double* cn_adj, double* grad, double* virial) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  bool active = idx < nnz;
  std::uint32_t i = 0u, j = 0u;
  double dx = 0.0, dy = 0.0, dz = 0.0, scale = 0.0;
  double local_vir[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  if (active) {
    const DevicePeriodicNeighbor nbr = nbrs[idx];
    const double adj = cn_adj[nbr.owner];
    if (adj == 0.0) {
      active = false;
    } else {
      i = nbr.owner;
      j = nbr.atom;
      dx = nbr.dx;
      dy = nbr.dy;
      dz = nbr.dz;
      double cv = 0.0;
      double dc = 0.0;
      d4_detail::cn_pair(static_cast<int>(i), static_cast<int>(j), z, d4_tables, nbr.r, cv, dc);
      double projected[1];
      ::generativeqc::generated::dispersion::radial_scatter(nbr.r, dc * adj, projected);
      scale = projected[0];
    }
  }
  accumulate_pair_grad_and_local_virial(active, i, j, dx, dy, dz, scale, grad, local_vir);
  block_reduce_add_energy_virial6(0.0, local_vir, nullptr, virial);
}

__global__ void periodic_d4_eeq_cn_backprop_kernel(std::size_t nnz,
                                                   const DevicePeriodicNeighbor* nbrs,
                                                   const std::int32_t* z, EEQTables eeq_tables,
                                                   const double* u_sol, const double* rhs_cn_slope,
                                                   double* grad, double* virial) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  bool active = idx < nnz;
  std::uint32_t i = 0u, j = 0u;
  double dx = 0.0, dy = 0.0, dz = 0.0, scale = 0.0;
  double local_vir[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  if (active) {
    const DevicePeriodicNeighbor nbr = nbrs[idx];
    const double u_slope = u_sol[nbr.owner] * rhs_cn_slope[nbr.owner];
    if (u_slope == 0.0) {
      active = false;
    } else {
      i = nbr.owner;
      j = nbr.atom;
      dx = nbr.dx;
      dy = nbr.dy;
      dz = nbr.dz;
      double count = 0.0;
      double dcount = 0.0;
      eeq_detail::eeq_cn_pair(eeq_tables.elements[z[i] - 1], eeq_tables.elements[z[j] - 1], nbr.r,
                              count, dcount);
      double projected[1];
      ::generativeqc::generated::dispersion::radial_scatter(nbr.r, u_slope * dcount, projected);
      scale = projected[0];
    }
  }
  accumulate_pair_grad_and_local_virial(active, i, j, dx, dy, dz, scale, grad, local_vir);
  block_reduce_add_energy_virial6(0.0, local_vir, nullptr, virial);
}

__global__ void periodic_d4_eeq_real_deriv_kernel(std::size_t nnz,
                                                  const DevicePeriodicNeighbor* nbrs,
                                                  const std::int32_t* z, EEQTables eeq_tables,
                                                  const double* u_sol, const double* q_sol,
                                                  double eta_ew, double* grad, double* virial) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const bool active = idx < nnz;
  std::uint32_t i = 0u, j = 0u;
  double dx = 0.0, dy = 0.0, dz = 0.0, scale = 0.0;
  double local_vir[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  if (active) {
    const DevicePeriodicNeighbor nbr = nbrs[idx];
    i = nbr.owner;
    j = nbr.atom;
    dx = nbr.dx;
    dy = nbr.dy;
    dz = nbr.dz;
    const double ri = eeq_tables.charge_elements[z[i] - 1].radius;
    const double rj = eeq_tables.charge_elements[z[j] - 1].radius;
    const double gamma = 1.0 / sqrt(ri * ri + rj * rj);
    const double er = eta_ew * nbr.r;
    const double gr = gamma * nbr.r;
    const double d_eta = -(erfc(er) + kTwoOverSqrtPi * er * exp(-er * er));
    const double d_gam = -(erfc(gr) + kTwoOverSqrtPi * gr * exp(-gr * gr));
    const double dA_over_r = (d_eta - d_gam) / (nbr.r2 * nbr.r);
    scale = -u_sol[i] * q_sol[j] * dA_over_r;
  }
  accumulate_pair_grad_and_local_virial(active, i, j, dx, dy, dz, scale, grad, local_vir);
  block_reduce_add_energy_virial6(0.0, local_vir, nullptr, virial);
}

__global__ void periodic_d4_eeq_recip_deriv_kernel(std::size_t ng, const DeviceRecipVec* gvecs,
                                                   std::size_t nat, const double* xyz,
                                                   const double* q_sol, const double* u_sol,
                                                   double vol, double inv_4eta2, double* grad,
                                                   double* virial) {
  const std::size_t g_idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const bool active = g_idx < ng;
  double local_vir[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  DeviceRecipVec gv{0.0, 0.0, 0.0, 0.0};
  double coeff = 0.0;
  double sq_re = 0.0;
  double sq_im = 0.0;
  double su_re = 0.0;
  double su_im = 0.0;
  if (active) {
    gv = gvecs[g_idx];
    // Factor 2 accounts for canonical half-space (+/-G inversion symmetry).
    coeff = (8.0 * kPi / vol) * exp(-gv.g2 * inv_4eta2) / gv.g2;
    for (std::size_t i = 0; i < nat; ++i) {
      const double gr =
          gv.gx * xyz[3u * i + 0u] + gv.gy * xyz[3u * i + 1u] + gv.gz * xyz[3u * i + 2u];
      double s = 0.0;
      double c = 0.0;
      sincos(gr, &s, &c);
      sq_re += q_sol[i] * c;
      sq_im += q_sol[i] * s;
      su_re += u_sol[i] * c;
      su_im += u_sol[i] * s;
    }
    if (virial != nullptr) {
      const double e_g = -coeff * (su_re * sq_re + su_im * sq_im);
      const double k_g = 2.0 * (1.0 / gv.g2 + inv_4eta2);
      const double e_k = e_g * k_g;
      local_vir[0] = -e_g + e_k * gv.gx * gv.gx;
      local_vir[1] = e_k * gv.gx * gv.gy;
      local_vir[2] = e_k * gv.gx * gv.gz;
      local_vir[3] = -e_g + e_k * gv.gy * gv.gy;
      local_vir[4] = e_k * gv.gy * gv.gz;
      local_vir[5] = -e_g + e_k * gv.gz * gv.gz;
    }
  }
  if (grad != nullptr) {
    // Keep warps converged over k = 0..nat-1 to warp-reduce per-atom gradients
    // across 32 G-vectors before atomicAdd (32x fewer global FP64 atomics).
    const unsigned lane = threadIdx.x & 31u;
    for (std::size_t k = 0; k < nat; ++k) {
      double gx = 0.0, gy = 0.0, gz = 0.0;
      if (active) {
        const double gr =
            gv.gx * xyz[3u * k + 0u] + gv.gy * xyz[3u * k + 1u] + gv.gz * xyz[3u * k + 2u];
        double s = 0.0;
        double c = 0.0;
        sincos(gr, &s, &c);
        const double dphi =
            q_sol[k] * (-su_re * s + su_im * c) + u_sol[k] * (-sq_re * s + sq_im * c);
        const double fac = -coeff * dphi;
        gx = fac * gv.gx;
        gy = fac * gv.gy;
        gz = fac * gv.gz;
      }
      gx = warp_reduce_sum(gx);
      gy = warp_reduce_sum(gy);
      gz = warp_reduce_sum(gz);
      if (lane == 0u) {
        if (gx != 0.0) atomic_add_f64(grad + 3u * k + 0u, gx);
        if (gy != 0.0) atomic_add_f64(grad + 3u * k + 1u, gy);
        if (gz != 0.0) atomic_add_f64(grad + 3u * k + 2u, gz);
      }
    }
  }
  if (virial != nullptr) {
    block_reduce_add_energy_virial6(0.0, local_vir, nullptr, virial);
  }
}

__global__ void periodic_d4_eeq_bg_virial_kernel(std::size_t nat, const double* u_sol,
                                                 double bg_const, double total_charge,
                                                 double* virial) {
  if (blockIdx.x != 0 || threadIdx.x != 0 || virial == nullptr || total_charge == 0.0) return;
  double sum_u = 0.0;
  for (std::size_t i = 0; i < nat; ++i) sum_u += u_sol[i];
  const double diag_bg = bg_const * sum_u * total_charge;
  virial[0] += diag_bg;
  virial[4] += diag_bg;
  virial[8] += diag_bg;
}

inline unsigned grid_blocks(std::size_t count) {
  return static_cast<unsigned>((count + kThreadsPerBlock - 1u) / kThreadsPerBlock);
}

bool check_cuda_status(cudaError_t st, const char* action, std::string& error) {
  if (st == cudaSuccess) return true;
  error = std::string(action) + ": " + cudaGetErrorString(st);
  return false;
}

bool evaluate_periodic_d3_cuda(const core::PeriodicCell& cell, const std::vector<std::int32_t>& z,
                               const std::vector<double>& xyz,
                               const methods::named_ks::Dispersion& disp, cudaStream_t stream,
                               bool compute_forces, bool compute_stress,
                               DispersionMemoryTracker& tracker, PeriodicDispersionResult& out,
                               std::string& error) {
  const std::size_t nat = z.size();
  const bool is_bj = (disp.kind == 1u);
  for (std::size_t i = 0; i < nat; ++i) {
    if (z[i] < 1 || z[i] > 86) {
      error = "periodic D3 CUDA supports elements Z = 1..86";
      return false;
    }
  }

  const double cn_cutoff = (disp.cn_cutoff > 0.0) ? disp.cn_cutoff : kDefaultPeriodicCnCutoff;
  const double pair_cutoff =
      (disp.pair_cutoff > 0.0) ? disp.pair_cutoff : kDefaultPeriodicPairCutoff;
  const double atm_cutoff = (disp.atm_cutoff > 0.0) ? disp.atm_cutoff : kDefaultPeriodicAtmCutoff;
  const double pair_switch = (disp.pair_cutoff > 0.0) ? disp.pair_switch_width : 0.0;
  const double atm_switch = (disp.atm_cutoff > 0.0) ? disp.atm_switch_width : 0.0;
  const double alpha6 = (disp.alp > 0.0) ? disp.alp : 14.0;
  const double alpha8 = alpha6 + 2.0;
  const bool need_deriv = compute_forces || compute_stress;

  // Upload immutable D3 element/pair/reference tables and atomic numbers.
  DeviceBuffer<std::int32_t> d_z;
  DeviceBuffer<d3_data::ElementData> d_elements;
  DeviceBuffer<d3_data::PairData> d_pairs;
  DeviceBuffer<double> d_ref_cn;
  DeviceBuffer<double> d_ref_c6;
  StreamSyncGuard table_sync(stream);
  if (!d_z.upload(z.data(), nat, stream, tracker, error) ||
      !d_elements.upload(d3_data::kElements.data(), d3_data::kElements.size(), stream, tracker,
                         error) ||
      !d_pairs.upload(d3_data::kPairs.data(), d3_data::kPairs.size(), stream, tracker, error) ||
      !d_ref_cn.upload(d3_data::kReferenceCn.data(), d3_data::kReferenceCn.size(), stream, tracker,
                       error) ||
      !d_ref_c6.upload(d3_data::kReferenceC6.data(), d3_data::kReferenceC6.size(), stream, tracker,
                       error)) {
    return false;
  }
  const D3Tables dev_tables{d_elements.get(), d_pairs.get(), d_ref_cn.get(), d_ref_c6.get()};

  DeviceBuffer<double> d_cn, d_weights, d_dweights, d_adjoints, d_energy, d_grad, d_virial;
  DeviceBuffer<int> d_fail;
  DeviceBuffer<DevicePeriodicNeighbor> d_cn_nbrs;
  StreamSyncGuard fn_sync(stream);
  if (!d_cn.allocate(nat, tracker, error) || !d_weights.allocate(7u * nat, tracker, error) ||
      !d_dweights.allocate(7u * nat, tracker, error) || !d_adjoints.allocate(nat, tracker, error) ||
      !d_energy.allocate(1u, tracker, error) || !d_fail.allocate(1u, tracker, error) ||
      !d_cn.zero(stream, error) || !d_adjoints.zero(stream, error) ||
      !d_energy.zero(stream, error) || !d_fail.zero(stream, error)) {
    return false;
  }
  if (compute_forces) {
    if (!d_grad.allocate(3u * nat, tracker, error) || !d_grad.zero(stream, error)) return false;
  }
  if (compute_stress) {
    if (!d_virial.allocate(9u, tracker, error) || !d_virial.zero(stream, error)) return false;
  }

  // 1. CN neighbors -> GPU CN & Gaussian weights.
  const bool reuse_cn_for_atm = (disp.s9 != 0.0 && cn_cutoff == atm_cutoff);
  std::vector<std::uint32_t> h_cn_offsets;
  std::vector<DevicePeriodicNeighbor> h_cn_nbrs;
  std::uint64_t h_cn_bytes = 0u;
  if (!build_csr_neighbors(cell, xyz, nat, cn_cutoff, tracker, h_cn_offsets, h_cn_nbrs, h_cn_bytes,
                           error)) {
    return false;
  }
  const std::uint64_t h_cn_off_bytes =
      static_cast<std::uint64_t>(h_cn_offsets.size()) * sizeof(std::uint32_t);
  if (!h_cn_nbrs.empty()) {
    StreamSyncGuard cn_sync(stream);
    if (!d_cn_nbrs.upload(h_cn_nbrs.data(), h_cn_nbrs.size(), stream, tracker, error)) return false;
    periodic_d3_cn_kernel<<<grid_blocks(h_cn_nbrs.size()), kThreadsPerBlock, 0, stream>>>(
        h_cn_nbrs.size(), d_cn_nbrs.get(), d_z.get(), dev_tables, d_cn.get());
    if (!check_cuda_status(cudaGetLastError(), "periodic D3 CN kernel", error) ||
        !check_cuda_status(cudaStreamSynchronize(stream), "periodic D3 CN sync", error)) {
      return false;
    }
    cn_sync.dismiss();
  }
  if (!need_deriv && !reuse_cn_for_atm) {
    d_cn_nbrs.reset();
  }
  h_cn_nbrs.clear();
  h_cn_nbrs.shrink_to_fit();
  if (reuse_cn_for_atm) {
    tracker.release(h_cn_bytes - h_cn_off_bytes);
  } else {
    h_cn_offsets.clear();
    h_cn_offsets.shrink_to_fit();
    tracker.release(h_cn_bytes);
  }

  periodic_d3_weights_kernel<<<grid_blocks(nat), kThreadsPerBlock, 0, stream>>>(
      nat, d_z.get(), d_cn.get(), dev_tables, d_weights.get(), d_dweights.get(), d_fail.get());
  if (!check_cuda_status(cudaGetLastError(), "periodic D3 weights kernel", error)) return false;

  // 2. Two-body lattice sum on GPU.
  {
    std::vector<std::uint32_t> h_pair_offsets;
    std::vector<DevicePeriodicNeighbor> h_pair_nbrs;
    std::uint64_t h_pair_bytes = 0u;
    if (!build_csr_neighbors(cell, xyz, nat, pair_cutoff, tracker, h_pair_offsets, h_pair_nbrs,
                             h_pair_bytes, error)) {
      return false;
    }
    if (!h_pair_nbrs.empty()) {
      DeviceBuffer<DevicePeriodicNeighbor> d_pair_nbrs;
      StreamSyncGuard pair_sync(stream);
      if (!d_pair_nbrs.upload(h_pair_nbrs.data(), h_pair_nbrs.size(), stream, tracker, error)) {
        return false;
      }
      periodic_d3_pair_kernel<<<grid_blocks(h_pair_nbrs.size()), kThreadsPerBlock, 0, stream>>>(
          h_pair_nbrs.size(), d_pair_nbrs.get(), d_z.get(), dev_tables, d_weights.get(),
          d_dweights.get(), is_bj, disp.s6, disp.s8, disp.a1, disp.a2, disp.rs6, disp.rs8, alpha6,
          alpha8, pair_cutoff, pair_switch, need_deriv, d_energy.get(), d_adjoints.get(),
          compute_forces ? d_grad.get() : nullptr, compute_stress ? d_virial.get() : nullptr,
          d_fail.get());
      if (!check_cuda_status(cudaGetLastError(), "periodic D3 pair kernel", error) ||
          !check_cuda_status(cudaStreamSynchronize(stream), "periodic D3 pair sync", error)) {
        return false;
      }
      pair_sync.dismiss();
    }
    h_pair_offsets.clear();
    h_pair_offsets.shrink_to_fit();
    h_pair_nbrs.clear();
    h_pair_nbrs.shrink_to_fit();
    tracker.release(h_pair_bytes);
  }

  // 3. Optional three-body ATM sum on GPU.
  if (disp.s9 != 0.0) {
    if (reuse_cn_for_atm) {
      if (d_cn_nbrs.size() > 0u) {
        DeviceBuffer<std::uint32_t> d_atm_offsets;
        StreamSyncGuard atm_sync(stream);
        if (!d_atm_offsets.upload(h_cn_offsets.data(), h_cn_offsets.size(), stream, tracker,
                                  error)) {
          return false;
        }
        periodic_d3_atm_kernel<<<grid_blocks(d_cn_nbrs.size()), kThreadsPerBlock, 0, stream>>>(
            d_cn_nbrs.size(), d_atm_offsets.get(), d_cn_nbrs.get(), d_z.get(), dev_tables,
            d_weights.get(), d_dweights.get(), disp.s9, atm_cutoff, atm_switch, need_deriv,
            d_energy.get(), d_adjoints.get(), compute_forces ? d_grad.get() : nullptr,
            compute_stress ? d_virial.get() : nullptr);
        if (!check_cuda_status(cudaGetLastError(), "periodic D3 ATM kernel", error) ||
            !check_cuda_status(cudaStreamSynchronize(stream), "periodic D3 ATM sync", error)) {
          return false;
        }
        atm_sync.dismiss();
      }
      if (!need_deriv) d_cn_nbrs.reset();
      h_cn_offsets.clear();
      h_cn_offsets.shrink_to_fit();
      tracker.release(h_cn_off_bytes);
    } else {
      std::vector<std::uint32_t> h_atm_offsets;
      std::vector<DevicePeriodicNeighbor> h_atm_nbrs;
      std::uint64_t h_atm_bytes = 0u;
      if (!build_csr_neighbors(cell, xyz, nat, atm_cutoff, tracker, h_atm_offsets, h_atm_nbrs,
                               h_atm_bytes, error)) {
        return false;
      }
      if (!h_atm_nbrs.empty()) {
        DeviceBuffer<std::uint32_t> d_atm_offsets;
        DeviceBuffer<DevicePeriodicNeighbor> d_atm_nbrs;
        StreamSyncGuard atm_sync(stream);
        if (!d_atm_offsets.upload(h_atm_offsets.data(), h_atm_offsets.size(), stream, tracker,
                                  error) ||
            !d_atm_nbrs.upload(h_atm_nbrs.data(), h_atm_nbrs.size(), stream, tracker, error)) {
          return false;
        }
        periodic_d3_atm_kernel<<<grid_blocks(h_atm_nbrs.size()), kThreadsPerBlock, 0, stream>>>(
            h_atm_nbrs.size(), d_atm_offsets.get(), d_atm_nbrs.get(), d_z.get(), dev_tables,
            d_weights.get(), d_dweights.get(), disp.s9, atm_cutoff, atm_switch, need_deriv,
            d_energy.get(), d_adjoints.get(), compute_forces ? d_grad.get() : nullptr,
            compute_stress ? d_virial.get() : nullptr);
        if (!check_cuda_status(cudaGetLastError(), "periodic D3 ATM kernel", error) ||
            !check_cuda_status(cudaStreamSynchronize(stream), "periodic D3 ATM sync", error)) {
          return false;
        }
        atm_sync.dismiss();
      }
      h_atm_offsets.clear();
      h_atm_offsets.shrink_to_fit();
      h_atm_nbrs.clear();
      h_atm_nbrs.shrink_to_fit();
      tracker.release(h_atm_bytes);
    }
  }

  // 4. Backpropagate CN adjoints into forces and virial on GPU.
  if (need_deriv && d_cn_nbrs.size() > 0u) {
    periodic_d3_cn_backprop_kernel<<<grid_blocks(d_cn_nbrs.size()), kThreadsPerBlock, 0, stream>>>(
        d_cn_nbrs.size(), d_cn_nbrs.get(), d_z.get(), dev_tables, d_adjoints.get(),
        compute_forces ? d_grad.get() : nullptr, compute_stress ? d_virial.get() : nullptr);
    if (!check_cuda_status(cudaGetLastError(), "periodic D3 CN backprop kernel", error)) {
      return false;
    }
  }

  double total_energy = 0.0;
  int fail_code = 0;
  std::vector<double> grad(compute_forces ? 3u * nat : 0u, 0.0);
  std::array<double, 9> virial{};
  {
    StreamSyncGuard dl_sync(stream);
    if (!d_energy.download(&total_energy, 1u, stream, error) ||
        !d_fail.download(&fail_code, 1u, stream, error) ||
        (compute_forces && !d_grad.download(grad.data(), 3u * nat, stream, error)) ||
        (compute_stress && !d_virial.download(virial.data(), 9u, stream, error)) ||
        !check_cuda_status(cudaStreamSynchronize(stream), "periodic D3 finalize sync", error)) {
      return false;
    }
    dl_sync.dismiss();
  }
  fn_sync.dismiss();
  table_sync.dismiss();
  if (fail_code != 0) {
    error = (fail_code == 1)   ? "periodic D3 CUDA weight preparation failed"
            : (fail_code == 2) ? "periodic D3 CUDA encountered non-finite C6 coefficient"
                               : "periodic D3 CUDA invalid damping parameters";
    return false;
  }
  if (!std::isfinite(total_energy)) {
    error = "periodic D3 CUDA produced non-finite energy";
    return false;
  }
  finalize_result(total_energy, cell.volume(), nat, compute_forces, compute_stress, grad, virial,
                  out);
  return true;
}

bool evaluate_periodic_d4_eeq_cuda(const core::PeriodicCell& cell,
                                   const std::vector<std::int32_t>& z,
                                   const std::vector<double>& xyz, double total_charge,
                                   const methods::named_ks::Dispersion& disp, cudaStream_t stream,
                                   bool compute_forces, bool compute_stress,
                                   DispersionMemoryTracker& tracker, PeriodicDispersionResult& out,
                                   std::string& error) {
  if (disp.composite_profile != 0u) {
    error = "periodic composite D4+gCP profiles are not yet admitted";
    return false;
  }
  const std::size_t nat = z.size();
  const auto host_eeq_tables = eeq2019_host_tables();
  const auto host_d4_tables = eeq_d4_host_tables(D4EEQProfile::standard);
  for (std::size_t i = 0; i < nat; ++i) {
    if (z[i] < 1 || z[i] > static_cast<int>(kD4TableElementCount)) {
      error = "periodic D4-EEQ CUDA supports elements Z = 1..86";
      return false;
    }
  }

  D4Parameters p{};
  p.reference_model = D4ReferenceModel::eeq;
  p.s6 = disp.s6;
  p.s8 = disp.s8;
  p.s9 = disp.s9;
  p.a1 = disp.a1;
  p.a2 = disp.a2;
  p.cn_cutoff = (disp.cn_cutoff > 0.0) ? disp.cn_cutoff : kDefaultPeriodicCnCutoff;
  p.pair_cutoff = (disp.pair_cutoff > 0.0) ? disp.pair_cutoff : kDefaultPeriodicPairCutoff;
  p.atm_cutoff = (disp.atm_cutoff > 0.0) ? disp.atm_cutoff : kDefaultPeriodicAtmCutoff;
  p.ga = (disp.ga > 0.0) ? disp.ga : 3.0;
  p.gc = (disp.gc > 0.0) ? disp.gc : 2.0;
  const double charge_cn_cutoff =
      (disp.charge_cn_cutoff > 0.0) ? disp.charge_cn_cutoff : kEEQCutoff;

  const bool need_deriv = compute_forces || compute_stress;
  const std::size_t m_sz = nat + 1u;
  if (m_sz > static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
      m_sz > std::numeric_limits<std::size_t>::max() / m_sz) {
    error = "periodic D4-EEQ CUDA matrix dimensions overflowed";
    return false;
  }
  const int m = static_cast<int>(m_sz);

  // Upload immutable D4/EEQ tables, atomic numbers, and atom coordinates.
  DeviceBuffer<std::int32_t> d_z;
  DeviceBuffer<double> d_xyz;
  DeviceBuffer<data::D4ElementData> d_elements;
  DeviceBuffer<data::D4ReferenceData> d_references;
  DeviceBuffer<double> d_ref_c6;
  DeviceBuffer<D4EEQChargeElementData> d_charge_elements;
  StreamSyncGuard table_sync(stream);
  if (!d_z.upload(z.data(), nat, stream, tracker, error) ||
      !d_xyz.upload(xyz.data(), 3u * nat, stream, tracker, error) ||
      !d_elements.upload(host_d4_tables.elements, host_d4_tables.element_count, stream, tracker,
                         error) ||
      !d_references.upload(host_d4_tables.references, host_d4_tables.reference_count, stream,
                           tracker, error) ||
      !d_ref_c6.upload(host_d4_tables.reference_c6, host_d4_tables.reference_c6_count, stream,
                       tracker, error) ||
      !d_charge_elements.upload(host_eeq_tables.charge_elements, host_eeq_tables.element_count,
                                stream, tracker, error)) {
    return false;
  }
  const EEQTables dev_eeq_tables{d_elements.get(), d_charge_elements.get(),
                                 host_eeq_tables.element_count};
  D4Tables dev_d4_tables = host_d4_tables;
  dev_d4_tables.elements = d_elements.get();
  dev_d4_tables.references = d_references.get();
  dev_d4_tables.reference_c6 = d_ref_c6.get();

  DeviceBuffer<double> d_eeq_raw_cn, d_a_mat, d_q_sol, d_rhs_cn_slope, d_u_sol;
  DeviceBuffer<int> d_pivots, d_fail;
  DeviceBuffer<double> d_d4_cn, d_w, d_wc, d_wq, d_cn_adj, d_q_adj, d_energy, d_grad, d_virial;
  DeviceBuffer<DevicePeriodicNeighbor> d_eeq_cn_nbrs, d_ewald_nbrs, d_d4_cn_nbrs;
  DeviceBuffer<DeviceRecipVec> d_gvecs;
  StreamSyncGuard fn_sync(stream);
  if (!d_eeq_raw_cn.allocate(nat, tracker, error) ||
      !d_a_mat.allocate(m_sz * m_sz, tracker, error) || !d_q_sol.allocate(m_sz, tracker, error) ||
      !d_rhs_cn_slope.allocate(nat, tracker, error) || !d_pivots.allocate(m_sz, tracker, error) ||
      !d_fail.allocate(1u, tracker, error) || !d_d4_cn.allocate(nat, tracker, error) ||
      !d_w.allocate(7u * nat, tracker, error) || !d_wc.allocate(7u * nat, tracker, error) ||
      !d_wq.allocate(7u * nat, tracker, error) || !d_cn_adj.allocate(nat, tracker, error) ||
      !d_q_adj.allocate(nat, tracker, error) || !d_energy.allocate(1u, tracker, error) ||
      !d_eeq_raw_cn.zero(stream, error) || !d_fail.zero(stream, error) ||
      !d_d4_cn.zero(stream, error) || !d_cn_adj.zero(stream, error) ||
      !d_q_adj.zero(stream, error) || !d_energy.zero(stream, error)) {
    return false;
  }
  if (need_deriv) {
    if (!d_u_sol.allocate(m_sz, tracker, error) || !d_u_sol.zero(stream, error)) return false;
  }
  if (compute_forces) {
    if (!d_grad.allocate(3u * nat, tracker, error) || !d_grad.zero(stream, error)) return false;
  }
  if (compute_stress) {
    if (!d_virial.allocate(9u, tracker, error) || !d_virial.zero(stream, error)) return false;
  }

  // 1. Periodic EEQ2019 charges via 3-D Ewald summation on GPU.
  std::vector<std::uint32_t> h_eeq_cn_offsets;
  std::vector<DevicePeriodicNeighbor> h_eeq_cn_nbrs;
  std::uint64_t h_eeq_cn_bytes = 0u;
  if (!build_csr_neighbors(cell, xyz, nat, charge_cn_cutoff, tracker, h_eeq_cn_offsets,
                           h_eeq_cn_nbrs, h_eeq_cn_bytes, error)) {
    return false;
  }
  if (!h_eeq_cn_nbrs.empty()) {
    StreamSyncGuard eeq_cn_sync(stream);
    if (!d_eeq_cn_nbrs.upload(h_eeq_cn_nbrs.data(), h_eeq_cn_nbrs.size(), stream, tracker, error)) {
      return false;
    }
    periodic_d4_eeq_cn_kernel<<<grid_blocks(h_eeq_cn_nbrs.size()), kThreadsPerBlock, 0, stream>>>(
        h_eeq_cn_nbrs.size(), d_eeq_cn_nbrs.get(), d_z.get(), dev_eeq_tables, d_eeq_raw_cn.get());
    if (!check_cuda_status(cudaGetLastError(), "periodic D4 EEQ CN kernel", error) ||
        !check_cuda_status(cudaStreamSynchronize(stream), "periodic D4 EEQ CN sync", error)) {
      return false;
    }
    eeq_cn_sync.dismiss();
  }
  if (!need_deriv) d_eeq_cn_nbrs.reset();
  h_eeq_cn_offsets.clear();
  h_eeq_cn_offsets.shrink_to_fit();
  h_eeq_cn_nbrs.clear();
  h_eeq_cn_nbrs.shrink_to_fit();
  tracker.release(h_eeq_cn_bytes);

  const double vol = cell.volume();
  const double eta_ew = std::clamp(std::sqrt(kPi) / std::cbrt(vol), 0.1, 1.5);
  const double inv_4eta2 = 1.0 / (4.0 * eta_ew * eta_ew);
  double min_gamma = std::numeric_limits<double>::infinity();
  for (std::size_t i = 0; i < nat; ++i) {
    const double rad = host_eeq_tables.charge_elements[z[i] - 1].radius;
    const double gii = 1.0 / std::sqrt(2.0 * rad * rad);
    min_gamma = std::min(min_gamma, gii);
  }
  const double real_kappa = std::min(eta_ew, min_gamma);
  const double ewald_r_cut = 6.0 / real_kappa;
  const double ewald_g_cut = 2.0 * eta_ew * 6.0;
  const double bg_const = -kPi / (vol * eta_ew * eta_ew);

  periodic_d4_eeq_init_kernel<<<grid_blocks(m_sz), kThreadsPerBlock, 0, stream>>>(
      nat, d_z.get(), d_eeq_raw_cn.get(), dev_eeq_tables, eta_ew, bg_const, total_charge,
      d_a_mat.get(), d_q_sol.get(), d_rhs_cn_slope.get());
  if (!check_cuda_status(cudaGetLastError(), "periodic D4 EEQ init kernel", error)) return false;

  std::vector<std::uint32_t> h_ewald_offsets;
  std::vector<DevicePeriodicNeighbor> h_ewald_nbrs;
  std::uint64_t h_ewald_bytes = 0u;
  if (!build_csr_neighbors(cell, xyz, nat, ewald_r_cut, tracker, h_ewald_offsets, h_ewald_nbrs,
                           h_ewald_bytes, error)) {
    return false;
  }
  if (!h_ewald_nbrs.empty()) {
    StreamSyncGuard ewald_sync(stream);
    if (!d_ewald_nbrs.upload(h_ewald_nbrs.data(), h_ewald_nbrs.size(), stream, tracker, error)) {
      return false;
    }
    periodic_d4_eeq_real_kernel<<<grid_blocks(h_ewald_nbrs.size()), kThreadsPerBlock, 0, stream>>>(
        h_ewald_nbrs.size(), d_ewald_nbrs.get(), d_z.get(), dev_eeq_tables, m_sz, eta_ew,
        d_a_mat.get());
    if (!check_cuda_status(cudaGetLastError(), "periodic D4 EEQ real kernel", error) ||
        !check_cuda_status(cudaStreamSynchronize(stream), "periodic D4 EEQ real sync", error)) {
      return false;
    }
    ewald_sync.dismiss();
  }
  if (!need_deriv) d_ewald_nbrs.reset();
  h_ewald_offsets.clear();
  h_ewald_offsets.shrink_to_fit();
  h_ewald_nbrs.clear();
  h_ewald_nbrs.shrink_to_fit();
  tracker.release(h_ewald_bytes);

  std::vector<DeviceRecipVec> h_gvecs;
  std::uint64_t h_gvecs_bytes = 0u;
  if (!build_recip_vectors(cell, ewald_g_cut, tracker, h_gvecs, h_gvecs_bytes)) return false;
  if (!h_gvecs.empty()) {
    StreamSyncGuard recip_sync(stream);
    if (!d_gvecs.upload(h_gvecs.data(), h_gvecs.size(), stream, tracker, error)) return false;
    const dim3 pair_block(16u, 16u);
    const dim3 pair_grid(static_cast<unsigned>((nat + 15u) / 16u),
                         static_cast<unsigned>((nat + 15u) / 16u));
    // Bound the trig tile workspace to <= 4 MiB and strictly within any remaining memory budget.
    constexpr std::uint64_t kTargetRecipTileBytes = 4u * 1024u * 1024u;
    const std::uint64_t per_g_bytes =
        2u * static_cast<std::uint64_t>(nat) * static_cast<std::uint64_t>(sizeof(double));
    const std::uint64_t avail_bytes = std::min(tracker.remaining_bytes(), kTargetRecipTileBytes);
    const std::size_t g_tile =
        (per_g_bytes > 0u)
            ? std::min<std::size_t>(h_gvecs.size(),
                                    static_cast<std::size_t>(avail_bytes / per_g_bytes))
            : 0u;
    if (g_tile >= 1u) {
      DeviceBuffer<double> d_cs;
      StreamSyncGuard cs_sync(stream);
      if (!d_cs.allocate(2u * g_tile * nat, tracker, error)) return false;
      for (std::size_t g_off = 0; g_off < h_gvecs.size(); g_off += g_tile) {
        const std::size_t tile_len = std::min(g_tile, h_gvecs.size() - g_off);
        double* d_cos = d_cs.get();
        double* d_sin = d_cs.get() + tile_len * nat;
        periodic_d4_eeq_recip_cs_kernel<<<grid_blocks(tile_len * nat), kThreadsPerBlock, 0,
                                          stream>>>(tile_len, g_off, d_gvecs.get(), nat,
                                                    d_xyz.get(), vol, inv_4eta2, d_cos, d_sin);
        if (!check_cuda_status(cudaGetLastError(), "periodic D4 EEQ recip cs kernel", error)) {
          return false;
        }
        periodic_d4_eeq_recip_accum_kernel<<<pair_grid, pair_block, 0, stream>>>(
            tile_len, nat, m_sz, d_cos, d_sin, d_a_mat.get());
        if (!check_cuda_status(cudaGetLastError(), "periodic D4 EEQ recip accum kernel", error)) {
          return false;
        }
      }
      if (!check_cuda_status(cudaStreamSynchronize(stream), "periodic D4 EEQ recip sync", error)) {
        return false;
      }
      cs_sync.dismiss();
    } else {
      periodic_d4_eeq_recip_direct_kernel<<<pair_grid, pair_block, 0, stream>>>(
          h_gvecs.size(), d_gvecs.get(), nat, m_sz, d_xyz.get(), vol, inv_4eta2, d_a_mat.get());
      if (!check_cuda_status(cudaGetLastError(), "periodic D4 EEQ recip direct kernel", error) ||
          !check_cuda_status(cudaStreamSynchronize(stream), "periodic D4 EEQ recip sync", error)) {
        return false;
      }
    }
    recip_sync.dismiss();
  }
  if (!need_deriv) d_gvecs.reset();
  h_gvecs.clear();
  h_gvecs.shrink_to_fit();
  tracker.release(h_gvecs_bytes);

  periodic_d4_eeq_lu_solve_kernel<<<1, kThreadsPerBlock, 0, stream>>>(
      m, d_a_mat.get(), d_pivots.get(), d_q_sol.get(), true, d_fail.get());
  if (!check_cuda_status(cudaGetLastError(), "periodic D4 EEQ LU solve kernel", error)) {
    return false;
  }

  // 2. Periodic D4 coordination numbers & weights on GPU.
  const bool reuse_d4_cn_for_atm = (p.s9 != 0.0 && p.cn_cutoff == p.atm_cutoff);
  std::vector<std::uint32_t> h_d4_cn_offsets;
  std::vector<DevicePeriodicNeighbor> h_d4_cn_nbrs;
  std::uint64_t h_d4_cn_bytes = 0u;
  if (!build_csr_neighbors(cell, xyz, nat, p.cn_cutoff, tracker, h_d4_cn_offsets, h_d4_cn_nbrs,
                           h_d4_cn_bytes, error)) {
    return false;
  }
  const std::uint64_t h_d4_cn_off_bytes =
      static_cast<std::uint64_t>(h_d4_cn_offsets.size()) * sizeof(std::uint32_t);
  if (!h_d4_cn_nbrs.empty()) {
    StreamSyncGuard d4_cn_sync(stream);
    if (!d_d4_cn_nbrs.upload(h_d4_cn_nbrs.data(), h_d4_cn_nbrs.size(), stream, tracker, error)) {
      return false;
    }
    periodic_d4_cn_kernel<<<grid_blocks(h_d4_cn_nbrs.size()), kThreadsPerBlock, 0, stream>>>(
        h_d4_cn_nbrs.size(), d_d4_cn_nbrs.get(), d_z.get(), dev_d4_tables, d_d4_cn.get());
    if (!check_cuda_status(cudaGetLastError(), "periodic D4 CN kernel", error) ||
        !check_cuda_status(cudaStreamSynchronize(stream), "periodic D4 CN sync", error)) {
      return false;
    }
    d4_cn_sync.dismiss();
  }
  if (!need_deriv && !reuse_d4_cn_for_atm) d_d4_cn_nbrs.reset();
  h_d4_cn_nbrs.clear();
  h_d4_cn_nbrs.shrink_to_fit();
  if (reuse_d4_cn_for_atm) {
    tracker.release(h_d4_cn_bytes - h_d4_cn_off_bytes);
  } else {
    h_d4_cn_offsets.clear();
    h_d4_cn_offsets.shrink_to_fit();
    tracker.release(h_d4_cn_bytes);
  }

  periodic_d4_weights_kernel<<<grid_blocks(nat), kThreadsPerBlock, 0, stream>>>(
      nat, d_z.get(), d_d4_cn.get(), d_q_sol.get(), false, p, dev_d4_tables, d_w.get(), d_wc.get(),
      d_wq.get());
  if (!check_cuda_status(cudaGetLastError(), "periodic D4 weights kernel", error)) return false;

  // 3. Periodic D4 two-body lattice sum on GPU.
  {
    std::vector<std::uint32_t> h_pair_offsets;
    std::vector<DevicePeriodicNeighbor> h_pair_nbrs;
    std::uint64_t h_pair_bytes = 0u;
    if (!build_csr_neighbors(cell, xyz, nat, p.pair_cutoff, tracker, h_pair_offsets, h_pair_nbrs,
                             h_pair_bytes, error)) {
      return false;
    }
    if (!h_pair_nbrs.empty()) {
      DeviceBuffer<DevicePeriodicNeighbor> d_pair_nbrs;
      StreamSyncGuard pair_sync(stream);
      if (!d_pair_nbrs.upload(h_pair_nbrs.data(), h_pair_nbrs.size(), stream, tracker, error)) {
        return false;
      }
      periodic_d4_pair_kernel<<<grid_blocks(h_pair_nbrs.size()), kThreadsPerBlock, 0, stream>>>(
          h_pair_nbrs.size(), d_pair_nbrs.get(), d_z.get(), dev_d4_tables, d_w.get(), d_wc.get(),
          d_wq.get(), p, need_deriv, d_energy.get(), d_q_adj.get(), d_cn_adj.get(),
          compute_forces ? d_grad.get() : nullptr, compute_stress ? d_virial.get() : nullptr);
      if (!check_cuda_status(cudaGetLastError(), "periodic D4 pair kernel", error) ||
          !check_cuda_status(cudaStreamSynchronize(stream), "periodic D4 pair sync", error)) {
        return false;
      }
      pair_sync.dismiss();
    }
    h_pair_offsets.clear();
    h_pair_offsets.shrink_to_fit();
    h_pair_nbrs.clear();
    h_pair_nbrs.shrink_to_fit();
    tracker.release(h_pair_bytes);
  }

  // 4. Periodic D4 zero-charge ATM three-body sum on GPU.
  if (p.s9 != 0.0) {
    if (reuse_d4_cn_for_atm) {
      if (d_d4_cn_nbrs.size() > 0u) {
        DeviceBuffer<double> d_w0, d_wc0, d_wq0;
        DeviceBuffer<std::uint32_t> d_atm_offsets;
        StreamSyncGuard atm_sync(stream);
        if (!d_w0.allocate(7u * nat, tracker, error) || !d_wc0.allocate(7u * nat, tracker, error) ||
            !d_wq0.allocate(7u * nat, tracker, error)) {
          return false;
        }
        periodic_d4_weights_kernel<<<grid_blocks(nat), kThreadsPerBlock, 0, stream>>>(
            nat, d_z.get(), d_d4_cn.get(), nullptr, true, p, dev_d4_tables, d_w0.get(), d_wc0.get(),
            d_wq0.get());
        if (!check_cuda_status(cudaGetLastError(), "periodic D4 ATM weights kernel", error)) {
          return false;
        }
        if (!d_atm_offsets.upload(h_d4_cn_offsets.data(), h_d4_cn_offsets.size(), stream, tracker,
                                  error)) {
          return false;
        }
        periodic_d4_atm_kernel<<<grid_blocks(d_d4_cn_nbrs.size()), kThreadsPerBlock, 0, stream>>>(
            d_d4_cn_nbrs.size(), d_atm_offsets.get(), d_d4_cn_nbrs.get(), d_z.get(), dev_d4_tables,
            d_w0.get(), d_wc0.get(), d_wq0.get(), p, need_deriv, d_energy.get(), d_cn_adj.get(),
            compute_forces ? d_grad.get() : nullptr, compute_stress ? d_virial.get() : nullptr);
        if (!check_cuda_status(cudaGetLastError(), "periodic D4 ATM kernel", error) ||
            !check_cuda_status(cudaStreamSynchronize(stream), "periodic D4 ATM sync", error)) {
          return false;
        }
        atm_sync.dismiss();
      }
      if (!need_deriv) d_d4_cn_nbrs.reset();
      h_d4_cn_offsets.clear();
      h_d4_cn_offsets.shrink_to_fit();
      tracker.release(h_d4_cn_off_bytes);
    } else {
      std::vector<std::uint32_t> h_atm_offsets;
      std::vector<DevicePeriodicNeighbor> h_atm_nbrs;
      std::uint64_t h_atm_bytes = 0u;
      if (!build_csr_neighbors(cell, xyz, nat, p.atm_cutoff, tracker, h_atm_offsets, h_atm_nbrs,
                               h_atm_bytes, error)) {
        return false;
      }
      if (!h_atm_nbrs.empty()) {
        DeviceBuffer<double> d_w0, d_wc0, d_wq0;
        DeviceBuffer<std::uint32_t> d_atm_offsets;
        DeviceBuffer<DevicePeriodicNeighbor> d_atm_nbrs;
        StreamSyncGuard atm_sync(stream);
        if (!d_w0.allocate(7u * nat, tracker, error) || !d_wc0.allocate(7u * nat, tracker, error) ||
            !d_wq0.allocate(7u * nat, tracker, error)) {
          return false;
        }
        periodic_d4_weights_kernel<<<grid_blocks(nat), kThreadsPerBlock, 0, stream>>>(
            nat, d_z.get(), d_d4_cn.get(), nullptr, true, p, dev_d4_tables, d_w0.get(), d_wc0.get(),
            d_wq0.get());
        if (!check_cuda_status(cudaGetLastError(), "periodic D4 ATM weights kernel", error)) {
          return false;
        }
        if (!d_atm_offsets.upload(h_atm_offsets.data(), h_atm_offsets.size(), stream, tracker,
                                  error) ||
            !d_atm_nbrs.upload(h_atm_nbrs.data(), h_atm_nbrs.size(), stream, tracker, error)) {
          return false;
        }
        periodic_d4_atm_kernel<<<grid_blocks(h_atm_nbrs.size()), kThreadsPerBlock, 0, stream>>>(
            h_atm_nbrs.size(), d_atm_offsets.get(), d_atm_nbrs.get(), d_z.get(), dev_d4_tables,
            d_w0.get(), d_wc0.get(), d_wq0.get(), p, need_deriv, d_energy.get(), d_cn_adj.get(),
            compute_forces ? d_grad.get() : nullptr, compute_stress ? d_virial.get() : nullptr);
        if (!check_cuda_status(cudaGetLastError(), "periodic D4 ATM kernel", error) ||
            !check_cuda_status(cudaStreamSynchronize(stream), "periodic D4 ATM sync", error)) {
          return false;
        }
        atm_sync.dismiss();
      }
      h_atm_offsets.clear();
      h_atm_offsets.shrink_to_fit();
      h_atm_nbrs.clear();
      h_atm_nbrs.shrink_to_fit();
      tracker.release(h_atm_bytes);
    }
  }

  // 5. Backpropagate D4 CN and EEQ charge-response adjoints on GPU.
  if (need_deriv) {
    if (d_d4_cn_nbrs.size() > 0u) {
      periodic_d4_cn_backprop_kernel<<<grid_blocks(d_d4_cn_nbrs.size()), kThreadsPerBlock, 0,
                                       stream>>>(
          d_d4_cn_nbrs.size(), d_d4_cn_nbrs.get(), d_z.get(), dev_d4_tables, d_cn_adj.get(),
          compute_forces ? d_grad.get() : nullptr, compute_stress ? d_virial.get() : nullptr);
      if (!check_cuda_status(cudaGetLastError(), "periodic D4 CN backprop kernel", error)) {
        return false;
      }
    }
    // Copy q_adj[0..nat-1] into u_sol[0..nat-1] (u_sol[nat] is already 0) and solve A^T u = q_adj.
    if (!check_cuda_status(cudaMemcpyAsync(d_u_sol.get(), d_q_adj.get(), nat * sizeof(double),
                                           cudaMemcpyDeviceToDevice, stream),
                           "periodic D4 adjoint copy", error)) {
      return false;
    }
    periodic_d4_eeq_lu_solve_kernel<<<1, 1, 0, stream>>>(m, d_a_mat.get(), d_pivots.get(),
                                                         d_u_sol.get(), false, d_fail.get());
    if (!check_cuda_status(cudaGetLastError(), "periodic D4 EEQ adjoint solve kernel", error)) {
      return false;
    }
    if (d_eeq_cn_nbrs.size() > 0u) {
      periodic_d4_eeq_cn_backprop_kernel<<<grid_blocks(d_eeq_cn_nbrs.size()), kThreadsPerBlock, 0,
                                           stream>>>(
          d_eeq_cn_nbrs.size(), d_eeq_cn_nbrs.get(), d_z.get(), dev_eeq_tables, d_u_sol.get(),
          d_rhs_cn_slope.get(), compute_forces ? d_grad.get() : nullptr,
          compute_stress ? d_virial.get() : nullptr);
      if (!check_cuda_status(cudaGetLastError(), "periodic D4 EEQ CN backprop kernel", error)) {
        return false;
      }
    }
    if (d_ewald_nbrs.size() > 0u) {
      periodic_d4_eeq_real_deriv_kernel<<<grid_blocks(d_ewald_nbrs.size()), kThreadsPerBlock, 0,
                                          stream>>>(
          d_ewald_nbrs.size(), d_ewald_nbrs.get(), d_z.get(), dev_eeq_tables, d_u_sol.get(),
          d_q_sol.get(), eta_ew, compute_forces ? d_grad.get() : nullptr,
          compute_stress ? d_virial.get() : nullptr);
      if (!check_cuda_status(cudaGetLastError(), "periodic D4 EEQ real deriv kernel", error)) {
        return false;
      }
    }
    if (d_gvecs.size() > 0u) {
      periodic_d4_eeq_recip_deriv_kernel<<<grid_blocks(d_gvecs.size()), kThreadsPerBlock, 0,
                                           stream>>>(
          d_gvecs.size(), d_gvecs.get(), nat, d_xyz.get(), d_q_sol.get(), d_u_sol.get(), vol,
          inv_4eta2, compute_forces ? d_grad.get() : nullptr,
          compute_stress ? d_virial.get() : nullptr);
      if (!check_cuda_status(cudaGetLastError(), "periodic D4 EEQ recip deriv kernel", error)) {
        return false;
      }
    }
    if (compute_stress && total_charge != 0.0) {
      periodic_d4_eeq_bg_virial_kernel<<<1, 1, 0, stream>>>(nat, d_u_sol.get(), bg_const,
                                                            total_charge, d_virial.get());
      if (!check_cuda_status(cudaGetLastError(), "periodic D4 EEQ bg virial kernel", error)) {
        return false;
      }
    }
  }

  double total_energy = 0.0;
  int fail_code = 0;
  std::vector<double> grad(compute_forces ? 3u * nat : 0u, 0.0);
  std::array<double, 9> virial{};
  {
    StreamSyncGuard dl_sync(stream);
    if (!d_energy.download(&total_energy, 1u, stream, error) ||
        !d_fail.download(&fail_code, 1u, stream, error) ||
        (compute_forces && !d_grad.download(grad.data(), 3u * nat, stream, error)) ||
        (compute_stress && !d_virial.download(virial.data(), 9u, stream, error)) ||
        !check_cuda_status(cudaStreamSynchronize(stream), "periodic D4 finalize sync", error)) {
      return false;
    }
    dl_sync.dismiss();
  }
  fn_sync.dismiss();
  table_sync.dismiss();
  if (fail_code != 0) {
    error = (fail_code == 1) ? "periodic D4-EEQ CUDA linear system failed to solve"
                             : "periodic D4-EEQ CUDA adjoint solve failed";
    return false;
  }
  if (!std::isfinite(total_energy)) {
    error = "periodic D4-EEQ CUDA produced non-finite energy";
    return false;
  }
  finalize_result(total_energy, vol, nat, compute_forces, compute_stress, grad, virial, out);
  return true;
}

}  // namespace

bool evaluate_periodic_dispersion_cuda(const core::PeriodicCell& cell, const core::System& system,
                                       const methods::named_ks::Dispersion& dispersion,
                                       int device_id, bool compute_forces, bool compute_stress,
                                       PeriodicDispersionResult& out, std::string& error,
                                       std::uint64_t maximum_bytes, bool* budget_exceeded) {
  if (budget_exceeded != nullptr) *budget_exceeded = false;
  if (dispersion.kind == 0u) {
    out = PeriodicDispersionResult{};
    out.has_forces = compute_forces;
    out.has_stress = compute_stress;
    if (compute_forces) out.forces.assign(3u * system.atoms.size(), 0.0);
    return true;
  }
  if (dispersion.kind != 1u && dispersion.kind != 2u && dispersion.kind != 3u) {
    error = "periodic dispersion CUDA currently admits only D3(BJ), D3(0), and D4-EEQ";
    return false;
  }
  const std::size_t nat = system.atoms.size();
  if (nat == 0u) {
    out = PeriodicDispersionResult{};
    out.has_forces = compute_forces;
    out.has_stress = compute_stress;
    return true;
  }

  DeviceScope scope(device_id);
  if (scope.error() != cudaSuccess) {
    error = std::string("select periodic dispersion CUDA device failed: ") +
            cudaGetErrorString(scope.error());
    return false;
  }
  ScopedStream stream;
  if (!stream.create(error)) return false;

  DispersionMemoryTracker tracker(maximum_bytes, budget_exceeded, error);
  if (!tracker.reserve_array(nat, sizeof(std::int32_t)) ||
      !tracker.reserve_array(3u * nat, sizeof(double))) {
    return false;
  }
  std::vector<std::int32_t> z(nat);
  std::vector<double> xyz(3u * nat);
  for (std::size_t i = 0; i < nat; ++i) {
    z[i] = system.atoms[i].atomic_number;
    xyz[3u * i + 0u] = system.atoms[i].position[0];
    xyz[3u * i + 1u] = system.atoms[i].position[1];
    xyz[3u * i + 2u] = system.atoms[i].position[2];
  }
  StreamSyncGuard host_sync(stream.get());
  bool ok = false;
  if (dispersion.kind == 1u || dispersion.kind == 2u) {
    ok = evaluate_periodic_d3_cuda(cell, z, xyz, dispersion, stream.get(), compute_forces,
                                   compute_stress, tracker, out, error);
  } else {
    ok = evaluate_periodic_d4_eeq_cuda(cell, z, xyz, static_cast<double>(system.charge), dispersion,
                                       stream.get(), compute_forces, compute_stress, tracker, out,
                                       error);
  }
  if (ok) host_sync.dismiss();
  return ok;
}

}  // namespace generativeqc::dft::dispersion
