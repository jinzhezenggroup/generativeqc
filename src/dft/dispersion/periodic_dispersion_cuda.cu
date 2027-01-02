#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <new>
#include <string>
#include <vector>

#include "dft/dispersion/cuda_dispersion_primitives.cuh"
#include "dft/dispersion/d3_atm.hpp"
#include "dft/dispersion/d3_bj.hpp"
#include "dft/dispersion/d3_zero.hpp"
#include "dft/dispersion/d4_eeq.hpp"
#include "dft/dispersion/d4_math.hpp"
#include "dft/dispersion/d4_reference.hpp"
#include "dft/dispersion/periodic_dispersion.hpp"
#include "dft/dispersion/periodic_dispersion_common.hpp"
#include "runtime/cuda_resources.cuh"
#include "runtime/resource_cuda.cuh"

namespace generativeqc::dft::dispersion {
namespace periodic_cuda_detail {

constexpr unsigned kThreadsPerBlock = 256u;

struct DevicePeriodicNeighbor {
  std::uint32_t owner;
  std::uint32_t atom;
  double dx;
  double dy;
  double dz;
  double r2;
  double r;
};

struct AtmTripleOut {
  double energy{0.0};
  double adj_i{0.0};
  double adj_j{0.0};
  double adj_k{0.0};
  double s0{0.0};
  double s1{0.0};
  double s2{0.0};
};

// Policy for periodic D3(BJ)/D3(0) ATM three-body evaluation inside
// periodic_atm_kernel<Policy>.
struct D3AtmPolicy {
  const std::int32_t* z;
  D3Tables tables;
  const double* weights;
  const double* dweights;
  double s9;
  double atm_cutoff;
  double atm_switch;

  struct PairData {
    d3_detail::Coefficient c;
    double r0;
    double sw;
    double dsw;
    __device__ bool positive() const noexcept { return c.c6 > 0.0; }
  };

  __device__ double atm_cut2() const noexcept { return atm_cutoff * atm_cutoff; }

  __device__ PairData prepare_pair(std::uint32_t a, std::uint32_t b, double r) const {
    double ds = 0.0;
    const double s = d3_detail::smooth_cutoff(r, atm_cutoff, atm_switch, ds);
    const auto c = d3_detail::coefficient(a, b, z, tables, weights, dweights);
    const double r0 = kD3BjAtmRs9 * tables.pairs[d3_detail::pair_index(z[a], z[b])].vdw_radius;
    return PairData{c, r0, s, ds};
  }

  __device__ bool evaluate_triple(const DevicePeriodicNeighbor& nj,
                                  const DevicePeriodicNeighbor& nk, std::uint32_t j,
                                  std::uint32_t k, double c2, const PairData& pair_ij,
                                  const PairData& pair_ik, bool need_deriv,
                                  AtmTripleOut& out) const {
    const auto cjk = d3_detail::coefficient(j, k, z, tables, weights, dweights);
    if (!(cjk.c6 > 0.0)) return false;
    constexpr double kOneThird = 1.0 / 3.0;
    const double rjk = sqrt(c2);
    double dsjk = 0.0;
    const double sjk = d3_detail::smooth_cutoff(rjk, atm_cutoff, atm_switch, dsjk);
    const double sw = pair_ij.sw * pair_ik.sw * sjk;
    const double r0jk = kD3BjAtmRs9 * tables.pairs[d3_detail::pair_index(z[j], z[k])].vdw_radius;
    const double r0 = pair_ij.r0 * pair_ik.r0 * r0jk;

    double atm_val[7]{};
    if (need_deriv) {
      ::generativeqc::generated::dispersion::atm(nj.r2, nk.r2, c2, r0, pair_ij.c.c6, pair_ik.c.c6,
                                                 cjk.c6, s9, kD3BjAtmAlpha, atm_val);
    } else {
      ::generativeqc::generated::dispersion::atm<false>(
          nj.r2, nk.r2, c2, r0, pair_ij.c.c6, pair_ik.c.c6, cjk.c6, s9, kD3BjAtmAlpha, atm_val);
    }
    out.energy = kOneThird * atm_val[0] * sw;
    if (need_deriv) {
      out.adj_i =
          kOneThird * sw * (atm_val[4] * pair_ij.c.first_cn + atm_val[5] * pair_ik.c.first_cn);
      out.adj_j = kOneThird * sw * (atm_val[4] * pair_ij.c.second_cn + atm_val[6] * cjk.first_cn);
      out.adj_k = kOneThird * sw * (atm_val[5] * pair_ik.c.second_cn + atm_val[6] * cjk.second_cn);
      double switched[4];
      ::generativeqc::generated::dispersion::atm_switch(
          atm_val[0], atm_val[1], atm_val[2], atm_val[3], pair_ij.sw, pair_ik.sw, sjk, pair_ij.dsw,
          pair_ik.dsw, dsjk, nj.r, nk.r, rjk, switched);
      out.s0 = kOneThird * switched[1];
      out.s1 = kOneThird * switched[2];
      out.s2 = kOneThird * switched[3];
    }
    return true;
  }
};

// Policy for periodic D4 zero-charge ATM three-body evaluation inside
// periodic_atm_kernel<Policy>.
struct D4AtmPolicy {
  const std::int32_t* z;
  D4Tables d4_tables;
  const double* w0;
  const double* wc0;
  const double* wq0;
  D4Parameters p;

  struct PairData {
    d4_detail::Coefficient c;
    double rad;
    __device__ bool positive() const noexcept { return c.c6 > 0.0; }
  };

  __device__ double atm_cut2() const noexcept { return p.atm_cutoff * p.atm_cutoff; }

  __device__ PairData prepare_pair(std::uint32_t a, std::uint32_t b, double /*r*/) const {
    const auto c = d4_detail::coefficient(static_cast<int>(a), static_cast<int>(b), z, d4_tables,
                                          w0, wc0, wq0);
    const double rad = d4_detail::radius(static_cast<int>(a), static_cast<int>(b), z, d4_tables, p);
    return PairData{c, rad};
  }

  __device__ bool evaluate_triple(const DevicePeriodicNeighbor& nj,
                                  const DevicePeriodicNeighbor& nk, std::uint32_t j,
                                  std::uint32_t k, double c2, const PairData& pair_ij,
                                  const PairData& pair_ik, bool need_deriv,
                                  AtmTripleOut& out) const {
    const auto cjk = d4_detail::coefficient(static_cast<int>(j), static_cast<int>(k), z, d4_tables,
                                            w0, wc0, wq0);
    if (!(cjk.c6 > 0.0)) return false;
    constexpr double kOneThird = 1.0 / 3.0;
    const double rjk_rad =
        d4_detail::radius(static_cast<int>(j), static_cast<int>(k), z, d4_tables, p);
    const auto atm = math::atm_response(nj.r2, nk.r2, c2, pair_ij.rad, pair_ik.rad, rjk_rad,
                                        pair_ij.c.c6, pair_ik.c.c6, cjk.c6, p.s9);
    out.energy = kOneThird * atm.energy;
    if (need_deriv) {
      out.s0 = kOneThird * atm.radial[0];
      out.s1 = kOneThird * atm.radial[1];
      out.s2 = kOneThird * atm.radial[2];
      out.adj_i =
          kOneThird * (atm.coefficient[0] * pair_ij.c.ci + atm.coefficient[1] * pair_ik.c.ci);
      out.adj_j = kOneThird * (atm.coefficient[0] * pair_ij.c.cj + atm.coefficient[2] * cjk.ci);
      out.adj_k = kOneThird * (atm.coefficient[1] * pair_ik.c.cj + atm.coefficient[2] * cjk.cj);
    }
    return true;
  }
};

// Shared triple evaluator/accumulator invoked by both the uniform-warp lockstep
// path and the general fallback path of periodic_atm_kernel<Policy>.
template <typename Policy>
__device__ inline bool accumulate_periodic_atm_triple(
    const Policy& policy, const DevicePeriodicNeighbor& nj, const DevicePeriodicNeighbor& nk,
    std::uint32_t j, std::uint32_t k, double djk_x, double djk_y, double djk_z, double c2,
    const typename Policy::PairData& pair_ij, const typename Policy::PairData& pair_ik,
    bool need_deriv, bool compute_grad, bool compute_virial, double& local_e, double& local_adj_i,
    double& local_adj_j, double& adj_k, double& sum_s0, double& local_gi_x, double& local_gi_y,
    double& local_gi_z, double& local_gj_x, double& local_gj_y, double& local_gj_z, double& gk_x,
    double& gk_y, double& gk_z, double local_vir[6]) {
  AtmTripleOut tri{};
  if (!policy.evaluate_triple(nj, nk, j, k, c2, pair_ij, pair_ik, need_deriv, tri)) {
    return false;
  }
  local_e += tri.energy;
  if (need_deriv) {
    local_adj_i += tri.adj_i;
    local_adj_j += tri.adj_j;
    adj_k = tri.adj_k;
    sum_s0 += tri.s0;
    if (compute_grad) {
      local_gi_x += tri.s1 * nk.dx;
      local_gi_y += tri.s1 * nk.dy;
      local_gi_z += tri.s1 * nk.dz;
      local_gj_x += tri.s2 * djk_x;
      local_gj_y += tri.s2 * djk_y;
      local_gj_z += tri.s2 * djk_z;
      gk_x = -tri.s1 * nk.dx - tri.s2 * djk_x;
      gk_y = -tri.s1 * nk.dy - tri.s2 * djk_y;
      gk_z = -tri.s1 * nk.dz - tri.s2 * djk_z;
    }
    if (compute_virial) {
      local_vir[0] += tri.s1 * nk.dx * nk.dx + tri.s2 * djk_x * djk_x;
      local_vir[1] += tri.s1 * nk.dx * nk.dy + tri.s2 * djk_x * djk_y;
      local_vir[2] += tri.s1 * nk.dx * nk.dz + tri.s2 * djk_x * djk_z;
      local_vir[3] += tri.s1 * nk.dy * nk.dy + tri.s2 * djk_y * djk_y;
      local_vir[4] += tri.s1 * nk.dy * nk.dz + tri.s2 * djk_y * djk_z;
      local_vir[5] += tri.s1 * nk.dz * nk.dz + tri.s2 * djk_z * djk_z;
    }
  }
  return true;
}

// Unified periodic ATM three-body CUDA kernel parameterized by D3AtmPolicy or
// D4AtmPolicy. Uses lockstep warp traversal with 32x warp reduction on atom k
// whenever all 32 lanes share the same CSR owner atom, with an exact per-lane
// fallback across owner boundaries.
template <typename Policy>
__global__ void periodic_atm_kernel(std::size_t nnz, const std::uint32_t* offsets,
                                    const DevicePeriodicNeighbor* nbrs, Policy policy,
                                    bool need_deriv, double* energy_out, double* adjoints,
                                    double* grad, double* virial) {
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
  const double atm_cut2 = policy.atm_cut2();

  double local_adj_i = 0.0;
  double local_adj_j = 0.0;
  double sum_s0 = 0.0;
  double local_gi_x = 0.0, local_gi_y = 0.0, local_gi_z = 0.0;
  double local_gj_x = 0.0, local_gj_y = 0.0, local_gj_z = 0.0;

  if (uniform_warp) {
    // Lockstep warp traversal: all 32 lanes share owner i and iterate the same
    // q_global, broadcasting nk/pair_ik and warp-reducing k-atom atomics 32x.
    const auto pair_ij = policy.prepare_pair(i0, j, nj.r);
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

      const auto pair_ik = policy.prepare_pair(i0, k, nk.r);

      double adj_k = 0.0;
      double gk_x = 0.0, gk_y = 0.0, gk_z = 0.0;
      bool active = false;
      if (in_range && pair_ij.positive() && pair_ik.positive()) {
        active = accumulate_periodic_atm_triple(
            policy, nj, nk, j, k, djk_x, djk_y, djk_z, c2, pair_ij, pair_ik, need_deriv,
            grad != nullptr, virial != nullptr, local_e, local_adj_i, local_adj_j, adj_k, sum_s0,
            local_gi_x, local_gi_y, local_gi_z, local_gj_x, local_gj_y, local_gj_z, gk_x, gk_y,
            gk_z, local_vir);
      }
      if (need_deriv && __ballot_sync(0xffffffffu, active) != 0u) {
        const double sum_adj_k = cuda_detail::warp_reduce_sum(adj_k);
        if (lane == 0u && sum_adj_k != 0.0) cuda_detail::atomic_add_f64(adjoints + k, sum_adj_k);
        if (grad != nullptr) {
          const double sum_gk_x = cuda_detail::warp_reduce_sum(gk_x);
          const double sum_gk_y = cuda_detail::warp_reduce_sum(gk_y);
          const double sum_gk_z = cuda_detail::warp_reduce_sum(gk_z);
          if (lane == 0u) {
            if (sum_gk_x != 0.0) cuda_detail::atomic_add_f64(grad + 3u * k + 0u, sum_gk_x);
            if (sum_gk_y != 0.0) cuda_detail::atomic_add_f64(grad + 3u * k + 1u, sum_gk_y);
            if (sum_gk_z != 0.0) cuda_detail::atomic_add_f64(grad + 3u * k + 2u, sum_gk_z);
          }
        }
      }
    }
  } else if (valid) {
    const auto pair_ij = policy.prepare_pair(i, j, nj.r);

    for (std::size_t q_global = p_global + 1u; q_global < end_i; ++q_global) {
      const DevicePeriodicNeighbor nk = nbrs[q_global];
      const std::uint32_t k = nk.atom;
      const double djk_x = nk.dx - nj.dx;
      const double djk_y = nk.dy - nj.dy;
      const double djk_z = nk.dz - nj.dz;
      const double c2 = djk_x * djk_x + djk_y * djk_y + djk_z * djk_z;
      if (c2 < 1.0e-12 || c2 > atm_cut2) continue;

      const auto pair_ik = policy.prepare_pair(i, k, nk.r);
      if (!(pair_ij.positive() && pair_ik.positive())) continue;

      double adj_k = 0.0;
      double gk_x = 0.0, gk_y = 0.0, gk_z = 0.0;
      if (accumulate_periodic_atm_triple(policy, nj, nk, j, k, djk_x, djk_y, djk_z, c2, pair_ij,
                                         pair_ik, need_deriv, grad != nullptr, virial != nullptr,
                                         local_e, local_adj_i, local_adj_j, adj_k, sum_s0,
                                         local_gi_x, local_gi_y, local_gi_z, local_gj_x, local_gj_y,
                                         local_gj_z, gk_x, gk_y, gk_z, local_vir) &&
          need_deriv) {
        cuda_detail::atomic_add_f64(adjoints + k, adj_k);
        if (grad != nullptr) {
          cuda_detail::atomic_add_f64(grad + 3u * k + 0u, gk_x);
          cuda_detail::atomic_add_f64(grad + 3u * k + 1u, gk_y);
          cuda_detail::atomic_add_f64(grad + 3u * k + 2u, gk_z);
        }
      }
    }
  }

  if (need_deriv) {
    cuda_detail::warp_atomic_add_owner(valid, i, local_adj_i, adjoints);
    if (valid && local_adj_j != 0.0) cuda_detail::atomic_add_f64(adjoints + j, local_adj_j);
    if (grad != nullptr) {
      const double gi_x = valid ? (local_gi_x + sum_s0 * nj.dx) : 0.0;
      const double gi_y = valid ? (local_gi_y + sum_s0 * nj.dy) : 0.0;
      const double gi_z = valid ? (local_gi_z + sum_s0 * nj.dz) : 0.0;
      cuda_detail::warp_atomic_add_owner_vec3(valid, i, gi_x, gi_y, gi_z, grad);
      if (valid) {
        const double gj_x = local_gj_x - sum_s0 * nj.dx;
        const double gj_y = local_gj_y - sum_s0 * nj.dy;
        const double gj_z = local_gj_z - sum_s0 * nj.dz;
        if (gj_x != 0.0) cuda_detail::atomic_add_f64(grad + 3u * j + 0u, gj_x);
        if (gj_y != 0.0) cuda_detail::atomic_add_f64(grad + 3u * j + 1u, gj_y);
        if (gj_z != 0.0) cuda_detail::atomic_add_f64(grad + 3u * j + 2u, gj_z);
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

  cuda_detail::block_reduce_add_energy_virial6<kThreadsPerBlock>(local_e, local_vir, energy_out,
                                                                 need_deriv ? virial : nullptr);
}

}  // namespace periodic_cuda_detail

namespace {

using cuda_detail::atomic_add_f64;
using cuda_detail::warp_atomic_add_owner;
using cuda_detail::warp_atomic_add_owner_vec3;
using cuda_detail::warp_reduce_sum;
using periodic_cuda_detail::D3AtmPolicy;
using periodic_cuda_detail::D4AtmPolicy;
using periodic_cuda_detail::DevicePeriodicNeighbor;
using periodic_cuda_detail::kThreadsPerBlock;
using periodic_cuda_detail::periodic_atm_kernel;
using periodic_detail::build_recip_vectors;
using periodic_detail::compute_periodic_ewald_parameters;
using periodic_detail::DispersionMemoryTracker;
using periodic_detail::enumerate_periodic_neighbors;
using periodic_detail::extract_system_arrays;
using periodic_detail::finalize_result;
using periodic_detail::kDefaultPeriodicAtmCutoff;
using periodic_detail::kDefaultPeriodicCnCutoff;
using periodic_detail::kDefaultPeriodicPairCutoff;
using periodic_detail::kPi;
using periodic_detail::kTwoOverSqrtPi;
using periodic_detail::PeriodicRecipVec;
using periodic_detail::release_tracked_vector;
using periodic_detail::tracked_vector_ensure_capacity;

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

__device__ inline void block_reduce_add_energy_virial6(double local_e, const double local_vir[6],
                                                       double* energy_out, double* virial) {
  cuda_detail::block_reduce_add_energy_virial6<kThreadsPerBlock>(local_e, local_vir, energy_out,
                                                                 virial);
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
  if (!enumerate_periodic_neighbors(
          cell, xyz, nat, cutoff, tracker,
          [&](std::size_t i) { offsets[i] = static_cast<std::uint32_t>(nbrs.size()); },
          [&](std::size_t i, std::size_t j, double dx, double dy, double dz, double r2, double r) {
            if (nbrs.size() >=
                static_cast<std::size_t>(std::numeric_limits<std::uint32_t>::max())) {
              error = "periodic dispersion CUDA neighbor count exceeds uint32_t CSR index range";
              return false;
            }
            if (!tracked_vector_ensure_capacity(nbrs, 32u, tracker, tracked_bytes)) return false;
            nbrs.push_back(DevicePeriodicNeighbor{
                static_cast<std::uint32_t>(i), static_cast<std::uint32_t>(j), dx, dy, dz, r2, r});
            return true;
          },
          error)) {
    return false;
  }
  offsets[nat] = static_cast<std::uint32_t>(nbrs.size());
  return true;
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
                                                const PeriodicRecipVec* gvecs, std::size_t nat,
                                                const double* xyz, double vol, double inv_4eta2,
                                                double* cos_buf, double* sin_buf) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = tile_len * nat;
  if (idx >= total) return;
  const std::size_t lt = idx / nat;
  const std::size_t i = idx - lt * nat;
  const PeriodicRecipVec gv = gvecs[g_offset + lt];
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
__global__ void periodic_d4_eeq_recip_direct_kernel(std::size_t ng, const PeriodicRecipVec* gvecs,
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
    const PeriodicRecipVec gv = gvecs[g_idx];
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

__global__ void periodic_d4_eeq_recip_deriv_kernel(std::size_t ng, const PeriodicRecipVec* gvecs,
                                                   std::size_t nat, const double* xyz,
                                                   const double* q_sol, const double* u_sol,
                                                   double vol, double inv_4eta2, double* grad,
                                                   double* virial) {
  const std::size_t g_idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const bool active = g_idx < ng;
  double local_vir[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  PeriodicRecipVec gv{0.0, 0.0, 0.0, 0.0};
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
  runtime::CudaStreamDrainGuard table_sync(stream, true);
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
  runtime::CudaStreamDrainGuard fn_sync(stream, true);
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
    runtime::CudaStreamDrainGuard cn_sync(stream, true);
    if (!d_cn_nbrs.upload(h_cn_nbrs.data(), h_cn_nbrs.size(), stream, tracker, error)) return false;
    periodic_d3_cn_kernel<<<grid_blocks(h_cn_nbrs.size()), kThreadsPerBlock, 0, stream>>>(
        h_cn_nbrs.size(), d_cn_nbrs.get(), d_z.get(), dev_tables, d_cn.get());
    if (!check_cuda_status(cudaGetLastError(), "periodic D3 CN kernel", error) ||
        !check_cuda_status(cudaStreamSynchronize(stream), "periodic D3 CN sync", error)) {
      return false;
    }
    cn_sync.disarm();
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
      runtime::CudaStreamDrainGuard pair_sync(stream, true);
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
      pair_sync.disarm();
    }
    h_pair_offsets.clear();
    h_pair_offsets.shrink_to_fit();
    h_pair_nbrs.clear();
    h_pair_nbrs.shrink_to_fit();
    tracker.release(h_pair_bytes);
  }

  // 3. Optional three-body ATM sum on GPU.
  if (disp.s9 != 0.0) {
    const D3AtmPolicy d3_atm_policy{d_z.get(), dev_tables, d_weights.get(), d_dweights.get(),
                                    disp.s9,   atm_cutoff, atm_switch};
    if (reuse_cn_for_atm) {
      if (d_cn_nbrs.size() > 0u) {
        DeviceBuffer<std::uint32_t> d_atm_offsets;
        runtime::CudaStreamDrainGuard atm_sync(stream, true);
        if (!d_atm_offsets.upload(h_cn_offsets.data(), h_cn_offsets.size(), stream, tracker,
                                  error)) {
          return false;
        }
        periodic_atm_kernel<<<grid_blocks(d_cn_nbrs.size()), kThreadsPerBlock, 0, stream>>>(
            d_cn_nbrs.size(), d_atm_offsets.get(), d_cn_nbrs.get(), d3_atm_policy, need_deriv,
            d_energy.get(), d_adjoints.get(), compute_forces ? d_grad.get() : nullptr,
            compute_stress ? d_virial.get() : nullptr);
        if (!check_cuda_status(cudaGetLastError(), "periodic D3 ATM kernel", error) ||
            !check_cuda_status(cudaStreamSynchronize(stream), "periodic D3 ATM sync", error)) {
          return false;
        }
        atm_sync.disarm();
      }
      if (!need_deriv) d_cn_nbrs.reset();
      release_tracked_vector(h_cn_offsets);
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
        runtime::CudaStreamDrainGuard atm_sync(stream, true);
        if (!d_atm_offsets.upload(h_atm_offsets.data(), h_atm_offsets.size(), stream, tracker,
                                  error) ||
            !d_atm_nbrs.upload(h_atm_nbrs.data(), h_atm_nbrs.size(), stream, tracker, error)) {
          return false;
        }
        periodic_atm_kernel<<<grid_blocks(h_atm_nbrs.size()), kThreadsPerBlock, 0, stream>>>(
            h_atm_nbrs.size(), d_atm_offsets.get(), d_atm_nbrs.get(), d3_atm_policy, need_deriv,
            d_energy.get(), d_adjoints.get(), compute_forces ? d_grad.get() : nullptr,
            compute_stress ? d_virial.get() : nullptr);
        if (!check_cuda_status(cudaGetLastError(), "periodic D3 ATM kernel", error) ||
            !check_cuda_status(cudaStreamSynchronize(stream), "periodic D3 ATM sync", error)) {
          return false;
        }
        atm_sync.disarm();
      }
      release_tracked_vector(h_atm_offsets);
      release_tracked_vector(h_atm_nbrs);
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
    runtime::CudaStreamDrainGuard dl_sync(stream, true);
    if (!d_energy.download(&total_energy, 1u, stream, error) ||
        !d_fail.download(&fail_code, 1u, stream, error) ||
        (compute_forces && !d_grad.download(grad.data(), 3u * nat, stream, error)) ||
        (compute_stress && !d_virial.download(virial.data(), 9u, stream, error)) ||
        !check_cuda_status(cudaStreamSynchronize(stream), "periodic D3 finalize sync", error)) {
      return false;
    }
    dl_sync.disarm();
  }
  fn_sync.disarm();
  table_sync.disarm();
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
  runtime::CudaStreamDrainGuard table_sync(stream, true);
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
  DeviceBuffer<PeriodicRecipVec> d_gvecs;
  runtime::CudaStreamDrainGuard fn_sync(stream, true);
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
    runtime::CudaStreamDrainGuard eeq_cn_sync(stream, true);
    if (!d_eeq_cn_nbrs.upload(h_eeq_cn_nbrs.data(), h_eeq_cn_nbrs.size(), stream, tracker, error)) {
      return false;
    }
    periodic_d4_eeq_cn_kernel<<<grid_blocks(h_eeq_cn_nbrs.size()), kThreadsPerBlock, 0, stream>>>(
        h_eeq_cn_nbrs.size(), d_eeq_cn_nbrs.get(), d_z.get(), dev_eeq_tables, d_eeq_raw_cn.get());
    if (!check_cuda_status(cudaGetLastError(), "periodic D4 EEQ CN kernel", error) ||
        !check_cuda_status(cudaStreamSynchronize(stream), "periodic D4 EEQ CN sync", error)) {
      return false;
    }
    eeq_cn_sync.disarm();
  }
  if (!need_deriv) d_eeq_cn_nbrs.reset();
  h_eeq_cn_offsets.clear();
  h_eeq_cn_offsets.shrink_to_fit();
  h_eeq_cn_nbrs.clear();
  h_eeq_cn_nbrs.shrink_to_fit();
  tracker.release(h_eeq_cn_bytes);

  const double vol = cell.volume();
  const auto ewald = compute_periodic_ewald_parameters(
      vol, nat, [&](std::size_t i) { return host_eeq_tables.charge_elements[z[i] - 1].radius; });
  const double eta_ew = ewald.eta_ew;
  const double inv_4eta2 = ewald.inv_4eta2;
  const double ewald_r_cut = ewald.r_cut;
  const double ewald_g_cut = ewald.g_cut;
  const double bg_const = ewald.bg_const;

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
    runtime::CudaStreamDrainGuard ewald_sync(stream, true);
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
    ewald_sync.disarm();
  }
  if (!need_deriv) d_ewald_nbrs.reset();
  h_ewald_offsets.clear();
  h_ewald_offsets.shrink_to_fit();
  h_ewald_nbrs.clear();
  h_ewald_nbrs.shrink_to_fit();
  tracker.release(h_ewald_bytes);

  std::vector<PeriodicRecipVec> h_gvecs;
  std::uint64_t h_gvecs_bytes = 0u;
  if (!build_recip_vectors(cell, ewald_g_cut, tracker, h_gvecs, h_gvecs_bytes)) return false;
  if (!h_gvecs.empty()) {
    runtime::CudaStreamDrainGuard recip_sync(stream, true);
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
      runtime::CudaStreamDrainGuard cs_sync(stream, true);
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
      cs_sync.disarm();
    } else {
      periodic_d4_eeq_recip_direct_kernel<<<pair_grid, pair_block, 0, stream>>>(
          h_gvecs.size(), d_gvecs.get(), nat, m_sz, d_xyz.get(), vol, inv_4eta2, d_a_mat.get());
      if (!check_cuda_status(cudaGetLastError(), "periodic D4 EEQ recip direct kernel", error) ||
          !check_cuda_status(cudaStreamSynchronize(stream), "periodic D4 EEQ recip sync", error)) {
        return false;
      }
    }
    recip_sync.disarm();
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
    runtime::CudaStreamDrainGuard d4_cn_sync(stream, true);
    if (!d_d4_cn_nbrs.upload(h_d4_cn_nbrs.data(), h_d4_cn_nbrs.size(), stream, tracker, error)) {
      return false;
    }
    periodic_d4_cn_kernel<<<grid_blocks(h_d4_cn_nbrs.size()), kThreadsPerBlock, 0, stream>>>(
        h_d4_cn_nbrs.size(), d_d4_cn_nbrs.get(), d_z.get(), dev_d4_tables, d_d4_cn.get());
    if (!check_cuda_status(cudaGetLastError(), "periodic D4 CN kernel", error) ||
        !check_cuda_status(cudaStreamSynchronize(stream), "periodic D4 CN sync", error)) {
      return false;
    }
    d4_cn_sync.disarm();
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
      runtime::CudaStreamDrainGuard pair_sync(stream, true);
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
      pair_sync.disarm();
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
        runtime::CudaStreamDrainGuard atm_sync(stream, true);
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
        const D4AtmPolicy d4_atm_policy{d_z.get(),   dev_d4_tables, d_w0.get(),
                                        d_wc0.get(), d_wq0.get(),   p};
        periodic_atm_kernel<<<grid_blocks(d_d4_cn_nbrs.size()), kThreadsPerBlock, 0, stream>>>(
            d_d4_cn_nbrs.size(), d_atm_offsets.get(), d_d4_cn_nbrs.get(), d4_atm_policy, need_deriv,
            d_energy.get(), d_cn_adj.get(), compute_forces ? d_grad.get() : nullptr,
            compute_stress ? d_virial.get() : nullptr);
        if (!check_cuda_status(cudaGetLastError(), "periodic D4 ATM kernel", error) ||
            !check_cuda_status(cudaStreamSynchronize(stream), "periodic D4 ATM sync", error)) {
          return false;
        }
        atm_sync.disarm();
      }
      if (!need_deriv) d_d4_cn_nbrs.reset();
      release_tracked_vector(h_d4_cn_offsets);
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
        runtime::CudaStreamDrainGuard atm_sync(stream, true);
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
        const D4AtmPolicy d4_atm_policy{d_z.get(),   dev_d4_tables, d_w0.get(),
                                        d_wc0.get(), d_wq0.get(),   p};
        periodic_atm_kernel<<<grid_blocks(h_atm_nbrs.size()), kThreadsPerBlock, 0, stream>>>(
            h_atm_nbrs.size(), d_atm_offsets.get(), d_atm_nbrs.get(), d4_atm_policy, need_deriv,
            d_energy.get(), d_cn_adj.get(), compute_forces ? d_grad.get() : nullptr,
            compute_stress ? d_virial.get() : nullptr);
        if (!check_cuda_status(cudaGetLastError(), "periodic D4 ATM kernel", error) ||
            !check_cuda_status(cudaStreamSynchronize(stream), "periodic D4 ATM sync", error)) {
          return false;
        }
        atm_sync.disarm();
      }
      release_tracked_vector(h_atm_offsets);
      release_tracked_vector(h_atm_nbrs);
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
    runtime::CudaStreamDrainGuard dl_sync(stream, true);
    if (!d_energy.download(&total_energy, 1u, stream, error) ||
        !d_fail.download(&fail_code, 1u, stream, error) ||
        (compute_forces && !d_grad.download(grad.data(), 3u * nat, stream, error)) ||
        (compute_stress && !d_virial.download(virial.data(), 9u, stream, error)) ||
        !check_cuda_status(cudaStreamSynchronize(stream), "periodic D4 finalize sync", error)) {
      return false;
    }
    dl_sync.disarm();
  }
  fn_sync.disarm();
  table_sync.disarm();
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

  runtime::CudaDeviceScope scope(device_id, std::nothrow);
  if (scope.status() != cudaSuccess) {
    error = std::string("select periodic dispersion CUDA device failed: ") +
            cudaGetErrorString(scope.status());
    return false;
  }
  ScopedStream stream;
  if (!stream.create(error)) return false;

  DispersionMemoryTracker tracker(maximum_bytes, budget_exceeded, error,
                                  "periodic dispersion CUDA");
  std::vector<std::int32_t> z;
  std::vector<double> xyz;
  if (!extract_system_arrays(system, tracker, z, xyz)) return false;
  runtime::CudaStreamDrainGuard host_sync(stream.get(), true);
  bool ok = false;
  if (dispersion.kind == 1u || dispersion.kind == 2u) {
    ok = evaluate_periodic_d3_cuda(cell, z, xyz, dispersion, stream.get(), compute_forces,
                                   compute_stress, tracker, out, error);
  } else {
    ok = evaluate_periodic_d4_eeq_cuda(cell, z, xyz, static_cast<double>(system.charge), dispersion,
                                       stream.get(), compute_forces, compute_stress, tracker, out,
                                       error);
  }
  if (ok) host_sync.disarm();
  return ok;
}

}  // namespace generativeqc::dft::dispersion
