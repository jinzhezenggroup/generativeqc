#include <cuda_runtime.h>

#include <algorithm>
#include <memory>
#include <string>

#include "d3_data.hpp"
#include "dft/dispersion/d3_runtime.hpp"
#include "runtime/resource_cuda.cuh"

namespace generativeqc::dft::dispersion {

struct D3CudaOwner {
  int device_id{-1};
  cudaStream_t stream{};
  std::uint32_t systems{};
  std::uint32_t max_atoms{};
  std::uint64_t atoms{};
  std::uint32_t* offsets{};
  std::int32_t* atomic_numbers{};
  double* coordinates{};
  std::uint8_t* active{};
  std::uint8_t* want_gradient{};
  D3Status* statuses{};
  double* energies{};
  double* gradients{};
  double* workspace{};
  d3_data::ElementData* elements{};
  d3_data::PairData* pairs{};
  double* reference_cn{};
  double* reference_c6{};
};

D3CudaDirectionSource D3Plan::cuda_direction_source() const noexcept {
  if (!cuda_ || cuda_->systems != 1) return {};
  return {cuda_->device_id,
          static_cast<std::size_t>(cuda_->atoms),
          cuda_->atomic_numbers,
          {cuda_->elements, cuda_->pairs, cuda_->reference_cn, cuda_->reference_c6}};
}

namespace {

inline constexpr unsigned kD3CooperativeThreads = 128;
inline constexpr unsigned kD3AtmThreads = 128;
inline constexpr unsigned kD3PullbackThreads = 256;
inline constexpr std::size_t kD3CooperativeMinimumAtoms = 8;

__device__ inline double d3_atomic_add_fp64(double* address, double value) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 600
  return atomicAdd(address, value);
#else
  auto* bits = reinterpret_cast<unsigned long long*>(address);
  unsigned long long old = *bits;
  while (true) {
    const unsigned long long assumed = old;
    const double current = __longlong_as_double(static_cast<long long>(assumed));
    old = atomicCAS(bits, assumed,
                    static_cast<unsigned long long>(__double_as_longlong(current + value)));
    if (old == assumed) return current;
  }
#endif
}

__device__ inline double d3_warp_reduce_sum(double value) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    value += __shfl_down_sync(0xffffffffu, value, offset);
  }
  return value;
}

__device__ inline void d3_record_status(D3Status* statuses, std::uint32_t system, D3Status status) {
  static_assert(sizeof(D3Status) == sizeof(int));
  atomicCAS(reinterpret_cast<int*>(statuses + system), static_cast<int>(D3Status::success),
            static_cast<int>(status));
}

__device__ inline void d3_unpack_pair(std::uint64_t packed, std::size_t& first,
                                      std::size_t& second) {
  std::uint64_t hi =
      static_cast<std::uint64_t>((1.0 + sqrt(1.0 + 8.0 * static_cast<double>(packed))) * 0.5);
  while (hi * (hi - 1u) / 2u > packed) --hi;
  while ((hi + 1u) * hi / 2u <= packed) ++hi;
  first = static_cast<std::size_t>(hi);
  second = static_cast<std::size_t>(packed - hi * (hi - 1u) / 2u);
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

generativeqc_status cuda_failure(cudaError_t error, const char* action, std::string& detail) {
  detail = std::string(action) + ": " + cudaGetErrorString(error);
  return error == cudaErrorMemoryAllocation ? GENERATIVEQC_STATUS_OUT_OF_MEMORY
                                            : GENERATIVEQC_STATUS_CUDA_ERROR;
}

template <typename T>
bool allocate(T*& pointer, std::size_t count, std::string& detail) {
  if (!count) {
    pointer = nullptr;
    return true;
  }
  const auto error = runtime::resource_cuda_malloc(&pointer, count * sizeof(T));
  if (error == cudaSuccess) return true;
  detail = std::string("D3 CUDA allocation failed: ") + cudaGetErrorString(error);
  return false;
}

template <typename T>
bool upload(cudaStream_t stream, T* destination, const T* source, std::size_t count,
            std::string& detail) {
  if (!count) return true;
  const auto error =
      cudaMemcpyAsync(destination, source, count * sizeof(T), cudaMemcpyHostToDevice, stream);
  if (error == cudaSuccess) return true;
  detail = std::string("D3 CUDA setup upload failed: ") + cudaGetErrorString(error);
  return false;
}

__global__ void d3_ragged_kernel(std::uint32_t systems, const std::uint32_t* offsets,
                                 const std::int32_t* atomic_numbers, const double* coordinates,
                                 const std::uint8_t* active, const std::uint8_t* want_gradient,
                                 D3ModelParameters parameters, D3Tables tables, double* workspace,
                                 D3Status* statuses, double* energies, double* gradients) {
  const auto system = static_cast<std::uint32_t>(blockIdx.x);
  if (system >= systems) return;
  if (!active[system]) {
    if (threadIdx.x == 0) {
      statuses[system] = D3Status::success;
      energies[system] = 0.0;
    }
    return;
  }

  const std::size_t begin = offsets[system];
  const std::size_t end = offsets[system + 1];
  const std::size_t atoms = end - begin;
  double* gradient = want_gradient[system] ? gradients + 3 * begin : nullptr;
  auto fail_and_clear = [&](D3Status status) {
    if (gradient) {
      for (std::size_t q = threadIdx.x; q < 3 * atoms; q += blockDim.x) gradient[q] = 0.0;
    }
    if (threadIdx.x == 0) {
      statuses[system] = status;
      energies[system] = 0.0;
    }
  };
  if (atoms < kD3CooperativeMinimumAtoms) {
    if (threadIdx.x == 0) {
      double energy = 0.0;
      const auto status =
          evaluate_d3_model(atoms, atomic_numbers + begin, coordinates + 3 * begin, parameters,
                            tables, workspace + 16 * begin, 16 * atoms, &energy, gradient);
      statuses[system] = status;
      energies[system] = status == D3Status::success ? energy : 0.0;
      if (status != D3Status::success && gradient) {
        for (std::size_t q = 0; q < 3 * atoms; ++q) gradient[q] = 0.0;
      }
    }
    return;
  }

  __shared__ int failure;
  if (threadIdx.x == 0) failure = 0;
  __syncthreads();

  const auto* z = atomic_numbers + begin;
  const auto* xyz = coordinates + 3 * begin;
  double* system_workspace = workspace + 16 * begin;
  double* weights = system_workspace;
  double* derivatives = weights + 7 * atoms;
  double* adjoints = derivatives + 7 * atoms;
  double* cn = adjoints + atoms;
  const double cn_cutoff =
      parameters.damping == D3Damping::bj ? parameters.bj.cn_cutoff : parameters.zero.cn_cutoff;
  const double cn_cut2 = cn_cutoff * cn_cutoff;
  const double pair_cutoff =
      parameters.damping == D3Damping::bj ? parameters.bj.pair_cutoff : parameters.zero.pair_cutoff;
  const double pair_cut2 = pair_cutoff * pair_cutoff;

  for (std::size_t atom = threadIdx.x; atom < atoms; atom += blockDim.x) {
    if (z[atom] < 1 || z[atom] > 86) {
      atomicMax(&failure, static_cast<int>(D3Status::unsupported));
      continue;
    }
    for (int axis = 0; axis < 3; ++axis)
      if (!d3_detail::finite(xyz[3 * atom + axis]))
        atomicMax(&failure, static_cast<int>(D3Status::invalid_argument));
  }
  __syncthreads();
  if (failure != 0) {
    fail_and_clear(static_cast<D3Status>(failure));
    return;
  }

  // Atom-centric CN evaluation duplicates each pair once per endpoint but
  // eliminates global atomics and gives each logical atom one deterministic
  // owner across ragged systems.
  for (std::size_t atom = threadIdx.x; atom < atoms; atom += blockDim.x) {
    const double ax = xyz[3 * atom];
    const double ay = xyz[3 * atom + 1];
    const double az = xyz[3 * atom + 2];
    const double r_cov_a = tables.elements[z[atom] - 1].covalent_radius;
    double value = 0.0;
    for (std::size_t other = 0; other < atoms; ++other) {
      if (other == atom) continue;
      const double dx = ax - xyz[3 * other];
      const double dy = ay - xyz[3 * other + 1];
      const double dz = az - xyz[3 * other + 2];
      const double r2 = dx * dx + dy * dy + dz * dz;
      if (!d3_detail::finite(r2) || r2 < 1.0e-12) {
        atomicMax(&failure, static_cast<int>(D3Status::numerical_failure));
        continue;
      }
      if (cn_cutoff > 0.0 && r2 > cn_cut2) continue;
      const double radius = r_cov_a + tables.elements[z[other] - 1].covalent_radius;
      double cn_pair[2];
      ::generativeqc::generated::dispersion::d3_coordination<false>(sqrt(r2), radius, cn_pair);
      value += cn_pair[0];
    }
    cn[atom] = value;
    adjoints[atom] = 0.0;
  }
  __syncthreads();
  if (failure != 0) {
    fail_and_clear(static_cast<D3Status>(failure));
    return;
  }

  for (std::size_t atom = threadIdx.x; atom < atoms; atom += blockDim.x)
    if (!d3_detail::prepare_atom_weights(atom, z, cn, tables, weights, derivatives))
      atomicMax(&failure, static_cast<int>(D3Status::numerical_failure));
  __syncthreads();
  if (failure != 0) {
    fail_and_clear(static_cast<D3Status>(failure));
    return;
  }

  // One logical owner per atom: unique-pair energy uses other < atom while
  // force/adjoint work visits both orientations, avoiding cross-thread writes.
  for (std::size_t atom = threadIdx.x; atom < atoms; atom += blockDim.x) {
    const double ax = xyz[3 * atom];
    const double ay = xyz[3 * atom + 1];
    const double az = xyz[3 * atom + 2];
    const std::int32_t za = z[atom];
    const int nref_a = tables.elements[za - 1].reference_count;
    const double* wa = weights + 7 * atom;
    const double* da = derivatives + 7 * atom;
    double partial_energy = 0.0;
    double adjoint = 0.0;
    double gx = 0.0, gy = 0.0, gz = 0.0;
    for (std::size_t other = 0; other < atoms; ++other) {
      if (other == atom) continue;
      const double dx = ax - xyz[3 * other];
      const double dy = ay - xyz[3 * other + 1];
      const double dz = az - xyz[3 * other + 2];
      const double r2 = dx * dx + dy * dy + dz * dz;
      if (pair_cutoff > 0.0 && r2 > pair_cut2) continue;
      D3PairTerm term{};
      if (!d3_pair_term(atom, other, z, r2, parameters, tables, term)) {
        atomicMax(&failure, static_cast<int>(D3Status::numerical_failure));
        continue;
      }
      if (!term.included) continue;
      const std::int32_t zb = z[other];
      const int nref_b = tables.elements[zb - 1].reference_count;
      const double* wb = weights + 7 * other;
      double c6 = 0.0;
      double first_cn = 0.0;
      for (int i = 0; i < nref_a; ++i) {
        double sw = 0.0;
        for (int j = 0; j < nref_b; ++j) {
          sw += wb[j] * d3_detail::reference_c6(tables, za, zb, i, j);
        }
        c6 += wa[i] * sw;
        first_cn += da[i] * sw;
      }
      if (!d3_detail::finite(c6) || !d3_detail::finite(first_cn)) {
        atomicMax(&failure, static_cast<int>(D3Status::numerical_failure));
        continue;
      }
      if (other < atom) {
        const double pair_energy = -c6 * term.damping;
        const double next_energy = partial_energy + pair_energy;
        if (!d3_detail::finite(pair_energy) || !d3_detail::finite(next_energy)) {
          atomicMax(&failure, static_cast<int>(D3Status::numerical_failure));
          continue;
        }
        partial_energy = next_energy;
      }
      if (gradient) {
        adjoint += -first_cn * term.damping;
        const double scale = -c6 * term.radial_derivative_over_distance;
        gx += scale * dx;
        gy += scale * dy;
        gz += scale * dz;
      }
    }
    cn[atom] = partial_energy;  // CN is dead after weight preparation; reuse as reduction scratch.
    if (gradient) {
      adjoints[atom] = adjoint;
      gradient[3 * atom] = gx;
      gradient[3 * atom + 1] = gy;
      gradient[3 * atom + 2] = gz;
    }
  }
  __syncthreads();
  if (failure != 0) {
    fail_and_clear(static_cast<D3Status>(failure));
    return;
  }

  if (threadIdx.x == 0) {
    double energy = 0.0;
    for (std::size_t atom = 0; atom < atoms; ++atom) {
      const double next_energy = energy + cn[atom];
      if (!d3_detail::finite(cn[atom]) || !d3_detail::finite(next_energy)) {
        failure = static_cast<int>(D3Status::numerical_failure);
        break;
      }
      energy = next_energy;
    }
    energies[system] = failure == 0 ? energy : 0.0;
  }
  __syncthreads();
  if (failure != 0) {
    fail_and_clear(static_cast<D3Status>(failure));
    return;
  }

  if (gradient) {
    for (std::size_t atom = threadIdx.x; atom < atoms; atom += blockDim.x) {
      const double ax = xyz[3 * atom];
      const double ay = xyz[3 * atom + 1];
      const double az = xyz[3 * atom + 2];
      const double r_cov_a = tables.elements[z[atom] - 1].covalent_radius;
      const double adj_a = adjoints[atom];
      double gx = gradient[3 * atom], gy = gradient[3 * atom + 1], gz = gradient[3 * atom + 2];
      for (std::size_t other = 0; other < atoms; ++other) {
        if (other == atom) continue;
        const double dx = ax - xyz[3 * other];
        const double dy = ay - xyz[3 * other + 1];
        const double dz = az - xyz[3 * other + 2];
        const double r2 = dx * dx + dy * dy + dz * dz;
        if (cn_cutoff > 0.0 && r2 > cn_cut2) continue;
        const double r = sqrt(r2);
        const double radius = r_cov_a + tables.elements[z[other] - 1].covalent_radius;
        double coordination[2];
        ::generativeqc::generated::dispersion::d3_coordination(r, radius, coordination);
        const double scale = (adj_a + adjoints[other]) * coordination[1];
        gx += scale * dx;
        gy += scale * dy;
        gz += scale * dz;
      }
      gradient[3 * atom] = gx;
      gradient[3 * atom + 1] = gy;
      gradient[3 * atom + 2] = gz;
      if (!d3_detail::finite(gx) || !d3_detail::finite(gy) || !d3_detail::finite(gz))
        atomicMax(&failure, static_cast<int>(D3Status::numerical_failure));
    }
    __syncthreads();
  }
  if (failure != 0) {
    fail_and_clear(static_cast<D3Status>(failure));
    return;
  }

  // Prepare ATM stage: validate ATM parameters, refresh CN weights if
  // atm.cn_cutoff differs from two-body cn_cutoff, and clear adjoints so the
  // multi-block warp-per-pair ATM kernels can accumulate into them.
  if (parameters.atm_enabled) {
    if (!d3_atm_detail::valid_parameters(parameters.atm)) {
      fail_and_clear(D3Status::invalid_argument);
      return;
    }
  }
  if (parameters.atm_enabled && parameters.atm.s9 != 0.0 && atoms >= 3) {
    const double atm_cn_cutoff = parameters.atm.cn_cutoff;
    const double atm_cn_cut2 = atm_cn_cutoff * atm_cn_cutoff;
    if (atm_cn_cutoff != cn_cutoff) {
      for (std::size_t atom = threadIdx.x; atom < atoms; atom += blockDim.x) {
        const double ax = xyz[3 * atom];
        const double ay = xyz[3 * atom + 1];
        const double az = xyz[3 * atom + 2];
        const double r_cov_a = tables.elements[z[atom] - 1].covalent_radius;
        double value = 0.0;
        for (std::size_t other = 0; other < atoms; ++other) {
          if (other == atom) continue;
          const double dx = ax - xyz[3 * other];
          const double dy = ay - xyz[3 * other + 1];
          const double dz = az - xyz[3 * other + 2];
          const double r2 = dx * dx + dy * dy + dz * dz;
          if (!d3_detail::finite(r2) || r2 < 1.0e-12) {
            atomicMax(&failure, static_cast<int>(D3Status::numerical_failure));
            continue;
          }
          if (atm_cn_cutoff > 0.0 && r2 > atm_cn_cut2) continue;
          const double radius = r_cov_a + tables.elements[z[other] - 1].covalent_radius;
          double cn_pair[2];
          ::generativeqc::generated::dispersion::d3_coordination<false>(sqrt(r2), radius, cn_pair);
          value += cn_pair[0];
        }
        cn[atom] = value;
      }
      __syncthreads();
      if (failure != 0) {
        fail_and_clear(static_cast<D3Status>(failure));
        return;
      }
      for (std::size_t atom = threadIdx.x; atom < atoms; atom += blockDim.x)
        if (!d3_detail::prepare_atom_weights(atom, z, cn, tables, weights, derivatives))
          atomicMax(&failure, static_cast<int>(D3Status::numerical_failure));
      __syncthreads();
      if (failure != 0) {
        fail_and_clear(static_cast<D3Status>(failure));
        return;
      }
    }
    for (std::size_t atom = threadIdx.x; atom < atoms; atom += blockDim.x) adjoints[atom] = 0.0;
    __syncthreads();
  }
  if (threadIdx.x == 0) statuses[system] = D3Status::success;
}

/** Multi-block warp-per-pair D3-ATM kernel: distributes ordered pairs
 * `(first, second)` across `(blockIdx.y, threadIdx.x >> 5)` without block
 * barriers, evaluating each unique triple `third < second < first` once (3x
 * fewer evaluations in gradient mode and full multi-SM scaling for single
 * large molecules). Systems with fewer than kD3CooperativeMinimumAtoms were
 * already completed by evaluate_d3_model inside d3_ragged_kernel. */
__global__ void __launch_bounds__(kD3AtmThreads, 4)
    d3_atm_pairs_kernel(std::uint32_t systems, const std::uint32_t* offsets,
                        const std::int32_t* atomic_numbers, const double* coordinates,
                        const std::uint8_t* active, const std::uint8_t* want_gradient,
                        D3ModelParameters parameters, D3Tables tables, double* workspace,
                        D3Status* statuses, double* energies, double* gradients) {
  const auto system = static_cast<std::uint32_t>(blockIdx.x);
  if (system >= systems || !active[system] || statuses[system] != D3Status::success) return;
  const std::size_t begin = offsets[system];
  const std::size_t end = offsets[system + 1];
  const std::size_t atoms = end - begin;
  if (atoms < kD3CooperativeMinimumAtoms || atoms < 3) return;

  const auto* z = atomic_numbers + begin;
  const auto* xyz = coordinates + 3 * begin;
  double* system_workspace = workspace + 16 * begin;
  const double* weights = system_workspace;
  const double* derivatives = weights + 7 * atoms;
  double* adjoints = system_workspace + 14 * atoms;
  double* gradient = want_gradient[system] ? gradients + 3 * begin : nullptr;

  constexpr std::uint64_t kWarpsPerBlock = kD3AtmThreads / 32u;
  const unsigned lane = threadIdx.x & 31u;
  const std::uint64_t global_warp =
      static_cast<std::uint64_t>(blockIdx.y) * kWarpsPerBlock + (threadIdx.x >> 5);
  const std::uint64_t warp_stride = static_cast<std::uint64_t>(gridDim.y) * kWarpsPerBlock;

  const double atm_cut = parameters.atm.atm_cutoff;
  const double atm_cut2 = atm_cut * atm_cut;
  const double atm_sw = parameters.atm.atm_switch_width;
  const double s9 = parameters.atm.s9;
  const std::uint64_t pair_count =
      static_cast<std::uint64_t>(atoms) * static_cast<std::uint64_t>(atoms - 1) / 2u;

  double thread_energy = 0.0;
  for (std::uint64_t packed = global_warp; packed < pair_count; packed += warp_stride) {
    std::size_t i = 0;
    std::size_t j = 0;
    d3_unpack_pair(packed, i, j);
    if (j == 0) continue;

    const double xi = xyz[3 * i];
    const double yi = xyz[3 * i + 1];
    const double zi_coord = xyz[3 * i + 2];
    const double xj = xyz[3 * j];
    const double yj = xyz[3 * j + 1];
    const double zj_coord = xyz[3 * j + 2];
    const double xij = xi - xj;
    const double yij = yi - yj;
    const double zij = zi_coord - zj_coord;
    const double a = xij * xij + yij * yij + zij * zij;
    if (!d3_detail::finite(a) || a < 1.0e-12) {
      d3_record_status(statuses, system, D3Status::numerical_failure);
      continue;
    }
    if (atm_cut > 0.0 && a > atm_cut2) continue;

    const double rij = sqrt(a);
    double dsij = 0.0;
    const double sij = d3_detail::smooth_cutoff(rij, atm_cut, atm_sw, dsij);
    const std::int32_t zi = z[i];
    const std::int32_t zj = z[j];
    const int nref_i = tables.elements[zi - 1].reference_count;
    const int nref_j = tables.elements[zj - 1].reference_count;
    const double* wi = weights + 7 * i;
    const double* di = derivatives + 7 * i;
    const double* wj = weights + 7 * j;
    const double* dj = derivatives + 7 * j;
    double cij_c6 = 0.0, cij_ci = 0.0, cij_cj = 0.0;
    for (int rj = 0; rj < nref_j; ++rj) {
      double sw = 0.0, sdi = 0.0;
      for (int ri = 0; ri < nref_i; ++ri) {
        const double ref = d3_detail::reference_c6(tables, zi, zj, ri, rj);
        sw += wi[ri] * ref;
        sdi += di[ri] * ref;
      }
      cij_c6 += wj[rj] * sw;
      cij_ci += wj[rj] * sdi;
      cij_cj += dj[rj] * sw;
    }
    const double r0ij = kD3BjAtmRs9 * tables.pairs[d3_detail::pair_index(zi, zj)].vdw_radius;

    double gix = 0.0, giy = 0.0, giz = 0.0;
    double gjx = 0.0, gjy = 0.0, gjz = 0.0;
    double adji = 0.0, adjj = 0.0;
    const std::size_t shift = static_cast<std::size_t>((global_warp * 7u) % j);
    for (std::size_t idx = lane; idx < j; idx += 32u) {
      std::size_t k = idx + shift;
      if (k >= j) k -= j;
      const double xk = xyz[3 * k];
      const double yk = xyz[3 * k + 1];
      const double zk_coord = xyz[3 * k + 2];
      const double xik = xi - xk;
      const double yik = yi - yk;
      const double zik = zi_coord - zk_coord;
      const double xjk = xj - xk;
      const double yjk = yj - yk;
      const double zjk = zj_coord - zk_coord;
      const double b = xik * xik + yik * yik + zik * zik;
      const double c = xjk * xjk + yjk * yjk + zjk * zjk;
      if (!d3_detail::finite(b) || !d3_detail::finite(c) || b < 1.0e-12 || c < 1.0e-12) {
        d3_record_status(statuses, system, D3Status::numerical_failure);
        continue;
      }
      if (atm_cut > 0.0 && (b > atm_cut2 || c > atm_cut2)) continue;

      const std::int32_t zk = z[k];
      const int nref_k = tables.elements[zk - 1].reference_count;
      const double* wk = weights + 7 * k;
      const double* dk = derivatives + 7 * k;
      double cik_c6 = 0.0, cik_ci = 0.0, cik_ck = 0.0;
      double cjk_c6 = 0.0, cjk_cj = 0.0, cjk_ck = 0.0;
      for (int rk = 0; rk < nref_k; ++rk) {
        const double wkr = wk[rk];
        const double dkr = dk[rk];
        double siw = 0.0, sidi = 0.0;
        for (int ri = 0; ri < nref_i; ++ri) {
          const double ref = d3_detail::reference_c6(tables, zi, zk, ri, rk);
          siw += wi[ri] * ref;
          sidi += di[ri] * ref;
        }
        cik_c6 += wkr * siw;
        cik_ci += wkr * sidi;
        cik_ck += dkr * siw;

        double sjw = 0.0, sjdj = 0.0;
        for (int rj = 0; rj < nref_j; ++rj) {
          const double ref = d3_detail::reference_c6(tables, zj, zk, rj, rk);
          sjw += wj[rj] * ref;
          sjdj += dj[rj] * ref;
        }
        cjk_c6 += wkr * sjw;
        cjk_cj += wkr * sjdj;
        cjk_ck += dkr * sjw;
      }
      if (!(cij_c6 > 0.0 && cik_c6 > 0.0 && cjk_c6 > 0.0) || !d3_detail::finite(cij_c6) ||
          !d3_detail::finite(cik_c6) || !d3_detail::finite(cjk_c6)) {
        d3_record_status(statuses, system, D3Status::numerical_failure);
        continue;
      }

      const double rik = sqrt(b);
      const double rjk = sqrt(c);
      double dsik = 0.0, dsjk = 0.0;
      const double sik = d3_detail::smooth_cutoff(rik, atm_cut, atm_sw, dsik);
      const double sjk = d3_detail::smooth_cutoff(rjk, atm_cut, atm_sw, dsjk);
      const double sw = sij * sik * sjk;

      const double r0ik = kD3BjAtmRs9 * tables.pairs[d3_detail::pair_index(zi, zk)].vdw_radius;
      const double r0jk = kD3BjAtmRs9 * tables.pairs[d3_detail::pair_index(zj, zk)].vdw_radius;
      const double r0 = r0ij * r0ik * r0jk;
      if (!(r0 > 0.0) || !d3_detail::finite(r0)) {
        d3_record_status(statuses, system, D3Status::numerical_failure);
        continue;
      }

      double atm[7]{};
      if (gradient) {
        ::generativeqc::generated::dispersion::atm(a, b, c, r0, cij_c6, cik_c6, cjk_c6, s9,
                                                   kD3BjAtmAlpha, atm);
      } else {
        ::generativeqc::generated::dispersion::atm<false>(a, b, c, r0, cij_c6, cik_c6, cjk_c6, s9,
                                                          kD3BjAtmAlpha, atm);
      }
      const double de = atm[0] * sw;
      if (!d3_detail::finite(de)) {
        d3_record_status(statuses, system, D3Status::numerical_failure);
        continue;
      }
      thread_energy += de;

      if (gradient) {
        adji += sw * (atm[4] * cij_ci + atm[5] * cik_ci);
        adjj += sw * (atm[4] * cij_cj + atm[6] * cjk_cj);
        const double adjk = sw * (atm[5] * cik_ck + atm[6] * cjk_ck);
        double switched[4];
        ::generativeqc::generated::dispersion::atm_switch(atm[0], atm[1], atm[2], atm[3], sij, sik,
                                                          sjk, dsij, dsik, dsjk, rij, rik, rjk,
                                                          switched);
        gix += switched[1] * xij + switched[2] * xik;
        giy += switched[1] * yij + switched[2] * yik;
        giz += switched[1] * zij + switched[2] * zik;
        gjx += -switched[1] * xij + switched[3] * xjk;
        gjy += -switched[1] * yij + switched[3] * yjk;
        gjz += -switched[1] * zij + switched[3] * zjk;
        d3_atomic_add_fp64(gradient + 3 * k + 0, -switched[2] * xik - switched[3] * xjk);
        d3_atomic_add_fp64(gradient + 3 * k + 1, -switched[2] * yik - switched[3] * yjk);
        d3_atomic_add_fp64(gradient + 3 * k + 2, -switched[2] * zik - switched[3] * zjk);
        d3_atomic_add_fp64(adjoints + k, adjk);
      }
    }
    if (gradient) {
      gix = d3_warp_reduce_sum(gix);
      giy = d3_warp_reduce_sum(giy);
      giz = d3_warp_reduce_sum(giz);
      gjx = d3_warp_reduce_sum(gjx);
      gjy = d3_warp_reduce_sum(gjy);
      gjz = d3_warp_reduce_sum(gjz);
      adji = d3_warp_reduce_sum(adji);
      adjj = d3_warp_reduce_sum(adjj);
      if (lane == 0u) {
        if (gix != 0.0) d3_atomic_add_fp64(gradient + 3 * i + 0, gix);
        if (giy != 0.0) d3_atomic_add_fp64(gradient + 3 * i + 1, giy);
        if (giz != 0.0) d3_atomic_add_fp64(gradient + 3 * i + 2, giz);
        if (gjx != 0.0) d3_atomic_add_fp64(gradient + 3 * j + 0, gjx);
        if (gjy != 0.0) d3_atomic_add_fp64(gradient + 3 * j + 1, gjy);
        if (gjz != 0.0) d3_atomic_add_fp64(gradient + 3 * j + 2, gjz);
        if (adji != 0.0) d3_atomic_add_fp64(adjoints + i, adji);
        if (adjj != 0.0) d3_atomic_add_fp64(adjoints + j, adjj);
      }
    }
  }
  const double warp_energy = d3_warp_reduce_sum(thread_energy);
  if (lane == 0u && warp_energy != 0.0) d3_atomic_add_fp64(energies + system, warp_energy);
}

/** Multi-block warp-per-atom D3-ATM coordination-number pullback kernel. */
__global__ void d3_atm_cn_pullback_kernel(std::uint32_t systems, const std::uint32_t* offsets,
                                          const std::int32_t* atomic_numbers,
                                          const double* coordinates, const std::uint8_t* active,
                                          const std::uint8_t* want_gradient,
                                          D3ModelParameters parameters, D3Tables tables,
                                          double* workspace, D3Status* statuses,
                                          double* gradients) {
  const auto system = static_cast<std::uint32_t>(blockIdx.x);
  if (system >= systems || !active[system] || !want_gradient[system] ||
      statuses[system] != D3Status::success)
    return;
  const std::size_t begin = offsets[system];
  const std::size_t end = offsets[system + 1];
  const std::size_t atoms = end - begin;
  if (atoms < kD3CooperativeMinimumAtoms || atoms < 3) return;

  const auto* z = atomic_numbers + begin;
  const auto* xyz = coordinates + 3 * begin;
  const double* adjoints = workspace + 16 * begin + 14 * atoms;
  double* gradient = gradients + 3 * begin;

  constexpr std::size_t kWarpsPerBlock = kD3PullbackThreads / 32u;
  const std::size_t lane = threadIdx.x & 31u;
  const std::size_t global_warp =
      static_cast<std::size_t>(blockIdx.y) * kWarpsPerBlock + (threadIdx.x >> 5);
  const std::size_t warp_stride = static_cast<std::size_t>(gridDim.y) * kWarpsPerBlock;

  const double atm_cn_cutoff = parameters.atm.cn_cutoff;
  const double atm_cn_cut2 = atm_cn_cutoff * atm_cn_cutoff;
  for (std::size_t atom = global_warp; atom < atoms; atom += warp_stride) {
    const double ax = xyz[3 * atom];
    const double ay = xyz[3 * atom + 1];
    const double az = xyz[3 * atom + 2];
    const double r_cov_a = tables.elements[z[atom] - 1].covalent_radius;
    const double adj_a = adjoints[atom];
    double gx = 0.0, gy = 0.0, gz = 0.0;
    for (std::size_t other = lane; other < atoms; other += 32u) {
      if (other == atom) continue;
      const double dx = ax - xyz[3 * other];
      const double dy = ay - xyz[3 * other + 1];
      const double dz = az - xyz[3 * other + 2];
      const double r2 = dx * dx + dy * dy + dz * dz;
      if (atm_cn_cutoff > 0.0 && r2 > atm_cn_cut2) continue;
      const double r = sqrt(r2);
      const double radius = r_cov_a + tables.elements[z[other] - 1].covalent_radius;
      double coordination[2];
      ::generativeqc::generated::dispersion::d3_coordination(r, radius, coordination);
      const double scale = (adj_a + adjoints[other]) * coordination[1];
      gx += scale * dx;
      gy += scale * dy;
      gz += scale * dz;
    }
    gx = d3_warp_reduce_sum(gx);
    gy = d3_warp_reduce_sum(gy);
    gz = d3_warp_reduce_sum(gz);
    if (lane == 0u) {
      gradient[3 * atom] += gx;
      gradient[3 * atom + 1] += gy;
      gradient[3 * atom + 2] += gz;
    }
  }
}

/** Transactional post-ATM finiteness check and failure-slot clearing. */
__global__ void d3_atm_finalize_kernel(std::uint32_t systems, const std::uint32_t* offsets,
                                       const std::uint8_t* active,
                                       const std::uint8_t* want_gradient, D3Status* statuses,
                                       double* energies, double* gradients) {
  const auto system = static_cast<std::uint32_t>(blockIdx.x);
  if (system >= systems || !active[system]) return;
  const std::size_t begin = offsets[system];
  const std::size_t end = offsets[system + 1];
  const std::size_t atoms = end - begin;
  if (atoms < kD3CooperativeMinimumAtoms || atoms < 3) return;
  double* gradient = want_gradient[system] ? gradients + 3 * begin : nullptr;

  if (statuses[system] == D3Status::success) {
    if (threadIdx.x == 0 && !d3_detail::finite(energies[system]))
      d3_record_status(statuses, system, D3Status::numerical_failure);
    if (gradient) {
      for (std::size_t q = threadIdx.x; q < 3 * atoms; q += blockDim.x) {
        if (!d3_detail::finite(gradient[q]))
          d3_record_status(statuses, system, D3Status::numerical_failure);
      }
    }
  }
  __syncthreads();

  if (statuses[system] != D3Status::success) {
    if (threadIdx.x == 0) energies[system] = 0.0;
    if (gradient) {
      for (std::size_t q = threadIdx.x; q < 3 * atoms; q += blockDim.x) gradient[q] = 0.0;
    }
  }
}

}  // namespace

D3CudaOwner* create_d3_cuda_owner(int device_id, std::span<const std::uint32_t> offsets,
                                  std::span<const std::int32_t> atomic_numbers,
                                  const D3ResourceUsage& resources, std::string& detail,
                                  generativeqc_status& status) {
  status = GENERATIVEQC_STATUS_CUDA_ERROR;
  DeviceScope scope(device_id);
  if (scope.error() != cudaSuccess) {
    status = cuda_failure(scope.error(), "select D3 CUDA device", detail);
    return nullptr;
  }

  // Setup can throw while formatting a failure or staging a table. Retire
  // every partial allocation (and its ledger charge) on exception paths too.
  std::unique_ptr<D3CudaOwner, decltype(&destroy_d3_cuda_owner)> owner(new D3CudaOwner(),
                                                                       destroy_d3_cuda_owner);
  owner->device_id = device_id;
  owner->systems = static_cast<std::uint32_t>(offsets.size() - 1);
  owner->atoms = atomic_numbers.size();
  std::uint32_t max_atoms = 0;
  for (std::size_t s = 0; s + 1 < offsets.size(); ++s) {
    max_atoms = std::max<std::uint32_t>(max_atoms, offsets[s + 1] - offsets[s]);
  }
  owner->max_atoms = max_atoms;

  auto error = cudaStreamCreateWithFlags(&owner->stream, cudaStreamNonBlocking);
  if (error != cudaSuccess) {
    status = cuda_failure(error, "create D3 nonblocking stream", detail);
    return nullptr;
  }

  const auto atoms = static_cast<std::size_t>(owner->atoms);
  const auto systems = static_cast<std::size_t>(owner->systems);
  if (!allocate(owner->offsets, offsets.size(), detail) ||
      !allocate(owner->atomic_numbers, atoms, detail) ||
      !allocate(owner->coordinates, 3 * atoms, detail) ||
      !allocate(owner->active, systems, detail) ||
      !allocate(owner->want_gradient, systems, detail) ||
      !allocate(owner->statuses, systems, detail) || !allocate(owner->energies, systems, detail) ||
      !allocate(owner->gradients, 3 * atoms, detail) ||
      !allocate(owner->workspace, d3_ragged_workspace_elements(atoms), detail) ||
      !allocate(owner->elements, d3_data::kElements.size(), detail) ||
      !allocate(owner->pairs, d3_data::kPairs.size(), detail) ||
      !allocate(owner->reference_cn, d3_data::kReferenceCn.size(), detail) ||
      !allocate(owner->reference_c6, d3_data::kReferenceC6.size(), detail)) {
    status = GENERATIVEQC_STATUS_OUT_OF_MEMORY;
    destroy_d3_cuda_owner(owner.release());
    return nullptr;
  }

  if (!upload(owner->stream, owner->offsets, offsets.data(), offsets.size(), detail) ||
      !upload(owner->stream, owner->atomic_numbers, atomic_numbers.data(), atoms, detail) ||
      !upload(owner->stream, owner->elements, d3_data::kElements.data(), d3_data::kElements.size(),
              detail) ||
      !upload(owner->stream, owner->pairs, d3_data::kPairs.data(), d3_data::kPairs.size(),
              detail) ||
      !upload(owner->stream, owner->reference_cn, d3_data::kReferenceCn.data(),
              d3_data::kReferenceCn.size(), detail) ||
      !upload(owner->stream, owner->reference_c6, d3_data::kReferenceC6.data(),
              d3_data::kReferenceC6.size(), detail)) {
    destroy_d3_cuda_owner(owner.release());
    return nullptr;
  }

  error = cudaStreamSynchronize(owner->stream);
  if (error != cudaSuccess) {
    status = cuda_failure(error, "synchronize D3 setup", detail);
    destroy_d3_cuda_owner(owner.release());
    return nullptr;
  }

  (void)resources;
  status = GENERATIVEQC_STATUS_SUCCESS;
  return owner.release();
}

void destroy_d3_cuda_owner(D3CudaOwner* owner) noexcept {
  if (!owner) return;
  DeviceScope scope(owner->device_id);
  if (scope.error() == cudaSuccess) {
    if (owner->stream) cudaStreamSynchronize(owner->stream);
    runtime::resource_cuda_free(owner->reference_c6);
    runtime::resource_cuda_free(owner->reference_cn);
    runtime::resource_cuda_free(owner->pairs);
    runtime::resource_cuda_free(owner->elements);
    runtime::resource_cuda_free(owner->workspace);
    runtime::resource_cuda_free(owner->gradients);
    runtime::resource_cuda_free(owner->energies);
    runtime::resource_cuda_free(owner->statuses);
    runtime::resource_cuda_free(owner->want_gradient);
    runtime::resource_cuda_free(owner->active);
    runtime::resource_cuda_free(owner->coordinates);
    runtime::resource_cuda_free(owner->atomic_numbers);
    runtime::resource_cuda_free(owner->offsets);
    if (owner->stream) cudaStreamDestroy(owner->stream);
  }
  delete owner;
}

generativeqc_status execute_d3_cuda(D3CudaOwner* owner, const D3ModelParameters& parameters,
                                    std::span<const double> coordinates,
                                    std::span<const std::uint8_t> active,
                                    std::span<const std::uint8_t> want_gradient,
                                    std::vector<D3Status>& statuses, std::vector<double>& energies,
                                    std::vector<double>& gradients, std::string& detail) {
  if (!owner || coordinates.size() != 3 * owner->atoms || active.size() != owner->systems ||
      want_gradient.size() != owner->systems) {
    detail = "invalid D3 CUDA replay shape";
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }

  DeviceScope scope(owner->device_id);
  if (scope.error() != cudaSuccess)
    return cuda_failure(scope.error(), "select D3 CUDA replay device", detail);

  struct ReplayDrain {
    cudaStream_t stream{};
    bool drained{false};
    ~ReplayDrain() noexcept {
      if (!drained && stream) (void)cudaStreamSynchronize(stream);
    }
  } replay_drain{owner->stream};

  auto copy_h2d = [&](void* destination, const void* source, std::size_t bytes,
                      const char* action) -> generativeqc_status {
    const auto error =
        cudaMemcpyAsync(destination, source, bytes, cudaMemcpyHostToDevice, owner->stream);
    return error == cudaSuccess ? GENERATIVEQC_STATUS_SUCCESS : cuda_failure(error, action, detail);
  };

  generativeqc_status status = copy_h2d(owner->coordinates, coordinates.data(),
                                        coordinates.size_bytes(), "upload D3 changed coordinates");
  if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
  status = copy_h2d(owner->active, active.data(), active.size_bytes(), "upload D3 active mask");
  if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
  status = copy_h2d(owner->want_gradient, want_gradient.data(), want_gradient.size_bytes(),
                    "upload D3 gradient mask");
  if (status != GENERATIVEQC_STATUS_SUCCESS) return status;

  // Failed, inactive and energy-only rows are copied with successful peers.
  // Initialize every publication slot rather than returning stale device data.
  const auto clear =
      cudaMemsetAsync(owner->gradients, 0, gradients.size() * sizeof(double), owner->stream);
  if (clear != cudaSuccess) return cuda_failure(clear, "clear D3 gradient publication", detail);
  const D3Tables tables{owner->elements, owner->pairs, owner->reference_cn, owner->reference_c6};
  d3_ragged_kernel<<<owner->systems, kD3CooperativeThreads, 0, owner->stream>>>(
      owner->systems, owner->offsets, owner->atomic_numbers, owner->coordinates, owner->active,
      owner->want_gradient, parameters, tables, owner->workspace, owner->statuses, owner->energies,
      owner->gradients);
  auto error = cudaGetLastError();
  if (error != cudaSuccess) return cuda_failure(error, "launch D3 ragged CUDA kernel", detail);

  if (parameters.atm_enabled && parameters.atm.s9 != 0.0 &&
      owner->max_atoms >= kD3CooperativeMinimumAtoms &&
      d3_atm_detail::valid_parameters(parameters.atm)) {
    const std::uint64_t max_pairs =
        static_cast<std::uint64_t>(owner->max_atoms) * (owner->max_atoms - 1u) / 2u;
    constexpr std::uint64_t kAtmWarpsPerBlock = kD3AtmThreads / 32u;
    const std::uint64_t pair_blocks = (max_pairs + kAtmWarpsPerBlock - 1u) / kAtmWarpsPerBlock;
    const std::uint32_t atm_blocks =
        owner->systems >= 512u
            ? 1u
            : static_cast<std::uint32_t>(std::max<std::uint64_t>(
                  1u, std::min<std::uint64_t>(pair_blocks, 1024u / owner->systems)));
    const dim3 atm_grid(owner->systems, atm_blocks, 1u);
    d3_atm_pairs_kernel<<<atm_grid, kD3AtmThreads, 0, owner->stream>>>(
        owner->systems, owner->offsets, owner->atomic_numbers, owner->coordinates, owner->active,
        owner->want_gradient, parameters, tables, owner->workspace, owner->statuses,
        owner->energies, owner->gradients);
    error = cudaGetLastError();
    if (error != cudaSuccess) return cuda_failure(error, "launch D3 ATM CUDA kernel", detail);

    if (std::any_of(want_gradient.begin(), want_gradient.end(),
                    [](std::uint8_t value) { return value != 0; })) {
      constexpr std::uint64_t kPullbackWarps = kD3PullbackThreads / 32u;
      const std::uint64_t atom_warp_blocks =
          (owner->max_atoms + kPullbackWarps - 1u) / kPullbackWarps;
      const std::uint32_t pullback_blocks =
          owner->systems >= 256u
              ? 1u
              : static_cast<std::uint32_t>(std::max<std::uint64_t>(
                    1u, std::min<std::uint64_t>(atom_warp_blocks, 512u / owner->systems)));
      const dim3 pullback_grid(owner->systems, pullback_blocks, 1u);
      d3_atm_cn_pullback_kernel<<<pullback_grid, kD3PullbackThreads, 0, owner->stream>>>(
          owner->systems, owner->offsets, owner->atomic_numbers, owner->coordinates, owner->active,
          owner->want_gradient, parameters, tables, owner->workspace, owner->statuses,
          owner->gradients);
      error = cudaGetLastError();
      if (error != cudaSuccess)
        return cuda_failure(error, "launch D3 ATM pullback CUDA kernel", detail);
    }

    d3_atm_finalize_kernel<<<owner->systems, kD3CooperativeThreads, 0, owner->stream>>>(
        owner->systems, owner->offsets, owner->active, owner->want_gradient, owner->statuses,
        owner->energies, owner->gradients);
    error = cudaGetLastError();
    if (error != cudaSuccess)
      return cuda_failure(error, "launch D3 ATM finalize CUDA kernel", detail);
  }

  auto copy_d2h = [&](void* destination, const void* source, std::size_t bytes,
                      const char* action) -> generativeqc_status {
    const auto copy_error =
        cudaMemcpyAsync(destination, source, bytes, cudaMemcpyDeviceToHost, owner->stream);
    return copy_error == cudaSuccess ? GENERATIVEQC_STATUS_SUCCESS
                                     : cuda_failure(copy_error, action, detail);
  };

  status = copy_d2h(statuses.data(), owner->statuses, statuses.size() * sizeof(D3Status),
                    "download D3 statuses");
  if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
  status = copy_d2h(energies.data(), owner->energies, energies.size() * sizeof(double),
                    "download D3 energies");
  if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
  if (std::any_of(want_gradient.begin(), want_gradient.end(),
                  [](std::uint8_t value) { return value != 0; })) {
    status = copy_d2h(gradients.data(), owner->gradients, gradients.size() * sizeof(double),
                      "download D3 gradients");
    if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
  }

  error = cudaStreamSynchronize(owner->stream);
  replay_drain.drained = true;
  return error == cudaSuccess ? GENERATIVEQC_STATUS_SUCCESS
                              : cuda_failure(error, "synchronize D3 CUDA replay", detail);
}

}  // namespace generativeqc::dft::dispersion
