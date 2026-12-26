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
inline constexpr std::size_t kD3CooperativeMinimumAtoms = 8;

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
    double value = 0.0;
    for (std::size_t other = 0; other < atoms; ++other) {
      if (other == atom) continue;
      const double dx = xyz[3 * atom] - xyz[3 * other];
      const double dy = xyz[3 * atom + 1] - xyz[3 * other + 1];
      const double dz = xyz[3 * atom + 2] - xyz[3 * other + 2];
      const double r2 = dx * dx + dy * dy + dz * dz;
      if (!d3_detail::finite(r2) || r2 < 1.0e-12) {
        atomicMax(&failure, static_cast<int>(D3Status::numerical_failure));
        continue;
      }
      if (cn_cutoff > 0.0 && r2 > cn_cutoff * cn_cutoff) continue;
      const double radius = tables.elements[z[atom] - 1].covalent_radius +
                            tables.elements[z[other] - 1].covalent_radius;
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
    double partial_energy = 0.0;
    double adjoint = 0.0;
    double gx = 0.0, gy = 0.0, gz = 0.0;
    for (std::size_t other = 0; other < atoms; ++other) {
      if (other == atom) continue;
      const double dx = xyz[3 * atom] - xyz[3 * other];
      const double dy = xyz[3 * atom + 1] - xyz[3 * other + 1];
      const double dz = xyz[3 * atom + 2] - xyz[3 * other + 2];
      const double r2 = dx * dx + dy * dy + dz * dz;
      D3PairTerm term{};
      if (!d3_pair_term(atom, other, z, r2, parameters, tables, term)) {
        atomicMax(&failure, static_cast<int>(D3Status::numerical_failure));
        continue;
      }
      if (!term.included) continue;
      const auto c = d3_detail::coefficient(atom, other, z, tables, weights, derivatives);
      if (!d3_detail::finite(c.c6) || !d3_detail::finite(c.first_cn)) {
        atomicMax(&failure, static_cast<int>(D3Status::numerical_failure));
        continue;
      }
      if (other < atom) {
        const double pair_energy = -c.c6 * term.damping;
        const double next_energy = partial_energy + pair_energy;
        if (!d3_detail::finite(pair_energy) || !d3_detail::finite(next_energy)) {
          atomicMax(&failure, static_cast<int>(D3Status::numerical_failure));
          continue;
        }
        partial_energy = next_energy;
      }
      if (gradient) {
        adjoint += -c.first_cn * term.damping;
        const double scale = -c.c6 * term.radial_derivative_over_distance;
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
      double gx = gradient[3 * atom], gy = gradient[3 * atom + 1], gz = gradient[3 * atom + 2];
      for (std::size_t other = 0; other < atoms; ++other) {
        if (other == atom) continue;
        const double dx = xyz[3 * atom] - xyz[3 * other];
        const double dy = xyz[3 * atom + 1] - xyz[3 * other + 1];
        const double dz = xyz[3 * atom + 2] - xyz[3 * other + 2];
        const double r2 = dx * dx + dy * dy + dz * dz;
        if (cn_cutoff > 0.0 && r2 > cn_cutoff * cn_cutoff) continue;
        const double r = sqrt(r2);
        const double radius = tables.elements[z[atom] - 1].covalent_radius +
                              tables.elements[z[other] - 1].covalent_radius;
        double coordination[2];
        ::generativeqc::generated::dispersion::d3_coordination(r, radius, coordination);
        const double scale = (adjoints[atom] + adjoints[other]) * coordination[1];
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

  // Cooperative atom-centric ATM three-body stage: validates ATM parameters
  // identically to evaluate_d3_bj_atm, reuses already-computed CN weights when
  // cn_cutoff matches, eliminates FP64 atomics, and zeroes gradient publication
  // slots on any failure for transactional isolation.
  if (parameters.atm_enabled) {
    if (!d3_atm_detail::valid_parameters(parameters.atm)) {
      fail_and_clear(D3Status::invalid_argument);
      return;
    }
  }
  if (parameters.atm_enabled && parameters.atm.s9 != 0.0 && atoms >= 3) {
    const double atm_cn_cutoff = parameters.atm.cn_cutoff;
    if (atm_cn_cutoff != cn_cutoff) {
      for (std::size_t atom = threadIdx.x; atom < atoms; atom += blockDim.x) {
        double value = 0.0;
        for (std::size_t other = 0; other < atoms; ++other) {
          if (other == atom) continue;
          const double dx = xyz[3 * atom] - xyz[3 * other];
          const double dy = xyz[3 * atom + 1] - xyz[3 * other + 1];
          const double dz = xyz[3 * atom + 2] - xyz[3 * other + 2];
          const double r2 = dx * dx + dy * dy + dz * dz;
          if (!d3_detail::finite(r2) || r2 < 1.0e-12) {
            atomicMax(&failure, static_cast<int>(D3Status::numerical_failure));
            continue;
          }
          if (atm_cn_cutoff > 0.0 && r2 > atm_cn_cutoff * atm_cn_cutoff) continue;
          const double radius = tables.elements[z[atom] - 1].covalent_radius +
                                tables.elements[z[other] - 1].covalent_radius;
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

    const double atm_cut = parameters.atm.atm_cutoff;
    const double atm_cut2 = atm_cut * atm_cut;
    const double atm_sw = parameters.atm.atm_switch_width;
    const double s9 = parameters.atm.s9;
    for (std::size_t atom = threadIdx.x; atom < atoms; atom += blockDim.x) {
      double partial_energy = 0.0;
      double adjoint = 0.0;
      double gx = 0.0, gy = 0.0, gz = 0.0;
      // Energy-only only needs ordered triples k < j < atom; gradient needs every
      // unordered pair {j, k} with j != atom, k != atom to accumulate atom's gradient
      // and CN adjoint deterministically without cross-thread atomics.
      const std::size_t j_end = gradient ? atoms : atom;
      for (std::size_t j = 0; j < j_end; ++j) {
        if (j == atom) continue;
        const double xij = xyz[3 * atom] - xyz[3 * j];
        const double yij = xyz[3 * atom + 1] - xyz[3 * j + 1];
        const double zij = xyz[3 * atom + 2] - xyz[3 * j + 2];
        const double a = xij * xij + yij * yij + zij * zij;
        if (!d3_detail::finite(a) || a < 1.0e-12) {
          atomicMax(&failure, static_cast<int>(D3Status::numerical_failure));
          continue;
        }
        if (atm_cut > 0.0 && a > atm_cut2) continue;
        const double rij = sqrt(a);
        double dsij = 0.0;
        const double sij = d3_detail::smooth_cutoff(rij, atm_cut, atm_sw, dsij);
        const auto cij = d3_detail::coefficient(atom, j, z, tables, weights, derivatives);
        const double r0ij =
            kD3BjAtmRs9 * tables.pairs[d3_detail::pair_index(z[atom], z[j])].vdw_radius;

        for (std::size_t k = 0; k < j; ++k) {
          if (k == atom) continue;
          const double xik = xyz[3 * atom] - xyz[3 * k];
          const double yik = xyz[3 * atom + 1] - xyz[3 * k + 1];
          const double zik = xyz[3 * atom + 2] - xyz[3 * k + 2];
          const double xjk = xyz[3 * j] - xyz[3 * k];
          const double yjk = xyz[3 * j + 1] - xyz[3 * k + 1];
          const double zjk = xyz[3 * j + 2] - xyz[3 * k + 2];
          const double b = xik * xik + yik * yik + zik * zik;
          const double c = xjk * xjk + yjk * yjk + zjk * zjk;
          if (!d3_detail::finite(b) || !d3_detail::finite(c) || b < 1.0e-12 || c < 1.0e-12) {
            atomicMax(&failure, static_cast<int>(D3Status::numerical_failure));
            continue;
          }
          if (atm_cut > 0.0 && (b > atm_cut2 || c > atm_cut2)) continue;

          const auto cik = d3_detail::coefficient(atom, k, z, tables, weights, derivatives);
          const auto cjk = d3_detail::coefficient(j, k, z, tables, weights, derivatives);
          if (!(cij.c6 > 0.0 && cik.c6 > 0.0 && cjk.c6 > 0.0) || !d3_detail::finite(cij.c6) ||
              !d3_detail::finite(cik.c6) || !d3_detail::finite(cjk.c6)) {
            atomicMax(&failure, static_cast<int>(D3Status::numerical_failure));
            continue;
          }

          const double rik = sqrt(b);
          const double rjk = sqrt(c);
          double dsik = 0.0, dsjk = 0.0;
          const double sik = d3_detail::smooth_cutoff(rik, atm_cut, atm_sw, dsik);
          const double sjk = d3_detail::smooth_cutoff(rjk, atm_cut, atm_sw, dsjk);
          const double sw = sij * sik * sjk;

          const double r0ik =
              kD3BjAtmRs9 * tables.pairs[d3_detail::pair_index(z[atom], z[k])].vdw_radius;
          const double r0jk =
              kD3BjAtmRs9 * tables.pairs[d3_detail::pair_index(z[j], z[k])].vdw_radius;
          const double r0 = r0ij * r0ik * r0jk;
          if (!(r0 > 0.0) || !d3_detail::finite(r0)) {
            atomicMax(&failure, static_cast<int>(D3Status::numerical_failure));
            continue;
          }

          double atm[7]{};
          if (gradient) {
            ::generativeqc::generated::dispersion::atm(a, b, c, r0, cij.c6, cik.c6, cjk.c6, s9,
                                                       kD3BjAtmAlpha, atm);
          } else {
            ::generativeqc::generated::dispersion::atm<false>(a, b, c, r0, cij.c6, cik.c6, cjk.c6,
                                                              s9, kD3BjAtmAlpha, atm);
          }
          const double de = atm[0] * sw;
          if (!d3_detail::finite(de)) {
            atomicMax(&failure, static_cast<int>(D3Status::numerical_failure));
            continue;
          }
          if (j < atom) {
            const double next_energy = partial_energy + de;
            if (!d3_detail::finite(next_energy)) {
              atomicMax(&failure, static_cast<int>(D3Status::numerical_failure));
              continue;
            }
            partial_energy = next_energy;
          }
          if (gradient) {
            adjoint += sw * (atm[4] * cij.first_cn + atm[5] * cik.first_cn);
            double switched[4];
            ::generativeqc::generated::dispersion::atm_switch(atm[0], atm[1], atm[2], atm[3], sij,
                                                              sik, sjk, dsij, dsik, dsjk, rij, rik,
                                                              rjk, switched);
            gx += switched[1] * xij + switched[2] * xik;
            gy += switched[1] * yij + switched[2] * yik;
            gz += switched[1] * zij + switched[2] * zik;
          }
        }
      }
      cn[atom] = partial_energy;
      if (gradient) {
        adjoints[atom] = adjoint;
        gradient[3 * atom] += gx;
        gradient[3 * atom + 1] += gy;
        gradient[3 * atom + 2] += gz;
      }
    }
    __syncthreads();
    if (failure != 0) {
      fail_and_clear(static_cast<D3Status>(failure));
      return;
    }

    if (threadIdx.x == 0) {
      double energy = energies[system];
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
        double gx = gradient[3 * atom], gy = gradient[3 * atom + 1], gz = gradient[3 * atom + 2];
        for (std::size_t other = 0; other < atoms; ++other) {
          if (other == atom) continue;
          const double dx = xyz[3 * atom] - xyz[3 * other];
          const double dy = xyz[3 * atom + 1] - xyz[3 * other + 1];
          const double dz = xyz[3 * atom + 2] - xyz[3 * other + 2];
          const double r2 = dx * dx + dy * dy + dz * dz;
          if (atm_cn_cutoff > 0.0 && r2 > atm_cn_cutoff * atm_cn_cutoff) continue;
          const double r = sqrt(r2);
          const double radius = tables.elements[z[atom] - 1].covalent_radius +
                                tables.elements[z[other] - 1].covalent_radius;
          double coordination[2];
          ::generativeqc::generated::dispersion::d3_coordination(r, radius, coordination);
          const double scale = (adjoints[atom] + adjoints[other]) * coordination[1];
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
  }
  if (threadIdx.x == 0) statuses[system] = D3Status::success;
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
