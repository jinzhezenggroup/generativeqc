#include <cuda_runtime.h>

#include <algorithm>
#include <limits>
#include <stdexcept>

#include "api/error.hpp"
#include "generated_ecp_ao.cuh"
#include "integrals/ecp_cuda.hpp"
#include "integrals/ecp_f12_catalog.hpp"
#include "molecule/basis.hpp"
#include "runtime/bounded_workspace.hpp"
#include "runtime/resource_cuda.cuh"

namespace generativeqc::integrals {
namespace {
static_assert(sizeof(EcpSpherePoint::harmonics) / sizeof(double) == generated::ecp_projector_count);
constexpr int projector_count = generated::ecp_projector_count;
struct Primitive {
  double exponent, coefficient;
};
struct Component {
  unsigned x, y, z;
  double coefficient;
};
struct AO {
  int atom, primitive_offset, primitive_count, term_count;
  double x, y, z;
  Component components[molecule::kMaximumF12AoExpansionTerms];
};
struct Four {
  double v[4];
};
__global__ void evaluate_ao(const AO* aos, const Primitive* primitives,
                            const EcpSpherePoint* sphere, const EcpRadialPoint* radial, int n,
                            int nq, int nr, double cx, double cy, double cz, bool derivatives,
                            Four* values) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= nr * n * nq) return;
  const int q = i % nq, a = (i / nq) % n, r = i / (nq * n);
  values[i] = generated::ecp_evaluate_ao<Four>(aos[a], primitives, sphere[q], radial[r].r, cx, cy,
                                               cz, derivatives);
}
__global__ void project(const Four* values, const EcpSpherePoint* sphere, int n, int nq, int nr,
                        bool derivatives, Four* projections) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= nr * n * projector_count) return;
  const int m = i % projector_count, a = (i / projector_count) % n, r = i / (projector_count * n);
  projections[i] = generated::ecp_project(values + (r * n + a) * nq, sphere, nq, m, derivatives);
}
__global__ void contract(const AO* aos, const core::EcpTerm* terms, int nt,
                         const EcpSpherePoint* sphere, const EcpRadialPoint* radii,
                         const Four* values, const Four* projections, int n, int nq, int nr,
                         int center, int ncoord, double* output) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n * n) return;
  const int b = i % n, a = i / n;
  if (b > a) return;
  const int size = n * n, stride = size * (1 + ncoord);
  // Each AO pair owns its radial loop. Keep the original FP64 addition order
  // while AO evaluation and projection expose several independent layers.
  for (int r = 0; r < nr; ++r) {
    double parts[2][10];
    generated::ecp_contract(terms, nt, radii[r], sphere, nq, center, values + (r * n + a) * nq,
                            values + (r * n + b) * nq, projections + (r * n + a) * projector_count,
                            projections + (r * n + b) * projector_count, ncoord != 0, parts);
    for (int part = 0; part < 2; ++part)
      for (int transpose = 0; transpose < (a == b ? 1 : 2); ++transpose) {
        const int item = transpose ? b * n + a : a * n + b;
        double* out = output + part * stride;
        atomicAdd(out + item, parts[part][0]);
        if (ncoord)
          for (int d = 0; d < 3; ++d) {
            atomicAdd(out + (1 + aos[a].atom * 3 + d) * size + item, parts[part][d + 1]);
            atomicAdd(out + (1 + aos[b].atom * 3 + d) * size + item, parts[part][d + 4]);
            atomicAdd(out + (1 + center * 3 + d) * size + item, parts[part][d + 7]);
          }
      }
  }
}
__global__ void consume(const double* output, int size, int ncoord, double* hcore,
                        const double* density, double* forces, double derivative_scale) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  const int stride = size * (1 + ncoord);
  if (hcore && i < size)
    hcore[i] = generated::ecp_add_operator(hcore[i], output[i], output[stride + i]);
  if (forces && i < ncoord) {
    forces[i] += derivative_scale * generated::ecp_force_component(output + (1 + i) * size,
                                                                   output + stride + (1 + i) * size,
                                                                   density, size);
  }
}
__global__ void contract_gradient_parts(const double* panels, int matrix, int coordinates,
                                        const double* alpha, const double* beta, double* output) {
  const int slot = blockIdx.x * blockDim.x + threadIdx.x;
  if (slot >= 2 * coordinates) return;
  const int part = slot / coordinates, coordinate = slot % coordinates;
  const auto* derivatives = panels + (part * (1 + coordinates) + 1 + coordinate) * matrix;
  double sum = 0.0;
  for (int pair = 0; pair < matrix; ++pair) {
    const double weight = alpha[pair] + (beta ? beta[pair] : 0.0);
    sum += generated::ecp_weighted_term(weight, derivatives[pair], 0.0);
  }
  output[slot] = sum;
}
struct CudaFailure {
  cudaError_t status;
};
void check(cudaError_t status) {
  if (status != cudaSuccess) throw CudaFailure{status};
}
// ECP callers may own resources on another device. Keep the thread's prior
// selection alive through cleanup, including failures after partial staging.
struct DeviceGuard {
  int previous{};
  DeviceGuard() { check(cudaGetDevice(&previous)); }
  ~DeviceGuard() { (void)cudaSetDevice(previous); }
};
generativeqc_status map_ecp_exception(std::string& detail) {
  try {
    throw;
  } catch (const CudaFailure& error) {
    detail = cudaGetErrorString(error.status);
    return error.status == cudaErrorMemoryAllocation ? GENERATIVEQC_STATUS_OUT_OF_MEMORY
                                                     : GENERATIVEQC_STATUS_CUDA_ERROR;
  } catch (...) {
    return api::map_exception(&detail);
  }
}
__global__ void check_grid(const double* coarse, const double* fine, int size, int stride,
                           int* failed) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= 2 * stride) return;
  if (!generated::ecp_grid_pair_accepted(coarse[i], fine[i], (i % stride) >= size))
    atomicExch(failed, 1);
}
struct Arena {
  cudaStream_t stream;
  std::vector<void*> allocations;
  ~Arena() {
    (void)cudaStreamSynchronize(stream);
    for (auto p : allocations) (void)runtime::resource_cuda_free(p);
  }
  template <class T>
  T* allocate(std::size_t n, const T* source = nullptr) {
    void* pointer = nullptr;
    bool host_oom = false;
    const auto status = runtime::resource_cuda_malloc(&pointer, n * sizeof(T), &host_oom);
    // Registry metadata OOM shares CUDA's status but cannot authorize a radial
    // staging retry. The allocator has already released and uncharged storage.
    if (host_oom) throw std::bad_alloc();
    check(status);
    try {
      allocations.push_back(pointer);
    } catch (...) {
      (void)runtime::resource_cuda_free(pointer);
      throw;
    }
    if (source)
      check(cudaMemcpyAsync(pointer, source, n * sizeof(T), cudaMemcpyHostToDevice, stream));
    return static_cast<T*>(pointer);
  }
};
constexpr auto index_limit = static_cast<std::size_t>(std::numeric_limits<int>::max());

std::size_t ecp_panel_stride(const core::System& system, std::size_t aos, bool derivatives) {
  // Generated matrix/coordinate offsets are signed ints. Enforce that actual
  // representability constraint rather than a historical molecular-size cap.
  // The convergence kernel indexes both local/nonlocal panels, including
  // rounded-up launch lanes, with signed int arithmetic.
  constexpr auto panel_limit = (index_limit - 127) / 2;
  const auto atoms = system.atoms.size();
  // Values still pass signed center indices to the contraction kernel, but
  // only derivatives append three matrix panels per atom.
  if (!atoms || atoms - 1 > index_limit || !aos || aos > panel_limit / aos ||
      (derivatives && atoms > (panel_limit / (aos * aos) - 1) / 3) || system.ecp_terms.empty() ||
      system.ecp_terms.size() > index_limit)
    throw std::invalid_argument(
        "ECP CUDA matrix/coordinate offsets exceed the generated index type");
  return aos * aos * (1 + (derivatives ? 3 * atoms : 0));
}

unsigned ecp_radial_tile(std::size_t aos, std::size_t nodes, unsigned radial, unsigned polar) {
  const auto width = std::max<std::size_t>(nodes, projector_count);
  if (!nodes || aos > (index_limit - 127) / width)
    throw std::overflow_error("ECP angular staging exceeds the generated index type");
  return std::min<std::size_t>(std::min(radial, generated::ecp_cuda_radial_tile(aos, polar)),
                               (index_limit - 127) / (aos * width));
}

void run(const core::System& system, unsigned radial, unsigned polar, bool derivatives,
         cudaStream_t stream, EcpData* export_result, double* hcore, const double* density,
         double* forces, bool convergence = false, double derivative_scale = 1.0,
         const double* beta_density = nullptr, std::span<double> gradient = {},
         bool allow_cartesian_g_for_spherical_parent = false) {
  const auto n = molecule::ao_count(system);
  const auto stride = ecp_panel_stride(system, n, derivatives);
  const unsigned max_orbital_angular =
      is_qualified_small_core_mdf_ecp_system(system)
          ? std::min(6U, generated::ecp_max_orbital_angular)
          : (allow_cartesian_g_for_spherical_parent
                 ? std::min(4U, generated::ecp_max_orbital_angular)
                 : std::min(3U, generated::ecp_max_orbital_angular));
  std::vector<AO> aos;
  std::vector<Primitive> primitives;
  for (const auto& shell : system.shells) {
    if (shell.angular_momentum > max_orbital_angular)
      throw std::invalid_argument("ECP AO expansion exceeds validated domain");
    const auto& atom = system.atoms[shell.atom_index];
    const auto offset = primitives.size();
    if (shell.primitives.size() > index_limit || offset > index_limit - shell.primitives.size())
      throw std::overflow_error("ECP primitive offsets exceed the generated index type");
    for (const auto& p : shell.primitives) primitives.push_back({p.exponent, p.coefficient});
    for (const auto& expansion :
         molecule::ao_expansions(shell.angular_momentum, system.basis_representation)) {
      if (expansion.size() > molecule::kMaximumF12AoExpansionTerms)
        throw std::invalid_argument("ECP AO expansion exceeds validated domain");
      AO ao{static_cast<int>(shell.atom_index),
            static_cast<int>(offset),
            static_cast<int>(shell.primitives.size()),
            static_cast<int>(expansion.size()),
            atom.position[0],
            atom.position[1],
            atom.position[2],
            {}};
      for (unsigned t = 0; t < expansion.size(); ++t) {
        const auto& v = expansion[t];
        ao.components[t] = {v.component[0], v.component[1], v.component[2],
                            generated::ecp_component_coefficient(v.component[0], v.component[1],
                                                                 v.component[2], v.coefficient)};
      }
      aos.push_back(ao);
    }
  }
  const int ncoord = derivatives ? static_cast<int>(system.atoms.size() * 3) : 0;
  const std::size_t size = n * n;
  // The compiler schedule bounds staging independently of radial grid length.
  Arena arena{stream, {}};
  auto daos = arena.allocate(aos.size(), aos.data());
  auto dprimitives = arena.allocate(primitives.size(), primitives.data());
  auto dterms = arena.allocate(system.ecp_terms.size(), system.ecp_terms.data());
  auto output = arena.allocate<double>(2 * stride);
  auto evaluate_grid = [&](unsigned nr, unsigned na, double* destination) {
    std::vector<EcpRadialPoint> radial_grid;
    std::vector<EcpSpherePoint> sphere;
    ecp_quadrature(nr, na, radial_grid, sphere);
    unsigned tile = ecp_radial_tile(n, sphere.size(), nr, na);
    const int nq = sphere.size();
    Arena grid{stream, {}};
    auto dsphere = grid.allocate(sphere.size(), sphere.data());
    auto dradii = grid.allocate(radial_grid.size(), radial_grid.data());
    Four* staging = nullptr;
    try {
      staging = grid.allocate<Four>(tile * n * (nq + projector_count));
    } catch (const CudaFailure& error) {
      if (error.status != cudaErrorMemoryAllocation || tile == 1) throw;
      // Optional batching may exhaust either the active ledger or the device.
      // A failed allocation owns no staging. Clear that OOM before retrying
      // the original bounded schedule; other CUDA/host errors propagate.
      (void)cudaGetLastError();
      tile = 1;
      staging = grid.allocate<Four>(n * (nq + projector_count));
    }
    auto values = staging;
    auto projections = staging + tile * n * nq;
    check(cudaMemsetAsync(destination, 0, 2 * stride * sizeof(double), stream));
    for (unsigned c = 0; c < system.atoms.size(); ++c) {
      const auto& atom = system.atoms[c];
      if (!atom.ecp_core) continue;
      for (unsigned r = 0; r < nr; r += tile) {
        const unsigned count = std::min(tile, nr - r);
        evaluate_ao<<<(count * n * nq + 127) / 128, 128, 0, stream>>>(
            daos, dprimitives, dsphere, dradii + r, n, nq, count, atom.position[0],
            atom.position[1], atom.position[2], derivatives, values);
        project<<<(count * n * projector_count + 127) / 128, 128, 0, stream>>>(
            values, dsphere, n, nq, count, derivatives, projections);
        contract<<<(size + 127) / 128, 128, 0, stream>>>(daos, dterms, system.ecp_terms.size(),
                                                         dsphere, dradii + r, values, projections,
                                                         n, nq, count, c, ncoord, destination);
        check(cudaPeekAtLastError());
      }
    }
    check(cudaStreamSynchronize(stream));
  };
  if (convergence) {
    auto coarse = arena.allocate<double>(2 * stride);
    evaluate_grid(generated::ecp_coarse_radial_points, generated::ecp_coarse_polar_points, coarse);
    evaluate_grid(generated::ecp_refined_radial_points, generated::ecp_refined_polar_points,
                  output);
    auto failed = arena.allocate<int>(1);
    check(cudaMemsetAsync(failed, 0, sizeof(int), stream));
    check_grid<<<(2 * stride + 127) / 128, 128, 0, stream>>>(coarse, output, size, stride, failed);
    check(cudaPeekAtLastError());
    int host_failed = 0;
    check(cudaMemcpyAsync(&host_failed, failed, sizeof(int), cudaMemcpyDeviceToHost, stream));
    check(cudaStreamSynchronize(stream));
    if (host_failed)
      throw std::runtime_error(
          "ECP quadrature convergence gate failed; input outside validated execution domain");
  } else {
    evaluate_grid(radial, polar, output);
  }
  if (hcore || forces) {
    consume<<<(std::max(size, static_cast<std::size_t>(ncoord)) + 127) / 128, 128, 0, stream>>>(
        output, size, ncoord, hcore, density, forces, derivative_scale);
    check(cudaPeekAtLastError());
  }
  if (!gradient.empty()) {
    auto* compact = arena.allocate<double>(gradient.size());
    contract_gradient_parts<<<(gradient.size() + 127) / 128, 128, 0, stream>>>(
        output, size, ncoord, density, beta_density, compact);
    check(cudaPeekAtLastError());
    check(cudaMemcpyAsync(gradient.data(), compact, gradient.size_bytes(), cudaMemcpyDeviceToHost,
                          stream));
  }
  if (export_result) {
    auto& out = *export_result;
    out = EcpData{n,
                  static_cast<std::size_t>(ncoord),
                  std::vector<double>(size),
                  std::vector<double>(size),
                  std::vector<double>(size * ncoord),
                  std::vector<double>(size * ncoord)};
    check(cudaMemcpyAsync(out.local.data(), output, size * sizeof(double), cudaMemcpyDeviceToHost,
                          stream));
    check(cudaMemcpyAsync(out.nonlocal.data(), output + stride, size * sizeof(double),
                          cudaMemcpyDeviceToHost, stream));
    if (ncoord) {
      check(cudaMemcpyAsync(out.local_derivative.data(), output + size,
                            size * ncoord * sizeof(double), cudaMemcpyDeviceToHost, stream));
      check(cudaMemcpyAsync(out.nonlocal_derivative.data(), output + stride + size,
                            size * ncoord * sizeof(double), cudaMemcpyDeviceToHost, stream));
    }
  }
  check(cudaStreamSynchronize(stream));
}
}  // namespace

EcpCudaAddCapacity quote_ecp_cuda_add(const core::System& system, bool derivatives) {
  if (system.ecp_terms.empty()) return {};
  using runtime::size_add;
  using runtime::size_mul;
  const auto aos = molecule::ao_count(system);
  const auto stride = ecp_panel_stride(system, aos, derivatives);
  const unsigned max_orbital_angular = is_qualified_small_core_mdf_ecp_system(system)
                                           ? std::min(6U, generated::ecp_max_orbital_angular)
                                           : std::min(3U, generated::ecp_max_orbital_angular);
  std::size_t primitives{};
  for (const auto& shell : system.shells) {
    if (shell.angular_momentum > max_orbital_angular)
      throw std::invalid_argument("ECP AO expansion exceeds validated domain");
    primitives = size_add(primitives, shell.primitives.size());
    if (primitives > index_limit)
      throw std::overflow_error("ECP primitive offsets exceed the generated index type");
    for (const auto& expansion :
         molecule::ao_expansions(shell.angular_momentum, system.basis_representation))
      if (expansion.size() > molecule::kMaximumF12AoExpansionTerms)
        throw std::invalid_argument("ECP AO expansion exceeds validated domain");
  }
  const auto ao_bytes =
      size_add(size_mul(aos, sizeof(AO)), size_mul(primitives, sizeof(Primitive)));
  const auto metadata =
      size_add(ao_bytes, size_mul(system.ecp_terms.size(), sizeof(core::EcpTerm)));
  const auto output = size_mul(stride, 4 * sizeof(double));  // local/nonlocal, coarse/refined
  const auto grid = [&](unsigned radial, unsigned polar) {
    const auto nodes = size_mul(2, size_mul(polar, polar));
    const auto tile = ecp_radial_tile(aos, nodes, radial, polar);
    const auto grid_data =
        size_add(size_mul(nodes, sizeof(EcpSpherePoint)), size_mul(radial, sizeof(EcpRadialPoint)));
    const auto staging =
        size_mul(size_mul(tile, aos), size_mul(nodes + projector_count, sizeof(Four)));
    // The host also keeps the temporary roots and quadrature weights. Allow
    // for vector growth in the packers, not a second copy of the device panels.
    return EcpCudaAddCapacity{size_add(grid_data, staging),
                              size_add(size_mul(4, grid_data), size_mul(radial + polar, 64))};
  };
  const auto coarse = grid(generated::ecp_coarse_radial_points, generated::ecp_coarse_polar_points);
  const auto fine = grid(generated::ecp_refined_radial_points, generated::ecp_refined_polar_points);
  return {size_add(size_add(metadata, output),
                   std::max({coarse.device_bytes, fine.device_bytes, sizeof(int)})),
          size_add(size_mul(4, ao_bytes),
                   std::max(coarse.host_staging_bytes, fine.host_staging_bytes))};
}

EcpCudaAddCapacity quote_ecp_cuda_gradient(const core::System& system) {
  auto capacity = quote_ecp_cuda_add(system, true);
  capacity.device_bytes = runtime::size_add(
      capacity.device_bytes, runtime::size_mul(system.atoms.size(), 6 * sizeof(double)));
  return capacity;
}

generativeqc_status ecp_gradient_cuda(int device, const core::System& system, void* stream,
                                      std::span<const double> alpha, std::span<const double> beta,
                                      std::span<double> output, std::size_t maximum_device_bytes,
                                      std::string& detail) {
  try {
    const auto aos = molecule::ao_count(system);
    const auto matrix = runtime::size_mul(aos, aos);
    if (!stream || !alpha.data() || alpha.size() != matrix ||
        (!beta.empty() && beta.size() != matrix) || system.ecp_terms.empty() ||
        output.size() != runtime::size_mul(system.atoms.size(), 6))
      throw std::invalid_argument("invalid CUDA ECP stationary gradient binding");
    if (quote_ecp_cuda_gradient(system).device_bytes > maximum_device_bytes) throw std::bad_alloc();
    DeviceGuard device_guard;
    check(cudaSetDevice(device));
    run(system, 0, 0, true, static_cast<cudaStream_t>(stream), nullptr, nullptr, alpha.data(),
        nullptr, true, 1.0, beta.empty() ? nullptr : beta.data(), output);
    return GENERATIVEQC_STATUS_SUCCESS;
  } catch (...) {
    return map_ecp_exception(detail);
  }
}

generativeqc_status ecp_integrals_cuda(int device, const core::System& system, unsigned radial,
                                       unsigned polar, bool derivatives, EcpData& output,
                                       std::string& detail, bool convergence,
                                       bool allow_cartesian_g_for_spherical_parent) {
  try {
    if (!convergence) {
      const auto status = validate_ecp_cuda_grid(radial, polar, detail);
      if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
    }
    DeviceGuard device_guard;
    check(cudaSetDevice(device));
    run(system, radial, polar, derivatives, nullptr, &output, nullptr, nullptr, nullptr,
        convergence, 1.0, nullptr, {}, allow_cartesian_g_for_spherical_parent);
    return GENERATIVEQC_STATUS_SUCCESS;
  } catch (...) {
    return map_ecp_exception(detail);
  }
}
generativeqc_status add_ecp_cuda(int device, const core::System& system, void* stream,
                                 double* hcore, const double* density, double* forces,
                                 std::string& detail, double derivative_scale) {
  if (system.ecp_terms.empty()) return GENERATIVEQC_STATUS_SUCCESS;
  try {
    if (forces && !density) throw std::invalid_argument("ECP force requires density weights");
    DeviceGuard device_guard;
    check(cudaSetDevice(device));
    run(system, generated::ecp_coarse_radial_points, generated::ecp_coarse_polar_points,
        forces != nullptr, static_cast<cudaStream_t>(stream), nullptr, hcore, density, forces, true,
        derivative_scale);
    return GENERATIVEQC_STATUS_SUCCESS;
  } catch (...) {
    return map_ecp_exception(detail);
  }
}
bool is_qualified_spherical_g_ecp_cuda_system(const core::System& system) {
  return is_qualified_small_core_mdf_ecp_system(system);
}
}  // namespace generativeqc::integrals
