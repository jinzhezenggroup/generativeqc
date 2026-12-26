#include <algorithm>
#include <array>
#include <climits>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <vector>

#include "dft/cuda_ks_grid_reference.hpp"
#include "dft/cuda_ks_projection_capacity.hpp"
#include "dft/cuda_ks_wb97mv_hessian.hpp"
#include "dft/cuda_ks_wb97mv_model.hpp"
#include "dft/dispersion/d3_response.hpp"
#include "dft/dispersion/d3_runtime.hpp"
#include "dft/dispersion/d4_runtime.hpp"
#include "dft/dispersion/d4_second_order.hpp"
#include "dft/dispersion/gcp_cuda.hpp"
#include "dft/dispersion/srb_gqc_rxn3c.hpp"
#include "dft/hessian_aot.hpp"
#include "integrals/coulomb_derivative_envelope.hpp"
#include "response/cuda_ks_cpks_reference.hpp"
#include "response/wb97mv_stationary_assembly.cuh"
#include "runtime/bounded_workspace.hpp"
#include "runtime/cuda_component_trace.hpp"
#include "runtime/resource_cuda.cuh"
#include "scf/cuda_density_fitting_device.hpp"
#include "scf/fock_prepared.hpp"
#include "solver/cuda/cholesky_provider.hpp"
#include "solver/cuda/symmetric_eigen_handles.hpp"
#include "tensor/cuda_contraction.cuh"
#include "tensor/cuda_runtime.cuh"
#include "tensor/cuda_square_linalg.hpp"

namespace generativeqc::dft {
namespace {
namespace maps = generativeqc_wb97mv_stationary_maps;
void require(bool condition, const char* message) {
  if (!condition) throw std::invalid_argument(message);
}
struct HessianCapacityExceeded final : std::runtime_error {
  using std::runtime_error::runtime_error;
};
void check(cudaError_t error, const char* phase = "stationary Hessian CUDA operation") {
  if (error == cudaErrorMemoryAllocation) throw std::bad_alloc();
  if (error != cudaSuccess)
    throw std::runtime_error(std::string(phase) + ": " + cudaGetErrorString(error));
}
std::size_t product(std::size_t first, std::size_t second) {
  require(!second || first <= SIZE_MAX / second, "stationary Hessian extent overflow");
  return first * second;
}
struct DrainOnFailure {
  cudaStream_t stream;
  bool active{true};
  ~DrainOnFailure() {
    // Failed submissions may leave earlier work borrowing caller/staging data.
    // The null handle is CUDA's valid default stream and must also drain.
    if (active) (void)cudaStreamSynchronize(stream);
  }
};
struct Layout {
  std::size_t bytes{};
  std::size_t reserve(std::size_t count, std::size_t size = sizeof(double)) {
    const auto offset = bytes, extra = product(count, size);
    require(extra <= SIZE_MAX - 255 && bytes <= SIZE_MAX - extra - 255,
            "stationary Hessian arena overflow");
    bytes = (bytes + extra + 255) / 256 * 256;
    return offset;
  }
};
struct Range {
  const void* pointer{};
  std::size_t bytes{};
};
bool disjoint(Range first, Range second) {
  const auto left = reinterpret_cast<std::uintptr_t>(first.pointer),
             right = reinterpret_cast<std::uintptr_t>(second.pointer);
  return left <= right ? right - left >= first.bytes : left - right >= second.bytes;
}
__global__ void finite(const double* input, std::size_t count, int* status) {
  for (std::size_t index = blockIdx.x * blockDim.x + threadIdx.x; index < count;
       index += static_cast<std::size_t>(blockDim.x) * gridDim.x)
    if (!isfinite(input[index])) atomicExch(status, 1);
}
__global__ void symmetric(const double* input, std::size_t count, double absolute, double relative,
                          int* status) {
  if (atomicAdd(status, 0)) return;
  for (std::size_t index = blockIdx.x * blockDim.x + threadIdx.x; index < count * count;
       index += static_cast<std::size_t>(blockDim.x) * gridDim.x) {
    const auto value = input[index], other = input[index % count * count + index / count];
    if (!isfinite(value) || !isfinite(other) ||
        fabs(value - other) > absolute + relative * fmax(fabs(value), fabs(other)))
      atomicExch(status, 1);
  }
}
__global__ void unit(double* output, std::size_t count, std::size_t coordinate) {
  for (std::size_t index = blockIdx.x * blockDim.x + threadIdx.x; index < count;
       index += static_cast<std::size_t>(blockDim.x) * gridDim.x)
    output[index] = index == coordinate ? 1.0 : 0.0;
}
__global__ void add_fitted_range(double* total, const double* range, std::size_t count) {
  for (std::size_t index = blockIdx.x * blockDim.x + threadIdx.x; index < count;
       index += static_cast<std::size_t>(blockDim.x) * gridDim.x)
    total[index] += range[index];
}

/** Cooperatively assemble and LU-factor the geometry-only EEQ system once per
 * Hessian owner directly into `d4_scratch` (matching `eeq_direction_layout`).
 * Reusing these factors across all 3N Hessian columns cuts EEQ LU from O(N^4)
 * on one GPU thread to O(N^3) across one 128-thread CTA with zero extra memory. */
__global__ void d4_eeq_factorize_cooperative(int atoms, const std::int32_t* numbers,
                                             const double* xyz, double total_charge,
                                             dispersion::EEQTables tables, double* scratch,
                                             int* status) {
  using namespace dispersion;
  using namespace dispersion::eeq_detail;
  __shared__ int shared_pivot;
  __shared__ int shared_stop;
  const int lane = static_cast<int>(threadIdx.x);
  const int width = static_cast<int>(blockDim.x);

  const auto capacity = eeq_direction_workspace_elements(atoms);
  if (lane == 0 && scratch && capacity) eeq_direction_layout(atoms, scratch).pivots[0] = -1;
  __syncthreads();
  if (!capacity || !tables.elements || !tables.charge_elements ||
      tables.element_count != kD4TableElementCount) {
    if (lane == 0) *status = static_cast<int>(D4Status::unsupported);
    return;
  }
  if (!eeq_detail::finite(total_charge) || !numbers || !xyz || !scratch) {
    if (lane == 0) *status = static_cast<int>(D4Status::invalid_argument);
    return;
  }
  bool unsupported_elem = false;
  bool invalid_coord = false;
  for (int atom = lane; atom < atoms; atom += width) {
    if (numbers[atom] < 1 || numbers[atom] > static_cast<int>(tables.element_count)) {
      unsupported_elem = true;
    } else {
      for (int axis = 0; axis < 3; ++axis)
        if (!eeq_detail::finite(xyz[3 * atom + axis])) invalid_coord = true;
    }
  }
  if (__syncthreads_or(unsupported_elem)) {
    if (lane == 0) *status = static_cast<int>(D4Status::unsupported);
    return;
  }
  if (__syncthreads_or(invalid_coord)) {
    if (lane == 0) *status = static_cast<int>(D4Status::invalid_argument);
    return;
  }

  const auto layout = eeq_direction_layout(atoms, scratch);
  const int extent = layout.extent;
  double* a = layout.lu;

  // Single-pass atom-centric assembly: each lane owns rows i = lane, lane+width, ...
  // with zero atomics and deterministic summation over j = 0..atoms-1.
  bool bad_pair = false;
  for (int i = lane; i < atoms; i += width) {
    const auto ei = tables.elements[numbers[i] - 1];
    const auto qi = tables.charge_elements[numbers[i] - 1];
    double cn_i = 0.0;
    for (int j = 0; j < atoms; ++j) {
      if (j == i) continue;
      double v[3];
      const double r2 = d4_detail::distance2(xyz, i, j, v);
      if (!eeq_detail::finite(r2) || r2 < 1.0e-12) {
        bad_pair = true;
        break;
      }
      const double r = sqrt(r2);
      if (r <= kEEQCutoff) {
        double count = 0.0, dcountdr = 0.0;
        eeq_cn_pair(ei, tables.elements[numbers[j] - 1], r, count, dcountdr);
        cn_i += count;
      }
      const auto qj = tables.charge_elements[numbers[j] - 1];
      const double gamma = 1.0 / sqrt(qi.radius * qi.radius + qj.radius * qj.radius);
      double coulomb[1];
      ::generativeqc::generated::dispersion::eeq_coulomb<false>(r, gamma, coulomb);
      a[static_cast<std::size_t>(i) * extent + j] = coulomb[0];
    }
    if (bad_pair) continue;
    layout.raw_cn[i] = cn_i;
    double rhs[2];
    ::generativeqc::generated::dispersion::eeq_rhs(cn_i, qi.chi, qi.kcnchi, rhs);
    layout.charges[i] = rhs[0];
    layout.rhs_slope[i] = rhs[1];
    a[static_cast<std::size_t>(i) * extent + i] = qi.eta + kSqrtTwoOverPi / qi.radius;
    a[static_cast<std::size_t>(i) * extent + atoms] = 1.0;
    a[static_cast<std::size_t>(atoms) * extent + i] = 1.0;
  }
  if (lane == 0) {
    a[static_cast<std::size_t>(atoms) * extent + atoms] = 0.0;
    layout.charges[atoms] = total_charge;
  }
  if (__syncthreads_or(bad_pair)) {
    if (lane == 0) *status = static_cast<int>(D4Status::invalid_argument);
    return;
  }

  // Exact partial-pivot LU matching `eeq_detail::lu_factor`, with parallel row swaps
  // and trailing submatrix updates across the CTA.
  for (int k = 0; k < extent; ++k) {
    if (lane == 0) {
      int pivot = k;
      double maximum = fabs(a[static_cast<std::size_t>(k) * extent + k]);
      for (int i = k + 1; i < extent; ++i) {
        const double value = fabs(a[static_cast<std::size_t>(i) * extent + k]);
        if (value > maximum) {
          maximum = value;
          pivot = i;
        }
      }
      shared_stop = (!(maximum > 1.0e-15) || !eeq_detail::finite(maximum)) ? 1 : 0;
      layout.pivots[k] = pivot;
      shared_pivot = pivot;
    }
    __syncthreads();
    const bool stop = shared_stop != 0;
    const int pivot = shared_pivot;
    __syncthreads();
    if (stop) {
      if (lane == 0) {
        layout.pivots[0] = -1;
        *status = static_cast<int>(D4Status::numerical_failure);
      }
      return;
    }
    if (pivot != k) {
      for (int j = lane; j < extent; j += width) {
        const auto p = static_cast<std::size_t>(pivot) * extent + j;
        const auto q = static_cast<std::size_t>(k) * extent + j;
        const double tmp = a[p];
        a[p] = a[q];
        a[q] = tmp;
      }
    }
    __syncthreads();
    const double diagonal = a[static_cast<std::size_t>(k) * extent + k];
    for (int i = k + 1 + lane; i < extent; i += width)
      a[static_cast<std::size_t>(i) * extent + k] /= diagonal;
    __syncthreads();
    const std::size_t rem = static_cast<std::size_t>(extent - k - 1);
    for (std::size_t e = static_cast<std::size_t>(lane); e < rem * rem;
         e += static_cast<std::size_t>(width)) {
      const int i = k + 1 + static_cast<int>(e / rem);
      const int j = k + 1 + static_cast<int>(e % rem);
      const double factor = a[static_cast<std::size_t>(i) * extent + k];
      a[static_cast<std::size_t>(i) * extent + j] -=
          factor * a[static_cast<std::size_t>(k) * extent + j];
    }
    __syncthreads();
  }
  if (lane == 0) {
    const bool ok = lu_solve(a, extent, layout.pivots, layout.charges);
    if (!ok) layout.pivots[0] = -1;
    *status = static_cast<int>(ok ? D4Status::success : D4Status::numerical_failure);
  }
}

/** Cooperative 256-thread directional D4-BJ/ATM/EEQ HVP kernel.
 * Parallelizes all 5 O(N^2) pair passes (atomic-free, 1 atom per lane) and the
 * O(N^3) ATM directional triplet loop across the CTA while reusing the exact
 * `d4_eeq_direction_workspace_elements(atoms)` scratch layout and prefactored
 * EEQ LU cache from `d4_eeq_factorize_cooperative`. Falls back on lane 0 to the
 * scalar reference path when no valid prefactored cache is present (e.g. during
 * CUDA graph capture) or for tiny molecules (`atoms <= 4`). */
__global__ void d4_correction_direction(int atoms, const std::int32_t* numbers, const double* xyz,
                                        const double* direction, double total_charge,
                                        dispersion::D4Parameters parameters,
                                        dispersion::D4Tables tables, dispersion::EEQTables charge,
                                        double* scratch, double* gradient, double* action,
                                        int* status, bool prefactored) {
  using namespace dispersion;
  const int lane = static_cast<int>(threadIdx.x);
  const int width = static_cast<int>(blockDim.x);
  const bool valid_cache = prefactored && scratch && eeq_direction_workspace_elements(atoms) > 0 &&
                           eeq_detail::eeq_direction_layout(atoms, scratch).pivots[0] >= 0;

  if (!valid_cache || atoms <= 4) {
    if (lane == 0) {
      const auto result = d4_eeq_direction(
          atoms, numbers, xyz, direction, total_charge, parameters, tables, charge, scratch,
          d4_eeq_direction_workspace_elements(atoms), gradient, action, valid_cache);
      *status = static_cast<int>(result);
    }
    return;
  }

  __shared__ int shared_status;
  if (lane == 0) {
    D4Status pre = D4Status::success;
    const auto required = d4_eeq_direction_workspace_elements(atoms);
    if (!required || parameters.reference_model != D4ReferenceModel::eeq ||
        !d4_detail::valid_parameters(parameters) || tables.element_count != kD4TableElementCount ||
        tables.reference_count != kD4TableReferenceCount ||
        tables.reference_c6_count != kD4PackedReferenceC6Count ||
        charge.element_count != kD4TableElementCount || fabs(parameters.ga - tables.ga) > 1.0e-15 ||
        fabs(parameters.gc - tables.gc) > 1.0e-15) {
      pre = D4Status::unsupported;
    } else if (!numbers || !xyz || !direction || !gradient || !action) {
      pre = D4Status::invalid_argument;
    }
    shared_status = static_cast<int>(pre);
  }
  __syncthreads();
  if (shared_status != static_cast<int>(D4Status::success)) {
    if (lane == 0) *status = shared_status;
    return;
  }

  bool bad_input = false;
  for (int atom = lane; atom < atoms; atom += width) {
    if (numbers[atom] < 1 || numbers[atom] > static_cast<int>(tables.element_count)) {
      bad_input = true;
      continue;
    }
    for (int axis = 0; axis < 3; ++axis) {
      if (!eeq_detail::finite(xyz[3 * atom + axis]) ||
          !eeq_detail::finite(direction[3 * atom + axis])) {
        bad_input = true;
      }
    }
  }
  if (__syncthreads_or(bad_input)) {
    if (lane == 0) *status = static_cast<int>(D4Status::invalid_argument);
    return;
  }

  // Partition scratch identically to `d4_eeq_direction` + `d4_fixed_charge_direction`.
  const auto eeq_capacity = eeq_direction_workspace_elements(atoms);
  const auto layout = eeq_detail::eeq_direction_layout(atoms, scratch);
  const int extent = layout.extent;
  double* lu = layout.lu;
  double* charges = layout.charges;
  double* charge_dot = layout.charge_dot;
  double* adjoint = layout.adjoint;
  double* adjoint_dot = layout.adjoint_dot;
  double* raw_cn = layout.raw_cn;
  double* rhs_slope = layout.rhs_slope;
  double* eeq_cn_dot = layout.cn_dot;
  double* slope_dot = layout.slope_dot;
  double* pivots = layout.pivots;

  double* fixed_scratch = scratch + eeq_capacity;
  double* fixed_gradient = fixed_scratch + d4_direction_workspace_elements(atoms);
  double* fixed_action = fixed_gradient + 3 * atoms;
  double* d4_cn = fixed_scratch;
  double* d4_cn_dot = d4_cn + atoms;
  double* adj = d4_cn_dot + atoms;
  double* adj_dot = adj + atoms;
  double* candidate_g = adj_dot + atoms;
  double* candidate_action = candidate_g + 3 * atoms;
  double* candidate_seed = candidate_action + 3 * atoms;
  double* candidate_seed_dot = candidate_seed + atoms;
  double* ref_weights = candidate_seed_dot + atoms;
  const auto panel = kD4MaximumReferences * static_cast<std::size_t>(atoms);
  d4_detail::WeightDirections weights{ref_weights,
                                      ref_weights + panel,
                                      ref_weights + 2 * panel,
                                      ref_weights + 3 * panel,
                                      ref_weights + 4 * panel,
                                      ref_weights + 5 * panel};

  // Stage 1: EEQ cn_dot and RHS derivative (atomic-free, 1 atom per lane).
  bool cutoff_hit = false;
  for (int i = lane; i < atoms; i += width) {
    double cn_d = 0.0;
    double q_rhs = 0.0;
    for (int j = 0; j < atoms; ++j) {
      if (j == i) continue;
      const auto pair = eeq_detail::directional_pair(i, j, numbers, xyz, direction, charge);
      if (pair.distance == kEEQCutoff) {
        cutoff_hit = true;
        continue;
      }
      if (pair.distance < kEEQCutoff) {
        double pair_count = 0.0, slope = 0.0;
        eeq_detail::eeq_cn_pair(charge.elements[numbers[i] - 1], charge.elements[numbers[j] - 1],
                                pair.distance, pair_count, slope);
        cn_d += slope * pair.distance_dot;
      }
      double coulomb[2];
      ::generativeqc::generated::dispersion::eeq_coulomb(pair.distance, pair.gamma, coulomb);
      const double matrix_dot = coulomb[1] * pair.distance * pair.distance_dot;
      q_rhs -= matrix_dot * charges[j];
    }
    eeq_cn_dot[i] = cn_d;
    const auto parameter = charge.charge_elements[numbers[i] - 1];
    double rhs[3];
    ::generativeqc::generated::dispersion::eeq_rhs_second(raw_cn[i], parameter.chi,
                                                          parameter.kcnchi, rhs);
    slope_dot[i] = rhs[2] * cn_d;
    charge_dot[i] = q_rhs + rhs_slope[i] * cn_d;
  }
  if (lane == 0) charge_dot[atoms] = 0.0;
  if (__syncthreads_or(cutoff_hit)) {
    if (lane == 0) *status = static_cast<int>(D4Status::unsupported);
    return;
  }
  if (lane == 0) {
    shared_status = static_cast<int>(eeq_detail::lu_solve(lu, extent, pivots, charge_dot)
                                         ? D4Status::success
                                         : D4Status::numerical_failure);
  }
  __syncthreads();
  if (shared_status != static_cast<int>(D4Status::success)) {
    if (lane == 0) *status = shared_status;
    return;
  }

  // Stage 2: Fixed-charge D4 CN + cn_dot and scratch initialization (atomic-free).
  bool bad_pair = false;
  cutoff_hit = false;
  for (int i = lane; i < atoms; i += width) {
    double cn_i = 0.0, cn_dot_i = 0.0;
    for (int j = 0; j < atoms; ++j) {
      if (j == i) continue;
      const auto edge = d4_detail::edge_direction(xyz, direction, i, j);
      if (!d4_detail::finite(edge.squared) || edge.squared < 1e-12) {
        bad_pair = true;
        continue;
      }
      if (edge.distance == parameters.cn_cutoff || edge.distance == parameters.pair_cutoff ||
          (parameters.s9 != 0.0 && edge.distance == parameters.atm_cutoff)) {
        cutoff_hit = true;
        continue;
      }
      if (edge.distance <= parameters.cn_cutoff) {
        double val = 0.0, slope = 0.0;
        d4_detail::cn_pair(i, j, numbers, tables, edge.distance, val, slope);
        cn_i += val;
        cn_dot_i += slope * edge.distance_dot;
      }
    }
    d4_cn[i] = cn_i;
    d4_cn_dot[i] = cn_dot_i;
    adj[i] = 0.0;
    adj_dot[i] = 0.0;
    candidate_seed[i] = 0.0;
    candidate_seed_dot[i] = 0.0;
    for (int axis = 0; axis < 3; ++axis) {
      candidate_g[3 * i + axis] = 0.0;
      candidate_action[3 * i + axis] = 0.0;
    }
  }
  if (__syncthreads_or(bad_pair)) {
    if (lane == 0) *status = static_cast<int>(D4Status::invalid_argument);
    return;
  }
  if (__syncthreads_or(cutoff_hit)) {
    if (lane == 0) *status = static_cast<int>(D4Status::unsupported);
    return;
  }

  // Stage 3: Charged D4 reference weights + 2-body directional response (atomic-free).
  auto atom_weight_slice = [&](int i) -> d4_detail::WeightDirections {
    const auto off = static_cast<std::size_t>(i) * kD4MaximumReferences;
    return {weights.value + off,     weights.cn + off,     weights.charge + off,
            weights.value_dot + off, weights.cn_dot + off, weights.charge_dot + off};
  };
  bool weight_unsupported = false;
  for (int i = lane; i < atoms; i += width) {
    if (d4_detail::reference_weight_directions(1, numbers + i, d4_cn + i, d4_cn_dot + i,
                                               charges + i, charge_dot + i, parameters, tables,
                                               atom_weight_slice(i)) != D4Status::success) {
      weight_unsupported = true;
    }
  }
  if (__syncthreads_or(weight_unsupported)) {
    if (lane == 0) *status = static_cast<int>(D4Status::unsupported);
    return;
  }
  for (int i = lane; i < atoms; i += width) {
    const auto elem_a = tables.elements[numbers[i] - 1];
    double s_i = 0.0, s_dot_i = 0.0, a_i = 0.0, a_dot_i = 0.0;
    double g_i[3] = {0.0, 0.0, 0.0};
    double act_i[3] = {0.0, 0.0, 0.0};
    for (int j = 0; j < atoms; ++j) {
      if (j == i) continue;
      const auto edge = d4_detail::edge_direction(xyz, direction, i, j);
      if (edge.distance > parameters.pair_cutoff) continue;
      const auto coeff = d4_detail::coefficient_direction(i, j, numbers, tables, weights);
      const auto elem_b = tables.elements[numbers[j] - 1];
      double damping[3];
      ::generativeqc::generated::dispersion::bj_damping_second(
          edge.squared, math::pair_rr(elem_a, elem_b),
          math::damping_radius(elem_a, elem_b, parameters.a1, parameters.a2), parameters.s6,
          parameters.s8, damping);
      const double damping_dot = 0.5 * damping[1] * edge.squared_dot;
      s_i -= coeff.value.first_charge * damping[0];
      s_dot_i -= coeff.tangent.first_charge * damping[0] + coeff.value.first_charge * damping_dot;
      a_i -= coeff.value.first_cn * damping[0];
      a_dot_i -= coeff.tangent.first_cn * damping[0] + coeff.value.first_cn * damping_dot;
      const double scale = -coeff.value.c6 * damping[1];
      const double scale_dot =
          -coeff.tangent.c6 * damping[1] - coeff.value.c6 * damping[2] * edge.squared_dot;
      for (int axis = 0; axis < 3; ++axis) {
        g_i[axis] += scale * edge.separation[axis];
        act_i[axis] += scale_dot * edge.separation[axis] + scale * edge.motion[axis];
      }
    }
    candidate_seed[i] = s_i;
    candidate_seed_dot[i] = s_dot_i;
    adj[i] = a_i;
    adj_dot[i] = a_dot_i;
    for (int axis = 0; axis < 3; ++axis) {
      candidate_g[3 * i + axis] = g_i[axis];
      candidate_action[3 * i + axis] = act_i[axis];
    }
  }
  __syncthreads();

  // Stage 4: Neutral D4 reference weights + parallel O(N^3) ATM directional triplets.
  if (parameters.s9 != 0.0) {
    weight_unsupported = false;
    for (int i = lane; i < atoms; i += width) {
      if (d4_detail::reference_weight_directions(1, numbers + i, d4_cn + i, d4_cn_dot + i, nullptr,
                                                 nullptr, parameters, tables,
                                                 atom_weight_slice(i)) != D4Status::success) {
        weight_unsupported = true;
      }
    }
    if (__syncthreads_or(weight_unsupported)) {
      if (lane == 0) *status = static_cast<int>(D4Status::unsupported);
      return;
    }

    // Parallelize over all (first, second) pairs with 2 <= first < atoms, 1 <= second < first.
    bool atm_failed = false;
    const std::int64_t total_pairs =
        static_cast<std::int64_t>(atoms) * static_cast<std::int64_t>(atoms - 1) / 2;
    for (std::int64_t pair_idx = lane; pair_idx < total_pairs; pair_idx += width) {
      int first = static_cast<int>(floor(0.5 * (1.0 + sqrt(1.0 + 8.0 * double(pair_idx)))));
      while (static_cast<std::int64_t>(first) * (first - 1) / 2 > pair_idx) --first;
      while (static_cast<std::int64_t>(first + 1) * first / 2 <= pair_idx) ++first;
      const int second =
          static_cast<int>(pair_idx - static_cast<std::int64_t>(first) * (first - 1) / 2);
      if (first < 2 || second < 1) continue;

      const auto first_edge = d4_detail::edge_direction(xyz, direction, first, second);
      if (first_edge.distance > parameters.atm_cutoff) continue;
      const auto first_c6 =
          d4_detail::coefficient_direction(first, second, numbers, tables, weights);
      const double r_ab = d4_detail::radius(first, second, numbers, tables, parameters);

      double g_first[3] = {0.0, 0.0, 0.0}, act_first[3] = {0.0, 0.0, 0.0};
      double g_second[3] = {0.0, 0.0, 0.0}, act_second[3] = {0.0, 0.0, 0.0};
      double adj_first = 0.0, adj_dot_first = 0.0;
      double adj_second = 0.0, adj_dot_second = 0.0;
      bool touched = false;

      for (int third = 0; third < second; ++third) {
        const auto second_edge = d4_detail::edge_direction(xyz, direction, first, third);
        const auto third_edge = d4_detail::edge_direction(xyz, direction, second, third);
        if (second_edge.distance > parameters.atm_cutoff ||
            third_edge.distance > parameters.atm_cutoff)
          continue;
        const auto second_c6 =
            d4_detail::coefficient_direction(first, third, numbers, tables, weights);
        const auto third_c6 =
            d4_detail::coefficient_direction(second, third, numbers, tables, weights);
        if (!(first_c6.value.c6 > 0.0 && second_c6.value.c6 > 0.0 && third_c6.value.c6 > 0.0)) {
          atm_failed = true;
          continue;
        }
        const double radius_product = r_ab *
                                      d4_detail::radius(first, third, numbers, tables, parameters) *
                                      d4_detail::radius(second, third, numbers, tables, parameters);
        double triplet[14];
        ::generativeqc::generated::dispersion::atm_direction(
            first_edge.squared, second_edge.squared, third_edge.squared, radius_product,
            first_c6.value.c6, second_c6.value.c6, third_c6.value.c6, parameters.s9, 16.0,
            first_edge.squared_dot, second_edge.squared_dot, third_edge.squared_dot,
            first_c6.tangent.c6, second_c6.tangent.c6, third_c6.tangent.c6, triplet);
        touched = true;

        // Leg 0: (first, second)
        for (int axis = 0; axis < 3; ++axis) {
          const double v0 = triplet[1] * first_edge.separation[axis];
          const double t0 =
              triplet[8] * first_edge.separation[axis] + triplet[1] * first_edge.motion[axis];
          g_first[axis] += v0;
          g_second[axis] -= v0;
          act_first[axis] += t0;
          act_second[axis] -= t0;
        }
        adj_first += triplet[4] * first_c6.value.first_cn;
        adj_second += triplet[4] * first_c6.value.second_cn;
        adj_dot_first +=
            triplet[11] * first_c6.value.first_cn + triplet[4] * first_c6.tangent.first_cn;
        adj_dot_second +=
            triplet[11] * first_c6.value.second_cn + triplet[4] * first_c6.tangent.second_cn;

        // Leg 1: (first, third) and Leg 2: (second, third)
        double g_third[3] = {0.0, 0.0, 0.0}, act_third[3] = {0.0, 0.0, 0.0};
        for (int axis = 0; axis < 3; ++axis) {
          const double v1 = triplet[2] * second_edge.separation[axis];
          const double t1 =
              triplet[9] * second_edge.separation[axis] + triplet[2] * second_edge.motion[axis];
          g_first[axis] += v1;
          g_third[axis] -= v1;
          act_first[axis] += t1;
          act_third[axis] -= t1;

          const double v2 = triplet[3] * third_edge.separation[axis];
          const double t2 =
              triplet[10] * third_edge.separation[axis] + triplet[3] * third_edge.motion[axis];
          g_second[axis] += v2;
          g_third[axis] -= v2;
          act_second[axis] += t2;
          act_third[axis] -= t2;
        }
        adj_first += triplet[5] * second_c6.value.first_cn;
        adj_dot_first +=
            triplet[12] * second_c6.value.first_cn + triplet[5] * second_c6.tangent.first_cn;
        adj_second += triplet[6] * third_c6.value.first_cn;
        adj_dot_second +=
            triplet[13] * third_c6.value.first_cn + triplet[6] * third_c6.tangent.first_cn;

        const double adj_third =
            triplet[5] * second_c6.value.second_cn + triplet[6] * third_c6.value.second_cn;
        const double adj_dot_third =
            triplet[12] * second_c6.value.second_cn + triplet[5] * second_c6.tangent.second_cn +
            triplet[13] * third_c6.value.second_cn + triplet[6] * third_c6.tangent.second_cn;
        atomicAdd(adj + third, adj_third);
        atomicAdd(adj_dot + third, adj_dot_third);
        for (int axis = 0; axis < 3; ++axis) {
          atomicAdd(candidate_g + 3 * third + axis, g_third[axis]);
          atomicAdd(candidate_action + 3 * third + axis, act_third[axis]);
        }
      }
      if (touched) {
        atomicAdd(adj + first, adj_first);
        atomicAdd(adj_dot + first, adj_dot_first);
        atomicAdd(adj + second, adj_second);
        atomicAdd(adj_dot + second, adj_dot_second);
        for (int axis = 0; axis < 3; ++axis) {
          atomicAdd(candidate_g + 3 * first + axis, g_first[axis]);
          atomicAdd(candidate_action + 3 * first + axis, act_first[axis]);
          atomicAdd(candidate_g + 3 * second + axis, g_second[axis]);
          atomicAdd(candidate_action + 3 * second + axis, act_second[axis]);
        }
      }
    }
    if (__syncthreads_or(atm_failed)) {
      if (lane == 0) *status = static_cast<int>(D4Status::numerical_failure);
      return;
    }
  }

  // Stage 5: D4 CN-adjoint chain rule (atomic-free, 1 atom per lane) + handoff to EEQ adjoint.
  bool nonfinite_fixed = false;
  for (int i = lane; i < atoms; i += width) {
    const auto elem_a = tables.elements[numbers[i] - 1];
    double g_i[3] = {candidate_g[3 * i + 0], candidate_g[3 * i + 1], candidate_g[3 * i + 2]};
    double act_i[3] = {candidate_action[3 * i + 0], candidate_action[3 * i + 1],
                       candidate_action[3 * i + 2]};
    for (int j = 0; j < atoms; ++j) {
      if (j == i) continue;
      const auto edge = d4_detail::edge_direction(xyz, direction, i, j);
      if (edge.distance > parameters.cn_cutoff) continue;
      const auto cp = math::coordination_parameters(elem_a, tables.elements[numbers[j] - 1]);
      double jet[3];
      ::generativeqc::generated::dispersion::d4_coordination_second(
          edge.distance, cp.radius, cp.electronegativity_factor, jet);
      const double inverse = 1.0 / edge.distance;
      const double coeff = jet[1] * inverse;
      const double coeff_dot = (jet[2] - coeff) * edge.distance_dot * inverse;
      const double weight = adj[i] + adj[j];
      const double weight_dot = adj_dot[i] + adj_dot[j];
      const double scale = weight * coeff;
      const double scale_dot = weight_dot * coeff + weight * coeff_dot;
      for (int axis = 0; axis < 3; ++axis) {
        g_i[axis] += scale * edge.separation[axis];
        act_i[axis] += scale_dot * edge.separation[axis] + scale * edge.motion[axis];
      }
    }
    for (int axis = 0; axis < 3; ++axis) {
      fixed_gradient[3 * i + axis] = g_i[axis];
      fixed_action[3 * i + axis] = act_i[axis];
      if (!d4_detail::finite(g_i[axis]) || !d4_detail::finite(act_i[axis])) nonfinite_fixed = true;
    }
    adjoint[i] = candidate_seed[i];
    adjoint_dot[i] = candidate_seed_dot[i];
    if (!d4_detail::finite(adjoint[i]) || !d4_detail::finite(adjoint_dot[i]))
      nonfinite_fixed = true;
  }
  if (lane == 0) adjoint[atoms] = adjoint_dot[atoms] = 0.0;
  if (__syncthreads_or(nonfinite_fixed)) {
    if (lane == 0) *status = static_cast<int>(D4Status::numerical_failure);
    return;
  }

  // Stage 6: EEQ adjoint LU solves + parallel A_dot * adjoint (atomic-free).
  if (lane == 0) {
    shared_status = static_cast<int>(eeq_detail::lu_solve(lu, extent, pivots, adjoint)
                                         ? D4Status::success
                                         : D4Status::numerical_failure);
  }
  __syncthreads();
  if (shared_status != static_cast<int>(D4Status::success)) {
    if (lane == 0) *status = shared_status;
    return;
  }
  for (int i = lane; i < atoms; i += width) {
    double acc = adjoint_dot[i];
    for (int j = 0; j < atoms; ++j) {
      if (j == i) continue;
      const auto pair = eeq_detail::directional_pair(i, j, numbers, xyz, direction, charge);
      double coulomb[2];
      ::generativeqc::generated::dispersion::eeq_coulomb(pair.distance, pair.gamma, coulomb);
      const double matrix_dot = coulomb[1] * pair.distance * pair.distance_dot;
      acc -= matrix_dot * adjoint[j];
    }
    adjoint_dot[i] = acc;
  }
  __syncthreads();
  if (lane == 0) {
    shared_status = static_cast<int>(eeq_detail::lu_solve(lu, extent, pivots, adjoint_dot)
                                         ? D4Status::success
                                         : D4Status::numerical_failure);
  }
  __syncthreads();
  if (shared_status != static_cast<int>(D4Status::success)) {
    if (lane == 0) *status = shared_status;
    return;
  }

  // Stage 7: EEQ pullback pair loop + atomic publication (atomic-free, 1 atom per lane).
  bool nonfinite_total = false;
  for (int i = lane; i < atoms; i += width) {
    double g_i[3] = {fixed_gradient[3 * i + 0], fixed_gradient[3 * i + 1],
                     fixed_gradient[3 * i + 2]};
    double act_i[3] = {fixed_action[3 * i + 0], fixed_action[3 * i + 1], fixed_action[3 * i + 2]};
    const double rad_i = charge.elements[numbers[i] - 1].covalent_radius;
    for (int j = 0; j < atoms; ++j) {
      if (j == i) continue;
      const auto pair = eeq_detail::directional_pair(i, j, numbers, xyz, direction, charge);
      double coulomb[3];
      ::generativeqc::generated::dispersion::eeq_coulomb_second(pair.distance, pair.gamma, coulomb);
      const double matrix_weight = adjoint[i] * charges[j] + adjoint[j] * charges[i];
      const double matrix_weight_dot = adjoint_dot[i] * charges[j] + adjoint_dot[j] * charges[i] +
                                       adjoint[i] * charge_dot[j] + adjoint[j] * charge_dot[i];
      double scatter = -matrix_weight * coulomb[1];
      double scatter_dot =
          -matrix_weight_dot * coulomb[1] - matrix_weight * coulomb[2] * pair.distance_dot;
      if (pair.distance < kEEQCutoff) {
        const double radius = rad_i + charge.elements[numbers[j] - 1].covalent_radius;
        double coordination[3];
        ::generativeqc::generated::dispersion::d4_coordination_second(pair.distance, radius, 1.0,
                                                                      coordination);
        const double cn_scatter = coordination[1] / pair.distance;
        const double cn_scatter_dot =
            (coordination[2] - cn_scatter) * pair.distance_dot / pair.distance;
        const double cn_weight = adjoint[i] * rhs_slope[i] + adjoint[j] * rhs_slope[j];
        const double cn_weight_dot = adjoint_dot[i] * rhs_slope[i] + adjoint_dot[j] * rhs_slope[j] +
                                     adjoint[i] * slope_dot[i] + adjoint[j] * slope_dot[j];
        scatter += cn_weight * cn_scatter;
        scatter_dot += cn_weight_dot * cn_scatter + cn_weight * cn_scatter_dot;
      }
      for (int axis = 0; axis < 3; ++axis) {
        g_i[axis] += scatter * pair.separation[axis];
        act_i[axis] += scatter_dot * pair.separation[axis] + scatter * pair.motion[axis];
      }
    }
    for (int axis = 0; axis < 3; ++axis) {
      fixed_gradient[3 * i + axis] = g_i[axis];
      fixed_action[3 * i + axis] = act_i[axis];
      if (!d4_detail::finite(g_i[axis]) || !d4_detail::finite(act_i[axis])) nonfinite_total = true;
    }
  }
  if (__syncthreads_or(nonfinite_total)) {
    if (lane == 0) *status = static_cast<int>(D4Status::numerical_failure);
    return;
  }
  for (int coord = lane; coord < 3 * atoms; coord += width) {
    gradient[coord] = fixed_gradient[coord];
    action[coord] = fixed_action[coord];
  }
  if (lane == 0) *status = static_cast<int>(D4Status::success);
}

/** Exact analytic 1-SRB directional HVP (H_srb @ direction) for GQC-Rxn-3c (v1.3).
 * One thread per atom sums H_aa_pair * (v_a - v_b) across all b != a with zero atomics. */
__global__ void srb_correction_direction(int atoms, const std::int32_t* numbers, const double* xyz,
                                         const double* direction, double* action, int* statuses) {
  const int a = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (a >= atoms) return;
  const std::int32_t za_num = numbers[a];
  if (!dispersion::gqc_rxn3c_supports_element(za_num)) {
    statuses[a] = 1;
    return;
  }
  const double rcov_a = dispersion::gqc_rxn3c_covalent_radius_bohr(za_num);
  const double za = dispersion::gqc_rxn3c_valence_electron_count(za_num);
  const double ax = xyz[3 * a + 0], ay = xyz[3 * a + 1], az = xyz[3 * a + 2];
  const double vax = direction[3 * a + 0], vay = direction[3 * a + 1], vaz = direction[3 * a + 2];
  double fx = 0.0, fy = 0.0, fz = 0.0;
  for (int b = 0; b < atoms; ++b) {
    if (b == a) continue;
    const std::int32_t zb_num = numbers[b];
    if (!dispersion::gqc_rxn3c_supports_element(zb_num)) {
      statuses[a] = 1;
      return;
    }
    const double r0 = rcov_a + dispersion::gqc_rxn3c_covalent_radius_bohr(zb_num);
    const double z_pref = za * dispersion::gqc_rxn3c_valence_electron_count(zb_num);
    const double dx = ax - xyz[3 * b + 0];
    const double dy = ay - xyz[3 * b + 1];
    const double dz = az - xyz[3 * b + 2];
    const double r2 = dx * dx + dy * dy + dz * dz;
    if (!(r2 >= 1.0e-18)) {
      statuses[a] = 1;
      return;
    }
    const double r = sqrt(r2);
    const double inv_r = 1.0 / r;
    const double u = r / r0;
    const double sqrt_u = sqrt(u);
    const double u_32 = u * sqrt_u;
    double pair_de_dr = 0.0;
    double pair_d2e_dr2 = 0.0;
    {
      constexpr double eta = dispersion::kGqcRxn3cSrbEta;
      constexpr double weight = dispersion::kGqcRxn3cSrbWeight;
      const double arg = -eta * u_32;
      if (arg >= -700.0) {
        const double e_m = -weight * z_pref * exp(arg);
        const double k_m = (1.5 * eta * sqrt_u) / r0;
        const double de_m = -e_m * k_m;
        const double d2e_m = de_m * (0.5 * inv_r - k_m);
        pair_de_dr += de_m;
        pair_d2e_dr2 += d2e_m;
      }
    }
    const double c1 = pair_de_dr * inv_r;
    const double c2 = (pair_d2e_dr2 - c1) * inv_r * inv_r;
    const double dvx = vax - direction[3 * b + 0];
    const double dvy = vay - direction[3 * b + 1];
    const double dvz = vaz - direction[3 * b + 2];
    const double d_dot_dv = dx * dvx + dy * dvy + dz * dvz;
    fx += c1 * dvx + c2 * d_dot_dv * dx;
    fy += c1 * dvy + c2 * d_dot_dv * dy;
    fz += c1 * dvz + c2 * d_dot_dv * dz;
  }
  const bool ok = isfinite(fx) && isfinite(fy) && isfinite(fz);
  statuses[a] = ok ? 0 : 1;
  if (ok) {
    action[3 * a + 0] = fx;
    action[3 * a + 1] = fy;
    action[3 * a + 2] = fz;
  }
}

__global__ void add_correction_direction(std::size_t coordinates, const double* d4,
                                         const double* gcp, const int* statuses, double* result,
                                         int* failure) {
  const auto coordinate = blockIdx.x * blockDim.x + threadIdx.x;
  if (coordinate >= coordinates) return;
  if (statuses[0] || (gcp && statuses[1 + coordinate / 3])) {
    atomicExch(failure, 1);
    return;
  }
  const double candidate = result[coordinate] + d4[coordinate] + (gcp ? gcp[coordinate] : 0.0);
  if (!isfinite(candidate))
    atomicExch(failure, 1);
  else
    result[coordinate] = candidate;
}

/** Separate launches provide global ordering without a cooperative grid or
 * atomics on FP64 outputs. Each thread owns one atom of response workspace. */
template <unsigned Phase>
__global__ void d3_direction(dispersion::D3CudaDirectionSource source,
                             dispersion::D3ModelParameters model, const double* geometry,
                             const double* motion, double* workspace, double* action,
                             double* candidate, int* status) {
  const auto atom = blockIdx.x * blockDim.x + threadIdx.x;
  if (atom >= source.atoms || atomicAdd(status, 0)) return;
  namespace d3 = dispersion::d3_response;
  const auto work = d3::workspace(workspace, source.atoms);
  const auto cutoff = d3::cn_cutoff(model);
  auto result = dispersion::D3Status::success;
  if constexpr (Phase == 0) {
    result = d3::weights_for_atom(source.atoms, atom, source.numbers, geometry, motion, cutoff,
                                  source.tables, work);
  } else if constexpr (Phase == 1) {
    result = d3::local_response(source.atoms, atom, source.numbers, geometry, motion, model,
                                source.tables, work, action + 3 * atom);
  } else {
    result = d3::cn_pullback(source.atoms, atom, source.numbers, geometry, motion, cutoff,
                             source.tables, work, action + 3 * atom);
    if (result == dispersion::D3Status::success)
      for (int axis = 0; axis < 3; ++axis) {
        const auto component = 3 * atom + axis;
        const auto total = candidate[component] + action[component];
        if (!isfinite(total))
          result = dispersion::D3Status::numerical_failure;
        else
          candidate[component] = total;
      }
  }
  if (result != dispersion::D3Status::success) atomicExch(status, 1);
}

__global__ void frozen_exact_response(const double* derivatives, const double* frozen,
                                      const double* delta_density, std::size_t panels,
                                      std::size_t coordinates, std::size_t column, double* output,
                                      int* status, bool screened) {
  for (std::size_t left = blockIdx.x * blockDim.x + threadIdx.x; left < coordinates;
       left += static_cast<std::size_t>(blockDim.x) * gridDim.x) {
    double value = frozen[column * coordinates + left];
    for (std::size_t index = 0; index < panels; ++index) {
      const auto response = delta_density[index];
      if (screened &&
          !(fabs(response) <= integrals::CoulombDerivativeOmissions::max_response_element))
        atomicExch(status, 1);
      value += derivatives[left * panels + index] * response;
    }
    if (!isfinite(value)) atomicExch(status, 1);
    output[left] = value;
  }
}
__global__ void frozen_core_response(const double* derivatives, const double* delta_weights,
                                     std::size_t matrix, std::size_t coordinates,
                                     std::size_t column, double* output, int* status) {
  if (atomicAdd(status, 0)) return;
  const auto* frozen = derivatives + coordinates * (2 * matrix) + column * coordinates;
  for (std::size_t left = blockIdx.x * blockDim.x + threadIdx.x; left < coordinates;
       left += static_cast<std::size_t>(blockDim.x) * gridDim.x) {
    double value = frozen[left];
    for (std::size_t index = 0; index < 2 * matrix; ++index)
      value += derivatives[left * (2 * matrix) + index] * delta_weights[index];
    if (!isfinite(value)) atomicExch(status, 1);
    output[left] = value;
  }
}

/** Fold one retained AO covector per block. The 128-thread tree consumes
 * contiguous entries of the wide panel in a fixed FP64 order. The exact
 * route still checks every input against the frozen omission certificate. */
__global__ void frozen_wide_response(const double* derivatives, const double* frozen,
                                     const double* response, std::size_t panel,
                                     std::size_t coordinates, std::size_t column, double* output,
                                     int* status, bool screened) {
  __shared__ int failed;
  __shared__ double warps[4];
  if (!threadIdx.x) failed = atomicAdd(status, 0);
  __syncthreads();
  if (failed) return;
  const auto left = blockIdx.x;
  const auto* row = derivatives + left * panel;
  double partial{};
  bool invalid{};
  for (std::size_t index = threadIdx.x; index < panel; index += blockDim.x) {
    const auto value = response[index];
    invalid |=
        screened && !(fabs(value) <= integrals::CoulombDerivativeOmissions::max_response_element);
    partial += row[index] * value;
  }
  const auto lane = threadIdx.x % 32;
  const auto warp = threadIdx.x / 32;
  if (__any_sync(0xffffffffu, invalid) && !lane) atomicExch(status, 1);
  for (unsigned offset = 16; offset; offset /= 2)
    partial += __shfl_down_sync(0xffffffffu, partial, offset);
  if (!lane) warps[warp] = partial;
  __syncthreads();
  if (!threadIdx.x) {
    const double value =
        frozen[column * coordinates + left] + ((warps[0] + warps[1]) + (warps[2] + warps[3]));
    if (!isfinite(value)) atomicExch(status, 1);
    output[left] = value;
  }
}
__global__ void pack_pairs(const double* basis, const double* charges, const double* direction,
                           const std::size_t* atoms, std::size_t pairs, double* first_charge,
                           double* second_charge, double* first_position, double* second_position,
                           double* first_motion, double* second_motion) {
  for (std::size_t pair = blockIdx.x * blockDim.x + threadIdx.x; pair < pairs;
       pair += static_cast<std::size_t>(blockDim.x) * gridDim.x) {
    const auto first = atoms[pair], second = atoms[pairs + pair];
    first_charge[pair] = charges[first];
    second_charge[pair] = charges[second];
    for (unsigned axis = 0; axis < 3; ++axis) {
      first_position[axis * pairs + pair] = basis[3 * first + axis];
      second_position[axis * pairs + pair] = basis[3 * second + axis];
      first_motion[axis * pairs + pair] = direction[3 * first + axis];
      second_motion[axis * pairs + pair] = direction[3 * second + axis];
    }
  }
}
/** Gather each physical incidence exactly once; generated maps own its sign
 * and reduction. Triangular indexing gives O(atoms^2), not O(atoms*pairs). */
__global__ void gather_atom(const double* first, const double* second, std::size_t atoms,
                            std::size_t atom, std::size_t pairs, double* incidences) {
  for (std::size_t index = blockIdx.x * blockDim.x + threadIdx.x; index < 3 * (atoms - 1);
       index += static_cast<std::size_t>(blockDim.x) * gridDim.x) {
    const auto axis = index / (atoms - 1), neighbor = index % (atoms - 1),
               other = neighbor < atom ? neighbor : neighbor + 1, low = atom < other ? atom : other,
               high = atom < other ? other : atom,
               pair = low * (2 * atoms - low - 1) / 2 + high - low - 1;
    incidences[index] = (atom < other ? first : second)[axis * pairs + pair];
  }
}
struct DenseAssemblyAudit {
  std::size_t completed;
  int failed;
  response::CudaCpksDenseReceipt cpks;
};

const char* rhs_failure_reason(int flags) {
  if (flags == cuda_grid_cartesian_repair_exhausted)
    return "Cartesian moving-grid repair work exhausted";
  if (flags & cuda_grid_geometry_invalid)
    return "Cartesian moving-grid geometry failed its device audit";
  if (flags & cuda_grid_nuclear_xc_invalid)
    return "moving-grid XC right-hand side failed its device audit";
  return "Hessian right-hand side failed its device transaction audit";
}

__global__ void store_column(const double* vector, std::size_t count, std::size_t column,
                             const int* column_status, double* matrix, DenseAssemblyAudit* audit) {
  const auto flags = *column_status;
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    // One writer per column on the owner stream, before its status is reused.
    if (flags)
      audit->failed |= flags;
    else
      ++audit->completed;
  }
  if (flags) return;
  for (std::size_t index = blockIdx.x * blockDim.x + threadIdx.x; index < count;
       index += static_cast<std::size_t>(blockDim.x) * gridDim.x)
    matrix[index * count + column] = vector[index];
}

__global__ void join_grid_column_status(int* status, unsigned lanes) {
  int flags = 0;
  for (unsigned lane = 0; lane < lanes; ++lane) flags |= status[lane];
  status[cuda_grid_mixed_right_lanes] = flags;
}
}  // namespace

struct CudaKsWb97mvHessian::Impl {
  methods::PreparedBatch& batch;
  std::size_t item;
  CudaKsFinalStateToken expected;
  CudaKsWb97mvHessianOptions options;
  CudaKsGridReference grid_reference, vv10_reference;
  response::CudaKsCpksReference cpks_reference;
  response::CudaCpksOperatorCache cpks_operator;
  CudaKsResidentFockBinding fock;
  CudaKsResidentOrbitalFrameBinding frame;
  CudaKsWb97mvResponse induced;
  CudaGridGeometryResponse geometry, vv10_geometry;
  CudaWb97mvGridResponse grid, vv10_grid;
  CudaKsOneElectronResponse one_electron;
  CudaKsWb97mvNuclearJk exact;
  struct FittedSource {
    CudaKsWb97mvDfResponse response;
    CudaKsWb97mvDfNuclear nuclear;
    std::size_t raw{}, metric{}, values{}, weights{}, energy{}, fock{}, direction{};
  } full_df, range_df;
  CudaKsWb97mvEcpNuclear ecp;
  methods::detail::KsHessianCorrections corrections;
  dispersion::D3CudaDirectionSource d3_source{};
  dispersion::D4Tables d4_tables{};
  dispersion::EEQTables eeq_tables{};
  std::size_t correction_geometry{}, correction_action{}, d3_scratch{}, d4_numbers{}, d4_elements{},
      d4_references{}, d4_c6{}, eeq_parameters{}, d4_scratch{}, d4_gradient{}, gcp_action{},
      d4_status{};
  bool d4_eeq_factored{};
  CudaKsWb97mvHessianWork receipt;
  const CudaKsWb97mvHessianMode mode;
  bool has_df{}, has_ecp{}, has_exact{};
  cudaStream_t stream{};
  void* arena{};
  void* operator_matrix{};
  void* folded_weights{};
  double* frozen_exact{};
  double* frozen_core{};
  double* xc_relaxation{};
  std::size_t xc_relaxation_bytes{};
  double* df_relaxation{};
  std::size_t df_relaxation_bytes{};
  double* frozen_df{};
  std::size_t frozen_df_bytes{};
  bool frozen_df_ready{};
  tensor::CudaContractionContext xc_relaxation_blas;
  solver::cuda::PreparedSymmetricEigenHandles cpks_factor_solver;
  double* cpks_factor{};
  std::size_t cpks_factor_bytes{}, cpks_factor_scratch_offset{}, cpks_factor_scratch_bytes{};
  int cpks_factor_order{}, cpks_factor_workspace{};
  bool cpks_factor_ready{};
  bool frozen_exact_ready{};
  bool frozen_core_ready{};
  struct GridWave {
    CudaGridGeometryCartesianView motion[cuda_grid_mixed_right_lanes];
    unsigned count{};
    bool shared_ready{};
  };
  double* grid_batch{};
  unsigned grid_batch_capacity{};
  std::size_t grid_batch_bytes{}, grid_batch_total{};
  std::size_t bytes{}, remaining{}, matrix{}, panels{}, coordinates{}, pairs{}, range_vector{};
  std::size_t map_offset{}, map_bytes{}, cpks_offset{}, cpks_bytes{}, geometry_offset{},
      geometry_bytes{}, grid_offset{}, grid_bytes{}, status_offset{}, dense_audit_offset{},
      vv10_geometry_offset{}, vv10_geometry_bytes{}, vv10_grid_offset{}, vv10_grid_bytes{},
      vv10_direction{};
  std::size_t zero{}, weights{}, delta_density{}, delta_weights{}, totals{}, delta_totals{}, core{},
      overlap{}, core_direction{}, overlap_direction{}, exact_energy{}, exact_fock{},
      exact_direction{}, xc_direction{}, rhs{}, ecp_values{}, vectors{}, scratch_gradient{},
      direction{}, left{}, candidate{}, complete{}, charges{}, pair_atoms{}, pair_fields{},
      pair_inputs{}, pair_first{}, pair_second{}, incidences{};

  Impl(methods::PreparedBatch& owner, std::size_t index, CudaKsFinalStateToken token,
       CudaKsWb97mvHessianOptions policy, CudaKsWb97mvHessianMode preparation_mode)
      : batch(owner),
        item(index),
        expected(std::move(token)),
        options(policy),
        grid_reference(batch, item, expected),
        vv10_reference(batch, item, expected, CudaKsGridRole::separate_nonlocal),
        cpks_reference(batch, item, expected),
        mode(preparation_mode),
        remaining(policy.max_device_bytes) {}
  ~Impl() {
    if (stream) (void)cudaStreamSynchronize(stream);
    if (operator_matrix) (void)runtime::resource_cuda_free(operator_matrix);
    if (folded_weights) (void)runtime::resource_cuda_free(folded_weights);
    if (grid_batch) (void)runtime::resource_cuda_free(grid_batch);
    if (frozen_exact) (void)runtime::resource_cuda_free(frozen_exact);
    if (frozen_core) (void)runtime::resource_cuda_free(frozen_core);
    if (xc_relaxation) (void)runtime::resource_cuda_free(xc_relaxation);
    if (df_relaxation) (void)runtime::resource_cuda_free(df_relaxation);
    if (frozen_df) (void)runtime::resource_cuda_free(frozen_df);
    cpks_factor_solver.reset();
    if (cpks_factor) (void)runtime::resource_cuda_free(cpks_factor);
    if (arena) (void)runtime::resource_cuda_free(arena);
  }
  template <class Value = double>
  Value* at(std::size_t offset) {
    return reinterpret_cast<Value*>(static_cast<char*>(arena) + offset);
  }
  double* vector(std::size_t source) { return at(vectors) + source * coordinates; }
  cudaError_t retain_grid_batch(std::size_t limit) {
    constexpr auto status_words =
        ((cuda_grid_mixed_right_lanes + 1) * sizeof(int) + sizeof(double) - 1) / sizeof(double);
    for (unsigned lanes = cuda_grid_mixed_right_lanes; lanes >= 2; --lanes) {
      const auto bytes = grid.cartesian_mixed_batch_workspace(lanes);
      const auto tail = (8 * coordinates * lanes + status_words) * sizeof(double);
      if (!bytes || tail > limit || bytes > limit - tail) continue;
      const auto error = runtime::resource_cuda_malloc(&grid_batch, bytes + tail);
      if (error == cudaErrorMemoryAllocation) {
        (void)cudaGetLastError();
        continue;
      }
      if (error != cudaSuccess) return error;
      grid_batch_capacity = lanes;
      grid_batch_bytes = bytes;
      grid_batch_total = bytes + tail;
      charge(grid_batch_total);
      break;
    }
    return cudaSuccess;
  }
  void retain_cpks_factor(bool projected_direct = false) {
    if (!operator_matrix ||
        options.cpks.resident_precision != response::CudaCpksResidentPrecision::fp64 ||
        (!df_relaxation && !projected_direct))
      return;
    const auto shape = cpks_reference.shape();
    const auto dimension = shape.occupied[0] * (shape.nao - shape.occupied[0]);
    constexpr std::size_t solver_allowance = 96ULL << 20;
    constexpr std::size_t trsm_workspace = 32ULL << 20;
    // Bound the optional POTRF work by the dense columns that can amortize it.
    // d^3/3 is at most 48 dense products (2*d^2 each) per Hessian column.
    constexpr std::size_t products_per_column = 48;
    const auto matrix_bytes = receipt.cpks_operator_bytes;
    // Reuse the relaxation-fold handle when available; otherwise the
    // triangular solve must budget and prepare its own handle.
    const auto provider_allowance =
        solver_allowance +
        (xc_relaxation_blas.handle() ? 0 : tensor::CudaContractionContext::kProviderAllowance);
    if (!dimension || dimension > INT_MAX ||
        (dimension - 1) / (6 * products_per_column) >= coordinates || matrix_bytes > remaining ||
        provider_allowance > remaining - matrix_bytes)
      return;
    // Preserve the immutable operator for GMRES; an unsuccessful Cholesky
    // may modify its input even when it cannot supply a useful initial guess.
    if (cpks_factor_solver.create() || cpks_factor_solver.bind_stream(stream)) {
      cpks_factor_solver.reset();
      return;
    }
    const auto order = static_cast<int>(dimension);
    int elements{};
    if (solver::cuda::query_lower_cholesky(cpks_factor_solver.view().solver, order,
                                           static_cast<double*>(operator_matrix), elements) ||
        elements < 0) {
      cpks_factor_solver.reset();
      return;
    }
    const auto solver_bytes = static_cast<std::size_t>(elements) * sizeof(double);
    const auto scratch = std::max(trsm_workspace, solver_bytes);
    runtime::WorkspaceLayout layout;
    std::size_t matrix_offset{}, scratch_offset{}, status_offset{};
    if (!layout.append_bytes(matrix_bytes, 256, matrix_offset) ||
        !layout.append_bytes(scratch, 256, scratch_offset) ||
        !layout.append<double>(1, status_offset) ||
        layout.bytes() > remaining - provider_allowance) {
      cpks_factor_solver.reset();
      return;
    }
    const auto bytes = layout.bytes();
    const auto error = runtime::resource_cuda_malloc(reinterpret_cast<void**>(&cpks_factor), bytes);
    if (error == cudaErrorMemoryAllocation) {
      (void)cudaGetLastError();
      cpks_factor_solver.reset();
      return;
    }
    check(error, "stationary CPKS Cholesky workspace");
    if (!xc_relaxation_blas.handle() && !xc_relaxation_blas.prepare(stream)) {
      check(runtime::resource_cuda_free(cpks_factor));
      cpks_factor = nullptr;
      cpks_factor_solver.reset();
      return;
    }
    charge(bytes + provider_allowance);
    cpks_factor_bytes = bytes;
    cpks_factor_scratch_offset = scratch_offset;
    cpks_factor_scratch_bytes = scratch;
    cpks_factor_order = order;
    cpks_factor_workspace = elements;
    runtime::cuda_trace::trace_counter("cpks_factor_cusolver_workspace_bytes", solver_bytes);
    cpks_operator.set_rotation_guess(guess_from_cpks_factor, this);
  }
  static cudaError_t guess_from_cpks_factor(void* context, const double* source, const double* rhs,
                                            double* result, std::size_t dimension, bool rebuild,
                                            cudaStream_t stream) noexcept {
    auto& owner = *static_cast<Impl*>(context);
    const auto order = owner.cpks_factor_order;
    if (source != owner.operator_matrix || stream != owner.stream ||
        dimension != static_cast<std::size_t>(order))
      return cudaErrorInvalidResourceHandle;
    runtime::cuda_trace::TraceRegion trace("hessian_cpks_initial_guess", stream);
    auto* factor = owner.cpks_factor;
    if (rebuild) {
      owner.cpks_factor_ready = false;
      auto* workspace = reinterpret_cast<double*>(reinterpret_cast<char*>(factor) +
                                                  owner.cpks_factor_scratch_offset);
      auto* status = reinterpret_cast<int*>(reinterpret_cast<char*>(workspace) +
                                            owner.cpks_factor_scratch_bytes);
      int info{};
      const auto read_info = [&] {
        auto error = cudaMemcpyAsync(&info, status, sizeof(info), cudaMemcpyDeviceToHost, stream);
        return error == cudaSuccess ? cudaStreamSynchronize(stream) : error;
      };
      auto error = cudaMemsetAsync(status, 0, sizeof(int), stream);
      if (error != cudaSuccess) return error;
      symmetric<<<maps::blocks(dimension * dimension), 128, 0, stream>>>(
          source, dimension, owner.options.cpks.symmetry_absolute_tolerance,
          owner.options.cpks.symmetry_relative_tolerance, status);
      if ((error = cudaGetLastError()) != cudaSuccess || (error = read_info()) != cudaSuccess)
        return error;
      if (info) return cudaErrorNotSupported;
      error = cudaMemcpyAsync(factor, source, dimension * dimension * sizeof(double),
                              cudaMemcpyDeviceToDevice, stream);
      if (error != cudaSuccess) return error;
      const auto status_code =
          solver::cuda::launch_lower_cholesky(owner.cpks_factor_solver.view().solver, order, factor,
                                              workspace, owner.cpks_factor_workspace, status);
      if (status_code) {
        runtime::cuda_trace::trace_counter("cpks_factor_provider_status", status_code);
        return cudaErrorUnknown;
      }
      if ((error = read_info()) != cudaSuccess) return error;
      if (info < 0) return cudaErrorInvalidValue;
      if (info > 0) return cudaErrorNotSupported;
      owner.cpks_factor_ready = true;
    }
    if (!owner.cpks_factor_ready) return cudaErrorNotSupported;
    const auto error =
        cudaMemcpyAsync(result, rhs, dimension * sizeof(double), cudaMemcpyDeviceToDevice, stream);
    if (error != cudaSuccess) return error;
    auto* scratch = reinterpret_cast<char*>(factor) + owner.cpks_factor_scratch_offset;
    cublasStatus_t restored{};
    const auto status = tensor::cuda::square_lower_vector_solve(
        owner.xc_relaxation_blas.handle(), order, factor, result, scratch,
        owner.cpks_factor_scratch_bytes, restored);
    if (restored != CUBLAS_STATUS_SUCCESS) return cudaErrorUnknown;
    if (status != CUBLAS_STATUS_SUCCESS) {
      runtime::cuda_trace::trace_counter("cpks_factor_trsm_status", status);
      if (status != CUBLAS_STATUS_ALLOC_FAILED && status != CUBLAS_STATUS_NOT_SUPPORTED)
        return cudaErrorUnknown;
      owner.cpks_factor_ready = false;
      const auto pending = cudaStreamSynchronize(stream);
      return pending == cudaSuccess ? cudaErrorNotSupported : pending;
    }
    return cudaSuccess;
  }
  maps::Extents extents() const {
    return {3, coordinates, frame.nao, coordinates / 3 - 1, pairs, frame.spins};
  }
  void charge(std::size_t size) {
    if (size > remaining)
      throw HessianCapacityExceeded(
          "stationary Hessian aggregate device budget exceeded (requested " + std::to_string(size) +
          " bytes, remaining " + std::to_string(remaining) + " of " +
          std::to_string(options.max_device_bytes) + " bytes)");
    remaining -= size;
    receipt.device_bytes += size;
  }
  cudaError_t authenticate() noexcept {
    try {
      CudaKsResidentFockBinding current;
      CudaKsResidentOrbitalFrameBinding current_frame;
      std::string detail;
      if (methods::detail::dft_cuda_resident_fock_sources(batch, item, expected, current, detail) !=
              GENERATIVEQC_STATUS_SUCCESS ||
          current != fock || !cuda_ks_hessian_model_matches(expected, current) ||
          methods::detail::dft_cuda_resident_orbital_frame(batch, item, expected, current_frame,
                                                           detail) != GENERATIVEQC_STATUS_SUCCESS ||
          current_frame != frame)
        return cudaErrorInvalidResourceHandle;
      const auto lease = grid_reference.reference();
      if (!lease.authenticate) return cudaErrorInvalidResourceHandle;
      const auto error = lease.authenticate(lease.owner);
      if (error != cudaSuccess || !expected.identity.model.nonlocal_grid) return error;
      const auto vv10 = vv10_reference.reference();
      return vv10.authenticate ? vv10.authenticate(vv10.owner) : cudaErrorInvalidResourceHandle;
    } catch (...) {
      return cudaErrorUnknown;
    }
  }
  cudaError_t gate() {
    int status{};
    auto error = cudaMemcpyAsync(&status, at<int>(status_offset), sizeof(status),
                                 cudaMemcpyDeviceToHost, stream);
    if (error == cudaSuccess) error = cudaStreamSynchronize(stream);
    return error != cudaSuccess ? error : status ? cudaErrorInvalidValue : cudaSuccess;
  }

  cudaError_t correction_direction() {
    if (corrections.d3) {
      const auto policy = corrections.d3->parameters();
      const auto launch = [&]<unsigned Phase>() {
        d3_direction<Phase><<<maps::blocks(d3_source.atoms), 128, 0, stream>>>(
            d3_source, policy, at(correction_geometry), at(direction), at(d3_scratch),
            at(correction_action), at(candidate), at<int>(status_offset));
        return cudaGetLastError();
      };
      auto error = launch.template operator()<0>();
      if (error == cudaSuccess) error = launch.template operator()<1>();
      if (error == cudaSuccess) error = launch.template operator()<2>();
      if (error == cudaSuccess) ++receipt.correction_directions;
      return error;
    }
    if (!corrections.d4) return cudaSuccess;
    const auto atoms = static_cast<int>(coordinates / 3);
    const auto* centers = at(correction_geometry);
    if (!d4_eeq_factored) {
      cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
      const auto capture_error = cudaStreamIsCapturing(stream, &capture);
      if (capture_error == cudaSuccess && capture == cudaStreamCaptureStatusNone) {
        d4_eeq_factorize_cooperative<<<1, 128, 0, stream>>>(
            atoms, at<std::int32_t>(d4_numbers), centers,
            static_cast<double>(fock.primary->system().charge), eeq_tables, at(d4_scratch),
            at<int>(d4_status));
        auto factor_error = cudaGetLastError();
        if (factor_error != cudaSuccess) return factor_error;
        d4_eeq_factored = true;
      }
    }
    d4_correction_direction<<<1, 256, 0, stream>>>(
        atoms, at<std::int32_t>(d4_numbers), centers, at(direction),
        static_cast<double>(fock.primary->system().charge), corrections.d4->parameters(), d4_tables,
        eeq_tables, at(d4_scratch), at(d4_gradient), at(correction_action), at<int>(d4_status),
        d4_eeq_factored);
    auto error = cudaGetLastError();
    if (error != cudaSuccess) return error;
    double* extra = nullptr;
    if (corrections.gcp) {
      extra = at(gcp_action);
      error = corrections.gcp->launch_hessian_device(centers, at(direction), extra,
                                                     at<int>(d4_status) + 1, stream);
      if (error != cudaSuccess) return error;
    } else if (corrections.gqc_rxn3c_srb) {
      extra = at(gcp_action);
      srb_correction_direction<<<maps::blocks(static_cast<std::size_t>(atoms)), 128, 0, stream>>>(
          atoms, at<std::int32_t>(d4_numbers), centers, at(direction), extra,
          at<int>(d4_status) + 1);
      error = cudaGetLastError();
      if (error != cudaSuccess) return error;
    }
    add_correction_direction<<<maps::blocks(coordinates), 128, 0, stream>>>(
        coordinates, at(correction_action), extra, at<int>(d4_status), at(candidate),
        at<int>(status_offset));
    error = cudaGetLastError();
    if (error == cudaSuccess) ++receipt.correction_directions;
    return error;
  }
  cudaError_t admit(const double* input, double* output, bool full, cudaStream_t requested) {
    if (requested != stream) return cudaErrorInvalidResourceHandle;
    cudaStreamCaptureStatus capture{};
    auto error = cudaStreamIsCapturing(stream, &capture);
    if (error != cudaSuccess) return error;
    if (capture != cudaStreamCaptureStatusNone) return cudaErrorStreamCaptureUnsupported;
    if ((error = authenticate()) != cudaSuccess) return error;
    const auto lease = grid_reference.reference();
    const auto geometry_lease = grid_reference.geometry_reference();
    const Range destination{
        output, product(full ? product(coordinates, coordinates) : coordinates, sizeof(double))};
    const Range source{input, input ? coordinates * sizeof(double) : 0};
    const auto device = [&](Range range) {
      if (!range.pointer || reinterpret_cast<std::uintptr_t>(range.pointer) % alignof(double))
        return cudaErrorInvalidValue;
      cudaPointerAttributes attributes{};
      const auto result = cudaPointerGetAttributes(&attributes, range.pointer);
      if (result != cudaSuccess) return result;
      return attributes.type == cudaMemoryTypeDevice && attributes.device == lease.device_id
                 ? cudaSuccess
                 : cudaErrorInvalidValue;
    };
    if ((error = device(destination)) != cudaSuccess) return error;
    if (!full && (error = device(source)) != cudaSuccess) return error;
    if (!disjoint(destination, {arena, bytes}) ||
        (xc_relaxation && !disjoint(destination, {xc_relaxation, xc_relaxation_bytes})) ||
        (df_relaxation && !disjoint(destination, {df_relaxation, df_relaxation_bytes})) ||
        (frozen_df && !disjoint(destination, {frozen_df, frozen_df_bytes})) ||
        (cpks_factor && !disjoint(destination, {cpks_factor, cpks_factor_bytes})) ||
        (frozen_core && !disjoint(destination, {frozen_core, receipt.frozen_core_bytes})) ||
        (grid_batch && !disjoint(destination, {grid_batch, grid_batch_total})) ||
        (frozen_exact && !disjoint(destination, {frozen_exact, receipt.frozen_exact_bytes})) ||
        (!full &&
         (!disjoint(source, {arena, bytes}) || !disjoint(source, destination) ||
          (xc_relaxation && !disjoint(source, {xc_relaxation, xc_relaxation_bytes})) ||
          (df_relaxation && !disjoint(source, {df_relaxation, df_relaxation_bytes})) ||
          (frozen_df && !disjoint(source, {frozen_df, frozen_df_bytes})) ||
          (cpks_factor && !disjoint(source, {cpks_factor, cpks_factor_bytes})) ||
          (frozen_core && !disjoint(source, {frozen_core, receipt.frozen_core_bytes})) ||
          (grid_batch && !disjoint(source, {grid_batch, grid_batch_total})) ||
          (frozen_exact && !disjoint(source, {frozen_exact, receipt.frozen_exact_bytes})))))
      return cudaErrorInvalidValue;
    const auto shape = grid_reference.shape();
    const Range immutable[]{
        {lease.basis, (3 * shape.atoms + 2 * shape.primitives + 16 * shape.nao) * sizeof(double)},
        {lease.points, 3 * shape.points * sizeof(double)},
        {lease.weights, shape.points * sizeof(double)},
        {geometry_lease.atomic_weights, shape.points * sizeof(double)},
        {geometry_lease.atomic_radii, shape.atoms * sizeof(double)},
        {geometry_lease.atom_offsets, (shape.atoms + 1) * sizeof(std::uint64_t)},
        {lease.density, panels * sizeof(double)},
        {frame.coefficients, panels * sizeof(double)},
        {frame.orbital_energies, frame.spins * frame.nao * sizeof(double)},
        {frame.overlap, matrix * sizeof(double)},
        {fock.hcore, matrix * sizeof(double)},
        {fock.fock, panels * sizeof(double)}};
    for (const auto range : immutable)
      if (!disjoint(destination, range)) return cudaErrorInvalidValue;
    if (expected.identity.model.nonlocal_grid) {
      const auto vv10 = vv10_reference.reference();
      const auto extent = vv10_reference.shape();
      const auto quad = vv10_reference.geometry_reference();
      const Range secondary[]{
          {vv10.basis,
           (3 * extent.atoms + 2 * extent.primitives + 16 * extent.nao) * sizeof(double)},
          {vv10.points, 3 * extent.points * sizeof(double)},
          {vv10.weights, extent.points * sizeof(double)},
          {quad.atomic_weights, extent.points * sizeof(double)},
          {quad.atomic_radii, extent.atoms * sizeof(double)},
          {quad.atom_offsets, (extent.atoms + 1) * sizeof(std::uint64_t)}};
      for (const auto range : secondary)
        if (!disjoint(destination, range)) return cudaErrorInvalidValue;
    }
    for (const auto* provider : {has_df ? fock.primary : nullptr, fock.fitted_range}) {
      if (!provider) continue;
      const auto* fitted_plan = provider->cuda_fitted_source();
      const auto source_df = scf::cuda_density_fitting_readonly_source(fitted_plan);
      const auto metric_df = scf::cuda_density_fitting_readonly_metric(fitted_plan);
      if (!source_df || !metric_df) return cudaErrorInvalidResourceHandle;
      if (!disjoint(destination,
                    {source_df.whitening, source_df.naux * source_df.naux * sizeof(double)}) ||
          !disjoint(destination, {metric_df.eigenvalues, source_df.naux * sizeof(double)}) ||
          !disjoint(destination,
                    {metric_df.eigenvectors, source_df.naux * source_df.naux * sizeof(double)}))
        return cudaErrorInvalidValue;
    }
    return cudaSuccess;
  }
  cudaError_t sum_weights(const double* density, const double* weight, std::size_t offset) {
    return maps::launch_weights(extents(), density, weight, at(offset), at(offset) + matrix,
                                at(map_offset), map_bytes, at<int>(status_offset), stream);
  }
  cudaError_t fitted_action(FittedSource& source, const double* density_direction,
                            CudaWb97mvDfAction action, const char*& failure_check,
                            bool factor = false, std::size_t column = 0) {
    const auto [raw, metric] = std::pair{source.raw, source.metric};
    const auto* values = at(source.values);
    auto* weight = at(source.weights);
    CudaWb97mvDfOutput output{
        at(source.energy), at(source.fock),       at(source.direction),     weight,
        weight + raw,      weight + raw + metric, weight + 2 * raw + metric};
    if (factor) {
      const auto naux = source.nuclear.shape().naux;
      output.frozen_charge_motion = df_relaxation + column * naux;
      output.frozen_rhs = df_relaxation + (coordinates + column) * naux;
    }
    return source.response.apply(density_direction, values + raw + metric,
                                 values + 2 * raw + metric, output, stream, &failure_check, action);
  }
  integrals::CudaOneElectronOutput core_output() {
    return {at(core), at(overlap), at(core_direction), at(overlap_direction), at(scratch_gradient),
            vector(0)};
  }
  CudaWb97mvJkOutput exact_output() {
    return {at(exact_energy), at(exact_fock), at(exact_direction), at(scratch_gradient), vector(3)};
  }
  cudaError_t nuclear() {
    if (!pairs) return cudaMemsetAsync(vector(6), 0, coordinates * sizeof(double), stream);
    const auto shape = grid_reference.shape();
    auto* fields = at(pair_fields);
    auto* packed = at(pair_inputs);
    pack_pairs<<<maps::blocks(pairs), 128, 0, stream>>>(
        grid_reference.reference().basis, at(charges), at(direction), at<std::size_t>(pair_atoms),
        pairs, fields, fields + pairs, fields + 2 * pairs, fields + 5 * pairs, fields + 8 * pairs,
        fields + 11 * pairs);
    auto error = cudaGetLastError();
    if (error != cudaSuccess) return error;
    // The scalar-array ABI is charge, dr[3], r[3], all field-major.
    error = maps::launch_nuclear_inputs(extents(), fields, fields + 8 * pairs, fields + 2 * pairs,
                                        fields + pairs, fields + 11 * pairs, fields + 5 * pairs,
                                        packed, packed + 4 * pairs, packed + pairs, at(map_offset),
                                        map_bytes, at<int>(status_offset), stream);
    if (error != cudaSuccess) return error;
    error = hessian_aot::launch_array("nuclear_pair_hvp", packed, pairs, at(pair_first),
                                      at<int>(status_offset), stream);
    if (error != cudaSuccess) return error;
    error = maps::launch_nuclear_second(extents(), at(pair_first), at(pair_second), at(map_offset),
                                        map_bytes, at<int>(status_offset), stream);
    if (error != cudaSuccess) return error;
    for (std::size_t atom = 0; atom < shape.atoms; ++atom) {
      gather_atom<<<maps::blocks(3 * (shape.atoms - 1)), 128, 0, stream>>>(
          at(pair_first), at(pair_second), shape.atoms, atom, pairs, at(incidences));
      if ((error = cudaGetLastError()) != cudaSuccess) return error;
      error = maps::launch_nuclear_atom(extents(), at(incidences), vector(6) + 3 * atom,
                                        at(map_offset), map_bytes, at<int>(status_offset), stream);
      if (error != cudaSuccess) return error;
    }
    return cudaSuccess;
  }
  cudaError_t prepare_frozen_df(int* status) {
    frozen_df_ready = false;
    if (!frozen_df) return cudaSuccess;
    CudaDfCoulombSweepInput input;
    auto error = full_df.response.borrow_private_coulomb_sweep(input, stream);
    if (error != cudaSuccess) return error == cudaErrorNotSupported ? cudaSuccess : error;
    auto* hessian = frozen_df + coordinates * panels;
    const auto naux = static_cast<int>(full_df.nuclear.shape().naux);
    auto* rhs = df_relaxation + coordinates * naux;
    error = full_df.nuclear.private_frozen_sweep(input.charge, {hessian, frozen_df, rhs}, remaining,
                                                 status, stream);
    if (error == cudaErrorNotSupported || error == cudaErrorMemoryAllocation) {
      (void)cudaGetLastError();
      return cudaSuccess;
    }
    if (error != cudaSuccess) return error;
    // Raw A is [AO,AO,aux] and W is [out_aux,source_aux]. Complete the
    // accepted solve W^T(W s_R) and add A q_R to the explicit A_R q.
    // The auxiliary scratch is disjoint from both retained relaxation tables.
    auto* whitened = hessian + coordinates * coordinates;
    const auto columns = static_cast<int>(coordinates), pairs = static_cast<int>(panels);
    const double one = 1, zero = 0;
    auto handle = xc_relaxation_blas.handle();
    using generativeqc_tensor::submit_column_gemm;
    if (submit_column_gemm({handle, true, false, naux, columns, naux, &one, input.whitening, naux,
                            rhs, naux, &zero, whitened, naux}) != CUBLAS_STATUS_SUCCESS ||
        submit_column_gemm({handle, false, false, naux, columns, naux, &one, input.whitening, naux,
                            whitened, naux, &zero, df_relaxation, naux}) != CUBLAS_STATUS_SUCCESS ||
        submit_column_gemm({handle, true, false, pairs, columns, naux, &one, input.three_center,
                            naux, df_relaxation, naux, &one, frozen_df, pairs}) !=
            CUBLAS_STATUS_SUCCESS)
      return cudaErrorUnknown;
    frozen_df_ready = true;
    return cudaSuccess;
  }
  cudaError_t prepare_frozen_sources() {
    frozen_exact_ready = false;
    frozen_core_ready = false;
    if (!frozen_exact && !frozen_core && !frozen_df) return cudaSuccess;
    auto error = authenticate();
    auto* status = at<int>(status_offset);
    if (error == cudaSuccess) error = cudaMemsetAsync(status, 0, sizeof(*status), stream);
    if (error == cudaSuccess) error = prepare_frozen_df(status);
    if (error == cudaSuccess && frozen_core)
      error = cudaMemsetAsync(at(delta_totals), 0, 2 * matrix * sizeof(double), stream);
    const integrals::CudaOneElectronWeights weights{at(totals), at(delta_totals),
                                                    at(totals) + matrix, at(delta_totals) + matrix};
    bool streamed_exact = false;
    if (frozen_exact && error == cudaSuccess) {
      const auto dense =
          exact.enqueue_private_frozen_dense(at(direction), at(zero), frozen_exact, status, stream);
      if (dense == cudaErrorNotSupported && exact.work().omitted_frozen_source_groups)
        return cudaErrorInvalidResourceHandle;
      if (dense != cudaErrorNotSupported) {
        error = dense;
        streamed_exact = error == cudaSuccess;
        if (streamed_exact) receipt.frozen_exact_columns += coordinates;
      }
    }
    for (std::size_t column = 0; column < coordinates && error == cudaSuccess; ++column) {
      if (!frozen_core && (!frozen_exact || streamed_exact)) break;
      unit<<<maps::blocks(coordinates), 128, 0, stream>>>(at(direction), coordinates, column);
      error = cudaGetLastError();
      if (error == cudaSuccess && frozen_core) {
        // One evaluation per unit direction supplies H_R and S_R to both the
        // CPKS RHS and every subsequent density response contraction.
        auto output = core_output();
        output.core_direction = frozen_core + column * (2 * matrix);
        output.overlap_direction = output.core_direction + matrix;
        output.hvp = frozen_core + coordinates * (2 * matrix) + column * coordinates;
        error =
            one_electron.enqueue_private(at(direction), weights, output, status, stream, column);
        if (error == cudaSuccess) ++receipt.frozen_core_columns;
      }
      if (!frozen_exact || streamed_exact) continue;
      if (error == cudaSuccess)
        error = exact.enqueue_private_frozen_column(column, at(direction), at(zero), exact_output(),
                                                    status, stream);
      if (error == cudaSuccess)
        error = cudaMemcpyAsync(frozen_exact + column * panels, at(exact_direction),
                                panels * sizeof(double), cudaMemcpyDeviceToDevice, stream);
      if (error == cudaSuccess)
        error =
            cudaMemcpyAsync(frozen_exact + coordinates * panels + column * coordinates, vector(3),
                            coordinates * sizeof(double), cudaMemcpyDeviceToDevice, stream);
      if (error == cudaSuccess) ++receipt.frozen_exact_columns;
    }
    if (error == cudaSuccess) error = gate();
    if (error == cudaSuccess) error = authenticate();
    frozen_exact_ready = frozen_exact && error == cudaSuccess;
    frozen_core_ready = frozen_core && error == cudaSuccess;
    return error;
  }
  double* grid_batch_vectors() { return grid_batch + grid_batch_bytes / sizeof(double); }
  double* grid_batch_xc() { return grid_batch_vectors() + grid_batch_capacity * 7 * coordinates; }
  int* grid_batch_status() {
    return reinterpret_cast<int*>(grid_batch_xc() + grid_batch_capacity * coordinates);
  }
  cudaError_t finish_grid_wave(GridWave& wave, DenseAssemblyAudit* audit) {
    if (!wave.count) return cudaSuccess;
    runtime::cuda_trace::TraceRegion trace("hessian_grid_mixed_batch", stream);
    auto* status = grid_batch_status() + cuda_grid_mixed_right_lanes;
    join_grid_column_status<<<1, 1, 0, stream>>>(grid_batch_status(), wave.count);
    auto error = cudaGetLastError();
    if (error != cudaSuccess ||
        (error = cudaMemsetAsync(grid_batch_xc(), 0, wave.count * coordinates * sizeof(double),
                                 stream)) != cudaSuccess)
      return error;
    error = grid.enqueue_private_cartesian_mixed_batch(
        wave.motion, wave.count, grid_batch_capacity, grid_batch, grid_batch_bytes,
        wave.shared_ready, grid_batch_xc(), status, stream);
    if (error != cudaSuccess) return error;
    for (unsigned lane = 0; lane < wave.count; ++lane) {
      auto* values = grid_batch_vectors() + lane * (7 * coordinates);
      error = maps::launch_hvp(extents(), values, values + coordinates, values + 2 * coordinates,
                               values + 3 * coordinates, values + 4 * coordinates,
                               grid_batch_xc() + lane * coordinates, values + 6 * coordinates,
                               at(candidate), at(map_offset), map_bytes, status, stream);
      if (error != cudaSuccess) return error;
      store_column<<<maps::blocks(coordinates), 128, 0, stream>>>(
          at(candidate), coordinates, wave.motion[lane].right, status, at(complete), audit);
      if ((error = cudaGetLastError()) != cudaSuccess) return error;
    }
    runtime::cuda_trace::trace_counter("grid_mixed_right_batches", 1);
    runtime::cuda_trace::trace_counter("grid_mixed_right_lanes", wave.count);
    wave.shared_ready = true;
    wave.count = 0;
    return cudaSuccess;
  }
  cudaError_t compute(CudaKsWb97mvHessianResult& result, bool repeated_rhs = false,
                      std::size_t column = SIZE_MAX,
                      response::CudaCpksDenseReplay* cpks_replay = nullptr,
                      bool allow_cartesian_column = true, bool* repair_exhausted = nullptr,
                      GridWave* wave = nullptr) {
    // The first column includes one-time CPKS setup; the middle column samples
    // steady work. Disabled traces do not enqueue events or alter capture.
    namespace trace = runtime::cuda_trace;
    std::optional<trace::TraceOperation> profile;
    if (has_df && repeated_rhs && (column == 0 || column == coordinates / 2))
      profile.emplace(column ? "hessian_df_mid_column" : "hessian_df_first_column", stream,
                      trace::TraceShape{1, grid_reference.shape().nao, full_df.nuclear.shape().naux,
                                        true, false});
    ++receipt.attempted_directions;
    result.failure_check = "stationary Hessian direction validation";
    auto error = authenticate();
    if (error != cudaSuccess) return error;
    if ((error = cudaMemsetAsync(at<int>(status_offset), 0, sizeof(int), stream)) != cudaSuccess)
      return error;
    // Dense directions are unit vectors generated on this stream. Only a
    // caller-supplied HVP direction needs a separate finite-input gate.
    if (!repeated_rhs) {
      finite<<<maps::blocks(coordinates), 128, 0, stream>>>(at(direction), coordinates,
                                                            at<int>(status_offset));
      if ((error = cudaGetLastError()) != cudaSuccess || (error = gate()) != cudaSuccess)
        return error;
    }
    if ((error = cudaMemsetAsync(at(delta_totals), 0, 2 * matrix * sizeof(double), stream)) !=
        cudaSuccess)
      return error;
    const integrals::CudaOneElectronWeights frozen{at(totals), at(delta_totals),
                                                   at(totals) + matrix, at(delta_totals) + matrix};
    result.failure_check = "frozen one-electron Hessian action";
    const bool cached_core = repeated_rhs && frozen_core_ready && column < coordinates;
    const auto* rhs_core = at(core_direction);
    const auto* rhs_overlap = at(overlap_direction);
    if (cached_core) {
      rhs_core = frozen_core + column * (2 * matrix);
      rhs_overlap = rhs_core + matrix;
    } else if ((error = one_electron.enqueue_private(at(direction), frozen, core_output(),
                                                     at<int>(status_offset), stream)) !=
               cudaSuccess) {
      return error;
    }
    result.failure_check = "frozen Direct J/K Hessian action";
    const bool cached_exact = repeated_rhs && frozen_exact_ready && column < coordinates;
    if (cached_exact)
      error = cudaMemcpyAsync(at(exact_direction), frozen_exact + column * panels,
                              panels * sizeof(double), cudaMemcpyDeviceToDevice, stream);
    else if (has_exact)
      error = exact.apply(at(direction), at(zero), exact_output(), stream);
    if (error != cudaSuccess) return error;
    const bool factor_df = df_relaxation && repeated_rhs && column < coordinates;
    const bool cached_df = factor_df && frozen_df_ready;
    trace::TraceRegion fitted_rhs_trace("hessian_fitted_rhs", stream);
    for (auto* source : {&full_df, &range_df}) {
      if (!source->raw) continue;
      if (cached_df) {
        error = cudaMemcpyAsync(at(source->direction), frozen_df + column * panels,
                                panels * sizeof(double), cudaMemcpyDeviceToDevice, stream);
        if (error != cudaSuccess) return error;
        continue;
      }
      auto* values = at(source->values);
      const auto raw = source->raw, metric = source->metric;
      const integrals::CudaDfNuclearValues output{nullptr, nullptr, values + raw + metric,
                                                  values + 2 * raw + metric};
      result.failure_check = "fitted nuclear values";
      {
        trace::TraceRegion df_val_trace(
            source == &full_df ? "hessian_df_full_values" : "hessian_df_range_values", stream);
        error = source->nuclear.values(at(direction), output, stream);
      }
      if (error != cudaSuccess) return error;
      {
        trace::TraceRegion df_rhs_trace(
            source == &full_df ? "hessian_df_full_rhs_action" : "hessian_df_range_rhs_action",
            stream);
        error = fitted_action(*source, at(zero), CudaWb97mvDfAction::fock_direction,
                              result.failure_check, factor_df, column);
      }
      if (error != cudaSuccess) return error;
    }
    fitted_rhs_trace.finish();
    if (range_df.raw) {
      add_fitted_range<<<maps::blocks(panels), 128, 0, stream>>>(at(full_df.direction),
                                                                 at(range_df.direction), panels);
      if ((error = cudaGetLastError()) != cudaSuccess) return error;
    }
    if (has_ecp) {
      result.failure_check = "ECP Hessian values";
      auto* values = at(ecp_values);
      if ((error = ecp.values(at(direction),
                              {values, values + matrix, values + 2 * matrix, values + 3 * matrix},
                              stream)) != cudaSuccess)
        return error;
    }
    // Prepare the right geometry once. The full Cartesian column can keep the
    // mixed weights live across CPKS without a second diagonal Becke sweep.
    trace::TraceRegion grid_rhs_trace("hessian_grid_rhs", stream);
    result.failure_check = "moving-grid CPKS right-hand side";
    const auto shape = grid_reference.shape();
    const auto ao_panel = 4 * shape.points * shape.nao;
    const auto vv10_shape = vv10_reference.shape();
    const auto vv10_panel = 4 * vv10_shape.points * vv10_shape.nao;
    const bool separate = expected.identity.model.nonlocal_grid.has_value();
    bool cartesian_mixed =
        repeated_rhs && column < coordinates && !separate && grid.admits_cartesian_mixed();
    CudaGridGeometryCartesianView cartesian_column;
    CudaGridGeometryDirectionView right_motion;
    if (allow_cartesian_column && cartesian_mixed && grid.admits_cartesian_mixed(coordinates)) {
      error = geometry.enqueue_private_cartesian_column(
          at(direction), column, cartesian_column, at<int>(status_offset), stream, &right_motion,
          grid.private_becke_activity());
      if (error != cudaSuccess && error != cudaErrorNotSupported) return error;
    }
    CudaGridGeometryMixedView motion, vv10_motion;
    if (!cartesian_column.weights) {
      error = repeated_rhs && column < coordinates
                  ? geometry.enqueue_private_cartesian_diagonal_view(at(direction), column, motion,
                                                                     at<int>(status_offset), stream)
                  : geometry.enqueue_private_mixed_view(at(direction), at(direction), motion,
                                                        at<int>(status_offset), stream);
      if (error != cudaSuccess) return error;
      right_motion = {motion.ao + ao_panel, motion.weights + shape.points,
                      motion.point_directions + 3 * shape.points};
    }
    if (separate && (error = vv10_geometry.enqueue_private_mixed_view(
                         at(direction), at(direction), vv10_motion, at<int>(status_offset),
                         stream)) != cudaSuccess)
      return error;
    if ((error = grid.enqueue_private_frozen_nuclear_direction(
             right_motion.ao, right_motion.weights, right_motion.point_directions, at(xc_direction),
             at<int>(status_offset), stream)) != cudaSuccess)
      return error;
    if (separate) {
      if ((error = vv10_grid.enqueue_private_nuclear_direction(
               vv10_motion.ao + vv10_panel, vv10_motion.weights + vv10_shape.points,
               vv10_motion.point_directions + 3 * vv10_shape.points, at(zero), at(vv10_direction),
               at<int>(status_offset), stream)) != cudaSuccess)
        return error;
      add_fitted_range<<<maps::blocks(panels), 128, 0, stream>>>(at(xc_direction),
                                                                 at(vv10_direction), panels);
      if ((error = cudaGetLastError()) != cudaSuccess) return error;
    }
    // The generated RHS finite check can replace the public failure flag with
    // 1. Keep the upstream reason in the adjacent private diagnostic slot.
    if ((error = cudaMemcpyAsync(at<int>(status_offset) + 1, at<int>(status_offset), sizeof(int),
                                 cudaMemcpyDeviceToDevice, stream)) != cudaSuccess)
      return error;
    error = maps::launch_rhs(extents(), rhs_core, at(ecp_values) + 2 * matrix,
                             at(ecp_values) + 3 * matrix, at(exact_direction),
                             at(full_df.direction), at(xc_direction), at(rhs), at(map_offset),
                             map_bytes, at<int>(status_offset), stream);
    if (error != cudaSuccess) return error;
    grid_rhs_trace.finish();
    trace::TraceRegion cpks_trace("hessian_cpks", stream);
    result.failure_check = "stationary CPKS solve and physical response audit";
    if (cached_core && operator_matrix) {
      if (const auto* projected = induced.metric_projection(column)) {
        cpks_operator.set_metric_projection(rhs_overlap, projected,
                                            CudaKsWb97mvResponse::induced_nonlocal_fock);
        trace::trace_counter("cpks_projected_metric_rhs", 1);
      }
    }
    error = response::solve_cuda_cpks(
        cpks_reference.shape(), options.cpks, cpks_reference.reference(), at(rhs), rhs_overlap,
        CudaKsWb97mvResponse::induced_fock, &induced, at(delta_density), at(delta_weights),
        at(cpks_offset), cpks_bytes, stream, result.response,
        repeated_rhs && operator_matrix ? &cpks_operator : nullptr, at<int>(status_offset),
        cpks_replay);
    cpks_operator.clear_metric_projection();
    cpks_trace.finish();
    if (error != cudaSuccess) {
      if (const char* check = induced.failure_check()) result.failure_check = check;
      return error;
    }
    receipt.cpks_proposal_iterations += result.response.proposal_iterations;
    receipt.cpks_proposal_seeds += result.response.proposal_seeded;
    if (!repeated_rhs || !operator_matrix ||
        options.cpks.resident_precision == response::CudaCpksResidentPrecision::fp32_proposal)
      receipt.cpks_strict_iterations += result.response.gmres.iterations;
    if (!result.response.converged() &&
        !(cpks_replay && result.response.status == response::CudaCpksStatus::running)) {
      // A synchronous solve can stop before store_column copies the sticky
      // geometry status into the dense audit. Report that upstream failure
      // instead of treating an invalid right-hand side as nonconvergence.
      if (result.response.status == response::CudaCpksStatus::numerical_failure) {
        int transaction_flags[2]{};
        error = cudaMemcpyAsync(transaction_flags, at<int>(status_offset),
                                sizeof(transaction_flags), cudaMemcpyDeviceToHost, stream);
        const auto synchronized = cudaStreamSynchronize(stream);
        if (error != cudaSuccess || synchronized != cudaSuccess)
          return error != cudaSuccess ? error : synchronized;
        const auto transaction_status = transaction_flags[0] | transaction_flags[1];
        if (transaction_status) {
          if (repair_exhausted)
            *repair_exhausted = transaction_status == cuda_grid_cartesian_repair_exhausted;
          result.failure_check = rhs_failure_reason(transaction_status);
          return cudaErrorInvalidValue;
        }
      }
      result.status = CudaKsWb97mvHessianStatus::response_not_converged;
      return cudaSuccess;
    }
    result.failure_check = "response one-electron Hessian action";
    // The weight reduction and private contractions share the sticky assembly
    // audit. The final gate covers their failures before any result is exposed.
    if ((error = sum_weights(at(delta_density), at(delta_weights), delta_totals)) != cudaSuccess)
      return error;
    if (cached_core) {
      // H and S are linear in their stationary weights: the only missing
      // terms are H_left:dD and S_left:(-dW), in full public AO ordering.
      if (options.grid.wide_cartesian_grid)
        frozen_wide_response<<<coordinates, 128, 0, stream>>>(
            frozen_core, frozen_core + coordinates * (2 * matrix), at(delta_totals), 2 * matrix,
            coordinates, column, vector(0), at<int>(status_offset), false);
      else
        frozen_core_response<<<maps::blocks(coordinates), 128, 0, stream>>>(
            frozen_core, at(delta_totals), matrix, coordinates, column, vector(0),
            at<int>(status_offset));
      if ((error = cudaGetLastError()) != cudaSuccess) return error;
      ++receipt.frozen_core_contractions;
    } else if ((error = one_electron.enqueue_private(at(direction), frozen, core_output(),
                                                     at<int>(status_offset), stream)) !=
               cudaSuccess) {
      return error;
    }
    result.failure_check = "response Direct J/K Hessian action";
    if (cached_exact) {
      // Exact J/K is quadratic in D: d(gradient)/dD : dD = F_R(D) : dD.
      // Retain contracted AO derivatives, not four-index value/gradient jets.
      const bool screened = exact.work().omitted_frozen_source_groups != 0;
      if (options.grid.wide_cartesian_grid)
        frozen_wide_response<<<coordinates, 128, 0, stream>>>(
            frozen_exact, frozen_exact + coordinates * panels, at(delta_density), panels,
            coordinates, column, vector(3), at<int>(status_offset), screened);
      else
        frozen_exact_response<<<maps::blocks(coordinates), 128, 0, stream>>>(
            frozen_exact, frozen_exact + coordinates * panels, at(delta_density), panels,
            coordinates, column, vector(3), at<int>(status_offset), screened);
      error = cudaGetLastError();
      if (error == cudaSuccess) ++receipt.frozen_exact_contractions;
    } else if (has_exact) {
      error = exact.apply(at(direction), at(delta_density), exact_output(), stream);
    }
    if (error != cudaSuccess) return error;
    trace::TraceRegion fitted_hvp_trace("hessian_fitted_hvp", stream);
    for (auto* source : {&full_df, &range_df}) {
      if (!source->raw) continue;
      const auto* weight = at(source->weights);
      auto* output = source == &full_df ? vector(4) : at(range_vector);
      if (cached_df) {
        error = cudaMemcpyAsync(output, frozen_df + coordinates * panels + column * coordinates,
                                coordinates * sizeof(double), cudaMemcpyDeviceToDevice, stream);
        if (error != cudaSuccess) return error;
        continue;
      }
      if (factor_df) {
        // With q=M^-1(B:D), this is q^T b_LR - (q^T M_LR q)/2.
        // The auxiliary-solve relaxation and F_L : D'_R are folded later.
        result.failure_check = "fitted nuclear fixed-weight contraction";
        error = source->nuclear.contract_fixed_weights(at(direction), weight, weight + source->raw,
                                                       output, stream);
        if (error != cudaSuccess) return error;
        continue;
      }
      {
        trace::TraceRegion df_hvp_act_trace(
            source == &full_df ? "hessian_df_full_hvp_action" : "hessian_df_range_hvp_action",
            stream);
        error = fitted_action(*source, at(delta_density), CudaWb97mvDfAction::source_weights,
                              result.failure_check);
      }
      if (error != cudaSuccess) return error;
      const auto raw = source->raw, metric = source->metric;
      const integrals::CudaDfNuclearWeights weights{weight, weight + raw, weight + raw + metric,
                                                    weight + 2 * raw + metric};
      {
        trace::TraceRegion df_con_trace(
            source == &full_df ? "hessian_df_full_contract" : "hessian_df_range_contract", stream);
        error = source->nuclear.contract(at(direction), weights, {at(scratch_gradient), output},
                                         stream);
      }
      if (error != cudaSuccess) {
        result.failure_check = "fitted nuclear cotangent contraction";
        return error;
      }
    }
    fitted_hvp_trace.finish();
    if (range_df.raw) {
      add_fitted_range<<<maps::blocks(coordinates), 128, 0, stream>>>(vector(4), at(range_vector),
                                                                      coordinates);
      if ((error = cudaGetLastError()) != cudaSuccess) return error;
    }
    result.failure_check = "ECP Hessian contraction";
    if (has_ecp && (error = ecp.contract(at(direction), at(delta_density),
                                         {at(scratch_gradient), at(scratch_gradient) + coordinates,
                                          vector(1), vector(2)},
                                         stream)) != cudaSuccess)
      return error;
    trace::TraceRegion grid_hvp_trace("hessian_grid_hvp", stream);
    result.failure_check = "moving-grid response Hessian contraction";
    if (xc_relaxation && repeated_rhs && column < coordinates) {
      // For local XC the relaxed term is (partial F_xc/partial R_L) : D'_R.
      // Keep the frozen grid covector intact and fold this term once after
      // every column passes its physical CPKS check.
      error = cudaMemcpyAsync(xc_relaxation + column * panels, at(xc_direction),
                              panels * sizeof(double), cudaMemcpyDeviceToDevice, stream);
      if (error == cudaSuccess && factor_df) {
        add_fitted_range<<<maps::blocks(panels), 128, 0, stream>>>(xc_relaxation + column * panels,
                                                                   at(full_df.direction), panels);
        error = cudaGetLastError();
      }
      if (error == cudaSuccess)
        error = cudaMemcpyAsync(xc_relaxation + (coordinates + column) * panels, at(delta_density),
                                panels * sizeof(double), cudaMemcpyDeviceToDevice, stream);
    } else {
      error = cartesian_column.weights
                  ? grid.enqueue_private_induced_density_covector(at(delta_density),
                                                                  at<int>(status_offset), stream)
                  : grid.enqueue_private_nuclear_covector(
                        right_motion.ao, right_motion.weights, right_motion.point_directions,
                        at(delta_density), at<int>(status_offset), stream);
    }
    if (error != cudaSuccess) return error;
    if (separate && (error = vv10_grid.enqueue_private_nuclear_covector(
                         vv10_motion.ao + vv10_panel, vv10_motion.weights + vv10_shape.points,
                         vv10_motion.point_directions + 3 * vv10_shape.points, at(delta_density),
                         at<int>(status_offset), stream)) != cudaSuccess)
      return error;
    if (wave && cartesian_column.weights) {
      const auto lane = wave->count;
      error =
          grid.stage_private_cartesian_mixed(cartesian_column, grid_batch, grid_batch_bytes, lane,
                                             grid_batch_capacity, at<int>(status_offset), stream);
      if (error == cudaSuccess) {
        if ((error = nuclear()) != cudaSuccess ||
            (error = cudaMemcpyAsync(grid_batch_vectors() + lane * (7 * coordinates), vector(0),
                                     7 * coordinates * sizeof(double), cudaMemcpyDeviceToDevice,
                                     stream)) != cudaSuccess ||
            (error = cudaMemcpyAsync(grid_batch_status() + lane, at<int>(status_offset),
                                     sizeof(int), cudaMemcpyDeviceToDevice, stream)) !=
                cudaSuccess ||
            (error = authenticate()) != cudaSuccess)
          return error;
        wave->motion[lane] = cartesian_column;
        ++wave->count;
        result.failure_check = nullptr;
        result.status = CudaKsWb97mvHessianStatus::converged;
        return cudaSuccess;
      }
      if (error != cudaErrorNotSupported) return error;
    }
    if (cartesian_column.weights &&
        (error = grid.enqueue_private_cartesian_mixed(
             cartesian_column, vector(5), at<int>(status_offset), stream)) != cudaSuccess)
      return error;
    for (std::size_t coordinate = 0; !cartesian_column.weights && coordinate < coordinates;
         ++coordinate) {
      unit<<<maps::blocks(coordinates), 128, 0, stream>>>(at(left), coordinates, coordinate);
      if ((error = cudaGetLastError()) != cudaSuccess) return error;
      if (cartesian_mixed) {
        CudaGridGeometryCartesianView cartesian;
        error = geometry.enqueue_private_cartesian_view(at(left), at(direction), coordinate, column,
                                                        cartesian, at<int>(status_offset), stream);
        if (error == cudaErrorNotSupported) {
          cartesian_mixed = false;
        } else {
          if (error != cudaSuccess || (error = grid.enqueue_private_cartesian_mixed(
                                           cartesian, vector(5) + coordinate,
                                           at<int>(status_offset), stream)) != cudaSuccess)
            return error;
          continue;
        }
      }
      if ((error = geometry.enqueue_private_mixed_view(
               at(left), at(direction), motion, at<int>(status_offset), stream)) != cudaSuccess)
        return error;
      if ((error = grid.enqueue_private_nuclear_mixed(
               motion.ao, motion.ao + 2 * ao_panel, motion.weights,
               motion.weights + 2 * shape.points, motion.point_directions, vector(5) + coordinate,
               at<int>(status_offset), stream)) != cudaSuccess)
        return error;
      if (separate) {
        if ((error = vv10_geometry.enqueue_private_mixed_view(at(left), at(direction), vv10_motion,
                                                              at<int>(status_offset), stream)) !=
                cudaSuccess ||
            (error = vv10_grid.enqueue_private_nuclear_mixed(
                 vv10_motion.ao, vv10_motion.ao + 2 * vv10_panel, vv10_motion.weights,
                 vv10_motion.weights + 2 * vv10_shape.points, vv10_motion.point_directions,
                 at(vv10_direction), at<int>(status_offset), stream)) != cudaSuccess)
          return error;
        add_fitted_range<<<1, 1, 0, stream>>>(vector(5) + coordinate, at(vv10_direction), 1);
        if ((error = cudaGetLastError()) != cudaSuccess) return error;
      }
    }
    result.failure_check = "stationary Hessian assembly and correction";
    if ((error = nuclear()) != cudaSuccess) return error;
    error = maps::launch_hvp(extents(), vector(0), vector(1), vector(2), vector(3), vector(4),
                             vector(5), vector(6), at(candidate), at(map_offset), map_bytes,
                             at<int>(status_offset), stream);
    if (error != cudaSuccess || (error = correction_direction()) != cudaSuccess ||
        (!repeated_rhs && (error = gate()) != cudaSuccess) ||
        (error = authenticate()) != cudaSuccess)
      return error;
    if (!repeated_rhs) {
      ++receipt.completed_directions;
      ++result.completed_directions;
    }
    result.failure_check = nullptr;
    result.status = CudaKsWb97mvHessianStatus::converged;
    return cudaSuccess;
  }
};

CudaKsWb97mvHessian::CudaKsWb97mvHessian() = default;
CudaKsWb97mvHessian::~CudaKsWb97mvHessian() = default;
generativeqc_status CudaKsWb97mvHessian::prepare(methods::PreparedBatch& batch, std::size_t item,
                                                 const CudaKsFinalStateToken& expected,
                                                 CudaKsWb97mvHessianMode mode,
                                                 const CudaKsWb97mvHessianOptions& options,
                                                 std::string& detail) {
  impl_.reset();
  if (!expected.strict_physical_fock) {
    detail = "native Hessian requires a fresh strict-FP64 physical SCF Fock";
    return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
  }
  if (expected.relaxed_stationarity) {
    detail = "native Hessian cannot use an SCF state with relaxed application stationarity";
    return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
  }
  try {
    require(options.max_device_bytes && options.max_assembly_terms &&
                std::isfinite(options.symmetry_absolute_tolerance) &&
                std::isfinite(options.symmetry_relative_tolerance) &&
                options.symmetry_absolute_tolerance >= 0 &&
                options.symmetry_relative_tolerance >= 0,
            "invalid stationary Hessian options");
    const bool force_direct_projection =
        mode == CudaKsWb97mvHessianMode::dense_only_force_projection_for_testing;
    if (force_direct_projection) mode = CudaKsWb97mvHessianMode::dense_only;
    const bool dense = mode != CudaKsWb97mvHessianMode::action_only;
    auto owner = std::make_unique<Impl>(batch, item, expected, options, mode);
    auto status = owner->grid_reference.prepare(detail);
    if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
    status = owner->cpks_reference.prepare(detail);
    if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
    status =
        methods::detail::dft_cuda_resident_fock_sources(batch, item, expected, owner->fock, detail);
    if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
    if (owner->fock.primary->system().external_electrostatics.active()) {
      detail = "CUDA Hessian does not yet support external point-charge or periodic electrostatics";
      return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
    }
    require(cuda_ks_hessian_model_matches(expected, owner->fock, &owner->options.grid),
            "stationary Hessian requires a matched native grid and Fock model");
    status = methods::detail::borrow_dft_hessian_corrections(batch, item, expected,
                                                             owner->corrections, detail);
    if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
    status = methods::detail::dft_cuda_resident_orbital_frame(batch, item, expected, owner->frame,
                                                              detail);
    if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
    const auto lease = owner->grid_reference.reference();
    const auto shape = owner->grid_reference.shape();
    auto geometry_shape = owner->grid_reference.geometry_shape();
    const bool separate = expected.identity.model.nonlocal_grid.has_value();
    if (separate) {
      status = owner->vv10_reference.prepare(detail);
      if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
    }
    const auto vv10_shape = owner->vv10_reference.shape();
    auto vv10_geometry_shape = owner->vv10_reference.geometry_shape();
    // Keep the existing read-heavy spatial cache for the qualified small
    // endpoints. Wide, pure s bases need the smaller geometry lease.
    geometry_shape.radial_s = shape.nao > 64 && !separate;
    for (const auto& shell : owner->fock.primary->system().shells) {
      const auto angular = static_cast<std::size_t>(shell.angular_momentum);
      geometry_shape.radial_s =
          geometry_shape.radial_s && angular == 0 &&
          std::all_of(shell.primitives.begin(), shell.primitives.end(), [](const auto& primitive) {
            return primitive.exponent >= 0x1p-32 && primitive.exponent <= 0x1p16 &&
                   std::abs(primitive.coefficient) <= 0x1p16;
          });
      const bool spherical =
          owner->fock.primary->system().basis_representation == core::kSphericalBasis;
      const auto components = spherical ? 2 * angular + 1 : (angular + 1) * (angular + 2) / 2;
      const auto terms = spherical && angular > 1 ? 3 : 1;
      const auto incidences = product(product(components, shell.primitives.size()), terms);
      require(incidences <= SIZE_MAX - geometry_shape.ao_primitive_terms,
              "moving-grid AO primitive incidence overflow");
      geometry_shape.ao_primitive_terms += incidences;
    }
    if (separate) {
      require(vv10_geometry_shape.atoms == shape.atoms && vv10_shape.nao == shape.nao &&
                  vv10_shape.primitives == shape.primitives,
              "stationary Hessian requires a native independent VV10 quadrature");
      vv10_geometry_shape.ao_primitive_terms = geometry_shape.ao_primitive_terms;
    }
    require(geometry_shape.atoms && shape.nao == owner->frame.nao &&
                shape.spins == owner->frame.spins && lease.density == owner->frame.density &&
                lease.device_id == owner->frame.device_id &&
                reinterpret_cast<void*>(lease.stream) == owner->frame.stream,
            "stationary Hessian requires matching native quadrature and canonical frame");
    owner->stream = lease.stream;
    cudaStreamCaptureStatus capture{};
    check(cudaStreamIsCapturing(owner->stream, &capture));
    require(capture == cudaStreamCaptureStatusNone,
            "stationary Hessian preparation cannot capture");
    runtime::cuda_trace::TraceOperation prepare_trace("hessian_prepare", owner->stream,
                                                      {1, shape.nao, 0, false, false});
    owner->coordinates = product(3, shape.atoms);
    owner->matrix = product(shape.nao, shape.nao);
    owner->panels = product(owner->matrix, shape.spins);
    owner->pairs = product(shape.atoms, shape.atoms - 1) / 2;
    require(owner->pairs <= options.max_nuclear_pairs, "nuclear pair work exceeds explicit bound");
    if (owner->pairs) {
      const auto* program = hessian_aot::find("nuclear_pair_hvp");
      require(program && program->kind == hessian_aot::Kind::array && program->inputs.size() == 7 &&
                  program->outputs == 3,
              "linked nuclear pair HVP closure is missing or incompatible");
    }
    owner->has_df = owner->fock.primary->strategy().spec.coulomb.approximation ==
                    scf::FockApproximation::DensityFitted;
    owner->has_ecp = !owner->fock.primary->system().ecp_terms.empty();
    // A fully fitted model has no exact nuclear quartet
    // source. Its zero-initialized exact assembly slots remain untouched.
    owner->has_exact = !owner->has_df || (owner->fock.correction && !owner->fock.fitted_range);
    const auto size_source = [&](const scf::PreparedFockPlan& provider, auto& fitted) {
      const auto source = scf::cuda_density_fitting_readonly_source(provider.cuda_fitted_source());
      require(source && source.nao == shape.nao,
              "stationary Hessian requires native raw DF sources");
      fitted.raw = product(owner->matrix, source.naux);
      fitted.metric = product(source.naux, source.naux);
      require(fitted.raw <= SIZE_MAX - fitted.metric, "DF Hessian source extent overflow");
    };
    if (owner->has_df) size_source(*owner->fock.primary, owner->full_df);
    if (owner->fock.fitted_range) size_source(*owner->fock.fitted_range, owner->range_df);
    const auto extents = owner->extents();
    const auto map = [&](auto workspace, auto work, std::size_t repetitions = 1) {
      std::size_t size{}, terms{};
      check(workspace(extents, size));
      require(work(extents, terms), "stationary assembly work overflow");
      terms = product(terms, repetitions);
      require(terms <= options.max_assembly_terms - owner->receipt.assembly_terms_per_direction,
              "stationary assembly exceeds explicit term bound");
      owner->receipt.assembly_terms_per_direction += terms;
      owner->map_bytes = std::max(owner->map_bytes, size);
    };
    map(maps::workspace_weights, maps::work_weights, 2);
    map(maps::workspace_rhs, maps::work_rhs);
    map(maps::workspace_hvp, maps::work_hvp);
    if (owner->range_df.raw) {
      const auto remaining =
          options.max_assembly_terms - owner->receipt.assembly_terms_per_direction;
      require(owner->panels <= remaining && owner->coordinates <= remaining - owner->panels,
              "fitted LR merge exceeds the stationary assembly term bound");
      owner->receipt.assembly_terms_per_direction += owner->panels + owner->coordinates;
    }
    if (owner->pairs) {
      map(maps::workspace_nuclear_inputs, maps::work_nuclear_inputs);
      map(maps::workspace_nuclear_second, maps::work_nuclear_second);
      map(maps::workspace_nuclear_atom, maps::work_nuclear_atom, shape.atoms);
    }
    if (owner->corrections.d3) {
      const auto& model = owner->corrections.d3->parameters();
      owner->d3_source = owner->corrections.d3->cuda_direction_source();
      require(dispersion::d3_hessian_supported(model) && owner->d3_source.numbers &&
                  owner->d3_source.atoms == shape.atoms &&
                  owner->d3_source.device_id == lease.device_id,
              "stationary D3 requires one matching native molecular correction owner");
      // Charge a conservative bound on reference visits, even when a real-space
      // cutoff excludes every edge. Linear memory does not bound ATM work.
      const auto directed_pairs = product(shape.atoms, shape.atoms - 1);
      auto terms = product(directed_pairs, 52);
      const auto available =
          options.max_assembly_terms - owner->receipt.assembly_terms_per_direction;
      require(terms <= available, "D3 two-body response exceeds explicit work bound");
      if (model.atm_enabled && shape.atoms >= 3) {
        const auto incident_triples = product(directed_pairs, shape.atoms - 2) / 2;
        const auto triple_terms = product(incident_triples, 3 * 49 + 3);
        require(triple_terms <= available - terms, "D3 ATM response exceeds explicit work bound");
        terms += triple_terms;
      }
      owner->receipt.assembly_terms_per_direction += terms;
    }
    // First reserve the complete mandatory baseline. Optional grid replay and
    // parallel one-electron schedules may spend only the surplus after every
    // mandatory consumer, including the moving-grid candidate and exact sources.
    owner->options.grid.nuclear_response = true;
    owner->options.grid.replay_nuclear_maps = false;
    owner->options.grid.max_nuclear_adjoint_bytes = 0;
    owner->options.grid.max_point_linearization_bytes = 0;
    auto grid_admission = cuda_wb97mv_grid_workspace(shape, owner->options.grid, owner->grid_bytes);
    bool wide_factored_exact = false;
    const bool wide_action = !dense && has_explicit_wide_cuda_hessian_capacity(options);
    const bool factored_grid_domain = !separate && shape.spins == 1 && shape.nao > 64 &&
                                      !owner->options.grid.includes_nonlocal() &&
                                      options.grid.replay_nuclear_maps;
    const bool wide_action_grid_domain =
        wide_action && factored_grid_domain &&
        (shape.nao <= 96 || owner->options.grid.supports_wide_cartesian_grid());
    const bool wide_dense_grid_domain =
        dense && factored_grid_domain && has_wide_dense_cuda_hessian_lease(owner->options) &&
        (shape.nao <= 96 || owner->options.grid.supports_wide_cartesian_grid());
    // Above 96 AOs with an explicit wide lease, prefer the tiled FP64 wide grid
    // even when a coarse quadrature fits the legacy affine fallback.
    const bool prefer_wide_grid = shape.nao > 96 && shape.points >= 4096 && factored_grid_domain &&
                                  owner->options.grid.supports_wide_cartesian_grid() &&
                                  (wide_dense_grid_domain || wide_action_grid_domain);
    if ((grid_admission == cudaErrorInvalidValue || prefer_wide_grid) && factored_grid_domain &&
        (dense || wide_action_grid_domain)) {
      // The required adjoints are charged to the original shared grid arena.
      // They replace the over-work affine fallback, not other consumers' budgets.
      if (shape.nao <= 96) {
        if (dense) {
          configure_factored_dense_cuda_hessian(owner->options);
          wide_factored_exact = has_wide_dense_cuda_hessian_lease(owner->options);
        } else {
          owner->options.grid.max_nuclear_adjoint_bytes = owner->options.grid.max_workspace_bytes;
          owner->options.grid.max_nuclear_affine_terms = 1ULL << 37;
          owner->options.geometry.max_ao_jet_values = 1ULL << 29;
          owner->options.geometry.max_ao_primitive_terms = 1ULL << 31;
        }
        if (owner->options.grid.max_nuclear_adjoint_bytes)
          grid_admission =
              cuda_wb97mv_grid_workspace(shape, owner->options.grid, owner->grid_bytes);
      } else if (owner->options.grid.supports_wide_cartesian_grid()) {
        // This route is bounded by the fused AO adjoint and tiled FP64 products,
        // not by the larger generated affine map. Size the mandatory adjoint
        // panels from the caller's grid workspace lease rather than a fixed
        // 2 GiB cap so 100-200 AO grids fit their explicit budget.
        auto wide_grid = owner->options.grid;
        wide_grid.wide_cartesian_grid = true;
        wide_grid.max_nuclear_adjoint_bytes = wide_grid.max_workspace_bytes;
        wide_grid.max_nuclear_affine_terms = 1ULL << 38;
        std::size_t wide_bytes{};
        const auto wide_status = cuda_wb97mv_grid_workspace(shape, wide_grid, wide_bytes);
        if (wide_status == cudaSuccess || grid_admission != cudaSuccess) {
          owner->options.grid = wide_grid;
          owner->grid_bytes = wide_bytes;
          grid_admission = wide_status;
        }
      }
    }
    check(grid_admission, "stationary Hessian XC/VV10 workspace admission");
    // The work bound for exact sources does not depend on whether the grid
    // needed a retry with factored adjoints.
    wide_factored_exact =
        (wide_factored_exact || wide_dense_grid_domain || wide_action_grid_domain) &&
        !owner->has_df;
    if (wide_action && owner->options.grid.max_nuclear_adjoint_bytes) {
      owner->options.geometry.max_partition_pairs =
          std::max<std::uint64_t>(owner->options.geometry.max_partition_pairs, 1ULL << 29);
    }
    if (owner->options.grid.wide_cartesian_grid) {
      owner->charge(CudaWb97mvGridResponse::wide_grid_provider_allowance());
      // A non-s basis retains all twenty spatial planes. The geometry owner
      // independently checks the authenticated primitive-incidence count and
      // charges the actual residency to the overall device lease below.
      owner->options.geometry.max_ao_jet_values = 1ULL << 31;
      owner->options.geometry.max_ao_primitive_terms = 1ULL << 33;
    }
    auto vv10_grid_options = owner->options.grid;
    if (separate) {
      vv10_grid_options.component = CudaWb97mvGridComponent::vv10_only;
      vv10_grid_options.max_workspace_bytes -= owner->grid_bytes;
      check(cuda_wb97mv_grid_workspace(vv10_shape, vv10_grid_options, owner->vv10_grid_bytes),
            "stationary Hessian independent VV10 workspace admission");
    }
    owner->options.geometry.partition_iterations =
        owner->grid_reference.geometry_options().partition_iterations;
    owner->options.geometry.coincident_tolerance =
        owner->grid_reference.geometry_options().coincident_tolerance;
    auto vv10_geometry_options = options.geometry;
    if (separate) {
      const auto policy = owner->vv10_reference.geometry_options();
      vv10_geometry_options.partition_iterations = policy.partition_iterations;
      vv10_geometry_options.coincident_tolerance = policy.coincident_tolerance;
      std::size_t minimum{};
      check(cuda_grid_geometry_workspace(vv10_geometry_shape, vv10_geometry_options,
                                         owner->vv10_geometry_bytes, &minimum),
            "stationary Hessian independent VV10 geometry workspace admission");
      owner->options.geometry.max_workspace_bytes -= minimum;
      // If full residency fails, keep a replay tile rather than spending the
      // remaining shared capacity before the second geometry plan can use it.
      owner->options.geometry.retain_partial_jets = false;
    }
    check(cuda_grid_geometry_workspace(geometry_shape, owner->options.geometry,
                                       owner->geometry_bytes),
          "stationary Hessian moving-grid workspace admission");
    if (separate) {
      vv10_geometry_options.max_workspace_bytes -= owner->geometry_bytes;
      check(cuda_grid_geometry_workspace(vv10_geometry_shape, vv10_geometry_options,
                                         owner->vv10_geometry_bytes),
            "stationary Hessian independent VV10 moving-grid workspace admission");
    }
    check(response::cuda_cpks_workspace(owner->cpks_reference.shape(), owner->options.cpks,
                                        owner->cpks_bytes),
          "stationary Hessian CPKS workspace admission");
    Layout layout;
    owner->map_offset = layout.reserve(owner->map_bytes, 1);
    owner->status_offset = layout.reserve(2, sizeof(int));
    const auto matrix = owner->matrix, panels = owner->panels, coordinates = owner->coordinates;
    for (auto* offset :
         {&owner->zero, &owner->weights, &owner->delta_density, &owner->delta_weights,
          &owner->exact_fock, &owner->exact_direction, &owner->xc_direction, &owner->rhs})
      *offset = layout.reserve(panels);
    for (auto* offset : {&owner->totals, &owner->delta_totals})
      *offset = layout.reserve(product(2, matrix));
    for (auto* offset :
         {&owner->core, &owner->overlap, &owner->core_direction, &owner->overlap_direction})
      *offset = layout.reserve(matrix);
    owner->exact_energy = layout.reserve(1);
    for (auto* source : {&owner->full_df, &owner->range_df}) {
      if (!source->raw && source == &owner->range_df) continue;
      source->direction = layout.reserve(owner->panels);
      source->fock = layout.reserve(source->raw ? owner->panels : 0);
      source->energy = layout.reserve(source->raw ? 1 : 0);
      source->values = layout.reserve(product(2, source->raw + source->metric));
      source->weights = layout.reserve(product(2, source->raw + source->metric));
    }
    owner->range_vector = layout.reserve(owner->range_df.raw ? coordinates : 0);
    owner->ecp_values = layout.reserve(product(4, matrix));
    owner->vectors = layout.reserve(product(7, coordinates));
    owner->scratch_gradient = layout.reserve(product(2, coordinates));
    for (auto* offset : {&owner->direction, &owner->left, &owner->candidate})
      *offset = layout.reserve(coordinates);
    if (dense) {
      owner->complete = layout.reserve(product(coordinates, coordinates));
      owner->dense_audit_offset = layout.reserve(1, sizeof(DenseAssemblyAudit));
    }
    owner->charges = layout.reserve(shape.atoms);
    owner->pair_atoms = layout.reserve(product(2, owner->pairs), sizeof(std::size_t));
    owner->pair_fields = layout.reserve(product(14, owner->pairs));
    owner->pair_inputs = layout.reserve(product(7, owner->pairs));
    owner->pair_first = layout.reserve(product(3, owner->pairs));
    owner->pair_second = layout.reserve(product(3, owner->pairs));
    owner->incidences = layout.reserve(product(3, shape.atoms - 1));
    if (owner->corrections.d3 || owner->corrections.d4) {
      owner->correction_geometry = layout.reserve(coordinates);
      owner->correction_action = layout.reserve(coordinates);
    }
    if (owner->corrections.d3)
      owner->d3_scratch = layout.reserve(dispersion::d3_hessian_workspace_elements(shape.atoms));
    if (owner->corrections.d4) {
      const auto d4_workspace =
          shape.atoms <= static_cast<std::size_t>(dispersion::kD4IndexableAtoms)
              ? dispersion::d4_eeq_direction_workspace_elements(static_cast<int>(shape.atoms))
              : 0;
      require(d4_workspace, "unqualified D4 Hessian correction shape");
      owner->d4_numbers = layout.reserve(shape.atoms, sizeof(std::int32_t));
      owner->d4_elements =
          layout.reserve(dispersion::kD4TableElementCount, sizeof(dispersion::data::D4ElementData));
      owner->d4_references = layout.reserve(dispersion::kD4TableReferenceCount,
                                            sizeof(dispersion::data::D4ReferenceData));
      owner->d4_c6 = layout.reserve(dispersion::kD4PackedReferenceC6Count);
      owner->eeq_parameters = layout.reserve(dispersion::kD4TableElementCount,
                                             sizeof(dispersion::D4EEQChargeElementData));
      owner->d4_scratch = layout.reserve(d4_workspace);
      owner->d4_gradient = layout.reserve(coordinates);
      // Standard D4 needs only its single status; gCP and GQC-Rxn-3c 1-SRB report one per atom.
      const bool has_extra = owner->corrections.gcp != nullptr || owner->corrections.gqc_rxn3c_srb;
      if (has_extra) owner->gcp_action = layout.reserve(coordinates);
      owner->d4_status = layout.reserve(1 + (has_extra ? shape.atoms : 0), sizeof(int));
    }
    owner->geometry_offset = layout.reserve(owner->geometry_bytes, 1);
    if (separate) {
      owner->vv10_geometry_offset = layout.reserve(owner->vv10_geometry_bytes, 1);
      owner->vv10_grid_offset = layout.reserve(owner->vv10_grid_bytes, 1);
      owner->vv10_direction = layout.reserve(panels);
    }
    owner->cpks_offset = layout.reserve(owner->cpks_bytes, 1);
    // Keep the optional grid tail last so its aligned reservation can grow
    // without moving any mandatory output or response workspace.
    owner->grid_offset = layout.reserve(owner->grid_bytes, 1);
    owner->bytes = layout.bytes;
    owner->charge(owner->bytes);
    auto core_options = options.one_electron;
    core_options.parallel_streams = 0;
    const auto core_bytes = cuda_ks_one_electron_workspace(
        owner->fock.primary->system(), {shape.atoms, shape.primitives, shape.nao}, core_options);
    owner->charge(core_bytes);
    auto induced_options = options.induced;
    induced_options.defer_resident_integrals = true;
    if (owner->options.grid.wide_cartesian_grid) {
      induced_options.grid.wide_cartesian_grid = true;
      induced_options.grid.max_nuclear_affine_terms = owner->options.grid.max_nuclear_affine_terms;
    }
    if (wide_action && (owner->options.grid.wide_cartesian_grid ||
                        owner->options.grid.max_nuclear_adjoint_bytes)) {
      // Action-only wide callers bypass configure_wide_dense_cuda_hessian(), so
      // raise the induced-Fock device cap out of its 512 MiB default while
      // staying strictly bounded by owner->remaining below.
      induced_options.max_device_bytes =
          std::max<std::size_t>(induced_options.max_device_bytes, 4ULL << 30);
    }
    const bool wide_df_budget = owner->options.grid.wide_cartesian_grid ||
                                has_wide_dense_cuda_hessian_lease(owner->options) || wide_action;
    if (wide_df_budget && owner->has_df) {
      induced_options.max_affine_term_visits = 1ULL << 29;
      induced_options.max_matrix_terms = 1ULL << 34;
    }
    if ((owner->options.grid.wide_cartesian_grid || (wide_action && wide_factored_exact)) &&
        owner->has_exact) {
      // The response owner admits against the unscreened Cartesian quartic
      // or, for deferred pure Coulomb, against the resident pair products.
      // Wide-grid range-separated exact providers (e.g. >96 AO Direct WB97X)
      // share this direct ERI work bound without altering the pure-Coulomb
      // resident-table specialization below.
      induced_options.max_direct_eri_evaluations = 1ULL << 32;
      if (!owner->has_df && !owner->fock.correction &&
          mode == CudaKsWb97mvHessianMode::dense_only && shape.spins == 1 &&
          !owner->fock.primary->strategy().spec.exchange.present &&
          induced_options.max_resident_integral_bytes) {
        // Budget the contiguous pair rows and their producer's temporary
        // storage. A 1 GiB cap instead repeats unscreened ERIs in CPKS.
        // Actual admission still occurs after mandatory allocations.
        induced_options.max_resident_integral_bytes = 12ULL << 30;
        induced_options.max_device_bytes = 16ULL << 30;
        induced_options.audit_after_resident_admission = true;
      }
    }
    induced_options.max_device_bytes = std::min(induced_options.max_device_bytes, owner->remaining);
    status = runtime::cuda_trace::trace_call("hessian_induced_prepare", owner->stream, [&] {
      return owner->induced.prepare(batch, item, expected, induced_options, detail);
    });
    if (status != GENERATIVEQC_STATUS_SUCCESS) {
      detail = "stationary Hessian induced Fock: " + detail;
      return status;
    }
    owner->charge(owner->induced.work().device_bytes);
    // Admit both mandatory fitted maps before letting optional nuclear tapes
    // spend the remaining lease. Fit preparation does not depend on the tape.
    for (auto* source : {&owner->full_df, &owner->range_df}) {
      if (!source->raw) continue;
      const bool range = source == &owner->range_df;
      auto fitted_options = options.fitted;
      fitted_options.coulomb = !range;
      if (wide_df_budget) {
        if (owner->options.grid.wide_cartesian_grid && shape.spins == 1 && !range &&
            !owner->fock.primary->strategy().spec.exchange.present) {
          // J-only maps stream a fixed number of cubic AO/aux panels. Keep the
          // generated term census and the independent arena/matrix limits;
          // split Coulomb remains pure-J only.
          fitted_options.max_affine_term_visits = 1ULL << 29;
          fitted_options.max_matrix_terms = 1ULL << 34;
          fitted_options.split_coulomb_action = dense;
        } else {
          // Wide DF hybrids (B3LYP, PBE0, wB97X, GQC-Rxn-3c, including
          // range-separated LR DF and 65-96 AO factored wide leases) need
          // elevated affine/matrix term bounds while remaining strictly
          // governed by workspace caps.
          fitted_options.max_affine_term_visits = 1ULL << 30;
          fitted_options.max_matrix_terms = 1ULL << 34;
        }
      }
      fitted_options.max_workspace_bytes =
          std::min(fitted_options.max_workspace_bytes, owner->remaining);
      status = source->response.prepare(batch, item, expected, fitted_options, detail);
      if (status != GENERATIVEQC_STATUS_SUCCESS) {
        detail = (range ? "stationary Hessian LR fitted response: "
                        : "stationary Hessian fitted response: ") +
                 detail;
        return status;
      }
      owner->charge(source->response.work().workspace_bytes);
    }
    for (auto* source : {&owner->full_df, &owner->range_df}) {
      if (!source->raw) continue;
      const bool range = source == &owner->range_df;
      auto raw_options = options.raw_df;
      raw_options.range_omega = range ? owner->fock.correction->spec.exchange.omega : 0;
      raw_options.retain_directional_source = false;
      if (wide_df_budget) {
        if (owner->options.grid.wide_cartesian_grid) {
          const auto& provider = range ? *owner->fock.fitted_range : *owner->fock.primary;
          const auto& orbital = provider.system();
          const auto* auxiliary = provider.auxiliary_system();
          const auto is_cartesian_sp = [](const core::System& system) {
            return system.basis_representation == core::kCartesianBasis &&
                   std::all_of(system.shells.begin(), system.shells.end(),
                               [](const auto& shell) { return shell.angular_momentum <= 1; });
          };
          if (!range && auxiliary && is_cartesian_sp(orbital) && is_cartesian_sp(*auxiliary)) {
            // Subordinate to the measured arena and the complete s/p AOT closure.
            // Do not admit millions of groups via the ordered host launch loop.
            raw_options.batch_cartesian_sp = true;
            // Unlike the optional all-s tape, this tape is a required part of the
            // bounded s/p provider's schedule and included in its mandatory arena.
            raw_options.retain_directional_source = true;
          }
        }
        raw_options.max_component_evaluations = 1ULL << 29;
        raw_options.max_projection_terms = 1ULL << 30;
        raw_options.max_reduction_terms_bound = 1ULL << 35;
      }
      raw_options.max_workspace_bytes = std::min(raw_options.max_workspace_bytes, owner->remaining);
      status = source->nuclear.prepare(batch, item, expected, raw_options, detail);
      if (status != GENERATIVEQC_STATUS_SUCCESS) {
        detail = std::string(range ? "stationary Hessian raw LR DF" : "stationary Hessian raw DF") +
                 " nuclear source: " + detail;
        return status;
      }
      owner->charge(source->nuclear.work().workspace_bytes);
    }
    std::size_t ecp_mandatory_bytes{};
    if (owner->has_ecp) {
      auto ecp_options = options.ecp;
      ecp_options.max_workspace_bytes = std::min(ecp_options.max_workspace_bytes, owner->remaining);
      ecp_mandatory_bytes = CudaKsWb97mvEcpNuclear::mandatory_workspace(
          owner->fock.primary->system(), shape, ecp_options);
      owner->charge(ecp_mandatory_bytes);
    }
    // Reserve every mandatory consumer before optional integral residency.
    auto exact_options = options.exact;
    exact_options.replay_unscreened_sources = mode == CudaKsWb97mvHessianMode::action_only;
    if (owner->options.grid.wide_cartesian_grid && owner->has_exact) {
      // Bound both the envelope census and the retained canonical windows.
      // This admits the wider topology (including >96 AO Direct/exact-LR
      // range-separated hybrids) without relaxing the omission ledger.
      exact_options.max_frozen_replay_candidates = 1ULL << 26;
      exact_options.max_primitive_component_evaluations = 1ULL << 34;
      exact_options.max_projection_terms =
          std::max<std::uint64_t>(exact_options.max_projection_terms, 1ULL << 34);
      exact_options.max_reduction_terms = 1ULL << 35;
      exact_options.frozen_atom_block_size = 16;
      exact_options.source_tile = 4096;
      exact_options.max_batch_workspace_bytes = 384ULL << 20;
      exact_options.max_batch_projection_bytes = 96ULL << 20;
    }
    // Only dense exact consumers can reuse these columns. A larger optional
    // table must not replace the original J/K schedule or displace other caches.
    const auto frozen_bytes =
        dense && owner->has_exact
            ? product(product(coordinates, panels + coordinates), sizeof(double))
            : 0;
    const bool wide_exact = owner->options.grid.wide_cartesian_grid;
    const auto exact_cache_limit = options.max_frozen_exact_bytes.value_or(
        wide_exact ? SIZE_MAX : options.ordinary_frozen_exact_target_bytes);
    constexpr std::size_t early_wide_exact_bytes = 128ULL << 20;
    const bool defer_frozen_exact = wide_exact && frozen_bytes > early_wide_exact_bytes;
    const bool allow_frozen_exact = frozen_bytes != 0 && frozen_bytes <= exact_cache_limit;
    exact_options.prefer_fresh_direction_batches = allow_frozen_exact && !defer_frozen_exact;
    exact_options.stream_frozen_windows =
        mode == CudaKsWb97mvHessianMode::dense_only && exact_options.prefer_fresh_direction_batches;
    const auto retain_frozen_exact = [&] {
      if (!allow_frozen_exact || owner->frozen_exact || frozen_bytes > owner->remaining) return;
      const auto allocation = runtime::resource_cuda_malloc(&owner->frozen_exact, frozen_bytes);
      if (allocation == cudaErrorMemoryAllocation) {
        (void)cudaGetLastError();
        owner->frozen_exact = nullptr;
      } else {
        check(allocation);
        owner->charge(frozen_bytes);
        owner->receipt.frozen_exact_bytes = frozen_bytes;
      }
    };
    const auto& exchange = owner->fock.primary->strategy().spec.exchange;
    exact_options.full_exchange_fraction = 0;
    if (owner->fock.correction) {
      exact_options.part = owner->has_df ? CudaWb97mvJkPart::correction : CudaWb97mvJkPart::exact;
    } else if (exchange.present) {
      exact_options.part = CudaWb97mvJkPart::full_hybrid;
      exact_options.full_exchange_fraction = -exchange.coefficient * (shape.spins == 1 ? 2 : 1);
    } else {
      exact_options.part = CudaWb97mvJkPart::coulomb;
    }
    exact_options.max_workspace_bytes =
        std::min(exact_options.max_workspace_bytes, owner->remaining);
    if (owner->has_exact) {
      const bool allow_screened = mode == CudaKsWb97mvHessianMode::dense_only &&
                                  allow_frozen_exact && frozen_bytes < owner->remaining &&
                                  shape.spins == 1 && !owner->has_df && !owner->fock.correction;
      status = admit_cuda_hessian_exact_jk(
          exact_options, allow_screened, wide_factored_exact,
          [&](auto limits, CudaWb97mvJkAdmissionFailure* failure) {
            if (owner->frozen_exact) {
              // An unsuccessful screened attempt left only its reserved table.
              check(runtime::resource_cuda_free(owner->frozen_exact));
              owner->frozen_exact = nullptr;
              owner->remaining += owner->receipt.frozen_exact_bytes;
              owner->receipt.device_bytes -= std::exchange(owner->receipt.frozen_exact_bytes, 0);
            }
            const auto prepared =
                owner->exact.prepare(batch, item, expected, limits, detail, false, failure);
            if (prepared != GENERATIVEQC_STATUS_SUCCESS ||
                !owner->exact.work().frozen_multi_right_bytes)
              return prepared;

            // The unscreened multi-right sweep needs a private table. If it
            // cannot coexist with this source, retry with the same admission limits.
            const auto source_bytes = owner->exact.work().workspace_bytes;
            auto allocation = cudaErrorMemoryAllocation;
            bool host_oom{};
            if (source_bytes <= owner->remaining &&
                frozen_bytes <= owner->remaining - source_bytes) {
              allocation = runtime::resource_cuda_malloc(
                  reinterpret_cast<void**>(&owner->frozen_exact), frozen_bytes, &host_oom);
              if (allocation == cudaErrorMemoryAllocation && !host_oom) (void)cudaGetLastError();
            }
            if (allocation == cudaErrorMemoryAllocation && !host_oom) {
              limits.max_frozen_multi_right_bytes = 0;
              return owner->exact.prepare(batch, item, expected, limits, detail, false, failure);
            }
            check(allocation);
            owner->charge(frozen_bytes);
            owner->receipt.frozen_exact_bytes = frozen_bytes;
            return prepared;
          },
          [&](auto limits) {
            // A derivative-only schedule is not a fallback for arbitrary HVPs.
            // Reserve its required table before admitting the screened source.
            check(runtime::resource_cuda_malloc(&owner->frozen_exact, frozen_bytes));
            owner->charge(frozen_bytes);
            owner->receipt.frozen_exact_bytes = frozen_bytes;
            limits.prefer_fresh_direction_batches = true;
            limits.max_workspace_bytes = std::min(limits.max_workspace_bytes, owner->remaining);
            return owner->exact.prepare(batch, item, expected, limits, detail, true);
          });
      if (status != GENERATIVEQC_STATUS_SUCCESS) {
        detail = "stationary Hessian exact nuclear J/K: " + detail;
        return status;
      }
      owner->charge(owner->exact.work().workspace_bytes);
    }
    const auto grid_reserved = owner->bytes - owner->grid_offset;
    owner->options.grid.replay_nuclear_maps = options.grid.replay_nuclear_maps;
    if (dense && options.grid.replay_nuclear_maps) {
      owner->options.grid.max_nuclear_adjoint_bytes =
          std::max<std::size_t>(owner->options.grid.max_nuclear_adjoint_bytes, 64ULL << 20);
    }
    // All arena slots are 256-byte aligned. Do not let an optional payload
    // consume the alignment bytes needed by its enclosing reservation.
    owner->options.grid.max_workspace_bytes =
        std::min(options.grid.max_workspace_bytes - owner->vv10_grid_bytes,
                 (grid_reserved + owner->remaining) / 256 * 256);
    check(cuda_wb97mv_grid_workspace(shape, owner->options.grid, owner->grid_bytes),
          "stationary Hessian optional XC/VV10 workspace admission");
    layout.bytes = owner->grid_offset;
    owner->grid_offset = layout.reserve(owner->grid_bytes, 1);
    owner->charge(layout.bytes - owner->bytes);
    owner->bytes = layout.bytes;
    core_options = options.one_electron;
    if (owner->options.grid.wide_cartesian_grid && !owner->has_ecp) {
      // Compact nuclear attraction records need more than the narrow basis
      // allowance when every atom attracts a mixed s/p shell pair. Admission
      // still charges the complete batch and keeps the ordered fallback.
      core_options.max_parallel_workspace_bytes = 3ULL << 30;
    }
    // A dense sweep reuses the same packed batch for every coordinate. Bound
    // its task descriptors by the admitted job census, and let payload bytes
    // and primitive work decide whether the batch actually fits.
    if (dense &&
        core_options.max_parallel_tasks == integrals::CudaOneElectronOptions{}.max_parallel_tasks)
      core_options.max_parallel_tasks = core_options.max_jobs;
    core_options.max_workspace_bytes =
        std::min(core_options.max_workspace_bytes, core_bytes + owner->remaining);
    status = owner->one_electron.prepare(batch, item, expected, core_options, detail);
    if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
    require(owner->one_electron.work().device_bytes >= core_bytes,
            "one-electron preparation differs from its mandatory reservation");
    owner->charge(owner->one_electron.work().device_bytes - core_bytes);
    bool arena_host_oom{};
    const auto allocate_arena = [&] {
      if (dense && options.grid.replay_nuclear_maps) {
        auto point_options = owner->options.grid;
        // The moving cache is optional. Keep the already planned replay and
        // one-electron batch, and quote only against the aligned capacity left.
        const auto available_grid = owner->bytes - owner->grid_offset + owner->remaining;
        point_options.max_workspace_bytes =
            std::min(point_options.max_workspace_bytes, available_grid / 256 * 256);
        point_options.max_point_linearization_bytes = point_options.max_workspace_bytes;
        std::size_t point_grid_bytes{};
        if (cuda_wb97mv_grid_workspace(shape, point_options, point_grid_bytes) == cudaSuccess &&
            point_grid_bytes > owner->grid_bytes) {
          Layout point_layout{owner->grid_offset};
          point_layout.reserve(point_grid_bytes, 1);
          const auto allocation =
              runtime::resource_cuda_malloc(&owner->arena, point_layout.bytes, &arena_host_oom);
          if (allocation == cudaSuccess) {
            owner->charge(point_layout.bytes - owner->bytes);
            owner->bytes = point_layout.bytes;
            owner->grid_bytes = point_grid_bytes;
            owner->options.grid = point_options;
            return cudaSuccess;
          }
          if (allocation != cudaErrorMemoryAllocation || arena_host_oom) return allocation;
          (void)cudaGetLastError();
        }
      }
      return runtime::resource_cuda_malloc(&owner->arena, owner->bytes, &arena_host_oom);
    };
    const auto arena_allocation = allocate_arena();
    if (arena_allocation == cudaErrorMemoryAllocation && !arena_host_oom &&
        options.exact.max_frozen_multi_right_bytes && owner->frozen_exact &&
        owner->exact.work().frozen_multi_right_bytes) {
      // Even the replay arena did not fit. Drop the mixed source and table
      // before replanning: their charge affected the grid and one-electron leases.
      (void)cudaGetLastError();
      auto fallback = options;
      fallback.exact.max_frozen_multi_right_bytes = 0;
      owner.reset();
      return prepare(batch, item, expected, mode, fallback, detail);
    }
    check(arena_allocation);
    std::vector<double> charges;
    for (const auto& atom : owner->fock.primary->system().atoms)
      charges.push_back(atom.ionic_charge());
    std::vector<std::size_t> pair_atoms(product(2, owner->pairs));
    std::size_t pair{};
    for (std::size_t first = 0; first < shape.atoms; ++first)
      for (std::size_t second = first + 1; second < shape.atoms; ++second, ++pair) {
        pair_atoms[pair] = first;
        pair_atoms[owner->pairs + pair] = second;
      }
    DrainOnFailure upload_drain{owner->stream};
    check(cudaMemsetAsync(owner->arena, 0, owner->bytes, owner->stream));
    check(cudaMemcpyAsync(owner->at(owner->charges), charges.data(),
                          charges.size() * sizeof(double), cudaMemcpyHostToDevice, owner->stream));
    if (owner->pairs)
      check(cudaMemcpyAsync(owner->at<std::size_t>(owner->pair_atoms), pair_atoms.data(),
                            pair_atoms.size() * sizeof(std::size_t), cudaMemcpyHostToDevice,
                            owner->stream));
    if (owner->corrections.d3 || owner->corrections.d4) {
      std::vector<std::int32_t> numbers;
      std::vector<double> xyz;
      for (const auto& atom : owner->fock.primary->system().atoms) {
        if (owner->corrections.d4) numbers.push_back(atom.atomic_number);
        xyz.insert(xyz.end(), atom.position.begin(), atom.position.end());
      }
      // All pageable inputs remain live until this producer-stream upload drains.
      DrainOnFailure correction_upload{owner->stream};
      const auto upload = [&]<typename Value>(std::size_t offset, const Value* data,
                                              std::size_t items) {
        check(cudaMemcpyAsync(owner->at(offset), data, items * sizeof(Value),
                              cudaMemcpyHostToDevice, owner->stream));
        return owner->at<Value>(offset);
      };
      upload(owner->correction_geometry, xyz.data(), xyz.size());
      if (owner->corrections.d4) {
        const auto model = dispersion::eeq_d4_host_tables(owner->corrections.d4->profile());
        const auto charge = dispersion::eeq2019_host_tables();
        upload(owner->d4_numbers, numbers.data(), numbers.size());
        owner->d4_tables = model;
        owner->d4_tables.elements = upload(owner->d4_elements, model.elements, model.element_count);
        owner->d4_tables.references =
            upload(owner->d4_references, model.references, model.reference_count);
        owner->d4_tables.reference_c6 =
            upload(owner->d4_c6, model.reference_c6, model.reference_c6_count);
        owner->eeq_tables = {
            owner->d4_tables.elements,
            upload(owner->eeq_parameters, charge.charge_elements, charge.element_count),
            charge.element_count};
      }
      check(cudaStreamSynchronize(owner->stream));
      correction_upload.active = false;
    }
    check(cudaStreamSynchronize(owner->stream));
    upload_drain.active = false;
    check(owner->geometry.prepare(geometry_shape, owner->options.geometry,
                                  owner->grid_reference.geometry_reference(),
                                  owner->at(owner->geometry_offset), owner->geometry_bytes));
    check(owner->grid.prepare(shape, owner->options.grid, lease, owner->at(owner->grid_offset),
                              owner->grid_bytes));
    if (separate) {
      check(owner->vv10_geometry.prepare(
          vv10_geometry_shape, vv10_geometry_options, owner->vv10_reference.geometry_reference(),
          owner->at(owner->vv10_geometry_offset), owner->vv10_geometry_bytes));
      check(owner->vv10_grid.prepare(vv10_shape, vv10_grid_options,
                                     owner->vv10_reference.reference(),
                                     owner->at(owner->vv10_grid_offset), owner->vv10_grid_bytes));
    }
    if (owner->has_ecp) {
      // The incumbent pair was charged before exact J/K. Only the device
      // budget left after preparing the required consumers can fund replay.
      auto ecp_options = options.ecp;
      ecp_options.max_workspace_bytes =
          std::min(ecp_options.max_workspace_bytes, ecp_mandatory_bytes + owner->remaining);
      status = owner->ecp.prepare(batch, item, expected, ecp_options, detail);
      if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
      require(owner->ecp.device_bytes() >= ecp_mandatory_bytes,
              "ECP preparation differs from its mandatory reservation");
      owner->charge(owner->ecp.device_bytes() - ecp_mandatory_bytes);
    }
    // Only the dense column loop consumes these caches. Preserve priority for
    // the existing cache sizes; larger wide-grid panels may only use slack
    // left by the other optional providers.
    const auto core_cache_bytes =
        dense ? product(product(owner->coordinates, product(2, owner->matrix) + owner->coordinates),
                        sizeof(double))
              : 0;
    constexpr std::size_t early_wide_core_cache_bytes = 256ULL << 20;
    const bool defer_core_cache =
        owner->options.grid.wide_cartesian_grid && core_cache_bytes > early_wide_core_cache_bytes;
    const auto retain_core_cache = [&] {
      const auto limit = options.max_frozen_core_bytes.value_or(
          owner->options.grid.wide_cartesian_grid ? owner->remaining
                                                  : options.ordinary_frozen_core_target_bytes);
      if (core_cache_bytes > limit || core_cache_bytes > owner->remaining) return;
      const auto allocation = runtime::resource_cuda_malloc(&owner->frozen_core, core_cache_bytes);
      if (allocation == cudaErrorMemoryAllocation) {
        (void)cudaGetLastError();
        owner->frozen_core = nullptr;
      } else {
        check(allocation);
        owner->charge(core_cache_bytes);
        owner->receipt.frozen_core_bytes = core_cache_bytes;
      }
    };
    bool direct_projection = false, replay_admitted = false;
    if (dense) {
      std::size_t operator_bytes{};
      check(response::cuda_cpks_operator_workspace(owner->cpks_reference.shape(),
                                                   owner->options.cpks, operator_bytes));
      const bool eligible =
          owner->options.cpks.resident_precision == response::CudaCpksResidentPrecision::fp64 ||
          owner->options.cpks.gmres.max_iterations > 1;
      // Building the dense operator costs one physical Fock action per
      // rotation. Keep the established small-cache regime, but require enough
      // RHSs to amortize larger caches. A small molecule in a large basis can
      // otherwise pay for many more columns than it has useful repeated work.
      constexpr std::size_t small_operator_bytes = 128ULL << 10;
      const auto cpks_shape = owner->cpks_reference.shape();
      constexpr std::size_t ordinary_operator_bytes = 512ULL << 10;
      // The explicit wide lease can amortize a fitted semilocal operator
      // across all columns without evicting the mandatory fitted sources.
      const bool wide_fitted = has_wide_dense_cuda_hessian_lease(options) &&
                               !owner->fock.primary->strategy().spec.exchange.present;
      const bool extended =
          operator_bytes > ordinary_operator_bytes && cpks_shape.spins == 1 &&
          (!owner->has_df || wide_fitted) && !owner->has_ecp && !owner->fock.correction &&
          !owner->expected.identity.model.nonlocal_grid &&
          owner->options.cpks.resident_precision == response::CudaCpksResidentPrecision::fp64;
      const auto replay_limit =
          extended ? options.max_resident_cpks_bytes
                   : std::min(options.max_resident_cpks_bytes, ordinary_operator_bytes);
      // A complete projection has its own one-time work cap. Unlike the
      // individual-column builder, it can use a larger lease after mandatory
      // owners are funded; this does not raise the per-direction CPKS scratch.
      const auto replay_bytes =
          std::min(replay_limit, owner->options.cpks.max_workspace_bytes - owner->cpks_bytes);
      // Dense semilocal Direct solves in the larger lease can revisit the
      // physical Fock operator more than 25 times per RHS. Still bound the
      // one-time build to ten rotations per RHS in this additional regime.
      constexpr std::size_t previous_extended_bytes = 2ULL << 20;
      const std::size_t build_actions_per_rhs =
          extended ? (operator_bytes > previous_extended_bytes ? 10 : 8) : 6;
      std::size_t rotations{};
      for (unsigned spin = 0; spin < cpks_shape.spins; ++spin)
        rotations += cpks_shape.occupied[spin] * (cpks_shape.nao - cpks_shape.occupied[spin]);
      const bool amortized =
          operator_bytes <= small_operator_bytes ||
          (owner->options.cpks.gmres.max_iterations > build_actions_per_rhs &&
           (rotations == 0 || (rotations - 1) / build_actions_per_rhs < coordinates));
      replay_admitted = amortized && operator_bytes <= replay_bytes;
      const bool fp64 =
          owner->options.cpks.resident_precision == response::CudaCpksResidentPrecision::fp64;
      direct_projection = mode == CudaKsWb97mvHessianMode::dense_only && fp64 &&
                          owner->induced.can_seed_direct_operator(cpks_shape) &&
                          (force_direct_projection ||
                           projection_capacity::direct_projection_amortized(
                               shape.nao, shape.points, rotations, coordinates,
                               replay_admitted && operator_bytes <= small_operator_bytes));
      const bool complete_projection =
          fp64 && (direct_projection || owner->induced.can_seed_fitted_operator(cpks_shape));
      if (options.max_resident_cpks_bytes && eligible && (complete_projection || replay_admitted) &&
          operator_bytes && operator_bytes <= owner->remaining) {
        const auto allocation =
            runtime::resource_cuda_malloc(&owner->operator_matrix, operator_bytes);
        if (allocation == cudaErrorMemoryAllocation) {
          (void)cudaGetLastError();
          owner->operator_matrix = nullptr;
        } else {
          check(allocation);
          owner->charge(operator_bytes);
          owner->receipt.cpks_operator_bytes = operator_bytes;
          owner->cpks_operator.reset(owner->operator_matrix, operator_bytes,
                                     owner->options.cpks.resident_precision);
        }
      }
      if (!defer_frozen_exact) retain_frozen_exact();
      if (!defer_core_cache) retain_core_cache();
    }
    direct_projection = direct_projection && owner->operator_matrix;
    const auto induced_bytes = owner->induced.work().device_bytes;
    status =
        runtime::cuda_trace::trace_call("hessian_induced_resident_integrals", owner->stream, [&] {
          return owner->induced.retain_integrals(owner->remaining, dense, detail,
                                                 mode == CudaKsWb97mvHessianMode::dense_only,
                                                 direct_projection);
        });
    if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
    if (dense && options.grid.replay_nuclear_maps &&
        owner->remaining > owner->induced.work().device_bytes - induced_bytes) {
      const auto spare = owner->remaining - (owner->induced.work().device_bytes - induced_bytes);
      // The response owner checks the complete point Jacobian against its own
      // grid and device limits. The CPKS matrix lease does not size this cache.
      check(owner->induced.retain_fixed_grid_points(spare),
            "stationary Hessian optional fixed XC residency");
    }
    if (owner->operator_matrix &&
        owner->options.cpks.resident_precision == response::CudaCpksResidentPrecision::fp64) {
      const auto spare = owner->remaining - (owner->induced.work().device_bytes - induced_bytes);
      const auto cpks_shape = owner->cpks_reference.shape();
      const bool fitted_projection = owner->induced.can_seed_fitted_operator(cpks_shape);
      std::optional<runtime::cuda_trace::TraceOperation> direct_admission;
      if (direct_projection)
        direct_admission.emplace("hessian_direct_projection_admission", owner->stream,
                                 runtime::cuda_trace::TraceShape{1, shape.nao, 0, true, false});
      // Complete projections have independent work bounds and exact workspace
      // quotes. Both can use the lease left after the matrix and pair rows.
      const std::size_t tile_lease =
          direct_projection || fitted_projection
              ? spare
              : (options.max_resident_cpks_bytes >= (64ULL << 20) ? 24ULL : 12ULL) << 20;
      check(owner->induced.retain_transition_builder(cpks_shape, std::min(tile_lease, spare),
                                                     direct_projection),
            "stationary Hessian optional CPKS XC projection");
      if (direct_admission) {
        const auto work = owner->induced.work();
        runtime::cuda_trace::trace_counter("aggregate_spare_bytes", spare);
        runtime::cuda_trace::trace_counter("resident_pair_bytes", work.resident_pair_bytes);
        runtime::cuda_trace::trace_counter("resident_integral_bytes", work.resident_integral_bytes);
        runtime::cuda_trace::trace_counter("transition_workspace_bytes",
                                           work.transition_workspace_bytes);
      }
      const bool projection_refused =
          (direct_projection || fitted_projection) && !owner->induced.has_transition_builder();
      if (projection_refused && (!direct_projection || !replay_admitted)) {
        // The projected matrix lease assumes the bounded complete builder,
        // not a potentially much larger unit-column replay. Return the unused
        // matrix allocation if its builder could not retain scratch.
        check(runtime::resource_cuda_free(owner->operator_matrix));
        owner->operator_matrix = nullptr;
        owner->cpks_operator.reset(nullptr, 0);
        owner->remaining += owner->receipt.cpks_operator_bytes;
        owner->receipt.device_bytes -= std::exchange(owner->receipt.cpks_operator_bytes, 0);
      } else if (direct_projection && !projection_refused)
        owner->cpks_operator.set_build_decomposition(CudaKsWb97mvResponse::seed_direct_operator,
                                                     nullptr);
      else if (fitted_projection)
        owner->cpks_operator.set_build_decomposition(CudaKsWb97mvResponse::seed_fitted_operator,
                                                     nullptr);
      else if (!projection_refused)
        owner->cpks_operator.set_build_decomposition(CudaKsWb97mvResponse::seed_local_xc,
                                                     CudaKsWb97mvResponse::induced_nonlocal_fock);
    }
    owner->charge(owner->induced.work().device_bytes - induced_bytes);
    check(response::cuda_cpks_reference_weights(
        owner->cpks_reference.shape(), owner->options.cpks, owner->cpks_reference.reference(),
        owner->at(owner->weights), owner->at(owner->cpks_offset), owner->cpks_bytes,
        owner->stream));
    check(owner->sum_weights(lease.density, owner->at(owner->weights), owner->totals));
    check(owner->gate());
    check(owner->authenticate());
    if (dense && !separate && owner->grid.admits_cartesian_mixed(coordinates)) {
      const auto* energy = owner->grid.private_becke_energy();
      const auto fold_bytes = owner->geometry.cartesian_weight_fold_workspace();
      const auto provider = owner->geometry.cartesian_weight_fold_provider_allowance();
      if (energy && fold_bytes && fold_bytes <= owner->remaining &&
          provider <= owner->remaining - fold_bytes) {
        auto fold = runtime::resource_cuda_malloc(&owner->folded_weights, fold_bytes);
        if (fold == cudaSuccess)
          fold = owner->geometry.prepare_cartesian_weight_fold(energy, owner->folded_weights,
                                                               fold_bytes, owner->stream);
        if (fold == cudaSuccess) {
          owner->charge(fold_bytes);
        } else if (fold == cudaErrorNotSupported || fold == cudaErrorMemoryAllocation) {
          if (owner->folded_weights) {
            check(runtime::resource_cuda_free(owner->folded_weights));
            owner->folded_weights = nullptr;
          }
        } else {
          check(fold, "stationary Hessian frozen Becke weights");
        }
      }
    }
    if (dense) {
      // Give both DF providers and all other mandatory consumers their full
      // budget before adding the optional single-direction tape.
      for (auto* source : {&owner->full_df, &owner->range_df}) {
        if (!source->raw) continue;
        const auto streamed = source->nuclear.work().workspace_bytes;
        const auto raw_limit = options.raw_df.max_workspace_bytes;
        if (streamed < raw_limit) {
          check(source->nuclear.retain_directional_source(
                    std::min(owner->remaining, raw_limit - streamed)),
                "stationary Hessian optional DF directional source");
          owner->charge(source->nuclear.work().workspace_bytes - streamed);
        }
      }
    }
    // Direct already has a physical residual audit and can use the same
    // mixed-partial identity as DF. Keep factor admission ahead of this
    // optional table so it cannot displace the existing rotation solver.
    if (!owner->has_df)
      owner->retain_cpks_factor(direct_projection && owner->induced.has_transition_builder());
    const bool direct_relaxation = mode == CudaKsWb97mvHessianMode::dense_only &&
                                   owner->has_exact && !owner->has_ecp && !owner->fock.correction &&
                                   !owner->fock.primary->strategy().spec.exchange.present;
    // Local/semilocal XC relaxation (partial F_xc/partial R_L) : D'_R holds for
    // every non-VV10 wide-grid functional (including GQC-Rxn-3c, r2SCAN, wB97X,
    // B3LYP, PBE0, PBE, LDA), replacing 3N moving-grid covector sweeps with one GEMM.
    if (dense && (owner->has_df || direct_relaxation || owner->has_exact) && !separate &&
        owner->options.grid.wide_cartesian_grid &&
        owner->options.grid.supports_wide_cartesian_grid() && coordinates <= INT_MAX &&
        owner->panels <= INT_MAX) {
      const auto table_bytes = product(product(coordinates, owner->panels), 2 * sizeof(double));
      const auto provider_bytes = owner->xc_relaxation_blas.handle()
                                      ? 0
                                      : tensor::CudaContractionContext::kProviderAllowance;
      if (table_bytes <= owner->remaining && provider_bytes <= owner->remaining - table_bytes) {
        const auto allocation = runtime::resource_cuda_malloc(
            reinterpret_cast<void**>(&owner->xc_relaxation), table_bytes);
        if (allocation == cudaSuccess) {
          if (owner->xc_relaxation_blas.handle() ||
              owner->xc_relaxation_blas.prepare(owner->stream)) {
            owner->xc_relaxation_bytes = table_bytes;
            owner->charge(table_bytes + provider_bytes);
          } else {
            check(runtime::resource_cuda_free(owner->xc_relaxation));
            owner->xc_relaxation = nullptr;
          }
        } else if (allocation == cudaErrorMemoryAllocation) {
          (void)cudaGetLastError();
        } else {
          check(allocation, "stationary Hessian XC relaxation table");
        }
      }
    }
    if (owner->xc_relaxation && !owner->range_df.raw &&
        owner->full_df.response.work().split_coulomb_action) {
      // The same BLAS lease folds both the AO and auxiliary tables. If the
      // extra table cannot be retained, keep the complete cotangent replay.
      const auto naux = owner->full_df.nuclear.shape().naux;
      const auto table_bytes = product(product(coordinates, naux), 2 * sizeof(double));
      if (naux && naux <= INT_MAX && table_bytes <= owner->remaining) {
        const auto allocation = runtime::resource_cuda_malloc(
            reinterpret_cast<void**>(&owner->df_relaxation), table_bytes);
        if (allocation == cudaSuccess) {
          owner->charge(table_bytes);
          owner->df_relaxation_bytes = table_bytes;
        } else if (allocation == cudaErrorMemoryAllocation) {
          (void)cudaGetLastError();
        } else {
          check(allocation, "stationary Hessian fitted relaxation table");
        }
      }
    }
    if (owner->has_df) owner->retain_cpks_factor();
    if (owner->df_relaxation && owner->options.grid.wide_cartesian_grid &&
        owner->frame.spins == 1 && owner->panels <= INT_MAX && coordinates <= INT_MAX) {
      const auto naux = owner->full_df.nuclear.shape().naux;
      const auto table_bytes =
          product(product(coordinates, owner->panels + coordinates + naux), sizeof(double));
      if (table_bytes <= owner->remaining) {
        const auto allocation =
            runtime::resource_cuda_malloc(reinterpret_cast<void**>(&owner->frozen_df), table_bytes);
        if (allocation == cudaSuccess) {
          owner->charge(table_bytes);
          owner->frozen_df_bytes = table_bytes;
        } else if (allocation == cudaErrorMemoryAllocation) {
          (void)cudaGetLastError();
        } else {
          check(allocation, "stationary Hessian frozen fitted table");
        }
      }
    }
    if (defer_core_cache) retain_core_cache();
    if (mode == CudaKsWb97mvHessianMode::dense_only && owner->operator_matrix &&
        owner->frozen_core && owner->options.grid.wide_cartesian_grid) {
      const auto prior = owner->induced.work().device_bytes;
      check(owner->induced.retain_metric_projection(owner->frozen_core, owner->remaining),
            "stationary Hessian optional projected metric RHS");
      owner->charge(owner->induced.work().device_bytes - prior);
    }
    if (defer_frozen_exact) retain_frozen_exact();
    if (owner->has_exact && !owner->frozen_exact)
      check(owner->exact.complete_directional_prepare(), "stationary Hessian exact window binding");
    if (dense && owner->options.grid.wide_cartesian_grid) {
      // The grid checks the actual panel against its own lease as well. Leave
      // this growing cache last so it cannot displace the other retained maps.
      const auto prior = owner->grid.work().workspace_bytes;
      check(owner->grid.retain_wide_nuclear_products(owner->remaining),
            "stationary Hessian optional wide nuclear AO products");
      owner->charge(owner->grid.work().workspace_bytes - prior);
    }
    if (dense && !separate && !owner->has_df && !owner->has_ecp && !owner->corrections.d3 &&
        !owner->corrections.d4 && !owner->xc_relaxation && shape.spins == 1 && shape.nao > 64 &&
        shape.nao <= 96 &&
        owner->options.grid.functional_code == semilocal_family_code(SemilocalFamily::B3lyp) &&
        has_wide_dense_cuda_hessian_lease(owner->options) &&
        owner->geometry.work().prepared_ao_jet_values ==
            product(product(geometry_shape.points, geometry_shape.nao),
                    geometry_shape.radial_s ? 4 : 20)) {
      const auto limit =
          std::min(owner->remaining, options.grid.max_workspace_bytes - owner->grid_bytes);
      check(owner->retain_grid_batch(limit), "stationary Hessian optional mixed grid batch");
    }
    owner->receipt.nuclear_pairs = owner->pairs;
    impl_ = std::move(owner);
    detail.clear();
    return GENERATIVEQC_STATUS_SUCCESS;
  } catch (const HessianCapacityExceeded& error) {
    detail = error.what();
    return GENERATIVEQC_STATUS_OUT_OF_MEMORY;
  } catch (const std::bad_alloc&) {
    detail = "native stationary Hessian allocation failed";
    return GENERATIVEQC_STATUS_OUT_OF_MEMORY;
  } catch (const std::exception& error) {
    detail = error.what();
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
}
cudaError_t CudaKsWb97mvHessian::apply(const double* direction, double* output, cudaStream_t stream,
                                       CudaKsWb97mvHessianResult& result) noexcept {
  result = {};
  if (!impl_ || impl_->mode == CudaKsWb97mvHessianMode::dense_only)
    return cudaErrorInvalidResourceHandle;
  try {
    auto& owner = *impl_;
    auto error = owner.admit(direction, output, false, stream);
    if (error == cudaSuccess) error = owner.geometry.admit_actions(owner.coordinates + 1);
    if (error == cudaSuccess && owner.expected.identity.model.nonlocal_grid)
      error = owner.vv10_geometry.admit_actions(owner.coordinates + 1);
    if (error != cudaSuccess) return error;
    DrainOnFailure drain{stream};
    error = cudaMemcpyAsync(owner.at(owner.direction), direction,
                            owner.coordinates * sizeof(double), cudaMemcpyDeviceToDevice, stream);
    if (error != cudaSuccess || (error = owner.compute(result)) != cudaSuccess ||
        !result.converged())
      return error;
    if ((error = owner.induced.collect_work()) != cudaSuccess) {
      result.status = CudaKsWb97mvHessianStatus::failed;
      result.failure_check = "induced Fock work receipt";
      return error;
    }
    error = cudaMemcpyAsync(output, owner.at(owner.candidate), owner.coordinates * sizeof(double),
                            cudaMemcpyDeviceToDevice, stream);
    if (error == cudaSuccess) error = cudaStreamSynchronize(stream);
    if (error == cudaSuccess) {
      drain.active = false;
      ++owner.receipt.published_hvps;
    } else {
      result.status = CudaKsWb97mvHessianStatus::failed;
    }
    return error;
  } catch (...) {
    result.status = CudaKsWb97mvHessianStatus::failed;
    return cudaErrorUnknown;
  }
}
cudaError_t CudaKsWb97mvHessian::hessian(double* output, cudaStream_t stream,
                                         CudaKsWb97mvHessianResult& result) noexcept {
  bool repair_exhausted = false;
  auto error = hessian_attempt(output, stream, result, true, repair_exhausted);
  // A failed attempt has drained its private candidate. Only capacity exhaustion
  // can replay it, once, without the optional Cartesian column cache.
  if (error == cudaErrorInvalidValue && repair_exhausted)
    error = hessian_attempt(output, stream, result, false, repair_exhausted);
  if (impl_) impl_->receipt.completed_directions += result.completed_directions;
  return error;
}

cudaError_t CudaKsWb97mvHessian::hessian_attempt(double* output, cudaStream_t stream,
                                                 CudaKsWb97mvHessianResult& result,
                                                 bool allow_cartesian_column,
                                                 bool& repair_exhausted) noexcept {
  result = {};
  repair_exhausted = false;
  if (!impl_ || impl_->mode == CudaKsWb97mvHessianMode::action_only)
    return cudaErrorInvalidResourceHandle;
  try {
    auto& owner = *impl_;
    auto error = owner.admit(nullptr, output, true, stream);
    if (error != cudaSuccess) return error;
    const auto actions = product(owner.coordinates, owner.coordinates + 1);
    if ((error = owner.geometry.admit_actions(actions)) != cudaSuccess) {
      result.failure_check = "dense Hessian exceeds the moving-grid AO replay work budget";
      return error;
    }
    if (owner.expected.identity.model.nonlocal_grid &&
        (error = owner.vv10_geometry.admit_actions(actions)) != cudaSuccess) {
      result.failure_check = "dense Hessian exceeds the nonlocal-grid AO replay work budget";
      return error;
    }
    auto* audit = owner.at<DenseAssemblyAudit>(owner.dense_audit_offset);
    auto* column_status = owner.at<int>(owner.status_offset);
    response::CudaCpksDenseReplay cpks_replay{&audit->cpks, column_status, column_status + 1, {}};
    // The deferred graph does not accept an eager triangular-solve proposal.
    // With an admitted factor, use the strict synchronous solve and its
    // independent physical audit; an unusable factor leaves that GMRES intact.
    const bool deferred_cpks =
        owner.options.cpks.resident_precision == response::CudaCpksResidentPrecision::fp64 &&
        !owner.cpks_factor && !owner.has_df && !owner.has_ecp && !owner.fock.correction &&
        !owner.fock.primary->strategy().spec.exchange.present &&
        !owner.expected.identity.model.nonlocal_grid && owner.frame.spins == 1 &&
        owner.fock.primary->system().basis_representation == core::kCartesianBasis;
    if (deferred_cpks && owner.coordinates > SIZE_MAX / 2 / owner.options.cpks.gmres.max_iterations)
      return cudaErrorInvalidValue;
    // Drain before destroying the graph or releasing its captured arena.
    DrainOnFailure drain{stream};
    std::optional<runtime::cuda_trace::TraceOperation> direct_trace;
    if (owner.has_exact && !owner.has_df)
      direct_trace.emplace(
          "hessian_direct_dense", stream,
          runtime::cuda_trace::TraceShape{1, owner.grid_reference.shape().nao, 0, true, false});
    else if (owner.has_df)
      direct_trace.emplace(
          "hessian_fitted_dense", stream,
          runtime::cuda_trace::TraceShape{1, owner.grid_reference.shape().nao,
                                          owner.full_df.nuclear.shape().naux, true, false});
    if (direct_trace) {
      if (!allow_cartesian_column)
        runtime::cuda_trace::trace_counter("hessian_cartesian_repair_retries", 1);
      const auto work = owner.induced.work();
      runtime::cuda_trace::trace_counter("resident_pair_bytes", work.resident_pair_bytes);
      runtime::cuda_trace::trace_counter("resident_source_evaluations",
                                         work.resident_source_evaluations);
    }
    result.failure_check = "stationary Hessian frozen-source preparation";
    if ((error = runtime::cuda_trace::trace_call("hessian_frozen_sources", stream, [&] {
           return owner.prepare_frozen_sources();
         })) != cudaSuccess)
      return error;
    if ((error = cudaMemsetAsync(audit, 0, sizeof(*audit), stream)) != cudaSuccess) return error;
    const auto collect_columns = [&](cudaError_t pending) {
      DenseAssemblyAudit columns{};
      auto read = cudaMemcpyAsync(&columns, audit, sizeof(columns), cudaMemcpyDeviceToHost, stream);
      if (read == cudaSuccess) read = cudaStreamSynchronize(stream);
      if (read != cudaSuccess) {
        repair_exhausted = false;
        return pending == cudaSuccess ? read : pending;
      }
      result.completed_directions = columns.completed;
      if (columns.failed && columns.failed != cuda_grid_cartesian_repair_exhausted)
        repair_exhausted = false;
      if (deferred_cpks && columns.cpks.last.code) {
        owner.cpks_operator.collect_dense(columns.cpks);
        if (!owner.operator_matrix) owner.receipt.cpks_strict_iterations += columns.cpks.iterations;
        const auto& last = columns.cpks.last;
        auto& gmres = result.response.gmres;
        gmres.status = static_cast<response::CudaGmresStatus>(last.code);
        gmres.rhs_norm = last.rhs_norm;
        gmres.residual_norm = last.residual_norm;
        gmres.tolerance = last.tolerance;
        gmres.iterations = last.iterations;
        gmres.restarts = last.restarts;
        gmres.operator_actions = 2 * last.iterations;
        gmres.preconditioner_actions = last.iterations;
        if (columns.cpks.upstream_flags) {
          // Ignore only the assembly marker emitted by CPKS, not generic
          // numerical failures in this receipt or another column.
          const auto other_failures = columns.failed & ~(response::cuda_cpks_dense_column_rejected |
                                                         cuda_grid_cartesian_repair_exhausted);
          const auto upstream_flags = columns.cpks.upstream_flags | other_failures;
          repair_exhausted =
              pending == cudaSuccess && upstream_flags == cuda_grid_cartesian_repair_exhausted;
          result.status = CudaKsWb97mvHessianStatus::failed;
          result.failure_check = rhs_failure_reason(upstream_flags);
          return pending == cudaSuccess ? cudaErrorInvalidValue : pending;
        }
        if (columns.cpks.failure != response::CudaCpksStatus::running) {
          result.response.status = columns.cpks.failure;
          result.status = CudaKsWb97mvHessianStatus::response_not_converged;
          result.failure_check = "stationary CPKS solve and physical response audit";
          return pending;
        }
        result.response.status = response::CudaCpksStatus::converged;
      }
      if (!columns.failed) return pending;
      result.status = CudaKsWb97mvHessianStatus::failed;
      if (columns.failed == cuda_grid_cartesian_repair_exhausted) {
        if (pending == cudaSuccess) repair_exhausted = true;
        result.failure_check = "Cartesian moving-grid repair work exhausted";
      } else if (columns.completed != owner.coordinates)
        result.failure_check = "Hessian column failed its device transaction audit";
      else
        result.failure_check = "nonfinite or nonsymmetric assembled Hessian";
      return pending == cudaSuccess ? cudaErrorInvalidValue : pending;
    };
    runtime::cuda_trace::TraceRegion columns_trace("hessian_response_columns", stream);
    Impl::GridWave grid_wave{};
    auto* wave =
        allow_cartesian_column && !deferred_cpks && owner.grid_batch ? &grid_wave : nullptr;
    for (std::size_t coordinate = 0; coordinate < owner.coordinates; ++coordinate) {
      const auto prior = grid_wave.count;
      result.status = CudaKsWb97mvHessianStatus::failed;
      unit<<<maps::blocks(owner.coordinates), 128, 0, stream>>>(owner.at(owner.direction),
                                                                owner.coordinates, coordinate);
      if ((error = cudaGetLastError()) != cudaSuccess ||
          (error = owner.compute(result, true, coordinate, deferred_cpks ? &cpks_replay : nullptr,
                                 allow_cartesian_column, &repair_exhausted, wave)) != cudaSuccess ||
          !result.converged())
        return collect_columns(error);
      result.status = CudaKsWb97mvHessianStatus::failed;
      if (grid_wave.count == prior) {
        store_column<<<maps::blocks(owner.coordinates), 128, 0, stream>>>(
            owner.at(owner.candidate), owner.coordinates, coordinate,
            owner.at<int>(owner.status_offset), owner.at(owner.complete), audit);
        if ((error = cudaGetLastError()) != cudaSuccess) return collect_columns(error);
      }
      if (grid_wave.count && (grid_wave.count == owner.grid_batch_capacity ||
                              grid_wave.count == prior || coordinate + 1 == owner.coordinates)) {
        result.failure_check = "batched moving-grid Hessian contraction and assembly";
        if ((error = owner.finish_grid_wave(grid_wave, audit)) != cudaSuccess)
          return collect_columns(error);
      }
    }
    result.status = CudaKsWb97mvHessianStatus::failed;
    columns_trace.finish();
    if (owner.xc_relaxation) {
      const int coordinates = static_cast<int>(owner.coordinates);
      const int panels = static_cast<int>(owner.panels);
      const double one = 1.0;
      // The output is the row-major [left,right] Hessian. Its column-major
      // view is transposed, so the right-density table belongs on the left.
      const auto* density = owner.xc_relaxation + owner.coordinates * owner.panels;
      runtime::cuda_trace::TraceRegion relaxation_trace("hessian_grid_relaxation", stream);
      const auto product = generativeqc_tensor::submit_column_gemm(
          {owner.xc_relaxation_blas.handle(), true, false, coordinates, coordinates, panels, &one,
           density, panels, owner.xc_relaxation, panels, &one, owner.at(owner.complete),
           coordinates});
      if (product != CUBLAS_STATUS_SUCCESS) {
        result.failure_check = "dense Hessian explicit Fock relaxation contraction";
        return collect_columns(cudaErrorUnknown);
      }
      if (owner.df_relaxation) {
        const auto naux = static_cast<int>(owner.full_df.nuclear.shape().naux);
        const auto* rhs = owner.df_relaxation + owner.coordinates * naux;
        const auto fit = generativeqc_tensor::submit_column_gemm(
            {owner.xc_relaxation_blas.handle(), true, false, coordinates, coordinates, naux, &one,
             owner.df_relaxation, naux, rhs, naux, &one, owner.at(owner.complete), coordinates});
        if (fit != CUBLAS_STATUS_SUCCESS) {
          result.failure_check = "dense Hessian auxiliary solve relaxation contraction";
          return collect_columns(cudaErrorUnknown);
        }
      }
    }
    symmetric<<<maps::blocks(owner.coordinates * owner.coordinates), 128, 0, stream>>>(
        owner.at(owner.complete), owner.coordinates, owner.options.symmetry_absolute_tolerance,
        owner.options.symmetry_relative_tolerance, &audit->failed);
    if ((error = collect_columns(cudaGetLastError())) != cudaSuccess) return error;
    if (result.status == CudaKsWb97mvHessianStatus::response_not_converged) return cudaSuccess;
    if (result.completed_directions != owner.coordinates) return cudaErrorInvalidValue;
    if ((error = owner.authenticate()) != cudaSuccess) return error;
    if ((error = owner.induced.collect_work()) != cudaSuccess) {
      result.failure_check = "induced Fock work receipt";
      return error;
    }
    if (direct_trace)
      runtime::cuda_trace::trace_counter("direct_projection_products",
                                         owner.induced.work().direct_projection_products);
    error = cudaMemcpyAsync(output, owner.at(owner.complete),
                            owner.coordinates * owner.coordinates * sizeof(double),
                            cudaMemcpyDeviceToDevice, stream);
    if (error == cudaSuccess) error = cudaStreamSynchronize(stream);
    if (error == cudaSuccess) {
      drain.active = false;
      ++owner.receipt.published_hessians;
      result.status = CudaKsWb97mvHessianStatus::converged;
    }
    return error;
  } catch (...) {
    result.status = CudaKsWb97mvHessianStatus::failed;
    return cudaErrorUnknown;
  }
}
CudaKsWb97mvHessianWork CudaKsWb97mvHessian::work() const noexcept {
  if (!impl_) return {};
  auto receipt = impl_->receipt;
  receipt.induced = impl_->induced.work();
  receipt.cpks_operator_columns = impl_->cpks_operator.columns();
  receipt.cpks_cached_actions = impl_->cpks_operator.actions();
  receipt.cpks_physical_checks = impl_->cpks_operator.physical_checks();
  receipt.geometry = impl_->geometry.work();
  receipt.grid = impl_->grid.work();
  receipt.vv10_geometry = impl_->vv10_geometry.work();
  receipt.separate_vv10 = impl_->vv10_grid.work();
  receipt.one_electron = impl_->one_electron.work();
  receipt.exact = impl_->exact.work();
  if (impl_->has_df) {
    receipt.fitted = impl_->full_df.response.work();
    receipt.raw_df = impl_->full_df.nuclear.work();
  }
  if (impl_->range_df.raw) {
    receipt.fitted_range = impl_->range_df.response.work();
    receipt.raw_df_range = impl_->range_df.nuclear.work();
  }
  if (impl_->has_ecp) receipt.ecp = impl_->ecp.work();
  return receipt;
}
}  // namespace generativeqc::dft
