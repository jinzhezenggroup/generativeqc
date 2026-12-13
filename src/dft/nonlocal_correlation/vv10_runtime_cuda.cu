#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <vector>

#include "dft/grid_task_view.cuh"
#include "dft/nonlocal_correlation/vv10_runtime.hpp"
#include "generated_nonlocal_pair_native.hpp"
#include "runtime/bounded_workspace.hpp"
#include "runtime/cuda_resources.cuh"

namespace generativeqc::dft::nlc {
namespace {

// Scientific pair formulas and output-demand closures have one compiler owner.
using PairKernelValues = generated::PairValues;

__device__ bool same_double_bits(double left, double right) {
  return __double_as_longlong(left) == __double_as_longlong(right);
}

// Admission 0 selects bounded pair arithmetic, 1 selects its generic fallback,
// and 2 retains already-computed outputs under an independently equal key.
__global__ void mark_cached_pair_outputs_kernel(int* admission, const int* mismatch) {
  if (threadIdx.x == 0 && *mismatch == 0) *admission = 2;
}

__global__ void cache_work_kernel(const int* mismatch, std::uint64_t* counters) {
  if (threadIdx.x != 0) return;
  if (mismatch) ++counters[0];
  if (mismatch && *mismatch == 0)
    ++counters[1];
  else
    ++counters[2];
}

__global__ void force_key_compare_kernel(std::size_t n, double b, double c, const double* weights,
                                         const double* density, const double* gradient,
                                         const double* retained, const int* domain_error,
                                         const int* pair_error, int* mismatch) {
  const auto i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const double rho = density[i];
  const double gx = gradient[3 * i], gy = gradient[3 * i + 1], gz = gradient[3 * i + 2];
  const double sigma = gx * gx + gy * gy + gz * gz;
  const auto local = generated::local_scales_cuda<Vv10Variant::vv10, true>(rho, sigma, b, c);
  double weighted = weights[i] * rho;
  if (weighted == 0.0 && weights[i] != 0.0) weighted = 0.0;
  // These are all density-dependent inputs of feature/geometry pair closures
  // and their row finalizers. Gradient direction is consumed independently by
  // the new AO geometry pass and does not enter these cached scalar seeds.
  const double values[] = {
      local.omega, local.kappa, local.domega_drho, local.domega_dsigma, local.dkappa_drho,
      weighted,    rho};
  const auto prior_invalid = reinterpret_cast<const std::uint64_t*>(retained + 7 * n);
  bool same = !*domain_error && !*pair_error && *prior_invalid == 0;
  for (unsigned k = 0; k < 7; ++k)
    same = same && isfinite(values[k]) && same_double_bits(values[k], retained[k * n + i]);
  if (!same) atomicExch(mismatch, 1);
}

__global__ void store_force_key_kernel(std::size_t n, const double* density, double* workspace,
                                       const int* collect_error, const int* domain_error,
                                       const int* pair_error) {
  const auto i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) workspace[6 * n + i] = density[i];
  // Active indices are dead after packing. Retain the previous generation's
  // failure status before a new domain/collection resets its own error flags.
  if (i == 0)
    *reinterpret_cast<std::uint64_t*>(workspace + 7 * n) =
        (*collect_error != 0 || *domain_error != 0 || *pair_error != 0) ? 1U : 0U;
}

template <Vv10Variant Variant, bool Features, bool Geometry>
__device__ PairKernelValues pair_kernel_values(double r2, double wi, double wj, double ki,
                                               double kj, double row_inverse_kappa) {
  if constexpr (Variant == Vv10Variant::vv10 && Features)
    return generated::pair_values_vv10_rational<Geometry>(r2, wi, wj, ki, kj, row_inverse_kappa);
  return generated::pair_values<Variant, Features, Geometry, true>(r2, wi, wj, ki, kj,
                                                                   row_inverse_kappa);
}

/** Borrow external outputs only when all live input and output spans are disjoint.
 * point_derivative may alias the input gradient: local scales already consumed
 * that gradient before this schedule begins. The final energy may still alias
 * workspace because it is written after every pair consumer has completed. */
bool parallel_pair_outputs_disjoint(std::size_t npoint, const double* points, const double* density,
                                    const void* workspace, std::size_t workspace_bytes,
                                    double* vrho, double* vsigma, double* point_derivative,
                                    double* weight_derivative) {
  using Span = std::pair<const void*, std::size_t>;
  const auto bytes = npoint * sizeof(double);
  const std::array<Span, 3> inputs{
      {{points, 3 * bytes}, {density, bytes}, {workspace, workspace_bytes}}};
  const std::array<Span, 4> outputs{
      {{vrho, bytes}, {vsigma, bytes}, {point_derivative, 3 * bytes}, {weight_derivative, bytes}}};
  const auto overlaps = [](Span a, Span b) {
    if (!a.first || !b.first) return false;
    const auto left = reinterpret_cast<std::uintptr_t>(a.first);
    const auto right = reinterpret_cast<std::uintptr_t>(b.first);
    return left <= right ? right - left < a.second : left - right < b.second;
  };
  for (std::size_t i = 0; i < outputs.size(); ++i) {
    for (const auto input : inputs)
      if (overlaps(outputs[i], input)) return false;
    for (std::size_t j = 0; j < i; ++j)
      if (overlaps(outputs[i], outputs[j])) return false;
  }
  return true;
}

/** Default scope: large molecular VV10, with an explicit ordered fallback.
 * The generated FP64 atomic/shuffle schedule needs no architecture whitelist.
 * Explicit parallel selection admits small real-device qualification fixtures;
 * neither preference bypasses numerical or output-lease guards. */
bool prefer_parallel_pairs(std::size_t npoint) {
  const auto* selector = std::getenv("GENERATIVEQC_VV10_PAIR_SCHEDULE");
  if (selector && *selector)
    return std::string_view(selector) == "parallel" ||
           std::string_view(selector) == "parallel-wide" ||
           std::string_view(selector) == "parallel-packet" ||
           std::string_view(selector) == "parallel-packet-reciprocal";
  return npoint >= 65536;
}

unsigned launch_blocks(std::size_t count, unsigned threads) {
  const auto blocks = 1 + (count - 1) / threads;
  if (blocks > static_cast<std::size_t>(std::numeric_limits<int>::max()))
    throw std::overflow_error("nonlocal CUDA launch grid overflow");
  return static_cast<unsigned>(blocks);
}

/** Grid size for the persistent grid-stride pair kernels.
 * Their warps statically interleave a fixed tile-pair inventory, so a grid
 * larger than one resident wave leaves its last blocks running alone after the
 * first wave drains. Size it from the executing device's multiprocessor count
 * and the compiled kernel's actual occupancy instead of one device's capacity.
 * GENERATIVEQC_VV10_PAIR_GRID=fixed restores the historical 680-block grid. */
template <class Kernel>
unsigned resident_pair_blocks(Kernel kernel, unsigned threads) {
  constexpr unsigned historical_blocks = 680;
  const auto* selector = std::getenv("GENERATIVEQC_VV10_PAIR_GRID");
  if (selector && *selector) {
    if (std::string_view(selector) == "fixed") return historical_blocks;
    if (std::string_view(selector) != "resident")
      throw std::invalid_argument("GENERATIVEQC_VV10_PAIR_GRID must be resident or fixed");
  }
  int device = 0, multiprocessors = 0, per_multiprocessor = 0;
  runtime::cuda_resource_check(cudaGetDevice(&device));
  runtime::cuda_resource_check(
      cudaDeviceGetAttribute(&multiprocessors, cudaDevAttrMultiProcessorCount, device));
  runtime::cuda_resource_check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
      &per_multiprocessor, kernel, static_cast<int>(threads), 0));
  if (multiprocessors <= 0 || per_multiprocessor <= 0)
    throw std::runtime_error("nonlocal CUDA pair kernel has no resident capacity");
  return static_cast<unsigned>(multiprocessors) * static_cast<unsigned>(per_multiprocessor);
}

template <Vv10Variant Variant, bool Features>
__global__ void local_scales_kernel(std::size_t npoint, double b, double c, const double* weights,
                                    const double* density, const double* gradient, double* omega,
                                    double* kappa, double* domega_drho, double* domega_dsigma,
                                    double* dkappa_drho, double* weighted_density, int* failed) {
  const auto i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= npoint) return;
  const double gx = gradient[3 * i];
  const double gy = gradient[3 * i + 1];
  const double gz = gradient[3 * i + 2];
  const double sigma = gx * gx + gy * gy + gz * gz;
  const double rho = density[i];
  const auto local = generated::local_scales_cuda<Variant, Features>(rho, sigma, b, c);
  omega[i] = local.omega;
  kappa[i] = local.kappa;
  weighted_density[i] = weights[i] * rho;
  // Preserve the inactive -0 marker, but do not create one when an active
  // negative integration weight underflows in the density product.
  if (weighted_density[i] == 0.0 && weights[i] != 0.0) weighted_density[i] = 0.0;
  if (!isfinite(omega[i]) || !isfinite(kappa[i]) || kappa[i] <= 0.0 ||
      !isfinite(weighted_density[i]))
    atomicExch(failed, 1);
  if constexpr (Features) {
    domega_drho[i] = local.domega_drho;
    domega_dsigma[i] = local.domega_dsigma;
    dkappa_drho[i] = local.dkappa_drho;
    if (!isfinite(domega_drho[i]) || !isfinite(domega_dsigma[i]) || !isfinite(dkappa_drho[i]))
      atomicExch(failed, 1);
  }
  generated::precondition_local_scales_cuda<Variant>(omega[i], kappa[i]);
  if constexpr (Variant == Vv10Variant::rvv10) {
    if (!isfinite(omega[i]) || !isfinite(kappa[i])) atomicExch(failed, 1);
  }
}

__global__ void count_active_partner_blocks_kernel(std::size_t npoint,
                                                   const double* weighted_density,
                                                   std::uint64_t* block_offsets) {
  constexpr unsigned kWarpSize = 32;
  __shared__ unsigned warp_counts[4];
  const auto j = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const bool active = j < npoint && weighted_density[j] != 0.0;
  const unsigned mask = __ballot_sync(0xffffffffu, active);
  const unsigned lane = threadIdx.x % kWarpSize;
  const unsigned warp = threadIdx.x / kWarpSize;
  if (lane == 0) warp_counts[warp] = __popc(mask);
  __syncthreads();
  if (threadIdx.x == 0) {
    std::uint64_t count = 0;
    for (unsigned w = 0; w < blockDim.x / kWarpSize; ++w) count += warp_counts[w];
    block_offsets[blockIdx.x] = count;
  }
}

__global__ void prefix_active_partner_blocks_kernel(std::size_t block_count,
                                                    std::uint64_t* block_offsets,
                                                    std::uint64_t* active_count) {
  if (blockIdx.x != 0 || threadIdx.x != 0) return;
  std::uint64_t offset = 0;
  for (std::size_t block = 0; block < block_count; ++block) {
    const auto count = block_offsets[block];
    block_offsets[block] = offset;
    offset += count;
  }
  *active_count = offset;
}

__global__ void scatter_active_partners_ordered_kernel(std::size_t npoint,
                                                       const double* weighted_density,
                                                       const std::uint64_t* block_offsets,
                                                       std::uint64_t* active_indices) {
  constexpr unsigned kWarpSize = 32;
  __shared__ unsigned warp_counts[4];
  __shared__ unsigned warp_offsets[4];
  const auto j = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const bool active = j < npoint && weighted_density[j] != 0.0;
  const unsigned mask = __ballot_sync(0xffffffffu, active);
  const unsigned lane = threadIdx.x % kWarpSize;
  const unsigned warp = threadIdx.x / kWarpSize;
  if (lane == 0) warp_counts[warp] = __popc(mask);
  __syncthreads();
  if (threadIdx.x == 0) {
    unsigned offset = 0;
    for (unsigned w = 0; w < blockDim.x / kWarpSize; ++w) {
      warp_offsets[w] = offset;
      offset += warp_counts[w];
    }
  }
  __syncthreads();
  if (!active) return;
  const unsigned lower_mask = lane == 0 ? 0u : (mask & ((1u << lane) - 1u));
  const auto rank = warp_offsets[warp] + __popc(lower_mask);
  active_indices[block_offsets[blockIdx.x] + rank] = static_cast<std::uint64_t>(j);
}

// A positive-zero row is still observable through potential/weight response;
// only the negative-zero density-screen marker is excluded. Absolute coordinate
// bounds imply r2 <= 3*2^30 < 2^32 for every admitted pair, including roundoff.
// This is sufficient, not necessary: translated/extreme grids use the fallback.
__global__ void admit_molecular_pair_domain_kernel(std::size_t npoint, const double* points,
                                                   const double* density, const double* omega,
                                                   const double* kappa, const double* domega_drho,
                                                   const double* domega_dsigma,
                                                   const double* dkappa_drho,
                                                   const double* weighted_density, int* rejected) {
  const auto i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= npoint) return;
  const double factor = weighted_density[i];
  if (factor == 0.0 && signbit(factor)) return;
  const bool admitted = fabs(points[3 * i]) <= 0x1p14 && fabs(points[3 * i + 1]) <= 0x1p14 &&
                        fabs(points[3 * i + 2]) <= 0x1p14 && omega[i] >= 0x1p-32 &&
                        omega[i] <= 0x1p32 && kappa[i] >= 0x1p-32 && kappa[i] <= 0x1p32 &&
                        fabs(factor) <= 0x1p64 && fabs(density[i]) <= 0x1p128 &&
                        fabs(domega_drho[i]) <= 0x1p128 && fabs(domega_dsigma[i]) <= 0x1p128 &&
                        fabs(dkappa_drho[i]) <= 0x1p128;
  if (!admitted) atomicExch(rejected, 1);
}

template <Vv10Variant Variant, bool Features, bool Geometry, bool MaskZeroRows,
          bool Prevalidated = false>
__global__ void pair_kernel_ordered(
    std::size_t row_offset, std::size_t row_count, double coefficient, const double* points,
    const double* density, const double* omega, const double* kappa, const double* domega_drho,
    const double* domega_dsigma, const double* dkappa_drho, const double* weighted_density,
    const std::uint64_t* active_indices, const std::uint64_t* active_count, double beta,
    double* energy_terms, double* vrho, double* vsigma, double* point_derivative,
    double* weight_derivative, int* failed, const int* bounds_rejected = nullptr,
    bool mixed_pair_arithmetic = false, std::uint64_t* arithmetic_work = nullptr) {
  static_assert(!Prevalidated || (Variant == Vv10Variant::vv10 && Features && MaskZeroRows));
  // Both launch variants read the same stream-ordered device predicate. Exactly
  // one traverses pairs, with no host readback or change to reduction order.
  if (bounds_rejected != nullptr &&
      (*bounds_rejected == 2 || ((*bounds_rejected == 0) != Prevalidated)))
    return;
  const auto lane = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (lane >= row_count) return;
  const auto i = row_offset + lane;

  const double xi = points[3 * i];
  const double yi = points[3 * i + 1];
  const double zi = points[3 * i + 2];
  const double wi = omega[i];
  const double ki = kappa[i];
  const double rhoi = density[i];
  const double weighted_i = weighted_density[i];
  const double domega_rhoi = Features ? domega_drho[i] : 0.0;
  const double domega_sigmai = Features ? domega_dsigma[i] : 0.0;
  const double dkappa_rhoi = Features ? dkappa_drho[i] : 0.0;
  if constexpr (MaskZeroRows) {
    // Only negative zero denotes a density-screened row. Finite negative
    // quadrature weights and active positive-zero rows retain their derivatives.
    if (weighted_i == 0.0 && signbit(weighted_i)) {
      energy_terms[i] = 0.0;
      if constexpr (Features) {
        vrho[i] = 0.0;
        vsigma[i] = 0.0;
      }
      if constexpr (Geometry) {
        point_derivative[3 * i] = 0.0;
        point_derivative[3 * i + 1] = 0.0;
        point_derivative[3 * i + 2] = 0.0;
        weight_derivative[i] = 0.0;
      }
      return;
    }
  }
  double row_inverse_kappa = 0.0;
  if constexpr (Variant == Vv10Variant::rvv10 && Features)
    row_inverse_kappa = 1.0 / (6.0 * rhoi * dkappa_rhoi);

  double sum_phi = 0.0;
  double sum_rho = 0.0;
  double sum_sigma = 0.0;
  double coordinate_sum[3]{0.0, 0.0, 0.0};
  const auto nactive = *active_count;
  std::uint64_t mixed_pairs = 0;
  // The preflight proved every pair and row-chain bound. Only this admitted
  // specialization changes feature summation rounding; the general route keeps
  // its original one-pass chain, without a rejected-prefix replay.
  for (std::uint64_t slot = 0; slot < nactive; ++slot) {
    const auto j = static_cast<std::size_t>(active_indices[slot]);
    const double factor = weighted_density[j];
    const double dx = points[3 * j] - xi;
    const double dy = points[3 * j + 1] - yi;
    const double dz = points[3 * j + 2] - zi;
    const double r2 = dx * dx + dy * dy + dz * dz;
    const auto pair = [&]() {
      PairKernelValues mixed{};
      if (mixed_pair_arithmetic && generated::try_pair_values_fp32<Variant, Features, Geometry>(
                                       r2, wi, omega[j], ki, kappa[j], row_inverse_kappa, mixed)) {
        ++mixed_pairs;
        return mixed;
      }
      if constexpr (Prevalidated)
        return generated::pair_values_vv10_admitted<Geometry>(r2, wi, omega[j], ki, kappa[j]);
      else
        return pair_kernel_values<Variant, Features, Geometry>(r2, wi, omega[j], ki, kappa[j],
                                                               row_inverse_kappa);
    }();
    sum_phi += factor * pair.phi;
    if constexpr (Features) {
      if constexpr (Prevalidated) {
        sum_rho += factor * pair.dphi_dkappa;
        sum_sigma += factor * pair.dphi_domega;
      } else {
        double dphi_drho{}, dphi_dsigma{};
        generated::pair_feature_values(pair.dphi_domega, pair.dphi_dkappa, domega_rhoi,
                                       domega_sigmai, dkappa_rhoi, dphi_drho, dphi_dsigma);
        sum_rho += factor * dphi_drho;
        sum_sigma += factor * dphi_dsigma;
      }
    }
    if constexpr (Geometry) {
      const double radial = -2.0 * factor * pair.dphi_dr2;
      coordinate_sum[0] += radial * dx;
      coordinate_sum[1] += radial * dy;
      coordinate_sum[2] += radial * dz;
    }
  }

  if (arithmetic_work) {
    atomicAdd(reinterpret_cast<unsigned long long*>(arithmetic_work),
              static_cast<unsigned long long>(mixed_pairs));
    atomicAdd(reinterpret_cast<unsigned long long*>(arithmetic_work + 1),
              static_cast<unsigned long long>(nactive - mixed_pairs));
  }

  energy_terms[i] = coefficient * weighted_i * (beta + 0.5 * sum_phi);
  bool nonfinite = !isfinite(energy_terms[i]);
  if constexpr (Features) {
    if constexpr (Prevalidated) {
      generated::row_feature_values(sum_phi, sum_sigma, sum_rho, rhoi, domega_rhoi, domega_sigmai,
                                    dkappa_rhoi, beta, coefficient, vrho[i], vsigma[i]);
    } else {
      generated::row_sum_values(sum_phi, sum_rho, sum_sigma, rhoi, beta, coefficient, vrho[i],
                                vsigma[i]);
    }
    nonfinite = nonfinite || !isfinite(vrho[i]) || !isfinite(vsigma[i]);
  }
  if constexpr (Geometry) {
    point_derivative[3 * i] = coefficient * weighted_i * coordinate_sum[0];
    point_derivative[3 * i + 1] = coefficient * weighted_i * coordinate_sum[1];
    point_derivative[3 * i + 2] = coefficient * weighted_i * coordinate_sum[2];
    generated::weight_feature_value(sum_phi, rhoi, beta, coefficient, weight_derivative[i]);
    nonfinite = nonfinite || !isfinite(point_derivative[3 * i]) ||
                !isfinite(point_derivative[3 * i + 1]) || !isfinite(point_derivative[3 * i + 2]) ||
                !isfinite(weight_derivative[i]);
  }
  if (nonfinite) atomicExch(failed, 1);
}

template <Vv10Variant Variant, bool Features, bool Geometry, bool MaskZeroRows>
void launch_pair_rows_impl(const Vv10CudaDeviceLayout& layout, cudaStream_t stream,
                           double coefficient, const double* points, const double* density,
                           const double* omega, const double* kappa, const double* domega_drho,
                           const double* domega_dsigma, const double* dkappa_drho,
                           const double* weighted_density, const std::uint64_t* active_indices,
                           const std::uint64_t* active_count, double beta, double* energy_terms,
                           double* vrho, double* vsigma, double* point_derivative,
                           double* weight_derivative, int* failed,
                           const int* bounds_rejected = nullptr, bool parallel_pairs = false,
                           bool mixed_pair_arithmetic = false,
                           std::uint64_t* arithmetic_work = nullptr) {
  constexpr unsigned threads = 128;
  const auto max_rows_per_launch =
      static_cast<std::size_t>(std::numeric_limits<int>::max()) * threads;
  for (std::size_t first = 0; first < layout.point_count; first += max_rows_per_launch) {
    const auto count = std::min(max_rows_per_launch, layout.point_count - first);
    const auto blocks = launch_blocks(count, threads);
    pair_kernel_ordered<Variant, Features, Geometry, MaskZeroRows><<<blocks, threads, 0, stream>>>(
        first, count, coefficient, points, density, omega, kappa, domega_drho, domega_dsigma,
        dkappa_drho, weighted_density, active_indices, active_count, beta, energy_terms, vrho,
        vsigma, point_derivative, weight_derivative, failed, bounds_rejected, mixed_pair_arithmetic,
        arithmetic_work);
    runtime::cuda_resource_check(cudaGetLastError());
    if constexpr (Variant == Vv10Variant::vv10 && Features && MaskZeroRows) {
      if (bounds_rejected != nullptr) {
        if (parallel_pairs) {
          // Admission bounds npoint to 2^32, below this launch's row capacity.
          // All four kernels borrow only expired output slots on this stream.
          const generated::ParallelPairInputs input{layout.point_count,
                                                    points,
                                                    density,
                                                    omega,
                                                    kappa,
                                                    domega_drho,
                                                    domega_dsigma,
                                                    dkappa_drho,
                                                    weighted_density,
                                                    active_indices,
                                                    active_count,
                                                    coefficient,
                                                    beta,
                                                    bounds_rejected,
                                                    mixed_pair_arithmetic,
                                                    arithmetic_work};
          const generated::ParallelPairOutputs output{
              energy_terms, vrho, vsigma, point_derivative, weight_derivative, failed};
          generated::parallel_pair_initialize<Geometry>
              <<<blocks, threads, 0, stream>>>(input, output);
          runtime::cuda_resource_check(cudaGetLastError());
          const auto* selector = std::getenv("GENERATIVEQC_VV10_PAIR_SCHEDULE");
          if (!selector || !*selector || std::string_view(selector) == "parallel-packet" ||
              std::string_view(selector) == "parallel-packet-reciprocal") {
            // Keep the qualified strict schedule independent of FP32 admission
            // state for both SCF features and stationary geometry forces. Mixed
            // packets carry each point's immutable scale proof through the
            // existing rotation instead of retesting every pair.
            if (!mixed_pair_arithmetic &&
                (!selector || !*selector || std::string_view(selector) != "parallel-packet")) {
              // Host-known strict arithmetic removes mixed admission and unused
              // per-pair census from the hot loop. A requested census still
              // counts every evaluated physical pair, including diagonal legs.
              if (arithmetic_work) {
                const auto kernel =
                    generated::parallel_pair_packet_kernel<Geometry, false, true, true>;
                kernel<<<resident_pair_blocks(kernel, threads), threads, 0, stream>>>(input,
                                                                                      output);
              } else {
                const auto kernel =
                    generated::parallel_pair_packet_kernel<Geometry, false, true, false>;
                kernel<<<resident_pair_blocks(kernel, threads), threads, 0, stream>>>(input,
                                                                                      output);
              }
            } else if (mixed_pair_arithmetic) {
              const auto kernel = generated::parallel_pair_packet_kernel<Geometry, true>;
              kernel<<<resident_pair_blocks(kernel, threads), threads, 0, stream>>>(input, output);
            } else {
              const auto kernel = generated::parallel_pair_packet_kernel<Geometry>;
              kernel<<<resident_pair_blocks(kernel, threads), threads, 0, stream>>>(input, output);
            }
          } else if (selector && std::string_view(selector) == "parallel-wide") {
            // Both kernels use the same admitted device count. Exactly one
            // executes, preserving small-domain occupancy without a host read.
            const auto narrow = generated::parallel_pair_kernel<Geometry, 4, false, true>;
            narrow<<<resident_pair_blocks(narrow, threads), threads, 0, stream>>>(input, output);
            runtime::cuda_resource_check(cudaGetLastError());
            const auto wide = generated::parallel_pair_kernel<Geometry, 8, true, true>;
            wide<<<resident_pair_blocks(wide, threads), threads, 0, stream>>>(input, output);
          } else {
            const auto kernel = generated::parallel_pair_kernel<Geometry>;
            kernel<<<resident_pair_blocks(kernel, threads), threads, 0, stream>>>(input, output);
          }
          runtime::cuda_resource_check(cudaGetLastError());
          generated::parallel_pair_zero_rows<<<resident_pair_blocks(
                                                   generated::parallel_pair_zero_rows, threads),
                                               threads, 0, stream>>>(input, output);
          runtime::cuda_resource_check(cudaGetLastError());
          generated::parallel_pair_finalize<Geometry>
              <<<blocks, threads, 0, stream>>>(input, output);
          runtime::cuda_resource_check(cudaGetLastError());
        } else {
          pair_kernel_ordered<Variant, Features, Geometry, MaskZeroRows, true>
              <<<blocks, threads, 0, stream>>>(
                  first, count, coefficient, points, density, omega, kappa, domega_drho,
                  domega_dsigma, dkappa_drho, weighted_density, active_indices, active_count, beta,
                  energy_terms, vrho, vsigma, point_derivative, weight_derivative, failed,
                  bounds_rejected, mixed_pair_arithmetic, arithmetic_work);
          runtime::cuda_resource_check(cudaGetLastError());
        }
      }
    }
  }
}

template <Vv10Variant Variant, bool Features, bool Geometry>
void launch_pair_rows(const Vv10CudaDeviceLayout& layout, cudaStream_t stream, double coefficient,
                      const double* points, const double* density, const double* omega,
                      const double* kappa, const double* domega_drho, const double* domega_dsigma,
                      const double* dkappa_drho, const double* weighted_density,
                      const std::uint64_t* active_indices, const std::uint64_t* active_count,
                      double beta, double* energy_terms, double* vrho, double* vsigma,
                      double* point_derivative, double* weight_derivative, int* failed,
                      const int* bounds_rejected = nullptr, bool parallel_pairs = false,
                      bool mixed_pair_arithmetic = false,
                      std::uint64_t* arithmetic_work = nullptr) {
  if (layout.mask_zero_weight_rows)
    launch_pair_rows_impl<Variant, Features, Geometry, true>(
        layout, stream, coefficient, points, density, omega, kappa, domega_drho, domega_dsigma,
        dkappa_drho, weighted_density, active_indices, active_count, beta, energy_terms, vrho,
        vsigma, point_derivative, weight_derivative, failed, bounds_rejected, parallel_pairs,
        mixed_pair_arithmetic, arithmetic_work);
  else
    launch_pair_rows_impl<Variant, Features, Geometry, false>(
        layout, stream, coefficient, points, density, omega, kappa, domega_drho, domega_dsigma,
        dkappa_drho, weighted_density, active_indices, active_count, beta, energy_terms, vrho,
        vsigma, point_derivative, weight_derivative, failed, bounds_rejected, parallel_pairs,
        mixed_pair_arithmetic, arithmetic_work);
}

constexpr unsigned kOrderedEnergyLoadThreads = 128U;

__global__ void reduce_energy_ordered_kernel(std::size_t npoint, const double* energy_terms,
                                             double* energy, int* failed,
                                             const int* admission = nullptr) {
  if (admission && *admission == 2) return;
  if (blockIdx.x != 0) return;
  __shared__ double staged[kOrderedEnergyLoadThreads];
  double sum = 0.0;
  for (std::size_t base = 0; base < npoint; base += kOrderedEnergyLoadThreads) {
    const std::size_t index = base + threadIdx.x;
    if (index < npoint) staged[threadIdx.x] = energy_terms[index];
    __syncthreads();
    if (threadIdx.x == 0) {
      const std::size_t width =
          npoint - base < kOrderedEnergyLoadThreads ? npoint - base : kOrderedEnergyLoadThreads;
      // Preserve the historical left-to-right FP64 additions exactly. Only
      // global-memory acquisition is cooperative; arithmetic association and
      // one-rounding-per-add semantics are unchanged.
      for (std::size_t i = 0; i < width; ++i) sum += staged[i];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    if (!isfinite(sum)) atomicExch(failed, 1);
    *energy = sum;
  }
}

__global__ void molecular_domain_kernel(std::size_t npoint, double threshold,
                                        double weight_threshold, const double* weights,
                                        const double* density, const double* gradient,
                                        double* effective_weights, double* effective_density,
                                        double* effective_gradient, int* failed) {
  for (std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < npoint;
       i += std::size_t(blockDim.x) * gridDim.x) {
    // The private force owner uses in-place effective rho/gradient storage.
    // Keep every input load before the first output store for this point.
    const double rho = density[i];
    const double gx = gradient[3 * i];
    const double gy = gradient[3 * i + 1];
    const double gz = gradient[3 * i + 2];
    const double weight = weights[i];
    const bool valid = isfinite(rho) && rho >= 0.0 && isfinite(gx) && isfinite(gy) &&
                       isfinite(gz) && isfinite(weight);
    if (!valid) atomicExch(failed, 1);
    // Near-zero quadrature weights are outside the molecular domain as well.
    // A zero threshold keeps every weight, including signed zeros, active.
    const bool inactive =
        !valid || rho < threshold || (weight_threshold > 0.0 && fabs(weight) <= weight_threshold);
    // Distinguish screened density rows from active signed-zero weights without
    // allocating an additional point mask.
    effective_weights[i] = inactive ? -0.0 : (weight == 0.0 ? 0.0 : weight);
    effective_density[i] = inactive ? 1.0 : rho;
    effective_gradient[3 * i] = inactive ? 0.0 : gx;
    effective_gradient[3 * i + 1] = inactive ? 0.0 : gy;
    effective_gradient[3 * i + 2] = inactive ? 0.0 : gz;
  }
}

__global__ void collect_total_features_kernel(generativeqc::dft::GridTaskView view,
                                              std::size_t offset, std::size_t total_points,
                                              double* density, double* gradient, int* failed) {
  const auto i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= view.npoint) return;
  if (offset > total_points || view.npoint > total_points - offset || !view.features) {
    atomicExch(failed, 1);
    return;
  }
  const auto np = view.npoint;
  const auto out = offset + i;
  // A finite feature buffer may still belong to a failed producer generation.
  // Carry its sticky status before reading features, and initialize safe padding
  // for the downstream domain kernel. Seed publication will poison every row.
  if (view.error && *view.error) {
    atomicExch(failed, 1);
    density[out] = 0.0;
    gradient[3 * out] = 0.0;
    gradient[3 * out + 1] = 0.0;
    gradient[3 * out + 2] = 0.0;
    return;
  }
  const double rho = view.features[i] + view.features[5 * np + i];
  const double gx = view.features[np + i] + view.features[6 * np + i];
  const double gy = view.features[2 * np + i] + view.features[7 * np + i];
  const double gz = view.features[3 * np + i] + view.features[8 * np + i];
  const bool valid = isfinite(rho) && rho >= 0.0 && isfinite(gx) && isfinite(gy) && isfinite(gz);
  if (!valid) atomicExch(failed, 1);
  density[out] = valid ? rho : 0.0;
  gradient[3 * out] = valid ? gx : 0.0;
  gradient[3 * out + 1] = valid ? gy : 0.0;
  gradient[3 * out + 2] = valid ? gz : 0.0;
}

__global__ void pack_force_seeds_kernel(std::size_t npoint, const double* effective_weights,
                                        const double* point_derivative, double* seeds,
                                        const int* collect_error, const int* domain_error,
                                        const int* pair_error, const int* cache_mismatch) {
  if (cache_mismatch && *cache_mismatch == 0) return;
  const auto i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= npoint) return;
  bool failed = *collect_error != 0 || *domain_error != 0 || *pair_error != 0;
  const double px = point_derivative[3 * i];
  const double py = point_derivative[3 * i + 1];
  const double pz = point_derivative[3 * i + 2];
  failed = failed || !isfinite(effective_weights[i]) || !isfinite(seeds[i]) ||
           !isfinite(seeds[npoint + i]) || !isfinite(px) || !isfinite(py) || !isfinite(pz) ||
           !isfinite(seeds[5 * npoint + i]);
  if (failed) {
    const double poison = __longlong_as_double(0x7ff8000000000000ULL);
    for (std::size_t row = 0; row < 6; ++row) seeds[row * npoint + i] = poison;
    return;
  }
  // Only the inactive negative-zero marker erases the force seeds.
  if (effective_weights[i] == 0.0 && signbit(effective_weights[i])) {
    for (std::size_t row = 0; row < 6; ++row) seeds[row * npoint + i] = 0.0;
    return;
  }
  seeds[2 * npoint + i] = px;
  seeds[3 * npoint + i] = py;
  seeds[4 * npoint + i] = pz;
}

}  // namespace

void enqueue_vv10_cache_work_cuda(cudaStream_t stream, const int* mismatch,
                                  std::uint64_t* counters) {
  cache_work_kernel<<<1, 1, 0, stream>>>(mismatch, counters);
  runtime::cuda_resource_check(cudaGetLastError());
}

void enqueue_vv10_store_force_key_cuda(cudaStream_t stream, std::size_t point_count,
                                       const double* density, double* workspace,
                                       const int* collect_error, const int* domain_error,
                                       const int* pair_error) {
  store_force_key_kernel<<<launch_blocks(point_count, 128), 128, 0, stream>>>(
      point_count, density, workspace, collect_error, domain_error, pair_error);
  runtime::cuda_resource_check(cudaGetLastError());
}

void enqueue_vv10_force_key_compare_cuda(cudaStream_t stream, std::size_t point_count,
                                         Vv10Parameters parameters, const double* weights,
                                         const double* density, const double* gradient,
                                         const double* retained_workspace, const int* domain_error,
                                         const int* pair_error, int* mismatch) {
  if (parameters.variant != Vv10Variant::vv10 || !point_count || !stream || !weights || !density ||
      !gradient || !retained_workspace || !domain_error || !pair_error || !mismatch)
    throw std::invalid_argument("invalid exact VV10 force key comparison");
  runtime::cuda_resource_check(cudaMemsetAsync(mismatch, 0, sizeof(int), stream));
  force_key_compare_kernel<<<launch_blocks(point_count, 128), 128, 0, stream>>>(
      point_count, parameters.b, parameters.c, weights, density, gradient, retained_workspace,
      domain_error, pair_error, mismatch);
  runtime::cuda_resource_check(cudaGetLastError());
}

void enqueue_vv10_molecular_domain_cuda(cudaStream_t stream, std::size_t point_count,
                                        double density_threshold, double weight_threshold,
                                        const double* weights, const double* density,
                                        const double* density_gradient, double* effective_weights,
                                        double* effective_density,
                                        double* effective_density_gradient, int* numerical_error) {
  if (stream == nullptr || !point_count || !std::isfinite(density_threshold) ||
      density_threshold <= 0.0 || !std::isfinite(weight_threshold) || weight_threshold < 0.0 ||
      weights == nullptr || density == nullptr || density_gradient == nullptr ||
      effective_weights == nullptr || effective_density == nullptr ||
      effective_density_gradient == nullptr || numerical_error == nullptr)
    throw std::invalid_argument("invalid resident molecular VV10 domain request");
  runtime::cuda_resource_check(cudaMemsetAsync(numerical_error, 0, sizeof(int), stream));
  constexpr unsigned threads = 128;
  molecular_domain_kernel<<<launch_blocks(point_count, threads), threads, 0, stream>>>(
      point_count, density_threshold, weight_threshold, weights, density, density_gradient,
      effective_weights, effective_density, effective_density_gradient, numerical_error);
  runtime::cuda_resource_check(cudaGetLastError());
}

void enqueue_vv10_collect_total_features_cuda(cudaStream_t stream,
                                              const generativeqc::dft::GridTaskView& view,
                                              std::size_t offset, std::size_t total_points,
                                              double* density, double* density_gradient,
                                              int* numerical_error) {
  if (stream == nullptr || view.version != 1 || !view.npoint || !view.features ||
      view.stream != stream || offset > total_points || view.npoint > total_points - offset ||
      density == nullptr || density_gradient == nullptr || numerical_error == nullptr)
    throw std::invalid_argument("invalid resident VV10 feature collection request");
  constexpr unsigned threads = 128;
  collect_total_features_kernel<<<launch_blocks(view.npoint, threads), threads, 0, stream>>>(
      view, offset, total_points, density, density_gradient, numerical_error);
  runtime::cuda_resource_check(cudaGetLastError());
}

void enqueue_vv10_pack_force_seeds_cuda(cudaStream_t stream, std::size_t point_count,
                                        const double* effective_weights,
                                        const double* point_derivative, double* seeds,
                                        const int* collect_error, const int* domain_error,
                                        const int* pair_error, const int* cache_mismatch) {
  if (stream == nullptr || !point_count || effective_weights == nullptr ||
      point_derivative == nullptr || seeds == nullptr || collect_error == nullptr ||
      domain_error == nullptr || pair_error == nullptr)
    throw std::invalid_argument("invalid resident VV10 force seed pack request");
  constexpr unsigned threads = 128;
  pack_force_seeds_kernel<<<launch_blocks(point_count, threads), threads, 0, stream>>>(
      point_count, effective_weights, point_derivative, seeds, collect_error, domain_error,
      pair_error, cache_mismatch);
  runtime::cuda_resource_check(cudaGetLastError());
}

void enqueue_vv10_cuda_device(const Vv10CudaDeviceLayout& layout, Vv10Parameters parameters,
                              int device_id, cudaStream_t stream, const double* points_xyz,
                              const double* weights, const double* density,
                              const double* density_gradient, void* workspace,
                              std::size_t workspace_bytes, double* energy, double* vrho,
                              double* vsigma, double* point_derivative, double* weight_derivative,
                              int* numerical_error, const int* cache_mismatch,
                              bool mixed_pair_arithmetic, std::uint64_t* arithmetic_work) {
  // The resident entry point can be called without Vv10Plan::prepare. Preserve
  // that owner's scientific parameter domain before touching the caller stream.
  if ((parameters.variant != Vv10Variant::vv10 && parameters.variant != Vv10Variant::rvv10) ||
      !std::isfinite(parameters.b) || parameters.b <= 0.0 || !std::isfinite(parameters.c) ||
      parameters.c <= 0.0 || !std::isfinite(parameters.coefficient) ||
      parameters.coefficient <= 0.0)
    throw std::invalid_argument(
        "resident VV10 CUDA parameters must have a supported variant and finite positive values");
  const auto canonical =
      vv10_cuda_device_layout(layout.point_count, layout.tile_points, layout.features,
                              layout.geometry, layout.mask_zero_weight_rows);
  if (layout.point_count != canonical.point_count || layout.tile_points != canonical.tile_points ||
      layout.workspace_bytes != canonical.workspace_bytes ||
      layout.mask_zero_weight_rows != canonical.mask_zero_weight_rows ||
      workspace_bytes < layout.workspace_bytes)
    throw std::invalid_argument("resident VV10 CUDA layout/workspace mismatch");
  if (device_id < 0 || stream == nullptr || points_xyz == nullptr || weights == nullptr ||
      density == nullptr || density_gradient == nullptr || workspace == nullptr ||
      energy == nullptr || numerical_error == nullptr)
    throw std::invalid_argument("resident VV10 CUDA execution received a null owner/input");
  if (reinterpret_cast<std::uintptr_t>(workspace) % alignof(double))
    throw std::invalid_argument("resident VV10 CUDA workspace is misaligned");
  if (layout.features != (vrho != nullptr && vsigma != nullptr) ||
      (vrho == nullptr) != (vsigma == nullptr))
    throw std::invalid_argument("resident VV10 CUDA feature outputs disagree with layout");
  if (layout.geometry != (point_derivative != nullptr && weight_derivative != nullptr) ||
      (point_derivative == nullptr) != (weight_derivative == nullptr))
    throw std::invalid_argument("resident VV10 CUDA geometry outputs disagree with layout");
  if (cache_mismatch &&
      (parameters.variant != Vv10Variant::vv10 || !layout.features ||
       !layout.mask_zero_weight_rows || layout.point_count > (std::uint64_t{1} << 32) ||
       std::fabs(parameters.coefficient) > 0x1p32))
    throw std::invalid_argument("exact VV10 component reuse is outside its admitted owner domain");

  runtime::CudaDeviceScope device(device_id);
  if (arithmetic_work)
    runtime::cuda_resource_check(
        cudaMemsetAsync(arithmetic_work, 0, 2 * sizeof(std::uint64_t), stream));
  auto* cursor = static_cast<double*>(workspace);
  auto take = [&](std::size_t count) {
    auto* out = cursor;
    cursor += count;
    return out;
  };
  const auto npoint = layout.point_count;
  double* omega = take(npoint);
  double* kappa = take(npoint);
  double* domega_drho = layout.features ? take(npoint) : nullptr;
  double* domega_dsigma = layout.features ? take(npoint) : nullptr;
  double* dkappa_drho = layout.features ? take(npoint) : nullptr;
  double* weighted_density = take(npoint);
  double* energy_terms = take(npoint);
  constexpr unsigned partner_threads = 128;
  const auto partner_blocks = launch_blocks(npoint, partner_threads);
  auto* active_indices = reinterpret_cast<std::uint64_t*>(take(npoint));
  auto* block_offsets = reinterpret_cast<std::uint64_t*>(take(partner_blocks));
  auto* active_count = reinterpret_cast<std::uint64_t*>(take(1));
  const auto expected_end =
      static_cast<double*>(workspace) + layout.workspace_bytes / sizeof(double);
  if (cursor != expected_end)
    throw std::logic_error("resident VV10 CUDA workspace partition mismatch");

  runtime::cuda_resource_check(cudaMemsetAsync(numerical_error, 0, sizeof(int), stream));
  constexpr unsigned threads = 128;
  const auto blocks = launch_blocks(npoint, threads);
  if (parameters.variant == Vv10Variant::rvv10) {
    if (layout.features)
      local_scales_kernel<Vv10Variant::rvv10, true><<<blocks, threads, 0, stream>>>(
          npoint, parameters.b, parameters.c, weights, density, density_gradient, omega, kappa,
          domega_drho, domega_dsigma, dkappa_drho, weighted_density, numerical_error);
    else
      local_scales_kernel<Vv10Variant::rvv10, false><<<blocks, threads, 0, stream>>>(
          npoint, parameters.b, parameters.c, weights, density, density_gradient, omega, kappa,
          domega_drho, domega_dsigma, dkappa_drho, weighted_density, numerical_error);
  } else {
    if (layout.features)
      local_scales_kernel<Vv10Variant::vv10, true><<<blocks, threads, 0, stream>>>(
          npoint, parameters.b, parameters.c, weights, density, density_gradient, omega, kappa,
          domega_drho, domega_dsigma, dkappa_drho, weighted_density, numerical_error);
    else
      local_scales_kernel<Vv10Variant::vv10, false><<<blocks, threads, 0, stream>>>(
          npoint, parameters.b, parameters.c, weights, density, density_gradient, omega, kappa,
          domega_drho, domega_dsigma, dkappa_drho, weighted_density, numerical_error);
  }
  runtime::cuda_resource_check(cudaGetLastError());

  // Build one stable device-resident partner list. Block counts are reduced in
  // block order and each warp scatters active lanes in increasing j order, so
  // every row preserves the historical ordered summation while skipping
  // density-screened/zero-factor partners entirely.
  count_active_partner_blocks_kernel<<<partner_blocks, partner_threads, 0, stream>>>(
      npoint, weighted_density, block_offsets);
  runtime::cuda_resource_check(cudaGetLastError());
  prefix_active_partner_blocks_kernel<<<1, 1, 0, stream>>>(partner_blocks, block_offsets,
                                                           active_count);
  runtime::cuda_resource_check(cudaGetLastError());
  scatter_active_partners_ordered_kernel<<<partner_blocks, partner_threads, 0, stream>>>(
      npoint, weighted_density, block_offsets, active_indices);
  runtime::cuda_resource_check(cudaGetLastError());

  // Compaction's block offsets are dead after scatter, and one slot always
  // exists. Borrow its first word for a predicate on this same stream. No new
  // allocation, retained state, or cross-invocation identity is introduced.
  int* bounds_rejected = nullptr;
  bool parallel_pairs = false;
  if (parameters.variant == Vv10Variant::vv10 && layout.features && layout.mask_zero_weight_rows &&
      npoint <= (std::uint64_t{1} << 32) && std::fabs(parameters.coefficient) <= 0x1p32) {
    parallel_pairs = prefer_parallel_pairs(npoint) &&
                     parallel_pair_outputs_disjoint(npoint, points_xyz, density, workspace,
                                                    layout.workspace_bytes, vrho, vsigma,
                                                    point_derivative, weight_derivative);
    bounds_rejected = reinterpret_cast<int*>(block_offsets);
    runtime::cuda_resource_check(cudaMemsetAsync(bounds_rejected, 0, sizeof(int), stream));
    admit_molecular_pair_domain_kernel<<<blocks, threads, 0, stream>>>(
        npoint, points_xyz, density, omega, kappa, domega_drho, domega_dsigma, dkappa_drho,
        weighted_density, bounds_rejected);
    runtime::cuda_resource_check(cudaGetLastError());
    if (cache_mismatch) {
      mark_cached_pair_outputs_kernel<<<1, 1, 0, stream>>>(bounds_rejected, cache_mismatch);
      runtime::cuda_resource_check(cudaGetLastError());
    }
  }

  const double beta = std::pow(3.0 / (parameters.b * parameters.b), 0.75) / 32.0;

  // Specialize the O(N^2) pair loop by scientific variant and requested
  // outputs. Resident rows launch as one flat 1D domain (with a finite
  // grid-limit fallback), avoiding logical-tile division/modulo and inactive
  // lanes while preserving each row's ordered j traversal and final reduction.
  if (parameters.variant == Vv10Variant::rvv10) {
    if (layout.features) {
      if (layout.geometry)
        launch_pair_rows<Vv10Variant::rvv10, true, true>(
            layout, stream, parameters.coefficient, points_xyz, density, omega, kappa, domega_drho,
            domega_dsigma, dkappa_drho, weighted_density, active_indices, active_count, beta,
            energy_terms, vrho, vsigma, point_derivative, weight_derivative, numerical_error,
            bounds_rejected, parallel_pairs, mixed_pair_arithmetic, arithmetic_work);
      else
        launch_pair_rows<Vv10Variant::rvv10, true, false>(
            layout, stream, parameters.coefficient, points_xyz, density, omega, kappa, domega_drho,
            domega_dsigma, dkappa_drho, weighted_density, active_indices, active_count, beta,
            energy_terms, vrho, vsigma, point_derivative, weight_derivative, numerical_error,
            bounds_rejected, parallel_pairs, mixed_pair_arithmetic, arithmetic_work);
    } else if (layout.geometry) {
      launch_pair_rows<Vv10Variant::rvv10, false, true>(
          layout, stream, parameters.coefficient, points_xyz, density, omega, kappa, domega_drho,
          domega_dsigma, dkappa_drho, weighted_density, active_indices, active_count, beta,
          energy_terms, vrho, vsigma, point_derivative, weight_derivative, numerical_error,
          bounds_rejected, parallel_pairs, mixed_pair_arithmetic, arithmetic_work);
    } else {
      launch_pair_rows<Vv10Variant::rvv10, false, false>(
          layout, stream, parameters.coefficient, points_xyz, density, omega, kappa, domega_drho,
          domega_dsigma, dkappa_drho, weighted_density, active_indices, active_count, beta,
          energy_terms, vrho, vsigma, point_derivative, weight_derivative, numerical_error,
          bounds_rejected, parallel_pairs, mixed_pair_arithmetic, arithmetic_work);
    }
  } else {
    if (layout.features) {
      if (layout.geometry)
        launch_pair_rows<Vv10Variant::vv10, true, true>(
            layout, stream, parameters.coefficient, points_xyz, density, omega, kappa, domega_drho,
            domega_dsigma, dkappa_drho, weighted_density, active_indices, active_count, beta,
            energy_terms, vrho, vsigma, point_derivative, weight_derivative, numerical_error,
            bounds_rejected, parallel_pairs, mixed_pair_arithmetic, arithmetic_work);
      else
        launch_pair_rows<Vv10Variant::vv10, true, false>(
            layout, stream, parameters.coefficient, points_xyz, density, omega, kappa, domega_drho,
            domega_dsigma, dkappa_drho, weighted_density, active_indices, active_count, beta,
            energy_terms, vrho, vsigma, point_derivative, weight_derivative, numerical_error,
            bounds_rejected, parallel_pairs, mixed_pair_arithmetic, arithmetic_work);
    } else if (layout.geometry) {
      launch_pair_rows<Vv10Variant::vv10, false, true>(
          layout, stream, parameters.coefficient, points_xyz, density, omega, kappa, domega_drho,
          domega_dsigma, dkappa_drho, weighted_density, active_indices, active_count, beta,
          energy_terms, vrho, vsigma, point_derivative, weight_derivative, numerical_error,
          bounds_rejected, parallel_pairs, mixed_pair_arithmetic, arithmetic_work);
    } else {
      launch_pair_rows<Vv10Variant::vv10, false, false>(
          layout, stream, parameters.coefficient, points_xyz, density, omega, kappa, domega_drho,
          domega_dsigma, dkappa_drho, weighted_density, active_indices, active_count, beta,
          energy_terms, vrho, vsigma, point_derivative, weight_derivative, numerical_error,
          bounds_rejected, parallel_pairs, mixed_pair_arithmetic, arithmetic_work);
    }
  }
  reduce_energy_ordered_kernel<<<1, kOrderedEnergyLoadThreads, 0, stream>>>(
      npoint, energy_terms, energy, numerical_error, bounds_rejected);
  runtime::cuda_resource_check(cudaGetLastError());
}

void execute_vv10_cuda(const double* points_xyz, const double* weights, const double* density,
                       const double* density_gradient, std::size_t npoint, std::size_t tile_points,
                       Vv10Parameters parameters, int device_id, double& energy, double* vrho,
                       double* vsigma, double* point_derivative, double* weight_derivative) {
  if ((point_derivative == nullptr) != (weight_derivative == nullptr))
    throw std::invalid_argument("nonlocal geometry outputs must be requested together");
  if ((vrho == nullptr) != (vsigma == nullptr))
    throw std::invalid_argument("nonlocal feature outputs must be requested together");
  const bool features = vrho != nullptr;
  const bool geometry = point_derivative != nullptr;
  const auto layout = vv10_cuda_device_layout(npoint, tile_points, features, geometry);
  const auto io_arrays = std::size_t{8} + (features ? 2u : 0u) + (geometry ? 4u : 0u);
  const auto io_doubles =
      runtime::size_mul(io_arrays, npoint, "VV10 CUDA resident I/O extent overflow");
  const auto workspace_doubles = layout.workspace_bytes / sizeof(double);
  const auto doubles = runtime::size_add(
      runtime::size_add(io_doubles, workspace_doubles, "VV10 CUDA arena extent overflow"),
      std::size_t{1}, "VV10 CUDA failure-slot extent overflow");

  int host_failed = 0;
  runtime::CudaDeviceScope device(device_id);
  runtime::OwnedCudaStream stream(device_id);
  runtime::OwnedCudaBuffer<double> arena(device_id, doubles, stream.get());
  double* cursor = arena.get();
  auto take = [&](std::size_t count) {
    double* out = cursor;
    cursor += count;
    return out;
  };
  double* d_points = take(3 * npoint);
  double* d_weights = take(npoint);
  double* d_density = take(npoint);
  double* d_gradient = take(3 * npoint);
  double* d_vrho = features ? take(npoint) : nullptr;
  double* d_vsigma = features ? take(npoint) : nullptr;
  double* d_point_derivative = geometry ? take(3 * npoint) : nullptr;
  double* d_weight_derivative = geometry ? take(npoint) : nullptr;
  double* workspace = take(workspace_doubles);
  int* failed = reinterpret_cast<int*>(take(1));
  if (cursor != arena.get() + doubles)
    throw std::logic_error("nonlocal CUDA arena layout mismatch");
  // The ordered reduction runs after every pair kernel, so this scalar may
  // safely reuse the first scratch double without extending the historical
  // provider-owned device bound.
  double* d_energy = workspace;

  const auto copy_h2d = [&](double* destination, const double* source, std::size_t count) {
    runtime::cuda_resource_check(cudaMemcpyAsync(destination, source, count * sizeof(double),
                                                 cudaMemcpyHostToDevice, stream.get()));
  };
  copy_h2d(d_points, points_xyz, 3 * npoint);
  copy_h2d(d_weights, weights, npoint);
  copy_h2d(d_density, density, npoint);
  copy_h2d(d_gradient, density_gradient, 3 * npoint);

  enqueue_vv10_cuda_device(layout, parameters, device_id, stream.get(), d_points, d_weights,
                           d_density, d_gradient, workspace, layout.workspace_bytes, d_energy,
                           d_vrho, d_vsigma, d_point_derivative, d_weight_derivative, failed);

  runtime::cuda_resource_check(
      cudaMemcpyAsync(&energy, d_energy, sizeof(double), cudaMemcpyDeviceToHost, stream.get()));
  if (vrho)
    runtime::cuda_resource_check(cudaMemcpyAsync(vrho, d_vrho, npoint * sizeof(double),
                                                 cudaMemcpyDeviceToHost, stream.get()));
  if (vsigma)
    runtime::cuda_resource_check(cudaMemcpyAsync(vsigma, d_vsigma, npoint * sizeof(double),
                                                 cudaMemcpyDeviceToHost, stream.get()));
  if (geometry) {
    runtime::cuda_resource_check(cudaMemcpyAsync(point_derivative, d_point_derivative,
                                                 3 * npoint * sizeof(double),
                                                 cudaMemcpyDeviceToHost, stream.get()));
    runtime::cuda_resource_check(cudaMemcpyAsync(weight_derivative, d_weight_derivative,
                                                 npoint * sizeof(double), cudaMemcpyDeviceToHost,
                                                 stream.get()));
  }
  runtime::cuda_resource_check(
      cudaMemcpyAsync(&host_failed, failed, sizeof(int), cudaMemcpyDeviceToHost, stream.get()));
  stream.synchronize();
  if (host_failed) throw std::overflow_error("nonfinite nonlocal CUDA result");
  if (!std::isfinite(energy)) throw std::overflow_error("nonfinite nonlocal CUDA energy");
}

}  // namespace generativeqc::dft::nlc
