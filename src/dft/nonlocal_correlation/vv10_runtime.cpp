#include "dft/nonlocal_correlation/vv10_runtime.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <limits>
#include <new>
#include <stdexcept>

#include "generated_nonlocal_pair_native.hpp"
#include "runtime/web_threads.hpp"

namespace generativeqc::dft::nlc {
namespace {

bool finite_positive(double value) { return std::isfinite(value) && value > 0.0; }

std::uint64_t checked_array_bytes(std::uint32_t points, std::uint64_t arrays) {
  constexpr std::uint64_t bytes = sizeof(double);
  const auto n = static_cast<std::uint64_t>(points);
  if (n > std::numeric_limits<std::uint64_t>::max() / arrays / bytes)
    throw std::overflow_error("VV10 workspace extent overflow");
  return arrays * bytes * n;
}

}  // namespace

Vv10ResourceUsage Vv10Plan::resource_usage(generativeqc_backend backend, std::uint32_t point_count,
                                           std::uint32_t tile_points, std::uint64_t maximum_bytes) {
  if ((backend != GENERATIVEQC_BACKEND_CPU_REFERENCE && backend != GENERATIVEQC_BACKEND_CUDA) ||
      !point_count || !tile_points || !maximum_bytes ||
      point_count > std::numeric_limits<std::uint32_t>::max() / 3u)
    throw std::invalid_argument("invalid VV10 resource shape");
  const auto n = static_cast<std::uint64_t>(point_count);
  const auto tile = static_cast<std::uint64_t>(std::min(tile_points, point_count));
  const auto host =
      checked_array_bytes(point_count, backend == GENERATIVEQC_BACKEND_CUDA ? 7u : 12u);
  std::uint64_t device = 0;
#if GENERATIVEQC_HAS_CUDA
  if (backend == GENERATIVEQC_BACKEND_CUDA) {
    // Full transactional CUDA execution retains fourteen I/O arrays plus the
    // exact resident pair workspace. Keep this accounting derived from the
    // same layout function so active-partner compaction cannot drift from
    // maximum_bytes admission.
    device = checked_array_bytes(point_count, 14u);
    const auto resident = static_cast<std::uint64_t>(
        vv10_cuda_device_layout(point_count, tile_points, true, true).workspace_bytes);
    if (resident > std::numeric_limits<std::uint64_t>::max() - device)
      throw std::overflow_error("VV10 CUDA resident workspace extent overflow");
    device += resident;
    if (device > std::numeric_limits<std::uint64_t>::max() - sizeof(double))
      throw std::overflow_error("VV10 CUDA failure-flag extent overflow");
    device += sizeof(double);
  }
#endif
  if (host > std::numeric_limits<std::uint64_t>::max() - device)
    throw std::overflow_error("VV10 total workspace extent overflow");
  const auto workspace = host + device;
  return Vv10ResourceUsage{workspace,   host,
                           device,      maximum_bytes,
                           n * n,       (n + tile - 1u) / tile,
                           point_count, static_cast<std::uint32_t>(tile)};
}

namespace {

using PairValues = generated::PairValues;

template <bool ComputeRadialDerivative>
PairValues pair_values(double r2, double omega_i, double omega_j, double kappa_i, double kappa_j,
                       Vv10Variant variant) {
  if (variant == Vv10Variant::rvv10)
    return generated::pair_values<Vv10Variant::rvv10, true, ComputeRadialDerivative>(
        r2, omega_i, omega_j, kappa_i, kappa_j);
  return generated::pair_values<Vv10Variant::vv10, true, ComputeRadialDerivative>(
      r2, omega_i, omega_j, kappa_i, kappa_j);
}

bool finite_pair(const PairValues& value) {
  return std::isfinite(value.phi) && std::isfinite(value.dphi_dr2) &&
         std::isfinite(value.dphi_domega) && std::isfinite(value.dphi_dkappa);
}

}  // namespace

std::unique_ptr<Vv10Plan> Vv10Plan::prepare(generativeqc_backend backend, int device_id,
                                            std::uint32_t point_count, std::uint32_t tile_points,
                                            Vv10Parameters parameters, std::uint64_t maximum_bytes,
                                            std::string& detail, generativeqc_status& status) {
  status = GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  detail.clear();
  if (backend != GENERATIVEQC_BACKEND_CPU_REFERENCE && backend != GENERATIVEQC_BACKEND_CUDA) {
    detail = "VV10 production pair execution requires CPU_REFERENCE or CUDA";
    status = GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
    return nullptr;
  }
#if !GENERATIVEQC_HAS_CUDA
  if (backend == GENERATIVEQC_BACKEND_CUDA) {
    detail = "VV10 CUDA lowerer is unavailable in this build";
    status = GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
    return nullptr;
  }
#endif
  if (backend == GENERATIVEQC_BACKEND_CUDA && device_id < 0) {
    detail = "VV10 CUDA execution requires a nonnegative device id";
    return nullptr;
  }
  if (!point_count || !tile_points) {
    detail = "VV10 plan requires nonzero point_count and tile_points";
    return nullptr;
  }
  if (point_count > std::numeric_limits<std::uint32_t>::max() / 3u) {
    detail = "VV10 point_count exceeds the public flattened-coordinate count domain";
    return nullptr;
  }
  if (parameters.variant != Vv10Variant::vv10 && parameters.variant != Vv10Variant::rvv10) {
    detail = "VV10 plan received an unsupported kernel variant";
    return nullptr;
  }
  if (!finite_positive(parameters.b) || !finite_positive(parameters.c) ||
      !finite_positive(parameters.coefficient)) {
    detail = "VV10 parameters b, C and coefficient must be finite and positive";
    return nullptr;
  }
  if (!maximum_bytes) {
    detail = "VV10 plan requires a positive maximum_bytes budget";
    return nullptr;
  }

  try {
    const auto resources = resource_usage(backend, point_count, tile_points, maximum_bytes);
    if (resources.workspace_bytes > maximum_bytes) {
      detail = "VV10 provider workspace exceeds maximum_bytes before execution";
      status = GENERATIVEQC_STATUS_OUT_OF_MEMORY;
      return nullptr;
    }
    auto plan = std::unique_ptr<Vv10Plan>(new Vv10Plan(backend, device_id, parameters, resources));
    if (backend == GENERATIVEQC_BACKEND_CPU_REFERENCE) {
      plan->omega_.resize(point_count);
      plan->kappa_.resize(point_count);
      plan->weighted_density_.resize(point_count);
      plan->domega_drho_.resize(point_count);
      plan->domega_dsigma_.resize(point_count);
      plan->dkappa_drho_.resize(point_count);
    }
    status = GENERATIVEQC_STATUS_SUCCESS;
    return plan;
  } catch (const std::bad_alloc&) {
    detail = "VV10 provider workspace allocation failed";
    status = GENERATIVEQC_STATUS_OUT_OF_MEMORY;
    return nullptr;
  } catch (const std::overflow_error& error) {
    detail = error.what();
    status = GENERATIVEQC_STATUS_OUT_OF_MEMORY;
    return nullptr;
  }
}

generativeqc_status Vv10Plan::execute(
    std::span<const double> coordinates, std::span<const double> weights,
    std::span<const double> density, std::span<const double> density_gradient, double& energy,
    std::span<double> vrho, std::span<double> vsigma, std::span<double> point_derivative,
    std::span<double> weight_derivative, std::string& detail, bool weighted_potential_only) {
  last_execution_pair_evaluations_ = 0;
  detail.clear();
  const auto n = static_cast<std::size_t>(resources_.point_count);
  if (coordinates.size() != 3 * n || weights.size() != n || density.size() != n ||
      density_gradient.size() != 3 * n) {
    detail = "VV10 fixed-grid input shape does not match the prepared point count";
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  const bool want_features = !vrho.empty() || !vsigma.empty();
  if (want_features && (vrho.size() != n || vsigma.size() != n)) {
    detail = "VV10 feature derivatives require matching vrho/vsigma output arrays";
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  const bool want_geometry = !point_derivative.empty() || !weight_derivative.empty();
  if (want_geometry && (point_derivative.size() != 3 * n || weight_derivative.size() != n)) {
    detail = "VV10 geometry derivatives require matching point/weight output arrays";
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  for (std::size_t i = 0; i < n; ++i) {
    if (!finite_positive(density[i]) || !std::isfinite(weights[i]) ||
        !std::isfinite(density_gradient[3 * i]) || !std::isfinite(density_gradient[3 * i + 1]) ||
        !std::isfinite(density_gradient[3 * i + 2]) || !std::isfinite(coordinates[3 * i]) ||
        !std::isfinite(coordinates[3 * i + 1]) || !std::isfinite(coordinates[3 * i + 2])) {
      detail = "VV10 fixed-grid inputs must be finite with strictly positive density";
      return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    }
  }

#if GENERATIVEQC_HAS_CUDA
  if (backend_ == GENERATIVEQC_BACKEND_CUDA) {
    try {
      execute_vv10_cuda(coordinates.data(), weights.data(), density.data(), density_gradient.data(),
                        n, resources_.tile_points, parameters_, device_id_, energy, vrho.data(),
                        vsigma.data(), want_geometry ? point_derivative.data() : nullptr,
                        want_geometry ? weight_derivative.data() : nullptr);
      return GENERATIVEQC_STATUS_SUCCESS;
    } catch (const std::bad_alloc&) {
      detail = "VV10 CUDA workspace allocation failed";
      return GENERATIVEQC_STATUS_OUT_OF_MEMORY;
    } catch (const std::overflow_error& error) {
      detail = error.what();
      return GENERATIVEQC_STATUS_NUMERICAL_FAILURE;
    } catch (const std::exception& error) {
      detail = error.what();
      return GENERATIVEQC_STATUS_CUDA_ERROR;
    }
  }
#endif

  const auto b = parameters_.b;
  const auto c = parameters_.c;
  const auto coefficient = parameters_.coefficient;
  const auto beta = std::pow(3.0 / (b * b), 0.75) / 32.0;
  if (!std::isfinite(beta)) {
    detail = "VV10 beta is nonfinite";
    return GENERATIVEQC_STATUS_NUMERICAL_FAILURE;
  }

  // Skip only exact-zero quadrature work in the molecular weighted-potential
  // consumer. Preserve raw zero-weight derivatives and all geometry consumers.
  // The envelope ensures even omitted pair arithmetic and zero-row reductions
  // would be finite; outside it, keep the original dense failure behavior.
  // With |xyz| <= 1e6 and scales in [1e-12, 1e12], r^2 <= 1.2e13,
  // |phi| < 1e36, and |dphi/domega| < 1.4e61. The remaining bounds,
  // including the admitted uint32 point count, keep every sum below 1e120.
  bool mask_zero_weights = weighted_potential_only && want_features && !want_geometry &&
                           parameters_.variant == Vv10Variant::vv10 && coefficient <= 1e6 &&
                           beta <= 1e24;
  std::uint64_t active_weights = 0;
  for (std::size_t i = 0; i < n; ++i) {
    const auto rho = density[i];
    const auto x = density_gradient[3 * i];
    const auto y = density_gradient[3 * i + 1];
    const auto z = density_gradient[3 * i + 2];
    const auto sigma = x * x + y * y + z * z;
    const auto local = want_features ? generated::local_scales_cpu<true>(rho, sigma, b, c)
                                     : generated::local_scales_cpu<false>(rho, sigma, b, c);
    const auto omega = local.omega;
    const auto kappa = local.kappa;
    const auto domega_drho = local.domega_drho;
    const auto domega_dsigma = local.domega_dsigma;
    const auto dkappa_drho = local.dkappa_drho;
    if (!finite_positive(omega) || !finite_positive(kappa) || !std::isfinite(domega_drho) ||
        !std::isfinite(domega_dsigma) || !std::isfinite(dkappa_drho)) {
      detail = "VV10 local scales are nonfinite";
      return GENERATIVEQC_STATUS_NUMERICAL_FAILURE;
    }
    omega_[i] = omega;
    kappa_[i] = kappa;
    weighted_density_[i] = weights[i] * rho;
    domega_drho_[i] = domega_drho;
    domega_dsigma_[i] = domega_dsigma;
    dkappa_drho_[i] = dkappa_drho;
    if (mask_zero_weights) {
      mask_zero_weights = std::abs(coordinates[3 * i]) <= 1e6 &&
                          std::abs(coordinates[3 * i + 1]) <= 1e6 &&
                          std::abs(coordinates[3 * i + 2]) <= 1e6 && rho <= 1e6 && omega >= 1e-12 &&
                          omega <= 1e12 && kappa >= 1e-12 && kappa <= 1e12 &&
                          std::abs(domega_drho) <= 1e24 && std::abs(domega_dsigma) <= 1e24 &&
                          std::abs(dkappa_drho) <= 1e24 && std::abs(weighted_density_[i]) <= 1e12;
      if (weights[i] != 0.0) ++active_weights;
    }
  }

  double total_energy = 0.0;
  const auto tile = static_cast<std::size_t>(resources_.tile_points);
  const auto execute_pairs = [&]<bool MaskZeroWeights>() {
    const auto eval_row = [&](std::size_t i, double& row_energy) -> bool {
      if (MaskZeroWeights && weights[i] == 0.0) {
        vrho[i] = vsigma[i] = 0.0;
        row_energy = 0.0;
        return true;
      }
      double sum_phi = 0.0;
      double sum_rho = 0.0;
      double sum_sigma = 0.0;
      std::array<double, 3> coordinate_sum{};
      for (std::size_t begin = 0; begin < n; begin += tile) {
        const auto end = std::min(begin + tile, n);
        for (std::size_t j = begin; j < end; ++j) {
          // Check the weight, not its density product: a nonzero signed weight
          // can underflow in weighted_density_ and still owns feature outputs.
          if (MaskZeroWeights && weights[j] == 0.0) continue;
          const auto dx = coordinates[3 * i] - coordinates[3 * j];
          const auto dy = coordinates[3 * i + 1] - coordinates[3 * j + 1];
          const auto dz = coordinates[3 * i + 2] - coordinates[3 * j + 2];
          const auto r2 = dx * dx + dy * dy + dz * dz;
          // The admitted weighted E/V consumer never reads dphi_dr2. The same
          // envelope proves the omitted legacy arithmetic finite: |phi| < 1e36,
          // logarithmic <= 3e24, so |dphi_dr2| < 3e60. Outside that envelope,
          // retain all legacy pair work and failure checks, even without geometry.
          const auto pair = pair_values<!MaskZeroWeights>(
              r2, omega_[i], omega_[j], kappa_[i], kappa_[j],
              MaskZeroWeights ? Vv10Variant::vv10 : parameters_.variant);
          if (!finite_pair(pair)) return false;
          const auto partner = weighted_density_[j];
          sum_phi += partner * pair.phi;
          if (MaskZeroWeights || want_features) {
            double dphi_drho{}, dphi_dsigma{};
            generated::pair_feature_values(pair.dphi_domega, pair.dphi_dkappa, domega_drho_[i],
                                           domega_dsigma_[i], dkappa_drho_[i], dphi_drho,
                                           dphi_dsigma);
            sum_rho += partner * dphi_drho;
            sum_sigma += partner * dphi_dsigma;
          }
          if (!MaskZeroWeights && want_geometry) {
            const auto factor = 2.0 * partner * pair.dphi_dr2;
            coordinate_sum[0] += factor * dx;
            coordinate_sum[1] += factor * dy;
            coordinate_sum[2] += factor * dz;
          }
        }
      }
      row_energy = weighted_density_[i] * (beta + 0.5 * sum_phi);
      if (MaskZeroWeights || want_features) {
        generated::row_sum_values(sum_phi, sum_rho, sum_sigma, density[i], beta, coefficient,
                                  vrho[i], vsigma[i]);
      }
      if (!MaskZeroWeights && want_geometry) {
        const auto prefactor = coefficient * weighted_density_[i];
        point_derivative[3 * i] = prefactor * coordinate_sum[0];
        point_derivative[3 * i + 1] = prefactor * coordinate_sum[1];
        point_derivative[3 * i + 2] = prefactor * coordinate_sum[2];
        generated::weight_feature_value(sum_phi, density[i], beta, coefficient,
                                        weight_derivative[i]);
      }
      return true;
    };

#if GENERATIVEQC_HAS_HOST_THREAD_POOL
    const unsigned n_threads = runtime::web_threads::worker_count(n);
    if (n_threads > 1U && n >= 64) {
      std::atomic<bool> failed{false};
      std::vector<double> partial_energy(n_threads, 0.0);
      runtime::web_threads::run_parallel(n_threads, [&](unsigned tid, unsigned num_workers) {
        const std::size_t row_begin = (n * tid) / num_workers;
        const std::size_t row_end = (n * (tid + 1U)) / num_workers;
        double local_energy = 0.0;
        for (std::size_t i = row_begin; i < row_end; ++i) {
          if (failed.load(std::memory_order_relaxed)) return;
          double row_energy = 0.0;
          if (!eval_row(i, row_energy)) {
            failed.store(true, std::memory_order_relaxed);
            return;
          }
          local_energy += row_energy;
        }
        partial_energy[tid] = local_energy;
      });
      if (failed.load(std::memory_order_relaxed)) {
        detail = "VV10 pair kernel produced a nonfinite value";
        return GENERATIVEQC_STATUS_NUMERICAL_FAILURE;
      }
      for (double chunk : partial_energy) total_energy += chunk;
      return GENERATIVEQC_STATUS_SUCCESS;
    }
#endif
    for (std::size_t i = 0; i < n; ++i) {
      double row_energy = 0.0;
      if (!eval_row(i, row_energy)) {
        detail = "VV10 pair kernel produced a nonfinite value";
        return GENERATIVEQC_STATUS_NUMERICAL_FAILURE;
      }
      total_energy += row_energy;
    }
    return GENERATIVEQC_STATUS_SUCCESS;
  };
  const auto pair_status = mask_zero_weights ? execute_pairs.template operator()<true>()
                                             : execute_pairs.template operator()<false>();
  if (pair_status != GENERATIVEQC_STATUS_SUCCESS) return pair_status;
  energy = coefficient * total_energy;
  if (!std::isfinite(energy) ||
      (want_features &&
       (!std::all_of(vrho.begin(), vrho.end(), [](double x) { return std::isfinite(x); }) ||
        !std::all_of(vsigma.begin(), vsigma.end(), [](double x) { return std::isfinite(x); }))) ||
      (want_geometry && (!std::all_of(point_derivative.begin(), point_derivative.end(),
                                      [](double x) { return std::isfinite(x); }) ||
                         !std::all_of(weight_derivative.begin(), weight_derivative.end(),
                                      [](double x) { return std::isfinite(x); })))) {
    detail = "VV10 execution produced nonfinite output";
    return GENERATIVEQC_STATUS_NUMERICAL_FAILURE;
  }
  last_execution_pair_evaluations_ =
      mask_zero_weights ? active_weights * active_weights : resources_.pair_evaluations;
  return GENERATIVEQC_STATUS_SUCCESS;
}

}  // namespace generativeqc::dft::nlc
