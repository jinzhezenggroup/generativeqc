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
                        n, resources_.tile_points, parameters_, device_id_, energy,
                        want_features ? vrho.data() : nullptr,
                        want_features ? vsigma.data() : nullptr,
                        want_geometry ? point_derivative.data() : nullptr,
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

  // Linear preflight for the admitted VV10 finite-denominator envelope.
  // With |xyz| <= 1e6 and scales in [1e-12, 1e12], r^2 <= 1.2e13,
  // g_i = omega_i * r^2 + kappa_i in [1e-12, 1.3e25], |phi| < 1e36,
  // |dphi/domega| < 1.4e61, and |dphi/dr2| < 3e60. Every pair and sum
  // stays strictly finite below 1e120, discharging per-pair checks and
  // allowing branchless SoA SIMD execution through the generated
  // `pair_values_vv10_admitted` and `row_feature_values` kernels.
  // Zero-weight row skipping remains restricted to the molecular
  // weighted-potential consumer (`mask_zero_weights`).
  bool admitted_vv10 =
      parameters_.variant == Vv10Variant::vv10 && coefficient <= 1e6 && beta <= 1e24;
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
    if (admitted_vv10) {
      admitted_vv10 = std::abs(coordinates[3 * i]) <= 1e6 &&
                      std::abs(coordinates[3 * i + 1]) <= 1e6 &&
                      std::abs(coordinates[3 * i + 2]) <= 1e6 && rho <= 1e6 && omega >= 1e-12 &&
                      omega <= 1e12 && kappa >= 1e-12 && kappa <= 1e12 &&
                      std::abs(domega_drho) <= 1e24 && std::abs(domega_dsigma) <= 1e24 &&
                      std::abs(dkappa_drho) <= 1e24 && std::abs(weighted_density_[i]) <= 1e12;
      if (weights[i] != 0.0) ++active_weights;
    }
  }
  const bool mask_zero_weights =
      admitted_vv10 && weighted_potential_only && want_features && !want_geometry;

  double total_energy = 0.0;
  const auto tile = static_cast<std::size_t>(resources_.tile_points);

  // Fast SIMD-friendly admitted VV10 path: packs L1-resident stack SoA partner
  // tiles (zero extra heap allocation) shared across a block of 8 rows, keeping
  // each inner `m` loop single-row so accumulators stay in registers without
  // spills while calling generated `pair_values_vv10_admitted` and hoisting
  // `row_feature_values` out of the O(N^2) loop.
  const auto execute_admitted_vv10 =
      [&]<bool MaskZeroWeights, bool WantFeatures, bool WantGeometry>() {
        constexpr std::size_t kRowBlock = 8;
        constexpr std::size_t kPartnerTile = 256;
        const auto eval_range = [&](std::size_t row_begin, std::size_t row_end,
                                    double& local_energy) {
          alignas(64) double tx[kPartnerTile];
          alignas(64) double ty[kPartnerTile];
          alignas(64) double tz[kPartnerTile];
          alignas(64) double to[kPartnerTile];
          alignas(64) double tk[kPartnerTile];
          alignas(64) double td[kPartnerTile];

          std::size_t rows[kRowBlock];
          std::size_t r = row_begin;
          while (r < row_end) {
            std::size_t rc = 0;
            while (r < row_end && rc < kRowBlock) {
              if constexpr (MaskZeroWeights) {
                if (weights[r] == 0.0) {
                  vrho[r] = vsigma[r] = 0.0;
                  ++r;
                  continue;
                }
              }
              rows[rc++] = r++;
            }
            if (rc == 0) break;

            double xi[kRowBlock]{}, yi[kRowBlock]{}, zi[kRowBlock]{};
            double wi[kRowBlock]{}, ki[kRowBlock]{};
            double sphi[kRowBlock]{}, somega[kRowBlock]{}, skappa[kRowBlock]{};
            double cx[kRowBlock]{}, cy[kRowBlock]{}, cz[kRowBlock]{};
            for (std::size_t b = 0; b < rc; ++b) {
              const auto i = rows[b];
              xi[b] = coordinates[3 * i];
              yi[b] = coordinates[3 * i + 1];
              zi[b] = coordinates[3 * i + 2];
              wi[b] = omega_[i];
              ki[b] = kappa_[i];
            }

            for (std::size_t begin = 0; begin < n; begin += kPartnerTile) {
              const auto end = std::min(begin + kPartnerTile, n);
              std::size_t count = 0;
              for (std::size_t j = begin; j < end; ++j) {
                // In the admitted envelope every pair value is strictly finite, so
                // partners with exact-zero weighted density contribute exact zero.
                if (weighted_density_[j] == 0.0) continue;
                tx[count] = coordinates[3 * j];
                ty[count] = coordinates[3 * j + 1];
                tz[count] = coordinates[3 * j + 2];
                to[count] = omega_[j];
                tk[count] = kappa_[j];
                td[count] = weighted_density_[j];
                ++count;
              }
              if (count == 0) continue;

              for (std::size_t b = 0; b < rc; ++b) {
                double pb = 0.0, wb = 0.0, kb = 0.0, xb = 0.0, yb = 0.0, zb = 0.0;
                const double xib = xi[b], yib = yi[b], zib = zi[b], wib = wi[b], kib = ki[b];
                for (std::size_t m = 0; m < count; ++m) {
                  const double dx = xib - tx[m], dy = yib - ty[m], dz = zib - tz[m];
                  const double pj = td[m];
                  const auto pv = generated::pair_values_vv10_admitted<WantGeometry>(
                      dx * dx + dy * dy + dz * dz, wib, to[m], kib, tk[m]);
                  pb += pj * pv.phi;
                  if constexpr (WantFeatures) {
                    wb += pj * pv.dphi_domega;
                    kb += pj * pv.dphi_dkappa;
                  }
                  if constexpr (WantGeometry) {
                    const double f = 2.0 * pj * pv.dphi_dr2;
                    xb += f * dx;
                    yb += f * dy;
                    zb += f * dz;
                  }
                }
                sphi[b] += pb;
                if constexpr (WantFeatures) {
                  somega[b] += wb;
                  skappa[b] += kb;
                }
                if constexpr (WantGeometry) {
                  cx[b] += xb;
                  cy[b] += yb;
                  cz[b] += zb;
                }
              }
            }

            for (std::size_t b = 0; b < rc; ++b) {
              const auto i = rows[b];
              local_energy += weighted_density_[i] * (beta + 0.5 * sphi[b]);
              if constexpr (WantFeatures) {
                generated::row_feature_values(sphi[b], somega[b], skappa[b], density[i],
                                              domega_drho_[i], domega_dsigma_[i], dkappa_drho_[i],
                                              beta, coefficient, vrho[i], vsigma[i]);
              }
              if constexpr (WantGeometry) {
                const auto prefactor = coefficient * weighted_density_[i];
                point_derivative[3 * i] = prefactor * cx[b];
                point_derivative[3 * i + 1] = prefactor * cy[b];
                point_derivative[3 * i + 2] = prefactor * cz[b];
                generated::weight_feature_value(sphi[b], density[i], beta, coefficient,
                                                weight_derivative[i]);
              }
            }
          }
        };

#if GENERATIVEQC_HAS_HOST_THREAD_POOL
        const unsigned n_threads = runtime::web_threads::worker_count(n);
        if (n_threads > 1U && n >= 64) {
          std::vector<double> partial_energy(n_threads, 0.0);
          runtime::web_threads::run_parallel(n_threads, [&](unsigned tid, unsigned num_workers) {
            const std::size_t row_begin = (n * tid) / num_workers;
            const std::size_t row_end = (n * (tid + 1U)) / num_workers;
            double local_energy = 0.0;
            eval_range(row_begin, row_end, local_energy);
            partial_energy[tid] = local_energy;
          });
          for (double chunk : partial_energy) total_energy += chunk;
          return GENERATIVEQC_STATUS_SUCCESS;
        }
#endif
        eval_range(0, n, total_energy);
        return GENERATIVEQC_STATUS_SUCCESS;
      };

  // General fallback for rVV10 or inputs outside the admitted VV10 finite envelope.
  const auto execute_general_pairs = [&]() {
    const auto eval_row = [&](std::size_t i, double& row_energy) -> bool {
      double sum_phi = 0.0;
      double sum_rho = 0.0;
      double sum_sigma = 0.0;
      std::array<double, 3> coordinate_sum{};
      for (std::size_t begin = 0; begin < n; begin += tile) {
        const auto end = std::min(begin + tile, n);
        for (std::size_t j = begin; j < end; ++j) {
          const auto dx = coordinates[3 * i] - coordinates[3 * j];
          const auto dy = coordinates[3 * i + 1] - coordinates[3 * j + 1];
          const auto dz = coordinates[3 * i + 2] - coordinates[3 * j + 2];
          const auto r2 = dx * dx + dy * dy + dz * dz;
          const auto pair = pair_values<true>(r2, omega_[i], omega_[j], kappa_[i], kappa_[j],
                                              parameters_.variant);
          if (!finite_pair(pair)) return false;
          const auto partner = weighted_density_[j];
          sum_phi += partner * pair.phi;
          if (want_features) {
            double dphi_drho{}, dphi_dsigma{};
            generated::pair_feature_values(pair.dphi_domega, pair.dphi_dkappa, domega_drho_[i],
                                           domega_dsigma_[i], dkappa_drho_[i], dphi_drho,
                                           dphi_dsigma);
            sum_rho += partner * dphi_drho;
            sum_sigma += partner * dphi_dsigma;
          }
          if (want_geometry) {
            const auto factor = 2.0 * partner * pair.dphi_dr2;
            coordinate_sum[0] += factor * dx;
            coordinate_sum[1] += factor * dy;
            coordinate_sum[2] += factor * dz;
          }
        }
      }
      row_energy = weighted_density_[i] * (beta + 0.5 * sum_phi);
      if (want_features) {
        generated::row_sum_values(sum_phi, sum_rho, sum_sigma, density[i], beta, coefficient,
                                  vrho[i], vsigma[i]);
      }
      if (want_geometry) {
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

  generativeqc_status pair_status = GENERATIVEQC_STATUS_SUCCESS;
  if (!admitted_vv10) {
    pair_status = execute_general_pairs();
  } else if (mask_zero_weights) {
    pair_status = execute_admitted_vv10.template operator()<true, true, false>();
  } else if (want_features && want_geometry) {
    pair_status = execute_admitted_vv10.template operator()<false, true, true>();
  } else if (want_features) {
    pair_status = execute_admitted_vv10.template operator()<false, true, false>();
  } else if (want_geometry) {
    pair_status = execute_admitted_vv10.template operator()<false, false, true>();
  } else {
    pair_status = execute_admitted_vv10.template operator()<false, false, false>();
  }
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

namespace {

/** First-order forward-mode dual number for exact VV10/rVV10 pair JVP. */
struct Dual {
  double v{};
  double d{};
};

inline Dual operator+(Dual a, Dual b) noexcept { return {a.v + b.v, a.d + b.d}; }
inline Dual operator-(Dual a, Dual b) noexcept { return {a.v - b.v, a.d - b.d}; }
inline Dual operator-(Dual a) noexcept { return {-a.v, -a.d}; }
inline Dual operator*(Dual a, Dual b) noexcept { return {a.v * b.v, a.v * b.d + a.d * b.v}; }
inline Dual operator*(double s, Dual a) noexcept { return {s * a.v, s * a.d}; }
inline Dual operator*(Dual a, double s) noexcept { return {a.v * s, a.d * s}; }
inline Dual operator/(Dual a, Dual b) noexcept {
  const double inv = 1.0 / b.v;
  return {a.v * inv, (a.d * b.v - a.v * b.d) * (inv * inv)};
}
inline Dual dual_inv(Dual a) noexcept {
  const double inv = 1.0 / a.v;
  return {inv, -a.d * (inv * inv)};
}
inline Dual dual_sqrt(Dual a) noexcept {
  const double s = std::sqrt(a.v);
  return {s, a.d / (2.0 * s)};
}
inline Dual dual_pow(Dual a, double p) noexcept {
  const double val = std::pow(a.v, p);
  return {val, (p * val / a.v) * a.d};
}
inline bool finite_dual(Dual a) noexcept { return std::isfinite(a.v) && std::isfinite(a.d); }

}  // namespace

generativeqc_status execute_vv10_second_order_cpu(
    Vv10Parameters parameters, std::size_t point_count, std::span<const double> fields,
    std::span<const double> direction, std::size_t budget_bytes, double& energy,
    std::span<double> base_partials, std::span<double> directional_partials, std::string& detail) {
  detail.clear();
  constexpr std::size_t kFields = 9;
  if (parameters.variant != Vv10Variant::vv10 && parameters.variant != Vv10Variant::rvv10) {
    detail = "unsupported VV10/rVV10 second-order variant";
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  if (!finite_positive(parameters.b) || !finite_positive(parameters.c) ||
      !std::isfinite(parameters.coefficient)) {
    detail = "VV10/rVV10 parameters must be finite with positive b and c";
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  if (point_count > std::numeric_limits<std::size_t>::max() / kFields) {
    detail = "VV10/rVV10 second-order point count overflow";
    return GENERATIVEQC_STATUS_OUT_OF_MEMORY;
  }
  const std::size_t total_elements = kFields * point_count;
  if (fields.size() != total_elements || direction.size() != total_elements ||
      base_partials.size() != total_elements || directional_partials.size() != total_elements) {
    detail = "VV10/rVV10 second-order array shape mismatch";
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  if (point_count == 0) {
    energy = 0.0;
    return GENERATIVEQC_STATUS_SUCCESS;
  }

  // O(N) precomputed local dual arrays (16 Duals = 32 doubles per active point).
  constexpr std::size_t kDoublesPerPoint = 32;
  if (point_count > std::numeric_limits<std::size_t>::max() / (kDoublesPerPoint * sizeof(double))) {
    detail = "VV10/rVV10 second-order workspace size overflow";
    return GENERATIVEQC_STATUS_OUT_OF_MEMORY;
  }
  const std::size_t workspace_bytes = point_count * kDoublesPerPoint * sizeof(double);
  if (workspace_bytes > budget_bytes) {
    detail = "VV10/rVV10 second-order workspace exceeds grid_budget_bytes";
    return GENERATIVEQC_STATUS_OUT_OF_MEMORY;
  }

  constexpr double kPi = 3.141592653589793238462643383279502884;
  constexpr double kFourPiOverThree = (4.0 * kPi) / 3.0;
  constexpr double kNinePi = 9.0 * kPi;
  const double b = parameters.b;
  const double c = parameters.c;
  const double factor = parameters.coefficient;
  const double beta = std::pow(3.0 / (b * b), 0.75) / 32.0;
  const double kappa_pref = 1.5 * kPi * b;
  if (!std::isfinite(beta)) {
    detail = "VV10/rVV10 beta is nonfinite";
    return GENERATIVEQC_STATUS_NUMERICAL_FAILURE;
  }

  for (std::size_t idx = 0; idx < total_elements; ++idx) {
    if (!std::isfinite(fields[idx]) || !std::isfinite(direction[idx])) {
      detail = "VV10/rVV10 second-order inputs must be finite";
      return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    }
  }

  std::vector<Dual> m_arr, omega_arr, kappa_arr, domega_drho_arr, domega_dsigma_arr,
      dkappa_drho_arr, u_arr, k32_arr;
  try {
    m_arr.resize(point_count);
    omega_arr.resize(point_count);
    kappa_arr.resize(point_count);
    domega_drho_arr.resize(point_count);
    domega_dsigma_arr.resize(point_count);
    dkappa_drho_arr.resize(point_count);
    if (parameters.variant == Vv10Variant::rvv10) {
      u_arr.resize(point_count);
      k32_arr.resize(point_count);
    }
  } catch (const std::bad_alloc&) {
    detail = "VV10/rVV10 second-order workspace allocation failed";
    return GENERATIVEQC_STATUS_OUT_OF_MEMORY;
  }

  const auto f_at = [&](std::size_t row, std::size_t i) -> Dual {
    return {fields[row * point_count + i], direction[row * point_count + i]};
  };

  for (std::size_t i = 0; i < point_count; ++i) {
    const Dual rho = f_at(0, i);
    if (!(rho.v > 0.0)) {
      detail = "VV10/rVV10 second-order active points require strictly positive density";
      return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    }
    const Dual gx = f_at(1, i);
    const Dual gy = f_at(2, i);
    const Dual gz = f_at(3, i);
    const Dual w = f_at(5, i);
    const Dual sigma = gx * gx + gy * gy + gz * gz;
    const Dual rho2 = rho * rho;
    const Dual rho4 = rho2 * rho2;
    const Dual inv_rho4 = dual_inv(rho4);
    const Dual inv_rho5 = inv_rho4 * dual_inv(rho);
    const Dual arg = c * (sigma * sigma) * inv_rho4 + kFourPiOverThree * rho;
    if (!(arg.v > 0.0) || !finite_dual(arg)) {
      detail = "VV10/rVV10 local frequency argument is nonpositive or nonfinite";
      return GENERATIVEQC_STATUS_NUMERICAL_FAILURE;
    }
    const Dual omega = dual_sqrt(arg);
    const Dual inv_omega = dual_inv(omega);
    const Dual domega_drho =
        ((-4.0 * c) * (sigma * sigma) * inv_rho5 + Dual{kFourPiOverThree, 0.0}) * (0.5 * inv_omega);
    const Dual domega_dsigma = (c * sigma) * inv_rho4 * inv_omega;
    const Dual kappa = kappa_pref * dual_pow(rho * (1.0 / kNinePi), 1.0 / 6.0);
    const Dual dkappa_drho = kappa * dual_inv(6.0 * rho);
    if (!finite_dual(omega) || !finite_dual(kappa) || !(omega.v > 0.0) || !(kappa.v > 0.0) ||
        !finite_dual(domega_drho) || !finite_dual(domega_dsigma) || !finite_dual(dkappa_drho)) {
      detail = "VV10/rVV10 local scale derivatives are nonfinite";
      return GENERATIVEQC_STATUS_NUMERICAL_FAILURE;
    }
    m_arr[i] = w * rho;
    omega_arr[i] = omega;
    kappa_arr[i] = kappa;
    domega_drho_arr[i] = domega_drho;
    domega_dsigma_arr[i] = domega_dsigma;
    dkappa_drho_arr[i] = dkappa_drho;
    if (parameters.variant == Vv10Variant::rvv10) {
      u_arr[i] = omega * dual_inv(kappa);
      k32_arr[i] = kappa * dual_sqrt(kappa);
      if (!finite_dual(u_arr[i]) || !finite_dual(k32_arr[i])) {
        detail = "rVV10 preconditioned local scales are nonfinite";
        return GENERATIVEQC_STATUS_NUMERICAL_FAILURE;
      }
    }
  }

  std::vector<double> staged_base, staged_delta;
  try {
    staged_base.assign(total_elements, 0.0);
    staged_delta.assign(total_elements, 0.0);
  } catch (const std::bad_alloc&) {
    detail = "VV10/rVV10 second-order output staging allocation failed";
    return GENERATIVEQC_STATUS_OUT_OF_MEMORY;
  }

  const bool is_rvv10 = parameters.variant == Vv10Variant::rvv10;
  const auto eval_row = [&](std::size_t i, double& row_energy) -> bool {
    const Dual rho_i = f_at(0, i);
    const Dual gx_i = f_at(1, i);
    const Dual gy_i = f_at(2, i);
    const Dual gz_i = f_at(3, i);
    const Dual w_i = f_at(5, i);
    const Dual xi = f_at(6, i);
    const Dual yi = f_at(7, i);
    const Dual zi = f_at(8, i);
    const Dual m_i = m_arr[i];
    const Dual omega_i = omega_arr[i];
    const Dual kappa_i = kappa_arr[i];

    Dual sum_phi{};
    Dual sum_omega{};
    Dual sum_kappa{};
    Dual sum_rx{};
    Dual sum_ry{};
    Dual sum_rz{};

    if (!is_rvv10) {
      for (std::size_t j = 0; j < point_count; ++j) {
        const Dual dx = xi - f_at(6, j);
        const Dual dy = yi - f_at(7, j);
        const Dual dz = zi - f_at(8, j);
        const Dual r2 = dx * dx + dy * dy + dz * dz;
        const Dual g1 = omega_i * r2 + kappa_i;
        const Dual g2 = omega_arr[j] * r2 + kappa_arr[j];
        const Dual g12 = g1 + g2;
        const Dual inv_g1 = dual_inv(g1);
        const Dual inv_g2 = dual_inv(g2);
        const Dual inv_g12 = dual_inv(g12);
        const Dual phi = -1.5 * (inv_g1 * inv_g2 * inv_g12);
        const Dual dphi_dg1 = -phi * (inv_g1 + inv_g12);
        const Dual dphi_dg2 = -phi * (inv_g2 + inv_g12);
        const Dual dphi_dr2 = omega_i * dphi_dg1 + omega_arr[j] * dphi_dg2;
        const Dual mj = m_arr[j];
        const Dual mj_dg1 = mj * dphi_dg1;
        sum_phi = sum_phi + mj * phi;
        sum_omega = sum_omega + mj_dg1 * r2;
        sum_kappa = sum_kappa + mj_dg1;
        const Dual rcoeff = (2.0 * mj) * dphi_dr2;
        sum_rx = sum_rx + rcoeff * dx;
        sum_ry = sum_ry + rcoeff * dy;
        sum_rz = sum_rz + rcoeff * dz;
      }
    } else {
      const Dual u_i = u_arr[i];
      const Dual inv_k32_i = dual_inv(k32_arr[i]);
      const Dual inv_kappa_i = dual_inv(kappa_i);
      for (std::size_t j = 0; j < point_count; ++j) {
        const Dual dx = xi - f_at(6, j);
        const Dual dy = yi - f_at(7, j);
        const Dual dz = zi - f_at(8, j);
        const Dual r2 = dx * dx + dy * dy + dz * dz;
        const Dual u_j = u_arr[j];
        const Dual g1 = u_i * r2 + Dual{1.0, 0.0};
        const Dual g2 = u_j * r2 + Dual{1.0, 0.0};
        const Dual g12 = g1 + g2;
        const Dual inv_g1 = dual_inv(g1);
        const Dual inv_g2 = dual_inv(g2);
        const Dual inv_g12 = dual_inv(g12);
        const Dual inv_k32_j = dual_inv(k32_arr[j]);
        const Dual phi = -1.5 * (inv_k32_i * inv_k32_j * inv_g1 * inv_g2 * inv_g12);
        const Dual dphi_dg1 = -phi * (inv_g1 + inv_g12);
        const Dual dphi_dg2 = -phi * (inv_g2 + inv_g12);
        const Dual dphi_dui = r2 * dphi_dg1;
        const Dual dphi_domega = dphi_dui * inv_kappa_i;
        const Dual dphi_dkappa = -(inv_kappa_i * (1.5 * phi + u_i * dphi_dui));
        const Dual dphi_dr2 = u_i * dphi_dg1 + u_j * dphi_dg2;
        const Dual mj = m_arr[j];
        sum_phi = sum_phi + mj * phi;
        sum_omega = sum_omega + mj * dphi_domega;
        sum_kappa = sum_kappa + mj * dphi_dkappa;
        const Dual rcoeff = (2.0 * mj) * dphi_dr2;
        sum_rx = sum_rx + rcoeff * dx;
        sum_ry = sum_ry + rcoeff * dy;
        sum_rz = sum_rz + rcoeff * dz;
      }
    }

    if (!finite_dual(sum_phi) || !finite_dual(sum_omega) || !finite_dual(sum_kappa) ||
        !finite_dual(sum_rx) || !finite_dual(sum_ry) || !finite_dual(sum_rz))
      return false;

    const Dual d_rho =
        factor * (w_i * (sum_phi + Dual{beta, 0.0}) +
                  m_i * (domega_drho_arr[i] * sum_omega + dkappa_drho_arr[i] * sum_kappa));
    const Dual g_coeff = (2.0 * factor) * m_i * domega_dsigma_arr[i] * sum_omega;
    const Dual d_gx = g_coeff * gx_i;
    const Dual d_gy = g_coeff * gy_i;
    const Dual d_gz = g_coeff * gz_i;
    const Dual d_w = factor * rho_i * (sum_phi + Dual{beta, 0.0});
    const Dual d_x = (factor * m_i) * sum_rx;
    const Dual d_y = (factor * m_i) * sum_ry;
    const Dual d_z = (factor * m_i) * sum_rz;

    const std::array<Dual, kFields> out{d_rho, d_gx, d_gy, d_gz, Dual{0.0, 0.0},
                                        d_w,   d_x,  d_y,  d_z};
    for (std::size_t row = 0; row < kFields; ++row) {
      if (!finite_dual(out[row])) return false;
      staged_base[row * point_count + i] = out[row].v;
      staged_delta[row * point_count + i] = out[row].d;
    }
    row_energy = factor * m_i.v * (0.5 * sum_phi.v + beta);
    return std::isfinite(row_energy);
  };

  double total_energy = 0.0;
#if GENERATIVEQC_HAS_HOST_THREAD_POOL
  const unsigned n_threads =
      point_count >= 32 ? runtime::web_threads::worker_count(point_count) : 1U;
  if (n_threads > 1U) {
    std::atomic<bool> failed{false};
    std::vector<double> partial_energy(n_threads, 0.0);
    runtime::web_threads::run_parallel(n_threads, [&](unsigned tid, unsigned num_workers) {
      const std::size_t row_begin = (point_count * tid) / num_workers;
      const std::size_t row_end = (point_count * (tid + 1U)) / num_workers;
      double local_energy = 0.0;
      for (std::size_t i = row_begin; i < row_end; ++i) {
        if (failed.load(std::memory_order_relaxed)) return;
        double row_e = 0.0;
        if (!eval_row(i, row_e)) {
          failed.store(true, std::memory_order_relaxed);
          return;
        }
        local_energy += row_e;
      }
      partial_energy[tid] = local_energy;
    });
    if (failed.load(std::memory_order_relaxed)) {
      detail = "VV10/rVV10 second-order pair kernel produced a nonfinite value";
      return GENERATIVEQC_STATUS_NUMERICAL_FAILURE;
    }
    for (double chunk : partial_energy) total_energy += chunk;
  } else
#endif
  {
    for (std::size_t i = 0; i < point_count; ++i) {
      double row_e = 0.0;
      if (!eval_row(i, row_e)) {
        detail = "VV10/rVV10 second-order pair kernel produced a nonfinite value";
        return GENERATIVEQC_STATUS_NUMERICAL_FAILURE;
      }
      total_energy += row_e;
    }
  }

  if (!std::isfinite(total_energy)) {
    detail = "VV10/rVV10 second-order total energy is nonfinite";
    return GENERATIVEQC_STATUS_NUMERICAL_FAILURE;
  }
  energy = total_energy;
  std::copy(staged_base.begin(), staged_base.end(), base_partials.begin());
  std::copy(staged_delta.begin(), staged_delta.end(), directional_partials.begin());
  return GENERATIVEQC_STATUS_SUCCESS;
}

}  // namespace generativeqc::dft::nlc
