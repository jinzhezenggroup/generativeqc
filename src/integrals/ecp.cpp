#include "integrals/ecp.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>

#include "generated_ecp_ao.cuh"
#include "integrals/ecp_gaussian.hpp"
#include "integrals/ecp_grid_cpu.hpp"
#include "integrals/ecp_workers.hpp"
#include "molecule/basis.hpp"
#include "runtime/bounded_workspace.hpp"
#include "runtime/resource_usage.hpp"

namespace generativeqc::integrals {
namespace {
constexpr int projector_count = generated::ecp_projector_count;

EcpData ecp_integrals_impl(const core::System& system, unsigned radial, unsigned angular,
                           bool derivatives, bool qualified_small_core_mdf_override,
                           const std::vector<bool>* require_ao_mask = nullptr) {
  if (radial < 16 || radial > generated::ecp_cpu_max_radial_points || angular < 8 ||
      angular > generated::ecp_cpu_max_polar_points)
    throw std::invalid_argument(
        "CPU ECP quadrature requires 16..1536 radial and 8..192 polar points");
  const auto n = molecule::ao_count(system);
  const auto size = runtime::size_mul(n, n);
  const auto ncoord = derivatives ? runtime::size_mul(3, system.atoms.size()) : 0;
  const auto derivative_elements = runtime::size_mul(ncoord, size);
  const auto aos = ecp_grid_cpu::orbitals(system, qualified_small_core_mdf_override);
  EcpData out{n, ncoord, std::vector<double>(size), std::vector<double>(size), {}, {}};
  out.local_derivative.resize(derivative_elements);
  out.nonlocal_derivative.resize(derivative_elements);
  if (system.ecp_terms.empty()) return out;
  std::vector<EcpRadialPoint> radii;
  std::vector<EcpSpherePoint> sphere;
  radii.reserve(radial);
  sphere.reserve(runtime::size_mul(2 * angular, angular));
  ecp_quadrature(radial, angular, radii, sphere);
  // A radial layer is still the lifetime boundary. Partition radial layers with
  // deterministic fixed-stride interleaving across bounded CPU workers so decaying
  // radial ECP potentials are load-balanced while preserving bitwise determinism via
  // independent per-thread accumulators reduced in ascending thread order (#3531).
  const unsigned nthreads = detail::resolve_ecp_worker_count(radii.size());
  std::vector<std::vector<double>> local_buf(nthreads);
  std::vector<std::vector<double>> nonlocal_buf(nthreads);
  std::vector<std::vector<double>> local_deriv_buf(nthreads);
  std::vector<std::vector<double>> nonlocal_deriv_buf(nthreads);
  if (nthreads > 1U) {
    for (unsigned tid = 0; tid < nthreads; ++tid) {
      local_buf[tid].assign(size, 0.0);
      nonlocal_buf[tid].assign(size, 0.0);
      if (derivatives) {
        local_deriv_buf[tid].assign(derivative_elements, 0.0);
        nonlocal_deriv_buf[tid].assign(derivative_elements, 0.0);
      }
    }
  }
  runtime::sample_cpu_capacity(runtime::vector_capacities(
      out.local, out.nonlocal, out.local_derivative, out.nonlocal_derivative, aos, radii, sphere));
  for (std::size_t center = 0; center < system.atoms.size(); ++center) {
    if (!system.atoms[center].ecp_core) continue;
    detail::run_ecp_workers(nthreads, [&](unsigned tid, const std::atomic<bool>& cancelled) {
      const auto part = detail::strided_radial_partition(radii.size(), nthreads, tid);
      if (part.empty()) return;
      ecp_grid_cpu::Scratch scratch{
          std::vector<ecp_grid_cpu::Jet>(runtime::size_mul(n, sphere.size())),
          std::vector<ecp_grid_cpu::Jet>(runtime::size_mul(n, projector_count))};
      auto& loc = (nthreads == 1U) ? out.local : local_buf[tid];
      auto& nloc = (nthreads == 1U) ? out.nonlocal : nonlocal_buf[tid];
      auto& loc_d = (nthreads == 1U) ? out.local_derivative : local_deriv_buf[tid];
      auto& nloc_d = (nthreads == 1U) ? out.nonlocal_derivative : nonlocal_deriv_buf[tid];
      for (std::size_t ridx = part.start; ridx < part.end; ridx += part.step) {
        if (cancelled.load(std::memory_order_acquire)) break;
        ecp_grid_cpu::layer(
            system, aos, radii[ridx], sphere, center, derivatives, scratch,
            [&](std::size_t a, std::size_t b, const double (&parts)[2][10]) {
              for (unsigned part_idx = 0; part_idx < 2; ++part_idx) {
                const auto& v = parts[part_idx];
                auto& matrix = part_idx == 0 ? loc : nloc;
                auto& gradient = part_idx == 0 ? loc_d : nloc_d;
                for (unsigned transpose = 0; transpose < (a == b ? 1U : 2U); ++transpose) {
                  const auto item = transpose ? b * n + a : a * n + b;
                  matrix[item] += v[0];
                  if (derivatives)
                    for (unsigned d = 0; d < 3; ++d) {
                      gradient[(std::size_t{aos[a].shell->atom_index} * 3 + d) * size + item] +=
                          v[d + 1];
                      gradient[(std::size_t{aos[b].shell->atom_index} * 3 + d) * size + item] +=
                          v[d + 4];
                      gradient[(center * 3 + d) * size + item] += v[d + 7];
                    }
                }
              }
            },
            nullptr, require_ao_mask);
      }
    });
  }
  if (nthreads > 1U) {
    for (unsigned tid = 0; tid < nthreads; ++tid) {
      for (std::size_t i = 0; i < size; ++i) {
        out.local[i] += local_buf[tid][i];
        out.nonlocal[i] += nonlocal_buf[tid][i];
      }
      if (derivatives) {
        for (std::size_t i = 0; i < derivative_elements; ++i) {
          out.local_derivative[i] += local_deriv_buf[tid][i];
          out.nonlocal_derivative[i] += nonlocal_deriv_buf[tid][i];
        }
      }
    }
  }
  return out;
}

bool ecp_grid_pair_all_accepted(const EcpData& a, const EcpData& b) {
  const auto check = [](const std::vector<double>& x, const std::vector<double>& y,
                        bool derivative) {
    for (std::size_t i = 0; i < x.size(); ++i)
      if (!generated::ecp_grid_pair_accepted(x[i], y[i], derivative)) return false;
    return true;
  };
  return check(a.local, b.local, false) && check(a.nonlocal, b.nonlocal, false) &&
         check(a.local_derivative, b.local_derivative, true) &&
         check(a.nonlocal_derivative, b.nonlocal_derivative, true);
}

EcpData checked_ecp_grid_integrals(const core::System& system, bool derivatives,
                                   bool qualified_small_core_mdf_override = false) {
  // Enforce the canonical two-grid convergence gate (160,32)->(224,44) so CPU
  // execution matches checked_ecp_cpu_grid_derivative_capacity, ecp_workspace_capacity,
  // and the CUDA checked-grid contract.
  const auto coarse = ecp_integrals_impl(system, generated::ecp_coarse_radial_points,
                                         generated::ecp_coarse_polar_points, derivatives,
                                         qualified_small_core_mdf_override);
  runtime::CpuRetainedCapacity retained(runtime::vector_capacities(
      coarse.local, coarse.nonlocal, coarse.local_derivative, coarse.nonlocal_derivative));
  auto fine = ecp_integrals_impl(system, generated::ecp_refined_radial_points,
                                 generated::ecp_refined_polar_points, derivatives,
                                 qualified_small_core_mdf_override);
  if (!ecp_grid_pair_all_accepted(coarse, fine))
    throw std::runtime_error(
        "ECP quadrature convergence gate failed; this input is outside the validated execution "
        "domain");
  return fine;
}

bool ecp_grid_pair_high_l_accepted(const EcpData& a, const EcpData& b,
                                   const std::vector<bool>& is_high_ao,
                                   std::size_t* worst_i = nullptr, std::size_t* worst_j = nullptr,
                                   double* worst_diff = nullptr) {
  const std::size_t n = a.nbf;
  const std::size_t mat = n * n;
  bool ok = true;
  double max_d = 0.0;
  std::size_t wi = 0, wj = 0;
  auto check_mat = [&](const std::vector<double>& x, const std::vector<double>& y,
                       bool derivative) {
    const std::size_t slices = derivative ? a.ncoord : 1U;
    for (std::size_t s = 0; s < slices; ++s) {
      const std::size_t base = s * mat;
      for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
          if (!is_high_ao[i] && !is_high_ao[j]) continue;
          const std::size_t idx = base + i * n + j;
          if (!generated::ecp_grid_pair_accepted(x[idx], y[idx], derivative)) {
            ok = false;
            const double d = std::abs(x[idx] - y[idx]);
            if (d > max_d) {
              max_d = d;
              wi = i;
              wj = j;
            }
          }
        }
      }
    }
  };
  check_mat(a.local, b.local, false);
  check_mat(a.nonlocal, b.nonlocal, false);
  check_mat(a.local_derivative, b.local_derivative, true);
  check_mat(a.nonlocal_derivative, b.nonlocal_derivative, true);
  if (worst_i) *worst_i = wi;
  if (worst_j) *worst_j = wj;
  if (worst_diff) *worst_diff = max_d;
  return ok;
}

// Split physical power-2 ECPs (e.g., Br ECP10MDF / I ECP28MDF) into analytic
// local/s/p/d channels and compact higher-l (f/g) residual grid channels.
// Returns true iff both subsets are non-empty and the s/p/d subset is supported
// by the analytic Gaussian ECP backend.
bool split_power_two_ecp_terms(const core::System& system, core::System& gauss_sys,
                               core::System& grid_sys) {
  if (system.ecp_terms.empty() ||
      !std::all_of(system.ecp_terms.begin(), system.ecp_terms.end(),
                   [](const core::EcpTerm& term) { return term.power == 2U; }))
    return false;
  gauss_sys = system;
  grid_sys = system;
  gauss_sys.ecp_terms.clear();
  grid_sys.ecp_terms.clear();
  for (const auto& term : system.ecp_terms) {
    if (term.channel >= -1 && term.channel <= 2) {
      gauss_sys.ecp_terms.push_back(term);
    } else {
      grid_sys.ecp_terms.push_back(term);
    }
  }
  return !gauss_sys.ecp_terms.empty() && !grid_sys.ecp_terms.empty() &&
         gaussian_ecp_supported(gauss_sys);
}

// When a physical power-2 ECP system includes g/h/i (l > 3) shells, the analytic
// Gaussian ECP backend (which supports l <= 3) cannot handle the l > 3 shells directly,
// while steep s/p/d shells in the (l <= 3, l <= 3) sub-block still benefit from exact
// analytic s/p/d evaluation.
// Partition into:
//   - analytic Gaussian ECP for s/p/d channels on (l <= 3, l <= 3);
//   - two-grid checked quadrature for s/p/d channels on blocks touching l > 3; and
//   - two-grid checked quadrature for higher ECP channels (channel >= 3) on all shells.
bool split_power_two_high_l_ecp(const core::System& system, core::System& low_l_gauss_sys,
                                core::System& full_spd_sys, core::System& full_hi_chan_sys,
                                std::vector<std::size_t>& low_ao_to_full,
                                std::vector<bool>& is_high_ao) {
  if (system.ecp_terms.empty() ||
      !std::all_of(system.ecp_terms.begin(), system.ecp_terms.end(),
                   [](const core::EcpTerm& term) { return term.power == 2U; }))
    return false;
  bool has_low = false;
  bool has_high = false;
  for (const auto& sh : system.shells) {
    if (sh.angular_momentum > 3U) {
      has_high = true;
    } else {
      has_low = true;
    }
  }
  if (!has_low || !has_high) return false;

  full_spd_sys = system;
  full_hi_chan_sys = system;
  full_spd_sys.ecp_terms.clear();
  full_hi_chan_sys.ecp_terms.clear();
  for (const auto& term : system.ecp_terms) {
    if (term.channel >= -1 && term.channel <= 2) {
      full_spd_sys.ecp_terms.push_back(term);
    } else {
      full_hi_chan_sys.ecp_terms.push_back(term);
    }
  }
  if (full_spd_sys.ecp_terms.empty()) return false;

  low_l_gauss_sys = full_spd_sys;
  low_l_gauss_sys.shells.clear();
  low_ao_to_full.clear();
  const std::size_t n_full = molecule::ao_count(system);
  is_high_ao.assign(n_full, false);
  std::size_t ao_offset = 0;
  for (const auto& sh : system.shells) {
    const std::size_t count =
        molecule::shell_ao_count(sh.angular_momentum, system.basis_representation);
    if (sh.angular_momentum <= 3U) {
      low_l_gauss_sys.shells.push_back(sh);
      for (std::size_t k = 0; k < count; ++k) low_ao_to_full.push_back(ao_offset + k);
    } else {
      for (std::size_t k = 0; k < count; ++k) is_high_ao[ao_offset + k] = true;
    }
    ao_offset += count;
  }
  return gaussian_ecp_supported(low_l_gauss_sys);
}

}  // namespace

void ecp_quadrature(unsigned radial, unsigned angular, std::vector<EcpRadialPoint>& radii,
                    std::vector<EcpSpherePoint>& sphere) {
  generated::ecp_make_grid(radial, angular, radii, sphere);
}

EcpData ecp_integrals(const core::System& system, unsigned radial, unsigned angular,
                      bool derivatives) {
  return ecp_integrals_impl(system, radial, angular, derivatives, false);
}

EcpData checked_ecp_integrals(const core::System& system, bool derivatives) {
  if (gaussian_ecp_supported(system)) return gaussian_ecp_integrals(system, derivatives);
  const bool qualified_mdf = is_qualified_small_core_mdf_ecp_system(system);
  // ECP integrals are strictly linear in ecp_terms. For physical power-2 ECPs (all terms
  // having r^2 weight, e.g. Br ECP10MDF or I ECP28MDF) where s/p/d channels are analytically
  // supported by gaussian_ecp_integrals while higher channels (f/g) require the radial/angular
  // grid, evaluate the compact higher-l grid subset first (at most 2 EcpData live during
  // the coarse/fine convergence gate) and then accumulate the analytic s/p/d channels in
  // place so peak matrix storage never exceeds 2 EcpData equivalents (#3588 Track D).
  core::System gauss_sys;
  core::System grid_sys;
  if (split_power_two_ecp_terms(system, gauss_sys, grid_sys)) {
    auto out = checked_ecp_grid_integrals(grid_sys, derivatives, qualified_mdf);
    runtime::CpuRetainedCapacity retained(runtime::vector_capacities(
        out.local, out.nonlocal, out.local_derivative, out.nonlocal_derivative));
    add_gaussian_ecp_integrals(gauss_sys, derivatives, out);
    return out;
  }
  core::System low_l_gauss_sys;
  core::System full_spd_sys;
  core::System full_hi_chan_sys;
  std::vector<std::size_t> low_ao_to_full;
  std::vector<bool> is_high_ao;
  if (qualified_mdf && split_power_two_high_l_ecp(system, low_l_gauss_sys, full_spd_sys,
                                                  full_hi_chan_sys, low_ao_to_full, is_high_ao)) {
    const std::size_t n = molecule::ao_count(system);
    const std::size_t mat = runtime::size_mul(n, n);
    const std::size_t ncoord = derivatives ? runtime::size_mul(3, system.atoms.size()) : 0U;
    EcpData out = full_hi_chan_sys.ecp_terms.empty()
                      ? EcpData{n,
                                ncoord,
                                std::vector<double>(mat, 0.0),
                                std::vector<double>(mat, 0.0),
                                std::vector<double>(runtime::size_mul(ncoord, mat), 0.0),
                                std::vector<double>(runtime::size_mul(ncoord, mat), 0.0)}
                      : checked_ecp_grid_integrals(full_hi_chan_sys, derivatives, true);

    // Evaluate s/p/d channels on blocks touching l > 3 via the checked two-grid gate.
    // Steep remote CABS/OBS pairs (e.g. BrF cc-pVQZ-PP-F12 with complete OptRI) may need
    // one step finer radial/angular resolution within the validated CPU quadrature domain
    // while enforcing the exact same two-grid convergence tolerance.
    // Register retained buffers with the resource observer and drop old grids before retry
    // and before Gaussian evaluation so peak memory never exceeds 3 live EcpData objects.
    const auto ecp_data_bytes = [](const EcpData& d) {
      return runtime::vector_capacities(d.local, d.nonlocal, d.local_derivative,
                                        d.nonlocal_derivative);
    };
    {
      runtime::CpuRetainedCapacity retain_out(ecp_data_bytes(out));
      auto spd_coarse =
          ecp_integrals_impl(full_spd_sys, generated::ecp_coarse_radial_points,
                             generated::ecp_coarse_polar_points, derivatives, true, &is_high_ao);
      EcpData spd_fine;
      {
        runtime::CpuRetainedCapacity retain_coarse(ecp_data_bytes(spd_coarse));
        spd_fine =
            ecp_integrals_impl(full_spd_sys, generated::ecp_refined_radial_points,
                               generated::ecp_refined_polar_points, derivatives, true, &is_high_ao);
      }
      std::size_t wi = 0, wj = 0;
      double wdiff = 0.0;
      if (!ecp_grid_pair_high_l_accepted(spd_coarse, spd_fine, is_high_ao, &wi, &wj, &wdiff)) {
        // Release the initial grid pair before allocating the finer (320,64)/(448,88) retry pair.
        spd_coarse = EcpData{};
        spd_fine = EcpData{};
        spd_coarse = ecp_integrals_impl(full_spd_sys, 320U, 64U, derivatives, true, &is_high_ao);
        {
          runtime::CpuRetainedCapacity retain_coarse_retry(ecp_data_bytes(spd_coarse));
          spd_fine = ecp_integrals_impl(full_spd_sys, 448U, 88U, derivatives, true, &is_high_ao);
        }
        if (!ecp_grid_pair_high_l_accepted(spd_coarse, spd_fine, is_high_ao, &wi, &wj, &wdiff)) {
          throw std::runtime_error(
              "ECP quadrature convergence gate failed on high-l (l > 3) block (i=" +
              std::to_string(wi) + ", j=" + std::to_string(wj) + ", max_diff=" +
              std::to_string(wdiff) + "); this input is outside the validated execution domain");
        }
      }
      spd_coarse = EcpData{};
      for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
          if (!is_high_ao[i] && !is_high_ao[j]) continue;
          const std::size_t idx = i * n + j;
          out.local[idx] += spd_fine.local[idx];
          out.nonlocal[idx] += spd_fine.nonlocal[idx];
        }
      }
      if (derivatives) {
        for (std::size_t c = 0; c < ncoord; ++c) {
          const std::size_t base = c * mat;
          for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t j = 0; j < n; ++j) {
              if (!is_high_ao[i] && !is_high_ao[j]) continue;
              const std::size_t idx = base + i * n + j;
              out.local_derivative[idx] += spd_fine.local_derivative[idx];
              out.nonlocal_derivative[idx] += spd_fine.nonlocal_derivative[idx];
            }
          }
        }
      }
      // spd_fine goes out of scope and frees its buffers before Gaussian evaluation below.
    }

    // Evaluate s/p/d channels on the (l <= 3, l <= 3) sub-block analytically to machine precision.
    EcpData low_gauss;
    {
      runtime::CpuRetainedCapacity retain_out(ecp_data_bytes(out));
      low_gauss = gaussian_ecp_integrals(low_l_gauss_sys, derivatives);
    }
    const std::size_t n_low = low_ao_to_full.size();
    const std::size_t mat_low = n_low * n_low;
    for (std::size_t ia = 0; ia < n_low; ++ia) {
      const std::size_t fi = low_ao_to_full[ia];
      for (std::size_t ib = 0; ib < n_low; ++ib) {
        const std::size_t fj = low_ao_to_full[ib];
        out.local[fi * n + fj] += low_gauss.local[ia * n_low + ib];
        out.nonlocal[fi * n + fj] += low_gauss.nonlocal[ia * n_low + ib];
      }
    }
    if (derivatives) {
      for (std::size_t c = 0; c < ncoord; ++c) {
        const std::size_t base_full = c * mat;
        const std::size_t base_low = c * mat_low;
        for (std::size_t ia = 0; ia < n_low; ++ia) {
          const std::size_t fi = low_ao_to_full[ia];
          for (std::size_t ib = 0; ib < n_low; ++ib) {
            const std::size_t fj = low_ao_to_full[ib];
            out.local_derivative[base_full + fi * n + fj] +=
                low_gauss.local_derivative[base_low + ia * n_low + ib];
            out.nonlocal_derivative[base_full + fi * n + fj] +=
                low_gauss.nonlocal_derivative[base_low + ia * n_low + ib];
          }
        }
      }
    }
    return out;
  }
  return checked_ecp_grid_integrals(system, derivatives);
}

std::size_t ecp_workspace_capacity(const core::System& system) {
  if (system.ecp_terms.empty()) return 0;
  const auto ao_count = molecule::ao_count(system);
  const auto polar = generated::ecp_refined_polar_points;
  const auto angular = runtime::size_mul(2 * polar, polar);
  const auto tile = generated::ecp_cuda_radial_tile(ao_count, polar);
  const auto coordinates = runtime::size_add(1, runtime::size_mul(3, system.atoms.size()));
  // Both checked grids can coexist with public value/coordinate output panels.
  auto bytes = runtime::size_mul(
      8 * sizeof(double), runtime::size_mul(runtime::size_mul(ao_count, ao_count), coordinates));
  // Four-component values/projections include simultaneous host/device staging.
  bytes = runtime::size_add(
      bytes,
      runtime::size_mul(
          64, runtime::size_mul(runtime::size_mul(tile, ao_count),
                                runtime::size_add(angular, generated::ecp_projector_count))));
  // Grid/metadata bounds include upload copies and geometric vector growth.
  bytes = runtime::size_add(bytes, runtime::size_mul(4 * sizeof(EcpSpherePoint), angular));
  bytes = runtime::size_add(
      bytes, runtime::size_mul(4 * sizeof(EcpRadialPoint), generated::ecp_refined_radial_points));
  bytes = runtime::size_add(bytes, runtime::size_mul(512, ao_count));
  bytes = runtime::size_add(bytes,
                            runtime::size_mul(4 * sizeof(core::EcpTerm), system.ecp_terms.size()));
  for (const auto& shell : system.shells)
    bytes = runtime::size_add(bytes, runtime::size_mul(64, shell.primitives.size()));
  if (gaussian_ecp_supported(system))
    return std::max(bytes, gaussian_ecp_workspace_capacity(system, true));
  core::System gauss_sys;
  core::System grid_sys;
  if (split_power_two_ecp_terms(system, gauss_sys, grid_sys))
    return std::max(bytes, gaussian_ecp_workspace_capacity(gauss_sys, true));
  if (is_qualified_small_core_mdf_ecp_system(system)) {
    core::System low_l_gauss_sys;
    core::System full_spd_sys;
    core::System full_hi_chan_sys;
    std::vector<std::size_t> low_ao_to_full;
    std::vector<bool> is_high_ao;
    if (split_power_two_high_l_ecp(system, low_l_gauss_sys, full_spd_sys, full_hi_chan_sys,
                                   low_ao_to_full, is_high_ao)) {
      const auto out_bytes =
          runtime::size_mul(2 * sizeof(double),
                            runtime::size_mul(runtime::size_mul(ao_count, ao_count), coordinates));
      const auto retry_bytes =
          checked_ecp_cpu_grid_derivative_capacity(ao_count, system.atoms.size());
      const auto gauss_bytes =
          runtime::size_add(out_bytes, gaussian_ecp_workspace_capacity(low_l_gauss_sys, true));
      return std::max(bytes, std::max(retry_bytes, gauss_bytes));
    }
  }
  return bytes;
}

std::size_t checked_ecp_cpu_grid_derivative_capacity(std::size_t aos, std::size_t atoms) {
  using runtime::size_add;
  using runtime::size_mul;
  // Cover the worst-case polar=88/radial=448 MDF high-l retry peak (3 live EcpData objects:
  // accumulated output + coarse grid + fine grid) as well as standard two-grid execution.
  const std::size_t polar = std::max<std::size_t>(generated::ecp_refined_polar_points, 88U);
  const std::size_t radial = std::max<std::size_t>(generated::ecp_refined_radial_points, 448U);
  const auto points = size_mul(2 * polar, polar);
  const auto slots = size_add(1, size_mul(3, atoms));
  // Up to three grids/outputs retain value/derivative panels; only the active radial layer
  // retains AO/projection jets. There is no CUDA radial-tile staging.
  auto bytes = size_mul(6 * sizeof(double), size_mul(size_mul(aos, aos), slots));
  bytes = size_add(
      bytes, size_mul(sizeof(ecp_grid_cpu::Jet), size_mul(aos, size_add(points, projector_count))));
  bytes = size_add(bytes, size_mul(sizeof(EcpSpherePoint), points));
  bytes = size_add(bytes, size_mul(sizeof(EcpRadialPoint), radial));
  bytes = size_add(bytes, size_mul(3 * sizeof(ecp_grid_cpu::AO) + 128, aos));
  return size_add(bytes, size_add(64 * radial, 4096));
}

std::size_t ecp_gradient_workspace_capacity(const core::System& system) {
  if (system.ecp_terms.empty()) return 0;
  if (gaussian_ecp_supported(system)) return gaussian_ecp_gradient_workspace_capacity(system);
  return runtime::size_add(ecp_workspace_capacity(system),
                           runtime::size_mul(3 * sizeof(double), system.atoms.size()));
}

std::vector<double> checked_ecp_gradient(const core::System& system,
                                         std::span<const double> weights) {
  if (gaussian_ecp_supported(system)) return gaussian_ecp_gradient(system, weights);
  const auto count = molecule::ao_count(system);
  const auto matrix = runtime::size_mul(count, count);
  if (weights.size() != matrix || !std::all_of(weights.begin(), weights.end(),
                                               [](double value) { return std::isfinite(value); }))
    throw std::invalid_argument("ECP gradient weights require a finite ordered AO matrix");
  std::vector<double> gradient(runtime::size_mul(3, system.atoms.size()));
  if (system.ecp_terms.empty()) return gradient;
  const auto ecp = checked_ecp_integrals(system, true);
  for (std::size_t coordinate = 0; coordinate < gradient.size(); ++coordinate)
    for (std::size_t item = 0; item < matrix; ++item)
      gradient[coordinate] += weights[item] * (ecp.local_derivative[coordinate * matrix + item] +
                                               ecp.nonlocal_derivative[coordinate * matrix + item]);
  return gradient;
}

void add_ecp(const EcpData& ecp, std::vector<double>& hcore, std::vector<double>& derivative) {
  if (hcore.size() != ecp.local.size() || derivative.size() != ecp.local_derivative.size())
    throw std::invalid_argument("ECP and one-electron matrix layouts differ");
  for (std::size_t i = 0; i < hcore.size(); ++i)
    hcore[i] = generated::ecp_add_operator(hcore[i], ecp.local[i], ecp.nonlocal[i]);
  for (std::size_t i = 0; i < derivative.size(); ++i)
    derivative[i] = generated::ecp_add_operator(derivative[i], ecp.local_derivative[i],
                                                ecp.nonlocal_derivative[i]);
}
}  // namespace generativeqc::integrals
