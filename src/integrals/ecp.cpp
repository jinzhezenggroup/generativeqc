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
}  // namespace

void ecp_quadrature(unsigned radial, unsigned angular, std::vector<EcpRadialPoint>& radii,
                    std::vector<EcpSpherePoint>& sphere) {
  generated::ecp_make_grid(radial, angular, radii, sphere);
}

EcpData ecp_integrals(const core::System& system, unsigned radial, unsigned angular,
                      bool derivatives) {
  if (radial < 16 || radial > generated::ecp_cpu_max_radial_points || angular < 8 ||
      angular > generated::ecp_cpu_max_polar_points)
    throw std::invalid_argument(
        "CPU ECP quadrature requires 16..1536 radial and 8..192 polar points");
  const auto n = molecule::ao_count(system);
  const auto size = runtime::size_mul(n, n);
  const auto ncoord = derivatives ? runtime::size_mul(3, system.atoms.size()) : 0;
  const auto derivative_elements = runtime::size_mul(ncoord, size);
  const auto aos = ecp_grid_cpu::orbitals(system);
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
            });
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

namespace {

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
                                   bool allow_adaptive_ladder) {
  // Baseline checked-grid gate uses (160,32)->(224,44). Pure power-2 physical ECPs
  // (e.g. MDF/Stuttgart small-core ECPs with f/g channels or g orbital shells) may
  // additionally escalate along an adaptive refinement ladder up to (448,88) before
  // failing closed. General non-power-2 operators preserve the strict 2-grid gate so
  // directional and raw checked-grid contracts remain identical.
  constexpr std::pair<unsigned, unsigned> kGridLadder[] = {
      {generated::ecp_coarse_radial_points, generated::ecp_coarse_polar_points},
      {generated::ecp_refined_radial_points, generated::ecp_refined_polar_points},
      {320U, 64U},
      {448U, 88U},
  };
  const std::size_t max_steps = allow_adaptive_ladder ? std::size(kGridLadder) : 2U;
  auto prev = ecp_integrals(system, kGridLadder[0].first, kGridLadder[0].second, derivatives);
  runtime::CpuRetainedCapacity retained(runtime::vector_capacities(
      prev.local, prev.nonlocal, prev.local_derivative, prev.nonlocal_derivative));
  for (std::size_t step = 1; step < max_steps; ++step) {
    auto next =
        ecp_integrals(system, kGridLadder[step].first, kGridLadder[step].second, derivatives);
    if (ecp_grid_pair_all_accepted(prev, next)) return next;
    prev = std::move(next);
  }
  throw std::runtime_error(
      "ECP quadrature convergence gate failed; this input is outside the validated execution "
      "domain");
}

}  // namespace

EcpData checked_ecp_integrals(const core::System& system, bool derivatives) {
  if (gaussian_ecp_supported(system)) return gaussian_ecp_integrals(system, derivatives);
  // ECP integrals are strictly linear in ecp_terms. For physical power-2 ECPs (all terms
  // having r^2 weight, e.g. Br ECP10MDF or I ECP28MDF) where s/p/d channels are analytically
  // supported by gaussian_ecp_integrals while higher channels (f/g) require the radial/angular
  // grid, split the terms so steep off-center light-atom 1s shells (e.g. BrF/FI) integrate
  // analytically on the diffuse s/p/d channels and only compact higher-l terms hit the grid
  // (#3588 Track D).
  const bool all_power_two =
      !system.ecp_terms.empty() &&
      std::all_of(system.ecp_terms.begin(), system.ecp_terms.end(),
                  [](const core::EcpTerm& term) { return term.power == 2U; });
  if (all_power_two) {
    core::System gauss_sys = system;
    core::System grid_sys = system;
    gauss_sys.ecp_terms.clear();
    grid_sys.ecp_terms.clear();
    for (const auto& term : system.ecp_terms) {
      if (term.channel >= -1 && term.channel <= 2) {
        gauss_sys.ecp_terms.push_back(term);
      } else {
        grid_sys.ecp_terms.push_back(term);
      }
    }
    if (!gauss_sys.ecp_terms.empty() && !grid_sys.ecp_terms.empty() &&
        gaussian_ecp_supported(gauss_sys)) {
      auto out = gaussian_ecp_integrals(gauss_sys, derivatives);
      const auto rem = checked_ecp_grid_integrals(grid_sys, derivatives, true);
      for (std::size_t i = 0; i < out.local.size(); ++i) {
        out.local[i] += rem.local[i];
        out.nonlocal[i] += rem.nonlocal[i];
      }
      for (std::size_t i = 0; i < out.local_derivative.size(); ++i) {
        out.local_derivative[i] += rem.local_derivative[i];
        out.nonlocal_derivative[i] += rem.nonlocal_derivative[i];
      }
      return out;
    }
  }
  return checked_ecp_grid_integrals(system, derivatives, all_power_two);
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
  return gaussian_ecp_supported(system)
             ? std::max(bytes, gaussian_ecp_workspace_capacity(system, true))
             : bytes;
}

std::size_t checked_ecp_cpu_grid_derivative_capacity(std::size_t aos, std::size_t atoms) {
  using runtime::size_add;
  using runtime::size_mul;
  const auto polar = generated::ecp_refined_polar_points;
  const auto radial = generated::ecp_refined_radial_points;
  const auto points = size_mul(2 * polar, polar);
  const auto slots = size_add(1, size_mul(3, atoms));
  // Both grids retain value/derivative panels; only the active radial layer
  // retains AO/projection jets. There is no CUDA radial-tile staging.
  auto bytes = size_mul(4 * sizeof(double), size_mul(size_mul(aos, aos), slots));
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
