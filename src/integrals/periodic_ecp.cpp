#include "integrals/periodic_ecp.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <complex>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>

#include "generated_ecp_ao.cuh"
#include "integrals/ecp.hpp"
#include "integrals/ecp_grid_cpu.hpp"
#include "integrals/ecp_workers.hpp"
#include "molecule/basis.hpp"

namespace generativeqc::integrals {
namespace {

constexpr int kProjectorCount = generated::ecp_projector_count;
constexpr double kTwoPi = 6.283185307179586476925286766559;

// Map spherical harmonic projector index m in [0, 16) to its channel potential
// slot in `potentials[0..4]` (potential[0] is local; potential[l+1] is l-channel).
inline int projector_channel_slot(int m) noexcept {
  if (m < 1) return 1;
  if (m < 4) return 2;
  if (m < 9) return 3;
  return 4;
}

// Conservative real-space extent (Bohr) of an AO shell at the requested
// screening tolerance.
double shell_extent(const core::Shell& shell, double tolerance) noexcept {
  double min_alpha = std::numeric_limits<double>::infinity();
  double max_coeff = 0.0;
  for (const auto& prim : shell.primitives) {
    if (prim.exponent > 0.0) {
      min_alpha = std::min(min_alpha, prim.exponent);
      max_coeff = std::max(max_coeff, std::abs(prim.coefficient));
    }
  }
  if (!std::isfinite(min_alpha) || !(min_alpha > 0.0)) return 0.0;
  const double tol = std::clamp(tolerance, 1.0e-16, 1.0e-6);
  // Allow headroom for polynomial prefactors r^l and derivative factors 2*alpha*r.
  const double log_factor =
      std::max(12.0, -std::log(tol) + std::log(std::max(1.0, max_coeff)) + 4.0);
  return std::sqrt(log_factor / min_alpha) + 2.0;
}

// Conservative radial extent (Bohr) of all residual ECP Gaussian terms on one atom
// evaluated directly on the active radial quadrature nodes so distant empty shells
// are excluded before enumerating lattice translations.
double ecp_center_actual_extent(const core::System& system, std::size_t center,
                                const std::vector<EcpRadialPoint>& radii,
                                double tolerance) noexcept {
  const double pot_tol = std::clamp(tolerance, 1.0e-16, 1.0e-6) * 1.0e-3;
  double max_r = 0.0;
  for (const auto& rp : radii) {
    double potentials[generated::ecp_max_projector_angular + 2];
    generated::ecp_potentials(system.ecp_terms.data(), static_cast<int>(system.ecp_terms.size()),
                              rp, static_cast<int>(center), potentials);
    double pot_max = 0.0;
    for (int c = 0; c < generated::ecp_max_projector_angular + 2; ++c) {
      pot_max = std::max(pot_max, std::abs(potentials[c]));
    }
    if (pot_max > pot_tol) {
      max_r = std::max(max_r, rp.r);
    }
  }
  return max_r;
}

// Conservative upper bound on |chi_mu(r_vec)| (and |grad chi_mu| when
// `derivatives` is true) over the sphere of radius `r` around ECP center C,
// given |A - C| = `dist_to_c`.
double shell_sphere_upper_bound(const core::Shell& shell, double dist_to_c, double r,
                                bool derivatives) noexcept {
  const double dr = std::max(0.0, dist_to_c - r);
  const double r_hi = dist_to_c + r;
  const double l_eff = static_cast<double>(shell.angular_momentum + (derivatives ? 1u : 0u));
  double bound = 0.0;
  for (const auto& prim : shell.primitives) {
    if (!(prim.exponent > 0.0)) continue;
    const double x_peak = (l_eff > 0.0) ? std::sqrt(l_eff / (2.0 * prim.exponent)) : 0.0;
    const double x_star = std::clamp(x_peak, dr, std::max(dr, r_hi));
    const double expo = -prim.exponent * x_star * x_star;
    if (expo < -700.0) continue;
    const double poly = (l_eff > 0.0) ? std::pow(std::max(1.0, x_star), l_eff) : 1.0;
    const double deriv_scale = derivatives ? std::max(1.0, 2.0 * prim.exponent * x_star) : 1.0;
    bound += std::abs(prim.coefficient) * poly * deriv_scale * std::exp(expo);
  }
  // Generous 16x factor covers spherical-harmonic / Cartesian normalization prefactors.
  return 16.0 * bound;
}

// Choose validated periodic ECP quadrature resolution based on the maximum
// orbital/projector angular momentum present in the system.
std::pair<unsigned, unsigned> select_periodic_ecp_quadrature(const core::System& system) noexcept {
  unsigned max_l = 0u;
  for (const auto& sh : system.shells) {
    max_l = std::max(max_l, sh.angular_momentum);
  }
  for (const auto& term : system.ecp_terms) {
    if (term.channel >= 0) {
      max_l = std::max(max_l, static_cast<unsigned>(term.channel));
    }
  }
  if (max_l <= 2u) return {96u, 16u};
  if (max_l <= 4u) return {128u, 24u};
  return {generated::ecp_coarse_radial_points, generated::ecp_coarse_polar_points};
}

struct ShiftedAoImage {
  ecp_grid_cpu::AO ao;
  std::size_t base_ao{};
  std::size_t atom_index{};
  // Vector A - C = (r_A + T) - r_C used for homogeneous strain virial.
  std::array<double, 3> shift_from_c{};
  double distance_to_c{};
  double ao_extent{};
  // Integer lattice shift T = n[0]*a1 + n[1]*a2 + n[2]*a3.
  std::array<int, 3> n_lat{};
};

// Enumerate all periodic AO images (mu, T) whose spatial support overlaps the
// residual ECP sphere around `center`.
std::vector<ShiftedAoImage> build_shifted_aos_for_center(const core::PeriodicCell& cell,
                                                         const core::System& system,
                                                         const std::vector<ecp_grid_cpu::AO>& aos,
                                                         const std::vector<double>& ao_extents,
                                                         std::size_t center, double r_ecp) {
  std::vector<ShiftedAoImage> images;
  if (!(r_ecp > 0.0) || aos.empty()) return images;
  const auto& c_pos = system.atoms[center].position;
  double max_ao_extent = 0.0;
  for (double ext : ao_extents) max_ao_extent = std::max(max_ao_extent, ext);
  const double max_cutoff = r_ecp + max_ao_extent;

  // Determine conservative integer lattice bounds using reciprocal lattice norms.
  std::array<int, 3> n_max{0, 0, 0};
  const auto& b_norms = cell.reciprocal_norms();
  for (int axis = 0; axis < 3; ++axis) {
    // Distance between parallel lattice planes along `axis` is 2*pi / |b_axis|.
    // Add +2 padding for arbitrary non-wrapped atom coordinates in the unit cell.
    n_max[axis] = static_cast<int>(std::ceil(max_cutoff * b_norms[axis] / kTwoPi)) + 2;
  }

  const auto& lat = cell.lattice();
  // Group AOs by shell so we compute translation distances once per shell.
  for (std::size_t mu = 0; mu < aos.size(); ++mu) {
    const auto& base = aos[mu];
    const std::size_t atom_a = base.shell->atom_index;
    const double cutoff = r_ecp + ao_extents[mu];
    const double cutoff_sq = cutoff * cutoff;
    // Shift base coordinate by integer cell offset closest to c_pos so atoms not
    // pre-wrapped into the same cell image are still centered accurately.
    const std::array<double, 3> dc_raw{base.x - c_pos[0], base.y - c_pos[1], base.z - c_pos[2]};
    const auto frac_dc = cell.cartesian_to_fractional(dc_raw);
    const std::array<int, 3> n_center{
        -static_cast<int>(std::llround(frac_dc[0])),
        -static_cast<int>(std::llround(frac_dc[1])),
        -static_cast<int>(std::llround(frac_dc[2])),
    };

    for (int n0 = n_center[0] - n_max[0]; n0 <= n_center[0] + n_max[0]; ++n0) {
      for (int n1 = n_center[1] - n_max[1]; n1 <= n_center[1] + n_max[1]; ++n1) {
        for (int n2 = n_center[2] - n_max[2]; n2 <= n_center[2] + n_max[2]; ++n2) {
          const double tx = n0 * lat[0] + n1 * lat[3] + n2 * lat[6];
          const double ty = n0 * lat[1] + n1 * lat[4] + n2 * lat[7];
          const double tz = n0 * lat[2] + n1 * lat[5] + n2 * lat[8];
          const double sx = (base.x + tx) - c_pos[0];
          const double sy = (base.y + ty) - c_pos[1];
          const double sz = (base.z + tz) - c_pos[2];
          const double dist_sq = sx * sx + sy * sy + sz * sz;
          if (dist_sq > cutoff_sq) continue;

          ShiftedAoImage img;
          img.ao = base;
          img.ao.x = base.x + tx;
          img.ao.y = base.y + ty;
          img.ao.z = base.z + tz;
          img.base_ao = mu;
          img.atom_index = atom_a;
          img.shift_from_c = {sx, sy, sz};
          img.distance_to_c = std::sqrt(dist_sq);
          img.ao_extent = ao_extents[mu];
          img.n_lat = {n0, n1, n2};
          images.push_back(img);
        }
      }
    }
  }
  return images;
}

// Exact modulo-1 product helper matching periodic_gaussian.cpp so large
// reciprocal-lattice-equivalent fractional coordinates (e.g. 1e16 or 1e308)
// preserve exact Bloch phases without floating-point overflow or drift.
inline double exact_frac_cycles_mul(double kr, double n) noexcept {
  const double hi = kr * n;
  const double lo = std::fma(kr, n, -hi);
  return (hi - std::round(hi)) + (lo - std::round(lo));
}

// Compute Bloch phases exp(+i * 2*pi * (k_frac . n_lat)) for every k-point and
// every shifted AO image.
std::vector<std::complex<double>> build_image_phases(
    const std::vector<core::PeriodicKPoint>& kpoints, const std::vector<ShiftedAoImage>& images) {
  const std::size_t nk = kpoints.size();
  const std::size_t nimg = images.size();
  std::vector<std::complex<double>> phases(nk * nimg);
  for (std::size_t m = 0; m < nk; ++m) {
    const auto& kf = kpoints[m].fractional;
    const double kr0 = kf[0] - std::round(kf[0]);
    const double kr1 = kf[1] - std::round(kf[1]);
    const double kr2 = kf[2] - std::round(kf[2]);
    for (std::size_t idx = 0; idx < nimg; ++idx) {
      const auto& n = images[idx].n_lat;
      double cycles = exact_frac_cycles_mul(kr0, static_cast<double>(n[0])) +
                      exact_frac_cycles_mul(kr1, static_cast<double>(n[1])) +
                      exact_frac_cycles_mul(kr2, static_cast<double>(n[2]));
      cycles -= std::round(cycles);
      const double phase = kTwoPi * cycles;
      phases[m * nimg + idx] = {std::cos(phase), std::sin(phase)};
    }
  }
  return phases;
}

}  // namespace

bool system_has_ecp(const core::System& system) noexcept {
  if (!system.ecp_terms.empty()) return true;
  return std::any_of(system.atoms.begin(), system.atoms.end(),
                     [](const core::Atom& a) { return a.ecp_core != 0; });
}

bool add_periodic_ecp_kpoints(const core::PeriodicCell& cell, const core::System& system,
                              const std::vector<core::PeriodicKPoint>& kpoints,
                              double screening_tolerance,
                              std::vector<std::vector<std::complex<double>>>& nuclear_k,
                              std::string& error) {
  if (system.ecp_terms.empty()) return true;
  const std::size_t nk = kpoints.size();
  const std::size_t nbf = molecule::ao_count(system);
  if (nuclear_k.size() != nk) {
    error = "periodic ECP nuclear_k size mismatch";
    return false;
  }
  for (std::size_t m = 0; m < nk; ++m) {
    if (nuclear_k[m].size() != nbf * nbf) {
      error = "periodic ECP nuclear_k matrix dimension mismatch";
      return false;
    }
  }

  std::vector<ecp_grid_cpu::AO> base_aos;
  try {
    base_aos = ecp_grid_cpu::orbitals(system);
  } catch (const std::exception& ex) {
    error = std::string("periodic ECP AO setup failed: ") + ex.what();
    return false;
  }
  if (base_aos.size() != nbf) {
    error = "periodic ECP AO count mismatch";
    return false;
  }

  std::vector<double> ao_extents(nbf, 0.0);
  for (std::size_t mu = 0; mu < nbf; ++mu) {
    ao_extents[mu] = shell_extent(*base_aos[mu].shell, screening_tolerance);
  }

  // Use adaptive validated quadrature resolution matching the system's angular momentum.
  const auto [n_radial, n_polar] = select_periodic_ecp_quadrature(system);
  std::vector<EcpRadialPoint> radii;
  std::vector<EcpSpherePoint> sphere;
  ecp_quadrature(n_radial, n_polar, radii, sphere);
  const std::size_t nq = sphere.size();
  const unsigned nthreads = detail::resolve_ecp_worker_count(radii.size());
  const double val_screen = std::clamp(screening_tolerance, 1.0e-16, 1.0e-6) * 1.0e-2;

  std::vector<std::vector<std::vector<std::complex<double>>>> thread_acc(
      nthreads, std::vector<std::vector<std::complex<double>>>(
                    nk, std::vector<std::complex<double>>(nbf * nbf, {0.0, 0.0})));

  for (std::size_t center = 0; center < system.atoms.size(); ++center) {
    const double r_ecp = ecp_center_actual_extent(system, center, radii, screening_tolerance);
    if (!(r_ecp > 0.0)) continue;
    const auto images =
        build_shifted_aos_for_center(cell, system, base_aos, ao_extents, center, r_ecp);
    if (images.empty()) continue;
    const auto phases = build_image_phases(kpoints, images);
    const std::size_t nimg = images.size();
    const auto& c_pos = system.atoms[center].position;

    detail::run_ecp_workers(nthreads, [&](unsigned tid, const std::atomic<bool>& cancelled) {
      const auto part = detail::strided_radial_partition(radii.size(), nthreads, tid);
      if (part.empty()) return;

      std::vector<double> img_vals(nq);
      std::vector<std::complex<double>> phi_k(nk * nbf * nq);
      std::vector<std::complex<double>> proj_k(nk * nbf * kProjectorCount);
      std::vector<std::uint8_t> ao_active(nbf);

      for (std::size_t ridx = part.start; ridx < part.end; ridx += part.step) {
        if (cancelled.load(std::memory_order_acquire)) break;
        double potentials[generated::ecp_max_projector_angular + 2];
        generated::ecp_potentials(system.ecp_terms.data(),
                                  static_cast<int>(system.ecp_terms.size()), radii[ridx],
                                  static_cast<int>(center), potentials);
        const bool has_local = (potentials[0] != 0.0);
        bool has_nonlocal = false;
        double pot_max = std::abs(potentials[0]);
        for (int c = 1; c < generated::ecp_max_projector_angular + 2; ++c) {
          if (potentials[c] != 0.0) has_nonlocal = true;
          pot_max = std::max(pot_max, std::abs(potentials[c]));
        }
        if ((!has_local && !has_nonlocal) || pot_max <= val_screen * 1.0e-3) continue;

        const double r = radii[ridx].r;
        const double pot_weight_bound = std::max(1.0, pot_max);
        std::fill(ao_active.begin(), ao_active.end(), 0u);
        if (has_local) std::fill(phi_k.begin(), phi_k.end(), std::complex<double>{0.0, 0.0});
        if (has_nonlocal) std::fill(proj_k.begin(), proj_k.end(), std::complex<double>{0.0, 0.0});

        bool any_active = false;
        for (std::size_t idx = 0; idx < nimg; ++idx) {
          const auto& img = images[idx];
          if (img.distance_to_c - r > img.ao_extent) continue;
          const double ub = shell_sphere_upper_bound(*img.ao.shell, img.distance_to_c, r, false);
          if (ub * pot_weight_bound <= val_screen) continue;
          const std::size_t mu = img.base_ao;
          double max_abs = 0.0;
          for (std::size_t q = 0; q < nq; ++q) {
            const auto jet = generated::ecp_evaluate_ao<ecp_grid_cpu::Jet>(
                img.ao, img.ao.shell->primitives.data(), sphere[q], r, c_pos[0], c_pos[1], c_pos[2],
                /*derivatives=*/false);
            img_vals[q] = jet.v[0];
            max_abs = std::max(max_abs, std::abs(jet.v[0]));
          }
          if (max_abs <= 1.0e-18) continue;
          ao_active[mu] = 1u;
          any_active = true;

          if (has_local) {
            for (std::size_t m = 0; m < nk; ++m) {
              const auto ph = phases[m * nimg + idx];
              auto* dst = phi_k.data() + (m * nbf + mu) * nq;
              for (std::size_t q = 0; q < nq; ++q) {
                dst[q] += ph * img_vals[q];
              }
            }
          }
          if (has_nonlocal) {
            double img_proj[kProjectorCount]{};
            for (int pm = 0; pm < kProjectorCount; ++pm) {
              if (potentials[projector_channel_slot(pm)] == 0.0) continue;
              double acc = 0.0;
              for (std::size_t q = 0; q < nq; ++q) {
                acc += sphere[q].weight * sphere[q].harmonics[pm] * img_vals[q];
              }
              img_proj[pm] = acc;
            }
            for (std::size_t m = 0; m < nk; ++m) {
              const auto ph = phases[m * nimg + idx];
              auto* dst = proj_k.data() + (m * nbf + mu) * kProjectorCount;
              for (int pm = 0; pm < kProjectorCount; ++pm) {
                if (potentials[projector_channel_slot(pm)] == 0.0) continue;
                dst[pm] += ph * img_proj[pm];
              }
            }
          }
        }
        if (!any_active) continue;

        for (std::size_t m = 0; m < nk; ++m) {
          auto& mat = thread_acc[tid][m];
          for (std::size_t mu = 0; mu < nbf; ++mu) {
            if (!ao_active[mu]) continue;
            const auto* phi_mu = phi_k.data() + (m * nbf + mu) * nq;
            const auto* proj_mu = proj_k.data() + (m * nbf + mu) * kProjectorCount;
            for (std::size_t nu = 0; nu <= mu; ++nu) {
              if (!ao_active[nu]) continue;
              std::complex<double> val{0.0, 0.0};
              if (has_local) {
                const auto* phi_nu = phi_k.data() + (m * nbf + nu) * nq;
                std::complex<double> loc{0.0, 0.0};
                for (std::size_t q = 0; q < nq; ++q) {
                  loc += sphere[q].weight * std::conj(phi_mu[q]) * phi_nu[q];
                }
                val += potentials[0] * loc;
              }
              if (has_nonlocal) {
                const auto* proj_nu = proj_k.data() + (m * nbf + nu) * kProjectorCount;
                for (int pm = 0; pm < kProjectorCount; ++pm) {
                  const double pot = potentials[projector_channel_slot(pm)];
                  if (pot == 0.0) continue;
                  val += pot * std::conj(proj_mu[pm]) * proj_nu[pm];
                }
              }
              if (mu == nu) {
                mat[mu * nbf + mu] += std::complex<double>{val.real(), 0.0};
              } else {
                mat[mu * nbf + nu] += val;
                mat[nu * nbf + mu] += std::conj(val);
              }
            }
          }
        }
      }
    });
  }

  // Deterministic ascending-thread reduction into caller's nuclear_k.
  for (unsigned tid = 0; tid < nthreads; ++tid) {
    for (std::size_t m = 0; m < nk; ++m) {
      for (std::size_t i = 0; i < nbf * nbf; ++i) {
        nuclear_k[m][i] += thread_acc[tid][m][i];
      }
    }
  }
  return true;
}

bool add_periodic_ecp_gamma(const core::PeriodicCell& cell, const core::System& system,
                            double screening_tolerance, std::vector<double>& nuclear,
                            std::string& error) {
  if (system.ecp_terms.empty()) return true;
  const std::size_t nbf = molecule::ao_count(system);
  if (nuclear.size() != nbf * nbf) {
    error = "periodic Gamma ECP nuclear matrix dimension mismatch";
    return false;
  }
  std::vector<core::PeriodicKPoint> gamma_k(1);
  gamma_k[0].fractional = {0.0, 0.0, 0.0};
  gamma_k[0].weight = 1.0;
  std::vector<std::vector<std::complex<double>>> nuclear_k(
      1, std::vector<std::complex<double>>(nbf * nbf, {0.0, 0.0}));
  if (!add_periodic_ecp_kpoints(cell, system, gamma_k, screening_tolerance, nuclear_k, error)) {
    return false;
  }
  for (std::size_t i = 0; i < nbf * nbf; ++i) {
    nuclear[i] += nuclear_k[0][i].real();
  }
  return true;
}

bool add_periodic_ecp_kpoints_derivatives(
    const core::PeriodicCell& cell, const core::System& system,
    const std::vector<core::PeriodicKPoint>& kpoints,
    const std::vector<std::vector<std::complex<double>>>& densities_k, double screening_tolerance,
    std::vector<double>* grad_out, std::array<double, 9>* strain_grad_out, std::string& error) {
  if (system.ecp_terms.empty() || (!grad_out && !strain_grad_out)) return true;
  const std::size_t nk = kpoints.size();
  const std::size_t nbf = molecule::ao_count(system);
  const std::size_t nat = system.atoms.size();
  if (densities_k.size() != nk) {
    error = "periodic ECP derivatives densities_k size mismatch";
    return false;
  }
  for (std::size_t m = 0; m < nk; ++m) {
    if (densities_k[m].size() != nbf * nbf) {
      error = "periodic ECP derivatives density matrix dimension mismatch";
      return false;
    }
  }
  if (grad_out && grad_out->size() != 3u * nat) {
    error = "periodic ECP derivatives grad_out size mismatch";
    return false;
  }

  std::vector<ecp_grid_cpu::AO> base_aos;
  try {
    base_aos = ecp_grid_cpu::orbitals(system);
  } catch (const std::exception& ex) {
    error = std::string("periodic ECP AO derivative setup failed: ") + ex.what();
    return false;
  }
  if (base_aos.size() != nbf) {
    error = "periodic ECP AO count mismatch";
    return false;
  }

  std::vector<double> ao_extents(nbf, 0.0);
  for (std::size_t mu = 0; mu < nbf; ++mu) {
    ao_extents[mu] = shell_extent(*base_aos[mu].shell, screening_tolerance);
  }

  const auto [n_radial, n_polar] = select_periodic_ecp_quadrature(system);
  std::vector<EcpRadialPoint> radii;
  std::vector<EcpSpherePoint> sphere;
  ecp_quadrature(n_radial, n_polar, radii, sphere);
  const std::size_t nq = sphere.size();
  const unsigned nthreads = detail::resolve_ecp_worker_count(radii.size());
  const double val_screen = std::clamp(screening_tolerance, 1.0e-16, 1.0e-6) * 1.0e-2;

  std::vector<std::vector<double>> thread_grad(nthreads, std::vector<double>(3u * nat, 0.0));
  std::vector<std::array<double, 9>> thread_strain(nthreads, std::array<double, 9>{});

  for (std::size_t center = 0; center < nat; ++center) {
    const double r_ecp = ecp_center_actual_extent(system, center, radii, screening_tolerance);
    if (!(r_ecp > 0.0)) continue;
    const auto images =
        build_shifted_aos_for_center(cell, system, base_aos, ao_extents, center, r_ecp);
    if (images.empty()) continue;
    const auto phases = build_image_phases(kpoints, images);
    const std::size_t nimg = images.size();
    const auto& c_pos = system.atoms[center].position;

    detail::run_ecp_workers(nthreads, [&](unsigned tid, const std::atomic<bool>& cancelled) {
      const auto part = detail::strided_radial_partition(radii.size(), nthreads, tid);
      if (part.empty()) return;

      // Keep per-thread workspace O(nq) bounded rather than O(nimg * nq): cache
      // evaluated gradient jets for up to kMaxCachedGradImages active shifted
      // images per radial shell and re-evaluate overflow images during the
      // contraction pass.
      constexpr std::size_t kMaxCachedGradImages = 64u;
      std::vector<ecp_grid_cpu::Jet> one_img_jets(nq);
      std::vector<std::array<double, 3>> cached_grads;
      std::vector<std::size_t> active_grad_images;
      active_grad_images.reserve(std::min<std::size_t>(nimg, 256u));
      std::vector<std::uint8_t> ao_val_active(nbf);
      std::vector<std::uint8_t> ao_grad_active(nbf);
      std::vector<std::complex<double>> phi_k(nk * nbf * nq);
      std::vector<std::complex<double>> proj_k(nk * nbf * kProjectorCount);
      std::vector<std::complex<double>> psi_k(nk * nbf * nq);
      std::vector<std::complex<double>> ptilde_k(nk * nbf * kProjectorCount);

      for (std::size_t ridx = part.start; ridx < part.end; ridx += part.step) {
        if (cancelled.load(std::memory_order_acquire)) break;
        double potentials[generated::ecp_max_projector_angular + 2];
        generated::ecp_potentials(system.ecp_terms.data(),
                                  static_cast<int>(system.ecp_terms.size()), radii[ridx],
                                  static_cast<int>(center), potentials);
        const bool has_local = (potentials[0] != 0.0);
        bool has_nonlocal = false;
        double pot_max = std::abs(potentials[0]);
        for (int c = 1; c < generated::ecp_max_projector_angular + 2; ++c) {
          if (potentials[c] != 0.0) has_nonlocal = true;
          pot_max = std::max(pot_max, std::abs(potentials[c]));
        }
        if ((!has_local && !has_nonlocal) || pot_max <= val_screen * 1.0e-3) continue;

        const double r = radii[ridx].r;
        const double pot_weight_bound = std::max(1.0, pot_max);
        const double active_thresh = val_screen * 1.0e-3;
        active_grad_images.clear();
        bool any_val_active = false;
        std::fill(ao_val_active.begin(), ao_val_active.end(), 0u);
        std::fill(ao_grad_active.begin(), ao_grad_active.end(), 0u);
        if (has_local) std::fill(phi_k.begin(), phi_k.end(), std::complex<double>{0.0, 0.0});
        if (has_nonlocal) std::fill(proj_k.begin(), proj_k.end(), std::complex<double>{0.0, 0.0});

        // Screen value and gradient contributions independently: on a radial
        // shell near a contracted s/p radial node or at small r for l >= 1
        // shells centered on the ECP atom, |chi| can vanish while |grad chi| is
        // O(1), so value-only screening would silently drop nonzero gradient
        // and strain virial terms <grad chi_mu | V_ecp | chi_nu>.
        for (std::size_t idx = 0; idx < nimg; ++idx) {
          const auto& img = images[idx];
          if (img.distance_to_c - r > img.ao_extent) continue;
          const double ub = shell_sphere_upper_bound(*img.ao.shell, img.distance_to_c, r, true);
          if (ub * pot_weight_bound <= val_screen) continue;
          double max_val = 0.0;
          double max_grad = 0.0;
          for (std::size_t q = 0; q < nq; ++q) {
            const auto jet = generated::ecp_evaluate_ao<ecp_grid_cpu::Jet>(
                img.ao, img.ao.shell->primitives.data(), sphere[q], r, c_pos[0], c_pos[1], c_pos[2],
                /*derivatives=*/true);
            one_img_jets[q] = jet;
            max_val = std::max(max_val, std::abs(jet.v[0]));
            max_grad = std::max(
                max_grad, std::max({std::abs(jet.v[1]), std::abs(jet.v[2]), std::abs(jet.v[3])}));
          }
          const bool val_ok = (max_val * pot_weight_bound > active_thresh);
          const bool grad_ok = (max_grad * pot_weight_bound > active_thresh);
          if (!val_ok && !grad_ok) continue;

          const std::size_t mu = img.base_ao;
          if (grad_ok) {
            const std::size_t slot = active_grad_images.size();
            active_grad_images.push_back(idx);
            ao_grad_active[mu] = 1u;
            if (slot < kMaxCachedGradImages) {
              if (cached_grads.size() < (slot + 1u) * nq) {
                cached_grads.resize((slot + 1u) * nq);
              }
              auto* gdst = cached_grads.data() + slot * nq;
              for (std::size_t q = 0; q < nq; ++q) {
                gdst[q] = {one_img_jets[q].v[1], one_img_jets[q].v[2], one_img_jets[q].v[3]};
              }
            }
          }
          if (!val_ok) continue;
          any_val_active = true;
          ao_val_active[mu] = 1u;

          if (has_local) {
            for (std::size_t m = 0; m < nk; ++m) {
              const auto ph = phases[m * nimg + idx];
              auto* dst = phi_k.data() + (m * nbf + mu) * nq;
              for (std::size_t q = 0; q < nq; ++q) {
                dst[q] += ph * one_img_jets[q].v[0];
              }
            }
          }
          if (has_nonlocal) {
            double img_proj0[kProjectorCount]{};
            for (int pm = 0; pm < kProjectorCount; ++pm) {
              if (potentials[projector_channel_slot(pm)] == 0.0) continue;
              double acc = 0.0;
              for (std::size_t q = 0; q < nq; ++q) {
                acc += sphere[q].weight * sphere[q].harmonics[pm] * one_img_jets[q].v[0];
              }
              img_proj0[pm] = acc;
            }
            for (std::size_t m = 0; m < nk; ++m) {
              const auto ph = phases[m * nimg + idx];
              auto* dst = proj_k.data() + (m * nbf + mu) * kProjectorCount;
              for (int pm = 0; pm < kProjectorCount; ++pm) {
                if (potentials[projector_channel_slot(pm)] == 0.0) continue;
                dst[pm] += ph * img_proj0[pm];
              }
            }
          }
        }
        if (active_grad_images.empty() || !any_val_active) continue;

        // Form density-contracted ket fields Psi_{mu,k} = sum_nu D_{nu,mu}(k) Phi_{nu,k}
        // and Ptilde_{mu,k} = sum_nu D_{nu,mu}(k) P_{nu,k} for every AO mu with a
        // nonzero gradient against every AO nu with a nonzero value.
        for (std::size_t m = 0; m < nk; ++m) {
          const auto& d_mat = densities_k[m];
          for (std::size_t mu = 0; mu < nbf; ++mu) {
            if (!ao_grad_active[mu]) continue;
            if (has_local) {
              auto* psi_mu = psi_k.data() + (m * nbf + mu) * nq;
              std::fill(psi_mu, psi_mu + nq, std::complex<double>{0.0, 0.0});
              for (std::size_t nu = 0; nu < nbf; ++nu) {
                if (!ao_val_active[nu]) continue;
                const auto d_nu_mu = d_mat[nu * nbf + mu];
                const auto* phi_nu = phi_k.data() + (m * nbf + nu) * nq;
                for (std::size_t q = 0; q < nq; ++q) {
                  psi_mu[q] += d_nu_mu * phi_nu[q];
                }
              }
            }
            if (has_nonlocal) {
              auto* pt_mu = ptilde_k.data() + (m * nbf + mu) * kProjectorCount;
              std::fill(pt_mu, pt_mu + kProjectorCount, std::complex<double>{0.0, 0.0});
              for (std::size_t nu = 0; nu < nbf; ++nu) {
                if (!ao_val_active[nu]) continue;
                const auto d_nu_mu = d_mat[nu * nbf + mu];
                const auto* pr_nu = proj_k.data() + (m * nbf + nu) * kProjectorCount;
                for (int pm = 0; pm < kProjectorCount; ++pm) {
                  if (potentials[projector_channel_slot(pm)] == 0.0) continue;
                  pt_mu[pm] += d_nu_mu * pr_nu[pm];
                }
              }
            }
          }
        }

        // Contract each active shifted AO image's gradient jet against Psi and Ptilde
        // to obtain both atomic nuclear gradients and homogeneous strain virials.
        for (std::size_t slot = 0; slot < active_grad_images.size(); ++slot) {
          const std::size_t idx = active_grad_images[slot];
          const auto& img = images[idx];
          const std::size_t mu = img.base_ao;
          const std::array<double, 3>* g_src = nullptr;
          if (slot < kMaxCachedGradImages) {
            g_src = cached_grads.data() + slot * nq;
          } else {
            for (std::size_t q = 0; q < nq; ++q) {
              one_img_jets[q] = generated::ecp_evaluate_ao<ecp_grid_cpu::Jet>(
                  img.ao, img.ao.shell->primitives.data(), sphere[q], r, c_pos[0], c_pos[1],
                  c_pos[2], /*derivatives=*/true);
            }
          }
          std::array<double, 3> g_vec{0.0, 0.0, 0.0};

          if (has_local) {
            for (std::size_t q = 0; q < nq; ++q) {
              double weight_re = 0.0;
              for (std::size_t m = 0; m < nk; ++m) {
                const auto prod =
                    std::conj(phases[m * nimg + idx]) * psi_k[(m * nbf + mu) * nq + q];
                weight_re += kpoints[m].weight * prod.real();
              }
              const double scale = 2.0 * potentials[0] * sphere[q].weight * weight_re;
              const double gx = g_src ? g_src[q][0] : one_img_jets[q].v[1];
              const double gy = g_src ? g_src[q][1] : one_img_jets[q].v[2];
              const double gz = g_src ? g_src[q][2] : one_img_jets[q].v[3];
              g_vec[0] += scale * gx;
              g_vec[1] += scale * gy;
              g_vec[2] += scale * gz;
            }
          }

          if (has_nonlocal) {
            for (int pm = 0; pm < kProjectorCount; ++pm) {
              const double pot = potentials[projector_channel_slot(pm)];
              if (pot == 0.0) continue;
              double pg[3]{0.0, 0.0, 0.0};
              for (std::size_t q = 0; q < nq; ++q) {
                const double wh = sphere[q].weight * sphere[q].harmonics[pm];
                const double gx = g_src ? g_src[q][0] : one_img_jets[q].v[1];
                const double gy = g_src ? g_src[q][1] : one_img_jets[q].v[2];
                const double gz = g_src ? g_src[q][2] : one_img_jets[q].v[3];
                pg[0] += wh * gx;
                pg[1] += wh * gy;
                pg[2] += wh * gz;
              }
              double weight_re = 0.0;
              for (std::size_t m = 0; m < nk; ++m) {
                const auto prod = std::conj(phases[m * nimg + idx]) *
                                  ptilde_k[(m * nbf + mu) * kProjectorCount + pm];
                weight_re += kpoints[m].weight * prod.real();
              }
              const double scale = 2.0 * pot * weight_re;
              g_vec[0] += scale * pg[0];
              g_vec[1] += scale * pg[1];
              g_vec[2] += scale * pg[2];
            }
          }

          if (grad_out) {
            for (int a = 0; a < 3; ++a) {
              thread_grad[tid][3u * img.atom_index + static_cast<std::size_t>(a)] += g_vec[a];
              thread_grad[tid][3u * center + static_cast<std::size_t>(a)] -= g_vec[a];
            }
          }
          if (strain_grad_out) {
            for (int a = 0; a < 3; ++a) {
              for (int b = 0; b < 3; ++b) {
                thread_strain[tid][static_cast<std::size_t>(3 * a + b)] +=
                    g_vec[a] * img.shift_from_c[b];
              }
            }
          }
        }
      }
    });
  }

  for (unsigned tid = 0; tid < nthreads; ++tid) {
    if (grad_out) {
      for (std::size_t i = 0; i < 3u * nat; ++i) {
        (*grad_out)[i] += thread_grad[tid][i];
      }
    }
    if (strain_grad_out) {
      for (std::size_t i = 0; i < 9u; ++i) {
        (*strain_grad_out)[i] += thread_strain[tid][i];
      }
    }
  }
  return true;
}

bool add_periodic_ecp_gamma_derivatives(const core::PeriodicCell& cell, const core::System& system,
                                        const std::vector<double>& density,
                                        double screening_tolerance, std::vector<double>* grad_out,
                                        std::array<double, 9>* strain_grad_out,
                                        std::string& error) {
  if (system.ecp_terms.empty() || (!grad_out && !strain_grad_out)) return true;
  const std::size_t nbf = molecule::ao_count(system);
  if (density.size() != nbf * nbf) {
    error = "periodic Gamma ECP derivatives density dimension mismatch";
    return false;
  }
  std::vector<core::PeriodicKPoint> gamma_k(1);
  gamma_k[0].fractional = {0.0, 0.0, 0.0};
  gamma_k[0].weight = 1.0;
  std::vector<std::vector<std::complex<double>>> densities_k(
      1, std::vector<std::complex<double>>(nbf * nbf));
  for (std::size_t i = 0; i < nbf * nbf; ++i) {
    densities_k[0][i] = {density[i], 0.0};
  }
  return add_periodic_ecp_kpoints_derivatives(
      cell, system, gamma_k, densities_k, screening_tolerance, grad_out, strain_grad_out, error);
}

}  // namespace generativeqc::integrals
