#include "integrals/external_electrostatics.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <vector>

#include "integrals/s_integrals.hpp"
#include "integrals/s_integrals_internal.hpp"
#include "molecule/basis.hpp"

namespace generativeqc::integrals {
namespace {

using detail::CoulombAuxiliary;
using detail::fill_coulomb;
using detail::fill_hermite;
using detail::HermiteCoefficients;
using detail::Jet;
using detail::product_center;
using detail::run_df_host_parallel;
using detail::Vec3;

constexpr double kMinPointChargeDistanceSq = 1.0e-18;  // (1e-9 Bohr)^2
constexpr double kImageResponseSymmetryTol = 1.0e-10;

struct CartesianAoInfo {
  const core::Shell* shell{};
  molecule::CartesianComponent angular{};
  double component_normalization{};
};

std::vector<CartesianAoInfo> build_cartesian_aos(const core::System& system) {
  std::vector<CartesianAoInfo> aos;
  aos.reserve(molecule::cartesian_ao_count(system));
  for (const auto& shell : system.shells) {
    const auto comps = molecule::cartesian_components(shell.angular_momentum);
    for (const auto& comp : comps) {
      aos.push_back({&shell, comp, molecule::cartesian_component_normalization(comp)});
    }
  }
  return aos;
}

/** Pull back a public (Cartesian or spherical) AO matrix weight D_pub to the
 * Cartesian AO basis so Tr(D_pub * V_pub) == Tr(D_cart * V_cart). */
std::vector<double> pullback_density_to_cartesian(const core::System& system,
                                                  std::span<const double> public_density,
                                                  std::size_t cartesian_nbf) {
  const std::size_t public_nbf = molecule::ao_count(system);
  if (public_density.size() != public_nbf * public_nbf) {
    throw std::invalid_argument("external electrostatics density shape does not match AO basis");
  }
  if (system.basis_representation != GENERATIVEQC_BASIS_SPHERICAL) {
    return std::vector<double>(public_density.begin(), public_density.end());
  }

  // Build sparse map: public AO -> list of (cartesian AO index, coefficient).
  struct Term {
    std::size_t cart_ao;
    double coeff;
  };
  std::vector<std::vector<Term>> expansions;
  expansions.reserve(public_nbf);
  std::size_t cart_offset = 0;
  for (const auto& shell : system.shells) {
    const auto comps = molecule::cartesian_components(shell.angular_momentum);
    const auto shell_expansions =
        molecule::ao_expansions(shell.angular_momentum, system.basis_representation);
    for (const auto& ao_exp : shell_expansions) {
      std::vector<Term> row;
      row.reserve(ao_exp.size());
      for (const auto& term : ao_exp) {
        const auto it = std::find(comps.begin(), comps.end(), term.component);
        if (it == comps.end()) {
          throw std::runtime_error("spherical expansion component missing from Cartesian shell");
        }
        row.push_back(
            {cart_offset + static_cast<std::size_t>(it - comps.begin()), term.coefficient});
      }
      expansions.push_back(std::move(row));
    }
    cart_offset += comps.size();
  }

  std::vector<double> cart_density(cartesian_nbf * cartesian_nbf, 0.0);
  for (std::size_t mu = 0; mu < public_nbf; ++mu) {
    const auto& row_mu = expansions[mu];
    for (std::size_t nu = 0; nu < public_nbf; ++nu) {
      const double w = public_density[mu * public_nbf + nu];
      if (w == 0.0) continue;
      const auto& row_nu = expansions[nu];
      for (const auto& a : row_mu) {
        const double wa = w * a.coeff;
        double* dst_row = cart_density.data() + a.cart_ao * cartesian_nbf;
        for (const auto& b : row_nu) {
          dst_row[b.cart_ao] += wa * b.coeff;
        }
      }
    }
  }
  return cart_density;
}

/** Contract precomputed Hermite coefficients against Coulomb auxiliary tensor
 * at one external center. Single-source-of-truth recurrence from fill_hermite
 * and fill_coulomb. */
inline Jet contract_hermite_coulomb(const std::array<HermiteCoefficients, 3>& hermite,
                                    const molecule::CartesianComponent& angular_a,
                                    const molecule::CartesianComponent& angular_b, double p,
                                    const Vec3& product, const Vec3& center) {
  const unsigned maximum =
      angular_a[0] + angular_a[1] + angular_a[2] + angular_b[0] + angular_b[1] + angular_b[2];
  const CoulombAuxiliary auxiliary = fill_coulomb(maximum, p, product, center);
  Jet value(0.0, product[0].derivative.size());
  for (unsigned t = 0; t <= angular_a[0] + angular_b[0]; ++t) {
    const Jet& ex = hermite[0].at(angular_a[0], angular_b[0], t);
    for (unsigned u = 0; u <= angular_a[1] + angular_b[1]; ++u) {
      const Jet ex_ey = ex * hermite[1].at(angular_a[1], angular_b[1], u);
      for (unsigned v = 0; v <= angular_a[2] + angular_b[2]; ++v) {
        value =
            value + ex_ey * hermite[2].at(angular_a[2], angular_b[2], v) * auxiliary.at(0, t, u, v);
      }
    }
  }
  return (2.0 * std::numbers::pi / p) * value;
}

}  // namespace

std::vector<double> pullback_public_density_to_cartesian(const core::System& system,
                                                         std::span<const double> public_density) {
  return pullback_density_to_cartesian(system, public_density,
                                       molecule::cartesian_ao_count(system));
}

bool validate_external_electrostatics(const core::System& system, std::string* detail) {
  const auto fail = [&](const char* message) {
    if (detail) *detail = message;
    return false;
  };
  const auto& ext = system.external_electrostatics;
  for (const auto& pc : ext.point_charges) {
    if (!std::isfinite(pc.charge) || !std::isfinite(pc.position[0]) ||
        !std::isfinite(pc.position[1]) || !std::isfinite(pc.position[2])) {
      return fail("external point charge has nonfinite coordinate or charge");
    }
    for (const auto& atom : system.atoms) {
      const double dx = atom.position[0] - pc.position[0];
      const double dy = atom.position[1] - pc.position[1];
      const double dz = atom.position[2] - pc.position[2];
      const double r2 = dx * dx + dy * dy + dz * dz;
      if (!std::isfinite(r2) || r2 <= kMinPointChargeDistanceSq) {
        return fail("external point charge coincides with a QM nucleus");
      }
    }
  }
  const std::size_t natoms = system.atoms.size();
  if (!ext.periodic_mm_shift.empty()) {
    if (ext.periodic_mm_shift.size() != natoms) {
      return fail("periodic MM shift length does not match QM atom count");
    }
    for (double v : ext.periodic_mm_shift) {
      if (!std::isfinite(v)) return fail("periodic MM shift contains nonfinite value");
    }
  }
  if (!ext.periodic_image_response.empty()) {
    if (ext.periodic_image_response.size() != natoms * natoms) {
      return fail("periodic image-response matrix size does not match atom_count^2");
    }
    for (double v : ext.periodic_image_response) {
      if (!std::isfinite(v)) return fail("periodic image-response matrix contains nonfinite");
    }
    for (std::size_t i = 0; i < natoms; ++i) {
      for (std::size_t j = i + 1; j < natoms; ++j) {
        const double aij = ext.periodic_image_response[i * natoms + j];
        const double aji = ext.periodic_image_response[j * natoms + i];
        // Scale by 0.25 before differencing so extreme finite opposite-sign
        // values (e.g. +/-1e308) cannot overflow the difference or scale to inf.
        const double q_aij = 0.25 * aij;
        const double q_aji = 0.25 * aji;
        const double q_scale = 0.25 + std::max(std::abs(q_aij), std::abs(q_aji));
        if (std::abs(q_aij - q_aji) > kImageResponseSymmetryTol * q_scale) {
          return fail("periodic image-response matrix must be symmetric");
        }
      }
    }
  }
  return true;
}

double external_point_charge_nuclear_energy(const core::System& system) {
  const auto& pcs = system.external_electrostatics.point_charges;
  if (pcs.empty()) return 0.0;
  double energy = 0.0;
  for (const auto& atom : system.atoms) {
    const double zi = static_cast<double>(atom.ionic_charge());
    if (zi == 0.0) continue;
    for (const auto& pc : pcs) {
      if (pc.charge == 0.0) continue;
      const double dx = atom.position[0] - pc.position[0];
      const double dy = atom.position[1] - pc.position[1];
      const double dz = atom.position[2] - pc.position[2];
      const double r2 = dx * dx + dy * dy + dz * dz;
      if (r2 <= kMinPointChargeDistanceSq) {
        throw std::invalid_argument("external point charge coincides with a QM nucleus");
      }
      energy += zi * pc.charge / std::sqrt(r2);
    }
  }
  return energy;
}

void add_external_point_charge_one_electron_cartesian(const core::System& system,
                                                      std::vector<double>& hcore_cartesian,
                                                      double& nuclear_repulsion) {
  const auto& pcs = system.external_electrostatics.point_charges;
  if (pcs.empty()) return;

  std::string detail;
  if (!validate_external_electrostatics(system, &detail)) {
    throw std::invalid_argument(detail);
  }

  nuclear_repulsion += external_point_charge_nuclear_energy(system);

  const auto aos = build_cartesian_aos(system);
  const std::size_t n = aos.size();
  if (hcore_cartesian.size() != n * n) {
    throw std::invalid_argument("Cartesian Hcore matrix size mismatch in external electrostatics");
  }

  std::vector<Vec3> atom_centers;
  atom_centers.reserve(system.atoms.size());
  for (const auto& atom : system.atoms) {
    atom_centers.push_back(
        {Jet(atom.position[0], 0), Jet(atom.position[1], 0), Jet(atom.position[2], 0)});
  }
  std::vector<Vec3> pc_centers;
  pc_centers.reserve(pcs.size());
  for (const auto& pc : pcs) {
    pc_centers.push_back({Jet(pc.position[0], 0), Jet(pc.position[1], 0), Jet(pc.position[2], 0)});
  }

  // Parallelize over upper-triangular AO pairs (i, j) with j <= i.
  struct Pair {
    std::size_t i;
    std::size_t j;
  };
  std::vector<Pair> pairs;
  pairs.reserve(n * (n + 1) / 2);
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = 0; j <= i; ++j) pairs.push_back({i, j});
  }

  std::vector<double> v_ext(n * n, 0.0);
  run_df_host_parallel(pairs.size(), [&](unsigned tid, unsigned nthreads) {
    for (std::size_t idx = tid; idx < pairs.size(); idx += nthreads) {
      const std::size_t i = pairs[idx].i;
      const std::size_t j = pairs[idx].j;
      const auto& a = aos[i];
      const auto& b = aos[j];
      const Vec3& center_a = atom_centers[a.shell->atom_index];
      const Vec3& center_b = atom_centers[b.shell->atom_index];
      const double angular_norm = a.component_normalization * b.component_normalization;

      double sum = 0.0;
      for (const auto& pa : a.shell->primitives) {
        for (const auto& pb : b.shell->primitives) {
          const double p = pa.exponent + pb.exponent;
          const Vec3 prod = product_center(pa.exponent, center_a, pb.exponent, center_b);
          // Hermite expansion depends only on Gaussian pair (a, b), not on MM center.
          const std::array<HermiteCoefficients, 3> hermite{
              fill_hermite(a.angular[0], b.angular[0], prod[0], center_a[0], center_b[0],
                           pa.exponent, pb.exponent),
              fill_hermite(a.angular[1], b.angular[1], prod[1], center_a[1], center_b[1],
                           pa.exponent, pb.exponent),
              fill_hermite(a.angular[2], b.angular[2], prod[2], center_a[2], center_b[2],
                           pa.exponent, pb.exponent)};
          const double coeff = angular_norm * pa.coefficient * pb.coefficient;
          double prim_sum = 0.0;
          for (std::size_t m = 0; m < pcs.size(); ++m) {
            if (pcs[m].charge == 0.0) continue;
            const Jet val =
                contract_hermite_coulomb(hermite, a.angular, b.angular, p, prod, pc_centers[m]);
            prim_sum -= pcs[m].charge * val.value;
          }
          sum += coeff * prim_sum;
        }
      }
      v_ext[i * n + j] = sum;
      v_ext[j * n + i] = sum;
    }
  });

  for (std::size_t k = 0; k < n * n; ++k) hcore_cartesian[k] += v_ext[k];
}

void evaluate_external_point_charge_gradients_cpu(const core::System& system,
                                                  std::span<const double> total_density,
                                                  std::vector<double>& qm_gradient_add,
                                                  std::vector<double>& mm_gradient_out) {
  const auto& pcs = system.external_electrostatics.point_charges;
  const std::size_t natoms = system.atoms.size();
  const std::size_t n_mm = pcs.size();
  if (qm_gradient_add.size() != 3 * natoms) {
    throw std::invalid_argument("QM gradient buffer size mismatch in external electrostatics");
  }
  mm_gradient_out.assign(3 * n_mm, 0.0);
  if (n_mm == 0) return;

  // 1. Nuclear-to-MM point-charge Coulomb repulsion gradients (+dE/dR).
  for (std::size_t atom_idx = 0; atom_idx < natoms; ++atom_idx) {
    const auto& atom = system.atoms[atom_idx];
    const double zi = static_cast<double>(atom.ionic_charge());
    if (zi == 0.0) continue;
    for (std::size_t m = 0; m < n_mm; ++m) {
      const double qm = pcs[m].charge;
      if (qm == 0.0) continue;
      const double dx = atom.position[0] - pcs[m].position[0];
      const double dy = atom.position[1] - pcs[m].position[1];
      const double dz = atom.position[2] - pcs[m].position[2];
      const double r2 = dx * dx + dy * dy + dz * dz;
      const double r3 = r2 * std::sqrt(r2);
      const double factor = -zi * qm / r3;
      qm_gradient_add[3 * atom_idx + 0] += factor * dx;
      qm_gradient_add[3 * atom_idx + 1] += factor * dy;
      qm_gradient_add[3 * atom_idx + 2] += factor * dz;
      mm_gradient_out[3 * m + 0] -= factor * dx;
      mm_gradient_out[3 * m + 1] -= factor * dy;
      mm_gradient_out[3 * m + 2] -= factor * dz;
    }
  }

  // 2. Electronic-to-MM point-charge gradients (+d/dR Tr(D V_ext)).
  const auto aos = build_cartesian_aos(system);
  const std::size_t n = aos.size();
  const auto d_cart = pullback_density_to_cartesian(system, total_density, n);

  struct ActivePair {
    std::size_t i;
    std::size_t j;
    double sym_weight;
  };
  std::vector<ActivePair> pairs;
  pairs.reserve(n * (n + 1) / 2);
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = 0; j <= i; ++j) {
      const double dij = 0.5 * (d_cart[i * n + j] + d_cart[j * n + i]);
      const double w = (i == j) ? dij : (2.0 * dij);
      if (w == 0.0) continue;
      pairs.push_back({i, j, w});
    }
  }
  if (pairs.empty()) return;

  // Parallelize over upper-triangular active AO pairs so fill_hermite is hoisted
  // once per primitive pair across all MM point charges. Each worker accumulates
  // into private QM and MM buffers to guarantee deterministic reduction.
  const unsigned nthreads = detail::df_host_worker_count(pairs.size());
  std::vector<std::vector<double>> worker_qm(nthreads, std::vector<double>(3 * natoms, 0.0));
  std::vector<std::vector<double>> worker_mm(nthreads, std::vector<double>(3 * n_mm, 0.0));

  std::vector<Vec3> pc_centers;
  pc_centers.reserve(n_mm);
  for (const auto& pc : pcs) {
    pc_centers.push_back({Jet(pc.position[0], 6), Jet(pc.position[1], 6), Jet(pc.position[2], 6)});
  }

  detail::run_df_host_parallel_workers(nthreads, [&](unsigned tid, unsigned stride) {
    auto& qm_local = worker_qm[tid];
    auto& mm_local = worker_mm[tid];
    for (std::size_t idx = tid; idx < pairs.size(); idx += stride) {
      const auto& pair = pairs[idx];
      const auto& a = aos[pair.i];
      const auto& b = aos[pair.j];
      const std::size_t atom_a = a.shell->atom_index;
      const std::size_t atom_b = b.shell->atom_index;
      const auto& pos_a = system.atoms[atom_a].position;
      const auto& pos_b = system.atoms[atom_b].position;

      // 6 inline Jet slots: 0..2 = A_xyz, 3..5 = B_xyz.
      // By translational invariance, dI/dP = -(dI/dA + dI/dB), exact even when atom_a == atom_b.
      const Vec3 center_a{Jet::variable(pos_a[0], 6, 0), Jet::variable(pos_a[1], 6, 1),
                          Jet::variable(pos_a[2], 6, 2)};
      const Vec3 center_b{Jet::variable(pos_b[0], 6, 3), Jet::variable(pos_b[1], 6, 4),
                          Jet::variable(pos_b[2], 6, 5)};
      const double pair_prefactor =
          pair.sym_weight * a.component_normalization * b.component_normalization;

      for (const auto& pa : a.shell->primitives) {
        for (const auto& pb : b.shell->primitives) {
          const double p = pa.exponent + pb.exponent;
          const Vec3 prod = product_center(pa.exponent, center_a, pb.exponent, center_b);
          const std::array<HermiteCoefficients, 3> hermite{
              fill_hermite(a.angular[0], b.angular[0], prod[0], center_a[0], center_b[0],
                           pa.exponent, pb.exponent),
              fill_hermite(a.angular[1], b.angular[1], prod[1], center_a[1], center_b[1],
                           pa.exponent, pb.exponent),
              fill_hermite(a.angular[2], b.angular[2], prod[2], center_a[2], center_b[2],
                           pa.exponent, pb.exponent)};
          const double coeff = pair_prefactor * pa.coefficient * pb.coefficient;
          for (std::size_t m = 0; m < n_mm; ++m) {
            const double qm = pcs[m].charge;
            if (qm == 0.0) continue;
            const Jet val =
                contract_hermite_coulomb(hermite, a.angular, b.angular, p, prod, pc_centers[m]);
            const double scale = -qm * coeff;
            for (std::size_t axis = 0; axis < 3; ++axis) {
              const double d_a = scale * val.derivative[axis];
              const double d_b = scale * val.derivative[3 + axis];
              qm_local[3 * atom_a + axis] += d_a;
              qm_local[3 * atom_b + axis] += d_b;
              mm_local[3 * m + axis] -= (d_a + d_b);
            }
          }
        }
      }
    }
  });

  for (unsigned tid = 0; tid < nthreads; ++tid) {
    for (std::size_t k = 0; k < 3 * natoms; ++k) qm_gradient_add[k] += worker_qm[tid][k];
    for (std::size_t k = 0; k < 3 * n_mm; ++k) mm_gradient_out[k] += worker_mm[tid][k];
  }
}

std::vector<std::uint32_t> public_ao_atom_indices(const core::System& system) {
  std::vector<std::uint32_t> indices;
  indices.reserve(molecule::ao_count(system));
  for (const auto& shell : system.shells) {
    const std::size_t count =
        molecule::shell_ao_count(shell.angular_momentum, system.basis_representation);
    indices.insert(indices.end(), count, shell.atom_index);
  }
  return indices;
}

std::vector<double> compute_mulliken_charges(const core::System& system,
                                             std::span<const double> total_density,
                                             std::span<const double> overlap) {
  const std::size_t natoms = system.atoms.size();
  const auto ao_atoms = public_ao_atom_indices(system);
  const std::size_t n = ao_atoms.size();
  if (total_density.size() != n * n || overlap.size() != n * n) {
    throw std::invalid_argument("Mulliken charge density/overlap shape mismatch");
  }
  std::vector<double> charges(natoms, 0.0);
  for (std::size_t i = 0; i < natoms; ++i) {
    charges[i] = static_cast<double>(system.atoms[i].ionic_charge());
  }
  for (std::size_t mu = 0; mu < n; ++mu) {
    const double* d_row = total_density.data() + mu * n;
    const double* s_row = overlap.data() + mu * n;
    double pop = 0.0;
    for (std::size_t nu = 0; nu < n; ++nu) pop += d_row[nu] * s_row[nu];
    charges[ao_atoms[mu]] -= pop;
  }
  return charges;
}

PeriodicMullikenEvaluation evaluate_periodic_mulliken(const core::System& system,
                                                      std::span<const double> total_density,
                                                      std::span<const double> overlap,
                                                      std::span<double> fock_add_alpha,
                                                      std::span<double> fock_add_beta) {
  PeriodicMullikenEvaluation out;
  out.mulliken_charges = compute_mulliken_charges(system, total_density, overlap);
  const auto& ext = system.external_electrostatics;
  const std::size_t natoms = system.atoms.size();
  out.atom_potential.assign(natoms, 0.0);
  if (!ext.has_periodic_mulliken()) return out;

  const bool has_b = !ext.periodic_mm_shift.empty();
  const bool has_a = !ext.periodic_image_response.empty();
  double e_linear = 0.0;
  double e_quad = 0.0;
  for (std::size_t i = 0; i < natoms; ++i) {
    const double bi = has_b ? ext.periodic_mm_shift[i] : 0.0;
    double aq_i = 0.0;
    if (has_a) {
      const double* a_row = ext.periodic_image_response.data() + i * natoms;
      for (std::size_t j = 0; j < natoms; ++j) aq_i += a_row[j] * out.mulliken_charges[j];
    }
    out.atom_potential[i] = bi + aq_i;
    e_linear += out.mulliken_charges[i] * bi;
    e_quad += out.mulliken_charges[i] * aq_i;
  }
  out.energy = e_linear + 0.5 * e_quad;

  // Tr(D * dF_per) = -sum_I (Z_I^ion - q_I) * V_I.
  double fock_dot = 0.0;
  for (std::size_t i = 0; i < natoms; ++i) {
    const double n_elec_i =
        static_cast<double>(system.atoms[i].ionic_charge()) - out.mulliken_charges[i];
    fock_dot -= n_elec_i * out.atom_potential[i];
  }
  out.fock_density_dot = fock_dot;

  if (!fock_add_alpha.empty() || !fock_add_beta.empty()) {
    const auto ao_atoms = public_ao_atom_indices(system);
    const std::size_t n = ao_atoms.size();
    if ((!fock_add_alpha.empty() && fock_add_alpha.size() != n * n) ||
        (!fock_add_beta.empty() && fock_add_beta.size() != n * n)) {
      throw std::invalid_argument("periodic Mulliken Fock matrix shape mismatch");
    }
    for (std::size_t mu = 0; mu < n; ++mu) {
      const double v_mu = out.atom_potential[ao_atoms[mu]];
      for (std::size_t nu = 0; nu < n; ++nu) {
        const std::size_t idx = mu * n + nu;
        const double df = -0.5 * (v_mu + out.atom_potential[ao_atoms[nu]]) * overlap[idx];
        if (!fock_add_alpha.empty()) fock_add_alpha[idx] += df;
        if (!fock_add_beta.empty()) fock_add_beta[idx] += df;
      }
    }
  }
  return out;
}

void add_periodic_mulliken_nuclear_gradient(const core::System& system,
                                            std::span<const double> total_density,
                                            std::span<const double> atom_potential,
                                            std::vector<double>& qm_gradient_add) {
  if (!system.external_electrostatics.has_periodic_mulliken()) return;
  const auto ao_atoms = public_ao_atom_indices(system);
  const std::size_t n = ao_atoms.size();
  const std::size_t ncoord = 3 * system.atoms.size();
  if (total_density.size() != n * n || atom_potential.size() != system.atoms.size() ||
      qm_gradient_add.size() != ncoord) {
    throw std::invalid_argument("periodic Mulliken gradient input shape mismatch");
  }
  std::vector<double> overlap_weights(n * n, 0.0);
  for (std::size_t mu = 0; mu < n; ++mu) {
    const double v_mu = atom_potential[ao_atoms[mu]];
    for (std::size_t nu = 0; nu < n; ++nu) {
      const std::size_t idx = mu * n + nu;
      overlap_weights[idx] = -0.5 * (v_mu + atom_potential[ao_atoms[nu]]) * total_density[idx];
    }
  }
  const std::vector<double> zeros(n * n, 0.0);
  const auto grad_per = contract_weighted_one_electron_derivative(
      system, overlap_weights, zeros, /*include_nuclear_repulsion=*/false,
      /*include_ecp_residual=*/false);
  for (std::size_t k = 0; k < ncoord; ++k) qm_gradient_add[k] += grad_per[k];
}

}  // namespace generativeqc::integrals
