#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "generativeqc/f12.h"
#include "generativeqc/generativeqc.h"
#include "integrals/f12_geminal.hpp"
#include "integrals/s_integrals.hpp"
#include "molecule/basis.hpp"

#if GENERATIVEQC_HAS_CUDA
#include <cuda_runtime_api.h>
#endif

namespace {

void require(bool condition, const std::string& message) {
  if (!condition) {
    throw std::runtime_error("test_f12_molecular failure: " + message);
  }
}

void update_max_finite(double& worst, double value, const char* label) {
  require(std::isfinite(value), std::string("non-finite value in ") + label);
  worst = std::max(worst, std::abs(value));
}

void require_near(double actual, double reference, double tol, const std::string& label) {
  require(std::isfinite(actual) && std::isfinite(reference), label + " contains non-finite value");
  const double err = std::abs(actual - reference);
  require(std::isfinite(err) && err < tol, label + " mismatch: actual=" + std::to_string(actual) +
                                               " ref=" + std::to_string(reference) +
                                               " err=" + std::to_string(err));
}

struct ShellBuilder {
  std::vector<generativeqc_atom> atoms;
  std::vector<generativeqc_shell> shells;
  std::vector<generativeqc_primitive> primitives;
  int charge{0};
  uint32_t multiplicity{1};
  generativeqc_basis_representation representation{GENERATIVEQC_BASIS_SPHERICAL};

  void add_shell(uint32_t atom_index, uint32_t angular_momentum,
                 const std::vector<std::pair<double, double>>& prims) {
    generativeqc_shell sh{};
    sh.atom_index = atom_index;
    sh.angular_momentum = angular_momentum;
    sh.primitive_offset = static_cast<uint32_t>(primitives.size());
    sh.primitive_count = static_cast<uint32_t>(prims.size());
    shells.push_back(sh);
    for (const auto& [exp, coeff] : prims) {
      primitives.push_back(generativeqc_primitive{exp, coeff});
    }
  }

  generativeqc_system* create(generativeqc_context* ctx) const {
    generativeqc_system_descriptor desc{};
    desc.struct_size = sizeof(desc);
    desc.abi_version = GENERATIVEQC_ABI_VERSION;
    desc.atoms = atoms.data();
    desc.atom_count = static_cast<uint32_t>(atoms.size());
    desc.shells = shells.data();
    desc.shell_count = static_cast<uint32_t>(shells.size());
    desc.primitives = primitives.data();
    desc.primitive_count = static_cast<uint32_t>(primitives.size());
    desc.charge = charge;
    desc.multiplicity = multiplicity;
    desc.basis_representation = representation;
    generativeqc_system* sys = nullptr;
    const auto status = generativeqc_system_create(ctx, &desc, &sys);
    require(status == GENERATIVEQC_STATUS_SUCCESS && sys != nullptr,
            "generativeqc_system_create failed with status " + std::to_string(status));
    return sys;
  }

  generativeqc::core::System to_core_system() const {
    generativeqc::core::System sys;
    sys.charge = charge;
    sys.multiplicity = multiplicity;
    sys.basis_representation = representation;
    for (const auto& a : atoms) {
      generativeqc::core::Atom atom{};
      atom.atomic_number = a.atomic_number;
      atom.position = {a.x, a.y, a.z};
      sys.atoms.push_back(atom);
    }
    for (const auto& s : shells) {
      generativeqc::core::Shell sh{};
      sh.atom_index = s.atom_index;
      sh.angular_momentum = s.angular_momentum;
      for (uint32_t k = 0; k < s.primitive_count; ++k) {
        const auto& p = primitives[s.primitive_offset + k];
        sh.primitives.push_back(generativeqc::core::Primitive{p.exponent, p.coefficient});
      }
      sys.shells.push_back(std::move(sh));
    }
    std::string detail;
    require(
        generativeqc::molecule::validate_and_normalize(sys, detail) == GENERATIVEQC_STATUS_SUCCESS,
        "validate_and_normalize failed: " + detail);
    return sys;
  }
};

void add_h_obs(ShellBuilder& b, uint32_t atom) {
  // cc-pVDZ H (3s->1s, 1s, 1p).
  b.add_shell(atom, 0, {{13.01, 0.019685}, {1.962, 0.137977}, {0.4446, 0.478148}});
  b.add_shell(atom, 0, {{0.1220, 1.0}});
  b.add_shell(atom, 1, {{0.727, 1.0}});
}

void add_h_cabs(ShellBuilder& b, uint32_t atom) {
  // Complementary s/p/d CABS shells on H.
  b.add_shell(atom, 0, {{2.80, 1.0}});
  b.add_shell(atom, 1, {{1.85, 1.0}});
  b.add_shell(atom, 1, {{0.28, 1.0}});
  b.add_shell(atom, 2, {{1.05, 1.0}});
}

void add_h_aux(ShellBuilder& b, uint32_t atom) {
  // Compact well-conditioned s/p/d DF auxiliary basis on H.
  for (double exp : {24.0, 6.2, 1.85, 0.55, 0.17}) {
    b.add_shell(atom, 0, {{exp, 1.0}});
  }
  for (double exp : {4.5, 1.35, 0.40}) {
    b.add_shell(atom, 1, {{exp, 1.0}});
  }
  for (double exp : {2.1, 0.65}) {
    b.add_shell(atom, 2, {{exp, 1.0}});
  }
}

void add_li_obs(ShellBuilder& b, uint32_t atom) {
  // Compact DZ+P Li orbital basis (core 1s + valence 2s/2s' + 2p).
  b.add_shell(atom, 0,
              {{921.3, 0.001367},
               {138.7, 0.010425},
               {31.94, 0.049859},
               {9.353, 0.160701},
               {3.158, 0.344604},
               {1.157, 0.425197}});
  b.add_shell(atom, 0, {{0.4446, 0.5}, {0.07666, 0.5}});
  b.add_shell(atom, 0, {{0.02864, 1.0}});
  b.add_shell(atom, 1, {{0.24, 1.0}});
}

void add_li_cabs(ShellBuilder& b, uint32_t atom) {
  b.add_shell(atom, 0, {{2.10, 1.0}});
  b.add_shell(atom, 1, {{1.15, 1.0}});
  b.add_shell(atom, 2, {{0.45, 1.0}});
}

void add_li_aux(ShellBuilder& b, uint32_t atom) {
  for (double exp : {120.0, 28.0, 7.5, 2.2, 0.65, 0.18, 0.05}) {
    b.add_shell(atom, 0, {{exp, 1.0}});
  }
  for (double exp : {5.0, 1.4, 0.38, 0.11}) {
    b.add_shell(atom, 1, {{exp, 1.0}});
  }
  for (double exp : {1.6, 0.45}) {
    b.add_shell(atom, 2, {{exp, 1.0}});
  }
}

void test_f12_df_integral_derivatives_fd() {
  // Verify #3198 build_f12_density_fitting_integrals values & nuclear derivatives
  // across all 4 Slater geminal operators (f, f/r, f^2, grad f . grad f) on
  // contracted spherical s/p/d shells.
  ShellBuilder orb_b;
  orb_b.atoms = {{1, 0.0, 0.0, -0.70}, {1, 0.0, 0.0, 0.70}};
  orb_b.add_shell(0, 0, {{3.42, 0.45}, {0.62, 0.65}});
  orb_b.add_shell(0, 1, {{0.85, 1.0}});
  orb_b.add_shell(1, 0, {{1.30, 1.0}});
  orb_b.add_shell(1, 2, {{0.95, 1.0}});

  ShellBuilder aux_b;
  aux_b.atoms = orb_b.atoms;
  aux_b.add_shell(0, 0, {{2.4, 1.0}});
  aux_b.add_shell(0, 2, {{1.1, 1.0}});
  aux_b.add_shell(1, 1, {{1.5, 1.0}});

  const auto orb_sys = orb_b.to_core_system();
  const auto aux_sys = aux_b.to_core_system();

  generativeqc::integrals::FittedSlater fit{};
  require(generativeqc::integrals::make_fitted_slater(
              1.1, generativeqc::integrals::SlaterFitNormalization::negative_exponential_over_beta,
              fit),
          "make_fitted_slater");

  const std::vector<generativeqc::integrals::GeminalProduct> ops{
      generativeqc::integrals::GeminalProduct::factor,
      generativeqc::integrals::GeminalProduct::factor_over_distance,
      generativeqc::integrals::GeminalProduct::product,
      generativeqc::integrals::GeminalProduct::gradient_product,
  };

  constexpr double kStep = 1e-6;
  double worst_fd_err = 0.0;
  double worst_trans_err = 0.0;

  for (const auto op : ops) {
    const auto base = generativeqc::integrals::build_f12_density_fitting_integrals(
        orb_sys, aux_sys, op, fit, fit, true);
    const std::size_t m_sz = base.naux * base.naux;
    const std::size_t t_sz = base.nbf * base.nbf * base.naux;

    // Translational invariance: sum_atom d/dR_{atom, axis} == 0.
    for (std::size_t axis = 0; axis < 3; ++axis) {
      for (std::size_t k = 0; k < m_sz; ++k) {
        const double sum =
            base.metric_derivative[axis * m_sz + k] + base.metric_derivative[(3 + axis) * m_sz + k];
        update_max_finite(worst_trans_err, sum, "metric translational invariance");
      }
      for (std::size_t k = 0; k < t_sz; ++k) {
        const double sum = base.three_center_derivative[axis * t_sz + k] +
                           base.three_center_derivative[(3 + axis) * t_sz + k];
        update_max_finite(worst_trans_err, sum, "three_center translational invariance");
      }
    }

    // Central finite difference along atom 1 z coordinate (coord = 5) and atom 0 x (coord = 0).
    for (const std::size_t coord : {std::size_t{0}, std::size_t{5}}) {
      auto orb_p = orb_sys;
      auto aux_p = aux_sys;
      auto orb_m = orb_sys;
      auto aux_m = aux_sys;
      const std::size_t atom = coord / 3;
      const std::size_t axis = coord % 3;
      orb_p.atoms[atom].position[axis] += kStep;
      aux_p.atoms[atom].position[axis] += kStep;
      orb_m.atoms[atom].position[axis] -= kStep;
      aux_m.atoms[atom].position[axis] -= kStep;

      const auto plus = generativeqc::integrals::build_f12_density_fitting_integrals(
          orb_p, aux_p, op, fit, fit, false);
      const auto minus = generativeqc::integrals::build_f12_density_fitting_integrals(
          orb_m, aux_m, op, fit, fit, false);
      for (std::size_t k = 0; k < m_sz; ++k) {
        const double fd = (plus.metric[k] - minus.metric[k]) / (2.0 * kStep);
        const double an = base.metric_derivative[coord * m_sz + k];
        update_max_finite(worst_fd_err, an - fd, "metric derivative FD");
      }
      for (std::size_t k = 0; k < t_sz; ++k) {
        const double fd = (plus.three_center[k] - minus.three_center[k]) / (2.0 * kStep);
        const double an = base.three_center_derivative[coord * t_sz + k];
        update_max_finite(worst_fd_err, an - fd, "three_center derivative FD");
      }
    }
  }

  require(worst_trans_err < 1e-13,
          "F12 DF integral translational invariance error: " + std::to_string(worst_trans_err));
  require(worst_fd_err < 1e-8,
          "F12 DF integral nuclear derivative FD error: " + std::to_string(worst_fd_err));
  std::cout << "[PASS] #3198 native F12 DF integrals + nuclear derivatives FD (4 operators, "
               "spherical s/p/d, max_fd_err="
            << worst_fd_err << ")\n";
}

struct MoleculeRun {
  std::string name;
  ShellBuilder obs;
  ShellBuilder cabs;
  ShellBuilder aux;
  double expected_hf_upper;
  // Independent DF-MP2-F12/3C(FIX) reference energies (Hartree) computed with
  // PySCF 2.14.0 (DF-RHF, CABS+, ordinary DF-MP2) and independent 1D
  // Gauss-Hermite / Laplace Gauss-Legendre six-Gaussian Slater geminal
  // integrals (beta = 1.0 bohr^-1, Psi4 1.11 f12_cgtg parameters).
  double ref_hf_energy;
  double ref_cabs_singles_energy;
  double ref_mp2_ordinary_energy;
  double ref_f12_correction_energy;
  double ref_total_energy;
};

MoleculeRun make_h2() {
  MoleculeRun m;
  m.name = "H2";
  m.expected_hf_upper = -1.10;
  m.ref_hf_energy = -1.128716699500937;
  m.ref_cabs_singles_energy = -0.002482717383090;
  m.ref_mp2_ordinary_energy = -0.026350087730477;
  m.ref_f12_correction_energy = -0.007201384466312;
  m.ref_total_energy = -1.164750889080815;
  const std::vector<generativeqc_atom> atoms{{1, 0.0, 0.0, -0.70}, {1, 0.0, 0.0, 0.70}};
  m.obs.atoms = atoms;
  m.cabs.atoms = atoms;
  m.aux.atoms = atoms;
  for (uint32_t a = 0; a < 2; ++a) {
    add_h_obs(m.obs, a);
    add_h_cabs(m.cabs, a);
    add_h_aux(m.aux, a);
  }
  return m;
}

MoleculeRun make_lih() {
  MoleculeRun m;
  m.name = "LiH";
  m.expected_hf_upper = -7.90;
  m.ref_hf_energy = -7.963653219003174;
  m.ref_cabs_singles_energy = -0.007462799405829;
  m.ref_mp2_ordinary_energy = -0.025040922713340;
  m.ref_f12_correction_energy = -0.047395094921267;
  m.ref_total_energy = -8.043552036043609;
  const std::vector<generativeqc_atom> atoms{{3, 0.0, 0.0, 0.0}, {1, 0.0, 0.0, 3.015}};
  m.obs.atoms = atoms;
  m.cabs.atoms = atoms;
  m.aux.atoms = atoms;
  add_li_obs(m.obs, 0);
  add_h_obs(m.obs, 1);
  add_li_cabs(m.cabs, 0);
  add_h_cabs(m.cabs, 1);
  add_li_aux(m.aux, 0);
  add_h_aux(m.aux, 1);
  return m;
}

generativeqc_df_mp2_f12_result_v1 run_c_api_molecule(const MoleculeRun& mol,
                                                     generativeqc_backend backend) {
  generativeqc_context_descriptor cdesc{};
  cdesc.struct_size = sizeof(cdesc);
  cdesc.abi_version = GENERATIVEQC_ABI_VERSION;
  cdesc.device_id = 0;
  cdesc.backend = backend;
  generativeqc_context* ctx = nullptr;
  require(
      generativeqc_context_create(&cdesc, &ctx) == GENERATIVEQC_STATUS_SUCCESS && ctx != nullptr,
      "generativeqc_context_create failed");

  generativeqc_system* obs_sys = mol.obs.create(ctx);
  generativeqc_system* cabs_sys = mol.cabs.create(ctx);
  generativeqc_system* aux_sys = mol.aux.create(ctx);

  generativeqc_df_mp2_f12_descriptor_v1 fdesc{};
  fdesc.struct_size = sizeof(fdesc);
  fdesc.abi_version = GENERATIVEQC_ABI_VERSION;
  fdesc.orbital_system = obs_sys;
  fdesc.cabs_system = cabs_sys;
  fdesc.auxiliary_system = aux_sys;
  fdesc.slater_beta = 1.0;

  generativeqc_df_mp2_f12_result_v1 res{};
  res.struct_size = sizeof(res);
  res.abi_version = GENERATIVEQC_ABI_VERSION;

  const auto status = generativeqc_df_mp2_f12_energy_v1(ctx, &fdesc, &res);
  generativeqc_system_destroy(aux_sys);
  generativeqc_system_destroy(cabs_sys);
  generativeqc_system_destroy(obs_sys);
  generativeqc_context_destroy(ctx);
  require(status == GENERATIVEQC_STATUS_SUCCESS, "generativeqc_df_mp2_f12_energy_v1 failed for " +
                                                     mol.name +
                                                     " status=" + std::to_string(status));
  return res;
}

void test_c_api_tplus_and_focal() {
  const double mp2[3] = {-0.215, 0.0, -0.064};
  const double f12[3] = {-0.052, -0.019, -0.013};
  const double tri[3] = {-0.011, -0.004, -0.003};
  const uint8_t inactive[3] = {0, 1, 0};
  double d_mp2[3]{}, d_f12[3]{}, d_tri[3]{};

  generativeqc_f12_tplus_result_v1 out{};
  out.struct_size = sizeof(out);
  out.abi_version = GENERATIVEQC_ABI_VERSION;
  out.mp2_cotangent = d_mp2;
  out.f12_cotangent = d_f12;
  out.triples_cotangent = d_tri;
  require(
      generativeqc_f12_tplus_v1(3, mp2, f12, tri, inactive, &out) == GENERATIVEQC_STATUS_SUCCESS,
      "generativeqc_f12_tplus_v1 masked call");
  require(out.active_channels == 2, "tplus active_channels");
  require(d_mp2[1] == 0.0 && d_f12[1] == 0.0 && d_tri[1] == 0.0, "inactive channel zero");
  const double ref = (1.0 + f12[0] / mp2[0]) * tri[0] + (1.0 + f12[2] / mp2[2]) * tri[2];
  require(std::abs(out.energy - ref) < 1e-14, "tplus C API energy mismatch");

  // Active zero denominator must fail with INVALID_ARGUMENT.
  require(generativeqc_f12_tplus_v1(3, mp2, f12, tri, nullptr, &out) ==
              GENERATIVEQC_STATUS_INVALID_ARGUMENT,
          "tplus active zero rejection");

  // Energy-only request (all cotangent pointers NULL) must succeed even when
  // unrequested cotangents (e.g. triples / mp2^2) overflow FP64.
  const double tiny_mp2[1] = {1e-310};
  const double tiny_f12[1] = {1e-310};
  const double unit_tri[1] = {0.1};
  generativeqc_f12_tplus_result_v1 energy_only{};
  energy_only.struct_size = sizeof(energy_only);
  energy_only.abi_version = GENERATIVEQC_ABI_VERSION;
  require(generativeqc_f12_tplus_v1(1, tiny_mp2, tiny_f12, unit_tri, nullptr, &energy_only) ==
              GENERATIVEQC_STATUS_SUCCESS,
          "tplus energy-only extreme exponent request should succeed");
  require_near(energy_only.energy, 0.2, 1e-14, "tplus energy-only extreme exponent energy");

  const double weights[3] = {1.0, 0.75, -0.75};
  const double energies[3] = {-76.35, -76.28, -76.31};
  const double forces[9] = {0.1, -0.2, 0.3, 0.4, -0.5, 0.6, -0.2, 0.1, -0.4};
  double tot_e = 0.0;
  double tot_f[3]{};
  require(generativeqc_f12_focal_combine_v1(3, 3, weights, energies, forces, &tot_e, tot_f) ==
              GENERATIVEQC_STATUS_SUCCESS,
          "generativeqc_f12_focal_combine_v1");
  require(std::abs(tot_e - (-76.35 + 0.75 * (-76.28 + 76.31))) < 1e-12, "focal C API energy");
  require(std::abs(tot_f[0] - (0.1 + 0.75 * (0.4 + 0.2))) < 1e-13, "focal C API force[0]");
  const std::size_t overflow_coords = (std::numeric_limits<std::size_t>::max() / 2) + 1;
  require(generativeqc_f12_focal_combine_v1(2, overflow_coords, weights, energies, forces, &tot_e,
                                            tot_f) == GENERATIVEQC_STATUS_INVALID_ARGUMENT,
          "focal C API overflow rejection");
  std::cout
      << "[PASS] Public C API generativeqc_f12_tplus_v1 & generativeqc_f12_focal_combine_v1\n";
}

void test_c_api_f12_contract_errors() {
  generativeqc_context_descriptor cdesc{};
  cdesc.struct_size = sizeof(cdesc);
  cdesc.abi_version = GENERATIVEQC_ABI_VERSION;
  cdesc.device_id = 0;
  cdesc.backend = GENERATIVEQC_BACKEND_CPU_REFERENCE;
  generativeqc_context* ctx = nullptr;
  require(
      generativeqc_context_create(&cdesc, &ctx) == GENERATIVEQC_STATUS_SUCCESS && ctx != nullptr,
      "generativeqc_context_create for contract checks");

  const auto h2 = make_h2();
  generativeqc_system* obs_sys = h2.obs.create(ctx);
  generativeqc_system* cabs_sys = h2.cabs.create(ctx);
  generativeqc_system* aux_sys = h2.aux.create(ctx);

  // Open-shell system must return NOT_IMPLEMENTED per include/generativeqc/f12.h.
  auto open_shell_obs = h2.obs;
  open_shell_obs.charge = 1;
  open_shell_obs.multiplicity = 2;
  generativeqc_system* open_obs_sys = open_shell_obs.create(ctx);

  generativeqc_df_mp2_f12_descriptor_v1 fdesc{};
  fdesc.struct_size = sizeof(fdesc);
  fdesc.abi_version = GENERATIVEQC_ABI_VERSION;
  fdesc.orbital_system = open_obs_sys;
  fdesc.cabs_system = cabs_sys;
  fdesc.auxiliary_system = aux_sys;
  fdesc.slater_beta = 1.0;

  generativeqc_df_mp2_f12_result_v1 res{};
  res.struct_size = sizeof(res);
  res.abi_version = GENERATIVEQC_ABI_VERSION;
  require(
      generativeqc_df_mp2_f12_energy_v1(ctx, &fdesc, &res) == GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
      "open-shell DF-MP2-F12 must return NOT_IMPLEMENTED");

  // Non-finite or negative cabs_eigenvalue_threshold must return INVALID_ARGUMENT.
  fdesc.orbital_system = obs_sys;
  fdesc.cabs_eigenvalue_threshold = std::numeric_limits<double>::quiet_NaN();
  require(
      generativeqc_df_mp2_f12_energy_v1(ctx, &fdesc, &res) == GENERATIVEQC_STATUS_INVALID_ARGUMENT,
      "NaN cabs_eigenvalue_threshold must return INVALID_ARGUMENT");
  fdesc.cabs_eigenvalue_threshold = -1.0e-6;
  require(
      generativeqc_df_mp2_f12_energy_v1(ctx, &fdesc, &res) == GENERATIVEQC_STATUS_INVALID_ARGUMENT,
      "negative cabs_eigenvalue_threshold must return INVALID_ARGUMENT");

  generativeqc_system_destroy(open_obs_sys);
  generativeqc_system_destroy(aux_sys);
  generativeqc_system_destroy(cabs_sys);
  generativeqc_system_destroy(obs_sys);
  generativeqc_context_destroy(ctx);
  std::cout << "[PASS] Public C API DF-MP2-F12 contract error statuses\n";
}

// Verify that default `cabs_eigenvalue_threshold` (1e-8) retains legitimate near-OBS CABS+
// modes with projected overlap eigenvalue in (1e-8, 1e-6) — preventing the ~2e-5 Eh AlH3
// core-valence F12 rank loss seen under 1e-6 (#3602 §3c).
void test_default_cabs_threshold_retains_tight_mode() {
  const auto h2 = make_h2();
  auto tight_cabs = h2.cabs;
  // Add an s shell on H(0) whose exponent sits very close to the OBS s primitive (0.1220 ->
  // 0.12211), yielding a projected CABS overlap eigenvalue ~3e-7 in (1e-8, 1e-6).
  tight_cabs.add_shell(0, 0, {{0.12211, 1.0}});

  generativeqc_context_descriptor cdesc{};
  cdesc.struct_size = sizeof(cdesc);
  cdesc.abi_version = GENERATIVEQC_ABI_VERSION;
  cdesc.device_id = 0;
  cdesc.backend = GENERATIVEQC_BACKEND_CPU_REFERENCE;
  generativeqc_context* ctx = nullptr;
  require(generativeqc_context_create(&cdesc, &ctx) == GENERATIVEQC_STATUS_SUCCESS,
          "context_create failed for tight CABS threshold test");

  generativeqc_system* obs_sys = h2.obs.create(ctx);
  generativeqc_system* cabs_sys = tight_cabs.create(ctx);
  generativeqc_system* aux_sys = h2.aux.create(ctx);

  auto eval_at = [&](double threshold) {
    generativeqc_df_mp2_f12_descriptor_v1 fdesc{};
    fdesc.struct_size = sizeof(fdesc);
    fdesc.abi_version = GENERATIVEQC_ABI_VERSION;
    fdesc.orbital_system = obs_sys;
    fdesc.cabs_system = cabs_sys;
    fdesc.auxiliary_system = aux_sys;
    fdesc.slater_beta = 1.0;
    fdesc.cabs_eigenvalue_threshold = threshold;
    generativeqc_df_mp2_f12_result_v1 res{};
    res.struct_size = sizeof(res);
    res.abi_version = GENERATIVEQC_ABI_VERSION;
    require(generativeqc_df_mp2_f12_energy_v1(ctx, &fdesc, &res) == GENERATIVEQC_STATUS_SUCCESS,
            "DF-MP2-F12 failed in tight CABS threshold test");
    return res;
  };

  const auto r_default = eval_at(0.0);
  const auto r_1e8 = eval_at(1.0e-8);
  const auto r_1e6 = eval_at(1.0e-6);

  require(r_default.n_cabs == r_1e8.n_cabs,
          "default cabs_eigenvalue_threshold must match explicit 1e-8 CABS rank");
  require(r_default.n_cabs > r_1e6.n_cabs,
          "default 1e-8 cabs_eigenvalue_threshold must retain tight CABS mode dropped at 1e-6");
  require_near(r_default.total_energy, r_1e8.total_energy, 1.0e-13,
               "default cabs_eigenvalue_threshold total energy vs explicit 1e-8");

  generativeqc_system_destroy(aux_sys);
  generativeqc_system_destroy(cabs_sys);
  generativeqc_system_destroy(obs_sys);
  generativeqc_context_destroy(ctx);
  std::cout << "[PASS] Default CABS+ threshold (1e-8) retains tight mode (n_cabs="
            << r_default.n_cabs << " vs " << r_1e6.n_cabs << " at 1e-6)\n";
}

}  // namespace

int main() {
  try {
    test_f12_df_integral_derivatives_fd();
    test_c_api_tplus_and_focal();
    test_c_api_f12_contract_errors();
    test_default_cabs_threshold_retains_tight_mode();

    const std::vector<MoleculeRun> molecules{make_h2(), make_lih()};
    std::vector<generativeqc_df_mp2_f12_result_v1> cpu_results;
    constexpr double kRefEnergyTol = 1.0e-9;

    for (const auto& mol : molecules) {
      const auto r = run_c_api_molecule(mol, GENERATIVEQC_BACKEND_CPU_REFERENCE);
      require(r.executed_backend == GENERATIVEQC_BACKEND_CPU_REFERENCE, "CPU backend tag");
      require(std::isfinite(r.cabs_max_residual) && r.cabs_max_residual < 1e-13,
              mol.name + " CABS residual too large");
      require(r.hf_energy < mol.expected_hf_upper,
              mol.name + " HF energy unexpectedly high: " + std::to_string(r.hf_energy));
      require(r.cabs_singles_energy < 0.0, mol.name + " CABS singles should lower energy");
      require(r.mp2_ordinary_energy < 0.0, mol.name + " ordinary MP2 should be negative");
      require(r.f12_correction_energy < 0.0,
              mol.name + " F12 3C(FIX) increment should be negative");
      require(r.total_energy < r.hf_energy + r.mp2_ordinary_energy,
              mol.name + " total F12 energy should beat ordinary MP2");
      require_near(r.hf_energy, mol.ref_hf_energy, kRefEnergyTol, mol.name + " E_HF");
      require_near(r.cabs_singles_energy, mol.ref_cabs_singles_energy, kRefEnergyTol,
                   mol.name + " E_CABS");
      require_near(r.mp2_ordinary_energy, mol.ref_mp2_ordinary_energy, kRefEnergyTol,
                   mol.name + " E_MP2");
      require_near(r.f12_correction_energy, mol.ref_f12_correction_energy, kRefEnergyTol,
                   mol.name + " E_F12");
      require_near(r.total_energy, mol.ref_total_energy, kRefEnergyTol, mol.name + " E_tot");
      require(r.contraction_work > 0, mol.name + " contraction_work must be positive");
      std::cout << "[PASS] CPU C-API DF-MP2-F12/3C(FIX) " << mol.name << " (occ=" << r.n_occ
                << ", vir=" << r.n_vir << ", cabs=" << r.n_cabs << ", aux=" << r.n_aux
                << "): E_HF=" << r.hf_energy << ", E_CABS=" << r.cabs_singles_energy
                << ", E_MP2=" << r.mp2_ordinary_energy << ", E_F12=" << r.f12_correction_energy
                << ", E_tot=" << r.total_energy << "\n";
      cpu_results.push_back(r);
    }

#if GENERATIVEQC_HAS_CUDA
    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) == cudaSuccess && device_count > 0) {
      cudaDeviceProp prop{};
      require(cudaGetDeviceProperties(&prop, 0) == cudaSuccess, "cudaGetDeviceProperties");
      double worst_diff = 0.0;
      for (std::size_t idx = 0; idx < molecules.size(); ++idx) {
        const auto& mol = molecules[idx];
        const auto& cpu = cpu_results[idx];
        const auto gpu = run_c_api_molecule(mol, GENERATIVEQC_BACKEND_CUDA);
        require(gpu.executed_backend == GENERATIVEQC_BACKEND_CUDA, "CUDA backend tag");
        update_max_finite(worst_diff, cpu.hf_energy - gpu.hf_energy, "CUDA parity hf_energy");
        update_max_finite(worst_diff, cpu.cabs_singles_energy - gpu.cabs_singles_energy,
                          "CUDA parity cabs_singles_energy");
        update_max_finite(worst_diff, cpu.mp2_ordinary_energy - gpu.mp2_ordinary_energy,
                          "CUDA parity mp2_ordinary_energy");
        update_max_finite(worst_diff, cpu.f12_correction_energy - gpu.f12_correction_energy,
                          "CUDA parity f12_correction_energy");
        update_max_finite(worst_diff, cpu.total_energy - gpu.total_energy,
                          "CUDA parity total_energy");
      }
      require(worst_diff < 1e-12, "CUDA vs CPU molecular DF-MP2-F12 parity exceeded 1e-12: " +
                                      std::to_string(worst_diff));
      std::cout << "[PASS] CUDA C-API DF-MP2-F12/3C(FIX) parity on " << prop.name
                << " for H2 + LiH (max_abs_diff=" << worst_diff << " Ha)\n";
    } else {
      std::cout << "[SKIP] CUDA molecular DF-MP2-F12 parity (no CUDA device visible)\n";
    }
#endif
    return 0;
  } catch (const std::exception& exc) {
    std::cerr << exc.what() << "\n";
    return 1;
  }
}
