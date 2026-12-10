#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "core/types.hpp"
#include "molecule/basis.hpp"
#include "molecule/basis_catalog.hpp"
#include "posthf/smooth_dlpno_sparse.hpp"

namespace {

using namespace generativeqc;
using namespace generativeqc::local_cc;

void require(bool cond, const std::string& msg) {
  if (!cond) {
    throw std::runtime_error("test_smooth_dlpno_sparse_forces failure: " + msg);
  }
}

void add_shell(core::System& sys, std::uint32_t atom, std::uint32_t l,
               const std::vector<std::pair<double, double>>& prims) {
  core::Shell sh{};
  sh.atom_index = atom;
  sh.angular_momentum = l;
  for (const auto& [e, c] : prims) {
    sh.primitives.push_back(core::Primitive{e, c});
  }
  sys.shells.push_back(std::move(sh));
}

core::System build_bundled_obs(const std::vector<core::Atom>& atoms,
                               const std::string& basis_name) {
  std::vector<generativeqc_atom> c_atoms;
  c_atoms.reserve(atoms.size());
  for (const auto& a : atoms) {
    c_atoms.push_back(generativeqc_atom{static_cast<int>(a.atomic_number), a.position[0],
                                        a.position[1], a.position[2]});
  }
  const auto exp =
      molecule::expand_bundled_basis(basis_name, c_atoms, GENERATIVEQC_BASIS_SPHERICAL);
  core::System sys{};
  sys.atoms = atoms;
  sys.charge = 0;
  sys.multiplicity = 1;
  sys.basis_representation = GENERATIVEQC_BASIS_SPHERICAL;
  for (const auto& sh : exp.shells) {
    core::Shell out{};
    out.atom_index = sh.atom_index;
    out.angular_momentum = sh.angular_momentum;
    for (std::size_t k = 0; k < sh.primitive_count; ++k) {
      const auto& p = exp.primitives[sh.primitive_offset + k];
      out.primitives.push_back(core::Primitive{p.exponent, p.coefficient});
    }
    sys.shells.push_back(std::move(out));
  }
  std::string detail;
  require(molecule::validate_and_normalize(sys, detail) == GENERATIVEQC_STATUS_SUCCESS,
          "bundled obs validate failed: " + detail);
  return sys;
}

void add_o_aux(core::System& sys, std::uint32_t atom) {
  add_shell(sys, atom, 0, {{40.0, 1.0}});
  add_shell(sys, atom, 0, {{10.0, 1.0}});
  add_shell(sys, atom, 0, {{2.5, 1.0}});
  add_shell(sys, atom, 0, {{0.6, 1.0}});
  add_shell(sys, atom, 1, {{8.0, 1.0}});
  add_shell(sys, atom, 1, {{2.0, 1.0}});
  add_shell(sys, atom, 1, {{0.5, 1.0}});
  add_shell(sys, atom, 2, {{3.5, 1.0}});
  add_shell(sys, atom, 2, {{0.9, 1.0}});
}

void add_h_aux(core::System& sys, std::uint32_t atom) {
  add_shell(sys, atom, 0, {{4.5, 1.0}});
  add_shell(sys, atom, 0, {{1.1, 1.0}});
  add_shell(sys, atom, 0, {{0.28, 1.0}});
  add_shell(sys, atom, 1, {{1.5, 1.0}});
  add_shell(sys, atom, 1, {{0.45, 1.0}});
  add_shell(sys, atom, 2, {{1.1, 1.0}});
}

void add_li_aux(core::System& sys, std::uint32_t atom) {
  add_shell(sys, atom, 0, {{30.0, 1.0}});
  add_shell(sys, atom, 0, {{8.0, 1.0}});
  add_shell(sys, atom, 0, {{2.2, 1.0}});
  add_shell(sys, atom, 0, {{0.65, 1.0}});
  add_shell(sys, atom, 0, {{0.18, 1.0}});
  add_shell(sys, atom, 1, {{4.5, 1.0}});
  add_shell(sys, atom, 1, {{1.3, 1.0}});
  add_shell(sys, atom, 1, {{0.35, 1.0}});
  add_shell(sys, atom, 2, {{1.4, 1.0}});
  add_shell(sys, atom, 2, {{0.42, 1.0}});
}

std::pair<core::System, core::System> make_system(const std::vector<core::Atom>& atoms,
                                                  const std::string& obs_name = "sto-3g",
                                                  const std::string& /*aux_name*/ = "ri") {
  core::System obs = build_bundled_obs(atoms, obs_name);
  core::System aux{};
  aux.atoms = atoms;
  aux.charge = 0;
  aux.multiplicity = 1;
  aux.basis_representation = GENERATIVEQC_BASIS_SPHERICAL;
  for (std::uint32_t a = 0; a < atoms.size(); ++a) {
    if (atoms[a].atomic_number == 8) {
      add_o_aux(aux, a);
    } else if (atoms[a].atomic_number == 3) {
      add_li_aux(aux, a);
    } else if (atoms[a].atomic_number == 1) {
      add_h_aux(aux, a);
    } else {
      throw std::invalid_argument("Unsupported atomic number in test_smooth_dlpno_sparse_forces");
    }
  }
  std::string detail;
  require(molecule::validate_and_normalize(aux, detail) == GENERATIVEQC_STATUS_SUCCESS,
          "aux validate failed: " + detail);
  return {std::move(obs), std::move(aux)};
}

std::vector<core::Atom> make_stretched_h2o_atoms() {
  return {
      core::Atom{8, {0.0, 0.0, 0.0}},
      core::Atom{1, {0.0, 1.55, 1.15}},
      core::Atom{1, {0.0, -1.30, 1.05}},
  };
}

std::vector<core::Atom> make_lih_atoms(double r_bohr) {
  return {
      core::Atom{3, {0.0, 0.0, 0.0}},
      core::Atom{1, {0.0, 0.0, r_bohr}},
  };
}

struct DirectionalFdResult {
  double hf_err{0.0};
  double mp2_err{0.0};
  double cc_inc_err{0.0};
  double trip_err{0.0};
  double total_err{0.0};
  double mp2_force_proj{0.0};
  double cc_inc_force_proj{0.0};
  double trip_force_proj{0.0};
  double total_force_proj{0.0};
};

/** Independent directional Richardson FD (-dE/ds along unit/non-unit direction dir)
 *  using strictly E-only evaluations (compute_forces = false)! */
DirectionalFdResult verify_directional_fd(const std::vector<core::Atom>& base_atoms,
                                          const std::vector<double>& dir,
                                          const std::string& obs_name, const std::string& aux_name,
                                          const SparseDlpnoOptions& base_opts,
                                          double step_h = 2.0e-3) {
  auto eval_e = [&](double s) {
    auto atoms = base_atoms;
    for (std::size_t a = 0; a < atoms.size(); ++a) {
      atoms[a].position[0] += s * dir[3 * a + 0];
      atoms[a].position[1] += s * dir[3 * a + 1];
      atoms[a].position[2] += s * dir[3 * a + 2];
    }
    auto [obs, aux] = make_system(atoms, obs_name, aux_name);
    auto opts = base_opts;
    opts.compute_forces = false;
    return compute_sparse_dlpno_cpu(obs, aux, opts);
  };

  auto [obs0, aux0] = make_system(base_atoms, obs_name, aux_name);
  auto opts_ef = base_opts;
  opts_ef.compute_forces = true;
  const auto r_ef = compute_sparse_dlpno_cpu(obs0, aux0, opts_ef);

  auto opts_e = base_opts;
  opts_e.compute_forces = false;
  const auto r_e0 = compute_sparse_dlpno_cpu(obs0, aux0, opts_e);

  // Strict E-only == E+F component energy parity!
  auto check_e = [](const char* name, double a, double b) {
    const double d = std::abs(a - b);
    if (!(d < 1.0e-12)) {
      std::ostringstream oss;
      oss << std::scientific << std::setprecision(16) << "E-only vs E+F " << name
          << " mismatch: ef=" << a << " e0=" << b << " diff=" << d;
      require(false, oss.str());
    }
  };
  check_e("HF", r_ef.hf_energy, r_e0.hf_energy);
  check_e("MP2", r_ef.mp2_corr_energy, r_e0.mp2_corr_energy);
  check_e("CC increment", r_ef.local_cc_increment_energy, r_e0.local_cc_increment_energy);
  check_e("triples", r_ef.triples_energy, r_e0.triples_energy);
  check_e("total", r_ef.total_energy, r_e0.total_energy);

  const auto rp1 = eval_e(+step_h);
  const auto rm1 = eval_e(-step_h);
  const auto rp2 = eval_e(+2.0 * step_h);
  const auto rm2 = eval_e(-2.0 * step_h);

  auto richardson_force = [&](auto getter) {
    const double d1 = -(getter(rp1) - getter(rm1)) / (2.0 * step_h);
    const double d2 = -(getter(rp2) - getter(rm2)) / (4.0 * step_h);
    return (4.0 * d1 - d2) / 3.0;
  };
  auto dot_dir = [&](const std::vector<double>& f) {
    double acc = 0.0;
    for (std::size_t k = 0; k < dir.size(); ++k) acc += f[k] * dir[k];
    return acc;
  };

  DirectionalFdResult out{};
  out.mp2_force_proj = dot_dir(r_ef.mp2_forces);
  out.cc_inc_force_proj = dot_dir(r_ef.cc_increment_forces);
  out.trip_force_proj = dot_dir(r_ef.triples_forces);
  out.total_force_proj = dot_dir(r_ef.total_forces);

  out.hf_err = std::abs(dot_dir(r_ef.hf_forces) -
                        richardson_force([](const auto& r) { return r.hf_energy; }));
  out.mp2_err = std::abs(out.mp2_force_proj -
                         richardson_force([](const auto& r) { return r.mp2_corr_energy; }));
  out.cc_inc_err = std::abs(out.cc_inc_force_proj - richardson_force([](const auto& r) {
                              return r.local_cc_increment_energy;
                            }));
  out.trip_err = std::abs(out.trip_force_proj -
                          richardson_force([](const auto& r) { return r.triples_energy; }));
  out.total_err = std::abs(out.total_force_proj -
                           richardson_force([](const auto& r) { return r.total_energy; }));
  return out;
}

void test_full_canonical_and_cc_off_mp2_endpoint() {
  std::cout << "[Test 1] Full-canonical localized H2O sparse E+F (CC-off MP2, CCSD, T0, T1)..."
            << std::endl;
  const auto atoms = make_stretched_h2o_atoms();
  const std::vector<double> dir = {0.0, 0.0, 0.0, 0.0, 0.8, 0.6, 0.0, -0.3, 0.4};

  // (1a) CC-off standalone MP2 endpoint restoration
  {
    SparseDlpnoOptions opts{};
    opts.mode = SmoothPnoMode::FullCanonical;
    opts.localize_occupied = true;
    opts.enable_pao_domain = false;
    opts.enable_local_fitting = false;
    opts.enable_pair_screening = false;
    opts.enable_pair_energy_screening = false;
    opts.include_ccsd = false;
    opts.filter_singles = false;
    opts.lmp2_tolerance = 1.0e-12;
    opts.lmp2_adjoint_tolerance = 1.0e-12;
    const auto fd = verify_directional_fd(atoms, dir, "sto-3g", "def2-svp-rifit", opts);
    std::cout << std::scientific << std::setprecision(3)
              << "  CC-off MP2 endpoint: err(HF=" << fd.hf_err << ", MP2=" << fd.mp2_err
              << ", CC_inc=" << fd.cc_inc_err << ", TOT=" << fd.total_err << ") Eh/bohr\n";
    require(fd.hf_err < 1.0e-7 && fd.mp2_err < 1.0e-7 && fd.cc_inc_err < 1.0e-14 &&
                fd.total_err < 1.0e-7,
            "CC-off MP2 endpoint FD failed");
  }

  // (1b) Full-canonical localized CCSD + (T0) and (T1)
  for (SmoothTriplesModel tm : {SmoothTriplesModel::LocalT0, SmoothTriplesModel::LocalT1}) {
    SparseDlpnoOptions opts{};
    opts.mode = SmoothPnoMode::FullCanonical;
    opts.localize_occupied = true;
    opts.enable_pao_domain = false;
    opts.enable_local_fitting = false;
    opts.enable_pair_screening = false;
    opts.enable_pair_energy_screening = false;
    opts.enable_tno_filter = false;
    opts.enable_triple_screening = false;
    opts.include_ccsd = true;
    opts.filter_singles = false;
    opts.triples_model = tm;
    opts.lmp2_tolerance = 1.0e-12;
    opts.lmp2_adjoint_tolerance = 1.0e-12;
    opts.ccsd_amplitude_tolerance = 1.0e-11;
    opts.ccsd_energy_tolerance = 1.0e-12;
    opts.ccsd_lambda_tolerance = 1.0e-11;
    opts.t1_tolerance = 1.0e-11;
    opts.t1_adjoint_tolerance = 1.0e-11;
    const auto fd = verify_directional_fd(atoms, dir, "sto-3g", "def2-svp-rifit", opts);
    const std::string tag = (tm == SmoothTriplesModel::LocalT0) ? "T0" : "T1";
    std::cout << std::scientific << std::setprecision(3) << "  FullCanonical " << tag
              << ": err(HF=" << fd.hf_err << ", MP2=" << fd.mp2_err << ", CC_inc=" << fd.cc_inc_err
              << ", " << tag << "=" << fd.trip_err << ", TOT=" << fd.total_err << ") | F_" << tag
              << "=" << fd.trip_force_proj << " Eh/bohr\n";
    require(std::abs(fd.trip_force_proj) > 1.0e-6, "Expected nonzero triples force in " + tag);
    require(fd.hf_err < 1.0e-7 && fd.mp2_err < 1.0e-7 && fd.cc_inc_err < 1.0e-6 &&
                fd.trip_err < 1.0e-6 && fd.total_err < 1.0e-6,
            "FullCanonical " + tag + " FD exceeded 1e-6 Eh/bohr");
  }
}

void test_changing_local_auxiliary_domain_fd() {
  std::cout << "[Test 2] Changing local auxiliary fitting domain sparse E+F FD (MP2, CC, T0, T1)..."
            << std::endl;
  const auto atoms = make_stretched_h2o_atoms();
  const std::vector<double> dir = {0.0, 0.0, 0.0, 0.0, 0.8, 0.6, 0.0, -0.2, 0.5};

  for (SmoothTriplesModel tm : {SmoothTriplesModel::LocalT0, SmoothTriplesModel::LocalT1}) {
    SparseDlpnoOptions opts{};
    opts.mode = SmoothPnoMode::FullCanonical;
    opts.localize_occupied = true;
    opts.enable_pao_domain = false;
    opts.enable_local_fitting = true;
    opts.fit_lo = 1.0e-3;
    opts.fit_hi = 2.0e-1;
    opts.fit_gamma = 1.0;
    opts.enable_pair_screening = false;
    opts.enable_pair_energy_screening = false;
    opts.enable_tno_filter = false;
    opts.enable_triple_screening = false;
    opts.include_ccsd = true;
    opts.filter_singles = false;
    opts.triples_model = tm;
    opts.lmp2_tolerance = 1.0e-12;
    opts.lmp2_adjoint_tolerance = 1.0e-12;
    opts.ccsd_amplitude_tolerance = 1.0e-11;
    opts.ccsd_energy_tolerance = 1.0e-12;
    opts.ccsd_lambda_tolerance = 1.0e-11;
    opts.t1_tolerance = 1.0e-11;
    opts.t1_adjoint_tolerance = 1.0e-11;

    const auto fd = verify_directional_fd(atoms, dir, "sto-3g", "def2-svp-rifit", opts);
    const std::string tag = (tm == SmoothTriplesModel::LocalT0) ? "T0" : "T1";
    std::cout << std::scientific << std::setprecision(3) << "  Local-Fit " << tag
              << ": err(MP2=" << fd.mp2_err << ", CC_inc=" << fd.cc_inc_err << ", " << tag << "="
              << fd.trip_err << ", TOT=" << fd.total_err << ") Eh/bohr\n";
    require(fd.mp2_err < 1.0e-6 && fd.cc_inc_err < 1.0e-6 && fd.trip_err < 1.0e-6 &&
                fd.total_err < 1.0e-6,
            "Local-Fit " + tag + " FD exceeded 1e-6 Eh/bohr");
  }
}

void test_overlapping_spatial_pno_tno_screening_fd() {
  std::cout << "[Test 3] Overlapping spatial + local-fit + PNO + pair-screen + TNO sparse E+F FD..."
            << std::endl;
  const auto atoms = make_stretched_h2o_atoms();
  const std::vector<double> dir = {0.0, 0.0, 0.0, 0.0, 0.8, 0.6, 0.0, -0.25, 0.45};

  for (SmoothTriplesModel tm : {SmoothTriplesModel::LocalT0, SmoothTriplesModel::LocalT1}) {
    SparseDlpnoOptions opts{};
    opts.mode = SmoothPnoMode::SmoothQuintic;
    opts.pno_lo = 1.0e-5;
    opts.pno_hi = 5.0e-4;
    opts.kappa = 1.0;
    opts.localize_occupied = true;
    opts.enable_pao_domain = true;
    opts.pao_lo = 1.0e-4;
    opts.pao_hi = 5.0e-2;
    opts.enable_local_fitting = true;
    opts.fit_lo = 1.0e-3;
    opts.fit_hi = 2.0e-1;
    opts.enable_pair_screening = true;
    opts.pair_lo = 1.0e-4;
    opts.pair_hi = 5.0e-1;
    opts.enable_pair_energy_screening = true;
    opts.pair_energy_lo = 1.0e-4;
    opts.pair_energy_hi = 5.0e-3;
    opts.include_ccsd = true;
    opts.filter_singles = true;
    opts.triples_model = tm;
    opts.enable_tno_filter = true;
    opts.tno_lo = 1.0e-5;
    opts.tno_hi = 5.0e-4;
    opts.enable_triple_screening = true;
    opts.triple_lo = 1.0e-5;
    opts.triple_hi = 5.0e-2;
    opts.lmp2_tolerance = 1.0e-12;
    opts.lmp2_adjoint_tolerance = 1.0e-12;
    opts.ccsd_amplitude_tolerance = 1.0e-11;
    opts.ccsd_energy_tolerance = 1.0e-12;
    opts.ccsd_lambda_tolerance = 1.0e-11;
    opts.t1_tolerance = 1.0e-11;
    opts.t1_adjoint_tolerance = 1.0e-11;

    const auto fd = verify_directional_fd(atoms, dir, "6-31g", "def2-svp-rifit", opts);
    auto [obs_diag, aux_diag] = make_system(atoms, "6-31g", "def2-svp-rifit");
    auto diag_opts = opts;
    diag_opts.compute_forces = true;
    const auto r_diag = compute_sparse_dlpno_cpu(obs_diag, aux_diag, diag_opts);
    const std::string tag = (tm == SmoothTriplesModel::LocalT0) ? "T0" : "T1";
    std::cout << std::scientific << std::setprecision(3) << "  All-Layers-Overlapping " << tag
              << ": err(MP2=" << fd.mp2_err << ", CC_inc=" << fd.cc_inc_err << ", " << tag << "="
              << fd.trip_err << ", TOT=" << fd.total_err << ") | F_" << tag << "="
              << fd.trip_force_proj << " Eh/bohr | rev_bytes=" << r_diag.stats.reverse_peak_bytes
              << " rev_flops=" << r_diag.stats.reverse_contraction_flops
              << " cpl_res=" << r_diag.stats.cpl_residual_norm << "\n";
    require(r_diag.stats.reverse_peak_bytes > 0 && r_diag.stats.reverse_contraction_flops > 0 &&
                r_diag.timing.reverse_total_sec > 0.0 && r_diag.stats.cpl_residual_norm < 1.0e-10,
            "Missing or unconverged reverse telemetry in overlapping " + tag);
    require(std::abs(fd.mp2_force_proj) > 1.0e-5 && std::abs(fd.cc_inc_force_proj) > 1.0e-5 &&
                std::abs(fd.trip_force_proj) > 1.0e-7,
            "Expected nonzero component forces in overlapping " + tag);
    require(fd.mp2_err < 1.0e-6 && fd.cc_inc_err < 1.0e-6 && fd.trip_err < 1.0e-6 &&
                fd.total_err < 1.0e-6,
            "All-Layers-Overlapping " + tag + " FD exceeded 1e-6 Eh/bohr");
  }
}

void test_frozen_core_and_truncated_metric_fd() {
  std::cout << "[Test 5] Frozen-core + truncated DF metric + LocalT1 sparse E+F FD..." << std::endl;
  const auto atoms = make_stretched_h2o_atoms();
  const std::vector<double> dir = {0.0, 0.0, 0.0, 0.0, 0.7, 0.5, 0.0, -0.4, 0.3};

  SparseDlpnoOptions opts{};
  opts.mode = SmoothPnoMode::SmoothQuintic;
  opts.pno_lo = 1.0e-5;
  opts.pno_hi = 5.0e-4;
  opts.n_frozen_core = 1;
  opts.metric_relative_threshold = 0.05;  // exercises Daleckii-Krein truncated local-fit path!
  opts.localize_occupied = true;
  opts.enable_pao_domain = true;
  opts.pao_lo = 1.0e-4;
  opts.pao_hi = 5.0e-2;
  opts.enable_local_fitting = true;
  opts.fit_lo = 1.0e-3;
  opts.fit_hi = 2.0e-1;
  opts.enable_pair_screening = true;
  opts.pair_lo = 1.0e-4;
  opts.pair_hi = 5.0e-1;
  opts.enable_pair_energy_screening = true;
  opts.pair_energy_lo = 1.0e-4;
  opts.pair_energy_hi = 5.0e-3;
  opts.include_ccsd = true;
  opts.filter_singles = true;
  opts.triples_model = SmoothTriplesModel::LocalT1;
  opts.enable_tno_filter = true;
  opts.tno_lo = 1.0e-5;
  opts.tno_hi = 5.0e-4;
  opts.enable_triple_screening = true;
  opts.triple_lo = 1.0e-5;
  opts.triple_hi = 5.0e-2;
  opts.lmp2_tolerance = 1.0e-12;
  opts.lmp2_adjoint_tolerance = 1.0e-12;
  opts.ccsd_amplitude_tolerance = 1.0e-11;
  opts.ccsd_energy_tolerance = 1.0e-12;
  opts.ccsd_lambda_tolerance = 1.0e-11;
  opts.t1_tolerance = 1.0e-11;
  opts.t1_adjoint_tolerance = 1.0e-11;

  const auto fd = verify_directional_fd(atoms, dir, "6-31g", "def2-svp-rifit", opts);
  std::cout << std::scientific << std::setprecision(3) << "  FrozenCore+TruncMetric T1"
            << ": err(HF=" << fd.hf_err << ", MP2=" << fd.mp2_err << ", CC_inc=" << fd.cc_inc_err
            << ", T1=" << fd.trip_err << ", TOT=" << fd.total_err << ") Eh/bohr\n";
  require(fd.hf_err < 1.0e-6 && fd.mp2_err < 1.0e-6 && fd.cc_inc_err < 1.0e-6 &&
              fd.trip_err < 1.0e-6 && fd.total_err < 1.0e-6,
          "FrozenCore+TruncMetric T1 FD exceeded 1e-6 Eh/bohr");
}

#if GENERATIVEQC_HAS_CUDA
void test_cuda_sparse_ef_parity_and_directional_fd() {
  std::cout << "[Test 6] #3605 §6.5 Live CUDA sparse E+F forward/reverse CPU-vs-GPU parity & FD..."
            << std::endl;
  const auto atoms = make_stretched_h2o_atoms();
  const std::vector<double> dir = {0.0, 0.0, 0.0, 0.0, 0.8, 0.6, 0.0, -0.25, 0.45};
  auto [obs, aux] = make_system(atoms, "6-31g", "def2-svp-rifit");

  for (SmoothTriplesModel tm : {SmoothTriplesModel::LocalT0, SmoothTriplesModel::LocalT1}) {
    SparseDlpnoOptions opts_cpu{};
    opts_cpu.mode = SmoothPnoMode::SmoothQuintic;
    opts_cpu.pno_lo = 1.0e-5;
    opts_cpu.pno_hi = 5.0e-4;
    opts_cpu.localize_occupied = true;
    opts_cpu.enable_pao_domain = true;
    opts_cpu.pao_lo = 1.0e-4;
    opts_cpu.pao_hi = 5.0e-2;
    opts_cpu.enable_local_fitting = true;
    opts_cpu.fit_lo = 1.0e-3;
    opts_cpu.fit_hi = 2.0e-1;
    opts_cpu.enable_pair_screening = true;
    opts_cpu.pair_lo = 1.0e-4;
    opts_cpu.pair_hi = 5.0e-1;
    opts_cpu.enable_pair_energy_screening = true;
    opts_cpu.pair_energy_lo = 1.0e-4;
    opts_cpu.pair_energy_hi = 5.0e-3;
    opts_cpu.include_ccsd = true;
    opts_cpu.filter_singles = true;
    opts_cpu.triples_model = tm;
    opts_cpu.enable_tno_filter = true;
    opts_cpu.tno_lo = 1.0e-5;
    opts_cpu.tno_hi = 5.0e-4;
    opts_cpu.enable_triple_screening = true;
    opts_cpu.triple_lo = 1.0e-5;
    opts_cpu.triple_hi = 5.0e-2;
    opts_cpu.lmp2_tolerance = 1.0e-12;
    opts_cpu.lmp2_adjoint_tolerance = 1.0e-12;
    opts_cpu.ccsd_amplitude_tolerance = 1.0e-11;
    opts_cpu.ccsd_energy_tolerance = 1.0e-12;
    opts_cpu.ccsd_lambda_tolerance = 1.0e-11;
    opts_cpu.t1_tolerance = 1.0e-11;
    opts_cpu.t1_adjoint_tolerance = 1.0e-11;
    opts_cpu.use_cuda = false;
    opts_cpu.compute_forces = true;
    const auto r_cpu = compute_sparse_dlpno_cpu(obs, aux, opts_cpu);

    auto opts_gpu = opts_cpu;
    opts_gpu.use_cuda = true;
    const auto r_gpu = compute_sparse_dlpno_cpu(obs, aux, opts_gpu);

    auto max_vec_diff = [](const std::vector<double>& a, const std::vector<double>& b) {
      require(a.size() == b.size(), "force vector size mismatch");
      double m = 0.0;
      for (std::size_t i = 0; i < a.size(); ++i) m = std::max(m, std::abs(a[i] - b[i]));
      return m;
    };
    const double d_e = std::abs(r_gpu.total_energy - r_cpu.total_energy);
    const double d_f_mp2 = max_vec_diff(r_gpu.mp2_forces, r_cpu.mp2_forces);
    const double d_f_cc = max_vec_diff(r_gpu.cc_increment_forces, r_cpu.cc_increment_forces);
    const double d_f_tr = max_vec_diff(r_gpu.triples_forces, r_cpu.triples_forces);
    const double d_f_tot = max_vec_diff(r_gpu.total_forces, r_cpu.total_forces);

    // Independent directional FD strictly using GPU E-only evaluations vs GPU analytic forces!
    auto opts_gpu_fd = opts_gpu;
    opts_gpu_fd.compute_forces = false;
    const auto fd_gpu = verify_directional_fd(atoms, dir, "6-31g", "def2-svp-rifit", opts_gpu_fd);

    const std::string tag = (tm == SmoothTriplesModel::LocalT0) ? "T0" : "T1";
    std::cout << std::scientific << std::setprecision(3) << "  CUDA " << tag
              << " CPU-vs-GPU: |dE|=" << d_e << " max|dF|(MP2=" << d_f_mp2 << ", CC_inc=" << d_f_cc
              << ", " << tag << "=" << d_f_tr << ", TOT=" << d_f_tot
              << ") | GPU_FD(MP2=" << fd_gpu.mp2_err << ", CC_inc=" << fd_gpu.cc_inc_err << ", "
              << tag << "=" << fd_gpu.trip_err << ", TOT=" << fd_gpu.total_err
              << ") | fwd(b=" << r_gpu.stats.cuda_forward_batches
              << ",k=" << r_gpu.stats.cuda_forward_kernels
              << ") rev(b=" << r_gpu.stats.cuda_reverse_batches
              << ",k=" << r_gpu.stats.cuda_reverse_kernels << ") h2d=" << r_gpu.stats.cuda_h2d_bytes
              << "B d2h=" << r_gpu.stats.cuda_d2h_bytes
              << "B peak=" << r_gpu.stats.cuda_peak_device_bytes
              << "B sync=" << r_gpu.stats.cuda_sync_count
              << " cpu_ref=" << r_gpu.stats.cpu_reference_stages << "\n";

    require(r_gpu.stats.used_cuda && r_gpu.stats.execution_backend == "cuda",
            "GPU E+F did not report cuda backend");
    require(r_gpu.stats.cuda_forward_batches > 0 && r_gpu.stats.cuda_forward_kernels > 0 &&
                r_gpu.stats.cuda_forward_flops > 0 && r_gpu.stats.cuda_reverse_batches > 0 &&
                r_gpu.stats.cuda_reverse_kernels > 0 && r_gpu.stats.cuda_reverse_flops > 0 &&
                r_gpu.stats.cuda_h2d_bytes > 0 && r_gpu.stats.cuda_d2h_bytes > 0 &&
                r_gpu.stats.cuda_sync_count > 0 && r_gpu.stats.cuda_peak_device_bytes > 0 &&
                !r_gpu.stats.cpu_reference_stages.empty(),
            "Incomplete GPU forward/reverse telemetry on " + tag);
    require(d_e < 1.0e-12 && d_f_mp2 < 1.0e-11 && d_f_cc < 1.0e-10 && d_f_tr < 1.0e-10 &&
                d_f_tot < 1.0e-10,
            "CPU vs GPU E+F parity failed on " + tag);
    require(fd_gpu.mp2_err < 1.0e-6 && fd_gpu.cc_inc_err < 1.0e-6 && fd_gpu.trip_err < 1.0e-6 &&
                fd_gpu.total_err < 1.0e-6,
            "GPU independent directional FD exceeded 1e-6 Eh/bohr on " + tag);

    if (tm == SmoothTriplesModel::LocalT0) {
      // Fail-closed tiny device budget rejection check on E+F path.
      auto opts_tiny = opts_gpu;
      opts_tiny.device_memory_budget_bytes = 64;
      bool threw = false;
      try {
        (void)compute_sparse_dlpno_cpu(obs, aux, opts_tiny);
      } catch (const std::runtime_error& e) {
        threw = std::string(e.what()).find("device_memory_budget_bytes") != std::string::npos;
      }
      require(threw, "Expected fail-closed device_memory_budget_bytes error on GPU E+F");
    }
  }
}
#endif

void test_tracked_fixed_window_edge_continuity() {
  std::cout << "[Test 4] #3605 §6.4 Tracked fixed-window LiH edge continuity & sparse E+F FD..."
            << std::endl;
  // LiH/6-31G around R*=4.625473 bohr (fixed-window fit crossing from §6.1 Audit 2b) and
  // R_pno*=4.210526 bohr (fixed-window PNO crossing from §6.1 Audit 2b).
  SparseDlpnoOptions opts{};
  opts.mode = SmoothPnoMode::SmoothQuintic;
  opts.pno_lo = 1.0e-5;
  opts.pno_hi = 1.0e-4;
  opts.kappa = 1.0;
  opts.localize_occupied = true;
  opts.enable_pao_domain = true;
  opts.pao_lo = 2.0e-2;
  opts.pao_hi = 1.2e-1;
  opts.enable_local_fitting = true;
  opts.fit_lo = 5.0e-2;
  opts.fit_hi = 1.6e-1;
  opts.enable_pair_screening = true;
  opts.pair_lo = 1.0e-4;
  opts.pair_hi = 2.0e-1;
  opts.enable_pair_energy_screening = false;
  opts.include_ccsd = true;
  opts.filter_singles = true;
  opts.triples_model = SmoothTriplesModel::None;
  opts.lmp2_tolerance = 1.0e-12;
  opts.lmp2_adjoint_tolerance = 1.0e-12;
  opts.ccsd_amplitude_tolerance = 1.0e-11;
  opts.ccsd_energy_tolerance = 1.0e-12;
  opts.ccsd_lambda_tolerance = 1.0e-11;

  const std::vector<double> dir = {0.0, 0.0, 0.0, 0.0, 0.0, 1.0};
  for (double r_star : {4.210526, 4.625473}) {
    const auto fd =
        verify_directional_fd(make_lih_atoms(r_star), dir, "6-31g", "def2-svp-rifit", opts, 1.0e-3);
    // One-sided force continuity check across R* (R* - 1e-4 vs R* + 1e-4)
    auto eval_ef = [&](double r) {
      auto [obs, aux] = make_system(make_lih_atoms(r), "6-31g", "def2-svp-rifit");
      auto o = opts;
      o.compute_forces = true;
      return compute_sparse_dlpno_cpu(obs, aux, o);
    };
    const auto rl = eval_ef(r_star - 1.0e-4);
    const auto rr = eval_ef(r_star + 1.0e-4);
    const auto rm = eval_ef(r_star);
    // Compare midpoint analytic force with secant across [R*-1e-4, R*+1e-4]:
    const double sec_f = -(rr.total_energy - rl.total_energy) / (2.0e-4);
    const double cont_err = std::abs(rm.total_forces[5] - sec_f);
    std::cout << std::scientific << std::setprecision(3) << "  LiH R*=" << r_star
              << " bohr: FD_err(MP2=" << fd.mp2_err << ", CC_inc=" << fd.cc_inc_err
              << ", TOT=" << fd.total_err << ") | |F(R*)-secant(2e-4)|=" << cont_err
              << " Eh/bohr | lam_iters=" << rm.ccsd_lambda_iterations
              << " rev_flops=" << rm.stats.reverse_contraction_flops << "\n";
    require(fd.mp2_err < 1.0e-6 && fd.cc_inc_err < 1.0e-6 && fd.total_err < 1.0e-6,
            "Tracked fixed-window edge FD exceeded 1e-6 Eh/bohr");
    require(cont_err < 1.0e-6, "Tracked fixed-window edge continuity exceeded 1e-6 Eh/bohr");
  }
}

}  // namespace

int main() {
  try {
    test_full_canonical_and_cc_off_mp2_endpoint();
    test_changing_local_auxiliary_domain_fd();
    test_overlapping_spatial_pno_tno_screening_fd();
    test_tracked_fixed_window_edge_continuity();
    test_frozen_core_and_truncated_metric_fd();
#if GENERATIVEQC_HAS_CUDA
    if (generativeqc::local_cc::has_visible_cuda_device_sparse()) {
      test_cuda_sparse_ef_parity_and_directional_fd();
    } else {
      std::cout << "[Test 6] Skipped live CUDA sparse E+F test (no visible CUDA device).\n";
    }
#endif
    std::cout << "ALL test_smooth_dlpno_sparse_forces TESTS PASSED!" << std::endl;
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "ERROR: " << e.what() << std::endl;
    return 1;
  }
}
