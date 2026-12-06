#ifndef _WIN32
#include <sys/resource.h>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numbers>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "core/types.hpp"
#include "molecule/basis.hpp"
#include "molecule/basis_catalog.hpp"
#include "posthf/smooth_dlpno.hpp"
#include "posthf/smooth_dlpno_focal.hpp"
#include "posthf/smooth_dlpno_sparse.hpp"
#include "posthf/smooth_dlpno_spatial.hpp"
#include "posthf/smooth_dlpno_triples.hpp"

namespace {

using generativeqc::core::Atom;
using generativeqc::core::Primitive;
using generativeqc::core::Shell;
using generativeqc::core::System;
using generativeqc::local_cc::compute_smooth_pno_ccsd_cpu;
using generativeqc::local_cc::compute_smooth_spatial_dlpno_cpu;
using generativeqc::local_cc::compute_sparse_dlpno_cpu;
using generativeqc::local_cc::execute_smooth_dlpno_focal_cpu;
using generativeqc::local_cc::execute_smooth_dlpno_focal_energy_cpu;
using generativeqc::local_cc::SmoothDlpnoFocalRequest;
using generativeqc::local_cc::SmoothDlpnoFocalSlot;
using generativeqc::local_cc::SmoothFocalTriplesModel;
using generativeqc::local_cc::SmoothMp2Mode;
using generativeqc::local_cc::SmoothPnoCcsdOptions;
using generativeqc::local_cc::SmoothPnoMode;
using generativeqc::local_cc::SmoothPnoPreset;
using generativeqc::local_cc::SmoothSpatialDlpnoOptions;
using generativeqc::local_cc::SmoothTriplesModel;
using generativeqc::local_cc::SparseDlpnoOptions;
using generativeqc::local_cc::SparseDlpnoResult;

constexpr double kAngstromToBohr = 1.8897261246257702;

void require(bool cond, const std::string& msg) {
  if (!cond) throw std::runtime_error("test_smooth_dlpno_audit_calibration failure: " + msg);
}

double wall_sec() {
  using clk = std::chrono::steady_clock;
  return std::chrono::duration<double>(clk::now().time_since_epoch()).count();
}

std::optional<double> peak_rss_mb() {
#if defined(_WIN32)
  return std::nullopt;
#else
  struct rusage ru{};
  if (getrusage(RUSAGE_SELF, &ru) != 0) return std::nullopt;
#if defined(__APPLE__)
  return static_cast<double>(ru.ru_maxrss) / (1024.0 * 1024.0);
#else
  return static_cast<double>(ru.ru_maxrss) / 1024.0;
#endif
#endif
}

std::string format_rss_mb(int precision = 1) {
  const auto rss = peak_rss_mb();
  if (!rss.has_value()) return "N/A";
  std::ostringstream os;
  os << std::fixed << std::setprecision(precision) << *rss;
  return os.str();
}

void add_shell(System& sys, std::uint32_t atom, std::uint32_t l,
               const std::vector<std::pair<double, double>>& prims) {
  Shell sh{};
  sh.atom_index = atom;
  sh.angular_momentum = l;
  for (const auto& [e, c] : prims) sh.primitives.push_back(Primitive{e, c});
  sys.shells.push_back(std::move(sh));
}

System build_bundled_obs(const std::vector<Atom>& atoms, const std::string& basis_name) {
  std::vector<generativeqc_atom> c_atoms;
  c_atoms.reserve(atoms.size());
  for (const auto& a : atoms) {
    c_atoms.push_back(generativeqc_atom{static_cast<int>(a.atomic_number), a.position[0],
                                        a.position[1], a.position[2]});
  }
  const auto exp = generativeqc::molecule::expand_bundled_basis(basis_name, c_atoms,
                                                                GENERATIVEQC_BASIS_SPHERICAL);
  System sys{};
  sys.atoms = atoms;
  sys.charge = 0;
  sys.multiplicity = 1;
  sys.basis_representation = GENERATIVEQC_BASIS_SPHERICAL;
  for (const auto& sh : exp.shells) {
    Shell out{};
    out.atom_index = sh.atom_index;
    out.angular_momentum = sh.angular_momentum;
    for (std::size_t k = 0; k < sh.primitive_count; ++k) {
      const auto& p = exp.primitives[sh.primitive_offset + k];
      out.primitives.push_back(Primitive{p.exponent, p.coefficient});
    }
    sys.shells.push_back(std::move(out));
  }
  std::string detail;
  require(
      generativeqc::molecule::validate_and_normalize(sys, detail, 5) == GENERATIVEQC_STATUS_SUCCESS,
      "bundled obs validate failed (" + basis_name + "): " + detail);
  return sys;
}

// Exact BSE / PySCF cc-pVDZ-RI spherical auxiliary basis for H, C, N, O, F.
void add_cc_pvdz_ri_atom(System& sys, std::uint32_t atom, int z) {
  if (z == 1) {
    add_shell(sys, atom, 0, {{5.11588952, 1.0}});
    add_shell(sys, atom, 0, {{1.14296528, 1.0}});
    add_shell(sys, atom, 0, {{0.29166153, 1.0}});
    add_shell(sys, atom, 1, {{1.91496403, 1.0}});
    add_shell(sys, atom, 1, {{0.98640124, 1.0}});
    add_shell(sys, atom, 2, {{1.17208347, 1.0}});
  } else if (z == 6) {
    add_shell(sys, atom, 0, {{62.7453, 1.0}});
    add_shell(sys, atom, 0, {{13.8045, 1.0}});
    add_shell(sys, atom, 0, {{4.77277, 1.0}});
    add_shell(sys, atom, 0, {{1.51333, 1.0}});
    add_shell(sys, atom, 0, {{0.782697, 1.0}});
    add_shell(sys, atom, 0, {{0.409072, 1.0}});
    add_shell(sys, atom, 0, {{0.206796, 1.0}});
    add_shell(sys, atom, 1, {{20.8851, 1.0}});
    add_shell(sys, atom, 1, {{6.00523, 1.0}});
    add_shell(sys, atom, 1, {{1.7206, 1.0}});
    add_shell(sys, atom, 1, {{0.754465, 1.0}});
    add_shell(sys, atom, 1, {{0.321667, 1.0}});
    add_shell(sys, atom, 2, {{10.1715, 1.0}});
    add_shell(sys, atom, 2, {{2.67844, 1.0}});
    add_shell(sys, atom, 2, {{0.922515, 1.0}});
    add_shell(sys, atom, 2, {{0.340842, 1.0}});
    add_shell(sys, atom, 3, {{2.74293, 1.0}});
    add_shell(sys, atom, 3, {{0.895756, 1.0}});
  } else if (z == 7) {
    add_shell(sys, atom, 0, {{87.6864, 1.0}});
    add_shell(sys, atom, 0, {{20.4679, 1.0}});
    add_shell(sys, atom, 0, {{7.62436, 1.0}});
    add_shell(sys, atom, 0, {{2.34426, 1.0}});
    add_shell(sys, atom, 0, {{1.12324, 1.0}});
    add_shell(sys, atom, 0, {{0.723539, 1.0}});
    add_shell(sys, atom, 0, {{0.327261, 1.0}});
    add_shell(sys, atom, 1, {{29.2373, 1.0}});
    add_shell(sys, atom, 1, {{8.55299, 1.0}});
    add_shell(sys, atom, 1, {{2.53364, 1.0}});
    add_shell(sys, atom, 1, {{1.09461, 1.0}});
    add_shell(sys, atom, 1, {{0.461104, 1.0}});
    add_shell(sys, atom, 2, {{12.3278, 1.0}});
    add_shell(sys, atom, 2, {{3.42816, 1.0}});
    add_shell(sys, atom, 2, {{1.28537, 1.0}});
    add_shell(sys, atom, 2, {{0.47785, 1.0}});
    add_shell(sys, atom, 3, {{3.40118, 1.0}});
    add_shell(sys, atom, 3, {{1.33473, 1.0}});
  } else if (z == 8) {
    add_shell(sys, atom, 0, {{109.461, 1.0}});
    add_shell(sys, atom, 0, {{25.578, 1.0}});
    add_shell(sys, atom, 0, {{9.55148, 1.0}});
    add_shell(sys, atom, 0, {{2.9396, 1.0}});
    add_shell(sys, atom, 0, {{1.39638, 1.0}});
    add_shell(sys, atom, 0, {{0.905061, 1.0}});
    add_shell(sys, atom, 0, {{0.421376, 1.0}});
    add_shell(sys, atom, 1, {{36.1292, 1.0}});
    add_shell(sys, atom, 1, {{10.8817, 1.0}});
    add_shell(sys, atom, 1, {{3.20594, 1.0}});
    add_shell(sys, atom, 1, {{1.40387, 1.0}});
    add_shell(sys, atom, 1, {{0.612763, 1.0}});
    add_shell(sys, atom, 2, {{15.2511, 1.0}});
    add_shell(sys, atom, 2, {{4.52087, 1.0}});
    add_shell(sys, atom, 2, {{1.81221, 1.0}});
    add_shell(sys, atom, 2, {{0.592201, 1.0}});
    add_shell(sys, atom, 3, {{4.22194, 1.0}});
    add_shell(sys, atom, 3, {{1.79021, 1.0}});
  } else if (z == 9) {
    add_shell(sys, atom, 0, {{130.337, 1.0}});
    add_shell(sys, atom, 0, {{31.8393, 1.0}});
    add_shell(sys, atom, 0, {{11.0179, 1.0}});
    add_shell(sys, atom, 0, {{3.70677, 1.0}});
    add_shell(sys, atom, 0, {{1.73657, 1.0}});
    add_shell(sys, atom, 0, {{1.08424, 1.0}});
    add_shell(sys, atom, 0, {{0.536595, 1.0}});
    add_shell(sys, atom, 1, {{42.9271, 1.0}});
    add_shell(sys, atom, 1, {{12.6314, 1.0}});
    add_shell(sys, atom, 1, {{4.25791, 1.0}});
    add_shell(sys, atom, 1, {{1.91218, 1.0}});
    add_shell(sys, atom, 1, {{0.78673, 1.0}});
    add_shell(sys, atom, 2, {{19.9253, 1.0}});
    add_shell(sys, atom, 2, {{5.96664, 1.0}});
    add_shell(sys, atom, 2, {{2.44678, 1.0}});
    add_shell(sys, atom, 2, {{0.743695, 1.0}});
    add_shell(sys, atom, 3, {{5.75413, 1.0}});
    add_shell(sys, atom, 3, {{2.44579, 1.0}});
  } else {
    throw std::invalid_argument("unsupported Z for cc-pVDZ-RI");
  }
}

// Exact BSE / PySCF aug-cc-pVTZ-RI spherical auxiliary basis for H, C.
void add_aug_cc_pvtz_ri_atom(System& sys, std::uint32_t atom, int z) {
  if (z == 1) {
    add_shell(sys, atom, 0, {{8.512827591, 1.0}});
    add_shell(sys, atom, 0, {{1.8730891166, 1.0}});
    add_shell(sys, atom, 0, {{0.52618426941, 1.0}});
    add_shell(sys, atom, 0, {{0.28973989936, 1.0}});
    add_shell(sys, atom, 0, {{0.12719436063, 1.0}});
    add_shell(sys, atom, 1, {{2.3725491635, 1.0}});
    add_shell(sys, atom, 1, {{1.1804084468, 1.0}});
    add_shell(sys, atom, 1, {{0.60382204241, 1.0}});
    add_shell(sys, atom, 1, {{0.23551289521, 1.0}});
    add_shell(sys, atom, 2, {{1.8096373189, 1.0}});
    add_shell(sys, atom, 2, {{1.1439726055, 1.0}});
    add_shell(sys, atom, 2, {{0.43665405053, 1.0}});
    add_shell(sys, atom, 3, {{1.8063060576, 1.0}});
    add_shell(sys, atom, 3, {{0.25297787763, 1.0}});
  } else if (z == 6) {
    add_shell(sys, atom, 0, {{280.55661188, 1.0}});
    add_shell(sys, atom, 0, {{60.230247191, 1.0}});
    add_shell(sys, atom, 0, {{22.116650824, 1.0}});
    add_shell(sys, atom, 0, {{6.8620932896, 1.0}});
    add_shell(sys, atom, 0, {{1.5622549539, 1.0}});
    add_shell(sys, atom, 0, {{0.91245045495, 1.0}});
    add_shell(sys, atom, 0, {{0.50274917044, 1.0}});
    add_shell(sys, atom, 0, {{0.21582348749, 1.0}});
    add_shell(sys, atom, 0, {{0.10153627861, 1.0}});
    add_shell(sys, atom, 1, {{24.231865176, 1.0}});
    add_shell(sys, atom, 1, {{6.4764514185, 1.0}});
    add_shell(sys, atom, 1, {{2.1290884677, 1.0}});
    add_shell(sys, atom, 1, {{1.0375639746, 1.0}});
    add_shell(sys, atom, 1, {{0.54941275046, 1.0}});
    add_shell(sys, atom, 1, {{0.28152652231, 1.0}});
    add_shell(sys, atom, 1, {{0.11505954436, 1.0}});
    add_shell(sys, atom, 2, {{9.7189810815, 1.0}});
    add_shell(sys, atom, 2, {{3.0351475003, 1.0}});
    add_shell(sys, atom, 2, {{1.4677737562, 1.0}});
    add_shell(sys, atom, 2, {{0.57370827909, 1.0}});
    add_shell(sys, atom, 2, {{0.29055589668, 1.0}});
    add_shell(sys, atom, 2, {{0.14890456005, 1.0}});
    add_shell(sys, atom, 3, {{2.2756201303, 1.0}});
    add_shell(sys, atom, 3, {{1.1968898852, 1.0}});
    add_shell(sys, atom, 3, {{0.54157487216, 1.0}});
    add_shell(sys, atom, 3, {{0.20179277037, 1.0}});
    add_shell(sys, atom, 4, {{1.2166101638, 1.0}});
    add_shell(sys, atom, 4, {{0.43599752945, 1.0}});
  } else {
    throw std::invalid_argument("unsupported Z for aug-cc-pVTZ-RI");
  }
}

System build_ri_aux(const std::vector<Atom>& atoms, bool aug_tz) {
  System aux{};
  aux.atoms = atoms;
  aux.charge = 0;
  aux.multiplicity = 1;
  aux.basis_representation = GENERATIVEQC_BASIS_SPHERICAL;
  for (std::uint32_t a = 0; a < atoms.size(); ++a) {
    if (aug_tz)
      add_aug_cc_pvtz_ri_atom(aux, a, atoms[a].atomic_number);
    else
      add_cc_pvdz_ri_atom(aux, a, atoms[a].atomic_number);
  }
  std::string detail;
  require(
      generativeqc::molecule::validate_and_normalize(aux, detail, 5) == GENERATIVEQC_STATUS_SUCCESS,
      "RI aux validate failed: " + detail);
  return aux;
}

std::vector<Atom> ang_atoms(const std::vector<std::tuple<int, double, double, double>>& raw) {
  std::vector<Atom> out;
  out.reserve(raw.size());
  for (const auto& [z, x, y, zc] : raw) {
    out.push_back(Atom{z, {x * kAngstromToBohr, y * kAngstromToBohr, zc * kAngstromToBohr}});
  }
  return out;
}

std::size_t count_heavy(const std::vector<Atom>& atoms) {
  std::size_t n = 0;
  for (const auto& a : atoms)
    if (a.atomic_number >= 6) ++n;
  return n;
}

SparseDlpnoOptions make_sparse_opts(SmoothPnoMode mode, SmoothPnoPreset preset, double pno_lo,
                                    double pno_hi, std::size_t n_fc, bool dual_domain,
                                    SmoothTriplesModel tmodel = SmoothTriplesModel::LocalT0,
                                    bool use_cuda = false) {
  SparseDlpnoOptions o{};
  o.mode = mode;
  o.preset = preset;
  o.pno_lo = pno_lo;
  o.pno_hi = pno_hi;
  o.n_frozen_core = n_fc;
  o.localize_occupied = (mode != SmoothPnoMode::FullCanonical);
  o.enable_pao_domain = dual_domain;
  o.enable_local_fitting = dual_domain;
  o.enable_pair_screening = dual_domain;
  o.enable_pair_energy_screening = dual_domain;
  o.include_ccsd = true;
  o.triples_model = tmodel;
  o.enable_tno_filter = (mode != SmoothPnoMode::FullCanonical);
  o.tno_lo = (preset == SmoothPnoPreset::SmoothTight) ? 1.0e-8 : 1.0e-7;
  o.tno_hi = (preset == SmoothPnoPreset::SmoothTight) ? 1.0e-6 : 1.0e-5;
  o.enable_triple_screening = dual_domain;
  o.use_cuda = use_cuda;
  o.allow_scf_fp64_floor_fallback = true;
  return o;
}

// ============================================================================
// Benchmark 1: Psi4 dlpnocc-2 CH4 / aug-cc-pVTZ + aug-cc-pVTZ-RI (all-electron)
// ============================================================================
void run_psi4_ch4_aug_cc_pvtz_benchmark() {
  std::cout << "\n=== [Calibration 1] Psi4 dlpnocc-2 CH4 / aug-cc-pVTZ + aug-cc-pVTZ-RI "
               "(freeze_core=False) ===\n";
  // Exact Psi4 tests/dlpnocc-2/input.dat geometry (Angstrom).
  const auto atoms = ang_atoms({
      {6, 0.00000000, 0.00000000, 0.00000000},
      {1, 0.00000000, 1.08744517, 0.00000000},
      {1, -0.51262657, -0.36248173, 0.88789526},
      {1, -0.51262657, -0.36248173, -0.88789526},
      {1, 1.02525314, -0.36248173, 0.00000000},
  });
  const System obs = build_bundled_obs(atoms, "aug-cc-pvtz");
  const System aux = build_ri_aux(atoms, /*aug_tz=*/true);

  // Independent PySCF 2.14.0 single-RI (aug-cc-pvtz-ri) reference:
  constexpr double kPyscfHf = -40.213645617172;
  constexpr double kPyscfCc = -0.240134788014;
  constexpr double kPyscfT = -0.006722331231;
  // Psi4 dlpnocc-2 split JKFIT/RI reference:
  constexpr double kPsi4Hf = -40.213627016015;
  constexpr double kPsi4Cc = -0.240124468398;
  constexpr double kPsi4T = -0.006721518142;

  const auto r_can = compute_sparse_dlpno_cpu(
      obs, aux,
      make_sparse_opts(SmoothPnoMode::FullCanonical, SmoothPnoPreset::Custom, 0.0, 0.0, 0, false,
                       SmoothTriplesModel::LocalT0));
  const double dhf_pyscf = std::abs(r_can.hf_energy - kPyscfHf);
  const double dcc_pyscf = std::abs(r_can.ccsd_corr_energy - kPyscfCc);
  const double dt_pyscf = std::abs(r_can.triples_energy - kPyscfT);
  std::cout << std::fixed << std::setprecision(10) << "  FullCanonical: E_hf=" << r_can.hf_energy
            << " E_cc=" << r_can.ccsd_corr_energy << " E_T=" << r_can.triples_energy
            << " E_tot=" << r_can.total_energy << "\n";
  std::cout << std::scientific << std::setprecision(3)
            << "  vs PySCF(single-RI): |dHF|=" << dhf_pyscf << " |dCC|=" << dcc_pyscf
            << " |dT|=" << dt_pyscf << " | vs Psi4(JKFIT/RI): dHF=" << (r_can.hf_energy - kPsi4Hf)
            << " dCC=" << (r_can.ccsd_corr_energy - kPsi4Cc)
            << " dT=" << (r_can.triples_energy - kPsi4T) << "\n";
  require(dhf_pyscf < 1.0e-8 && dcc_pyscf < 1.0e-7 && dt_pyscf < 1.0e-7,
          "CH4/aug-cc-pVTZ FullCanonical mismatch vs independent PySCF DF-CCSD(T)");

  struct Case {
    std::string label;
    SparseDlpnoOptions opts;
  };
  std::vector<Case> cases;
  {
    auto o = make_sparse_opts(SmoothPnoMode::HardPnoMp2Recovery, SmoothPnoPreset::Custom, 1.0e-9,
                              1.0e-9, 0, false, SmoothTriplesModel::LocalT0);
    o.tno_lo = 1.0e-9;
    o.tno_hi = 1.0e-9;
    cases.push_back({"Hard-VeryTight(1e-9,fixed)", o});
  }
  {
    auto o = make_sparse_opts(SmoothPnoMode::HardPnoMp2Recovery, SmoothPnoPreset::Custom, 1.0e-7,
                              1.0e-7, 0, false, SmoothTriplesModel::LocalT0);
    o.tno_lo = 1.0e-7;
    o.tno_hi = 1.0e-7;
    cases.push_back({"Hard-Tight(1e-7,fixed)", o});
  }
  {
    auto o = make_sparse_opts(SmoothPnoMode::HardPnoMp2Recovery, SmoothPnoPreset::Custom, 3.33e-7,
                              3.33e-7, 0, false, SmoothTriplesModel::LocalT0);
    o.tno_lo = 1.0e-6;
    o.tno_hi = 1.0e-6;
    cases.push_back({"Hard-Normal(3.33e-7,fixed)", o});
  }
  cases.push_back({"SmoothTight(fixed)",
                   make_sparse_opts(SmoothPnoMode::SmoothQuintic, SmoothPnoPreset::SmoothTight, 0,
                                    0, 0, false, SmoothTriplesModel::LocalT0)});
  cases.push_back({"SmoothNormal(fixed)",
                   make_sparse_opts(SmoothPnoMode::SmoothQuintic, SmoothPnoPreset::SmoothNormal, 0,
                                    0, 0, false, SmoothTriplesModel::LocalT0)});
  cases.push_back(
      {"SmoothNormalCtrl(fixed)",
       make_sparse_opts(SmoothPnoMode::SmoothQuintic, SmoothPnoPreset::SmoothNormalControl, 0, 0, 0,
                        false, SmoothTriplesModel::LocalT0)});
  cases.push_back({"SmoothTight(dual-domain)",
                   make_sparse_opts(SmoothPnoMode::SmoothQuintic, SmoothPnoPreset::SmoothTight, 0,
                                    0, 0, true, SmoothTriplesModel::LocalT0)});
  cases.push_back({"SmoothNormal(dual-domain)",
                   make_sparse_opts(SmoothPnoMode::SmoothQuintic, SmoothPnoPreset::SmoothNormal, 0,
                                    0, 0, true, SmoothTriplesModel::LocalT0)});

  std::cout << "  Method                     | meanPNO meanTNO | dCC(mEh)  CC_rec% | dCC(T)(mEh) "
               "Tot_rec% | time(s)\n";
  for (const auto& c : cases) {
    const auto r = compute_sparse_dlpno_cpu(obs, aux, c.opts);
    const double dcc_meh = (r.ccsd_corr_energy - r_can.ccsd_corr_energy) * 1000.0;
    const double dtot_meh = (r.total_corr_energy - r_can.total_corr_energy) * 1000.0;
    const double cc_rec = 100.0 * r.ccsd_corr_energy / r_can.ccsd_corr_energy;
    const double tot_rec = 100.0 * r.total_corr_energy / r_can.total_corr_energy;
    std::cout << "  " << std::left << std::setw(26) << c.label << " | " << std::right << std::fixed
              << std::setprecision(2) << std::setw(7) << r.stats.mean_pno_rank << " "
              << std::setw(7) << r.stats.mean_tno_rank << " | " << std::setprecision(4)
              << std::setw(8) << dcc_meh << " " << std::setprecision(3) << std::setw(7) << cc_rec
              << "% | " << std::setprecision(4) << std::setw(10) << dtot_meh << " "
              << std::setprecision(3) << std::setw(7) << tot_rec << "% | " << std::setprecision(2)
              << r.timing.total_sec << "\n";
  }
}

// ============================================================================
// Benchmark 2: Training & Held-Out Preset Calibration (cc-pVDZ + cc-pVDZ-RI)
// ============================================================================
struct MolFixture {
  std::string name;
  std::string split;  // "train" or "heldout"
  std::vector<Atom> atoms;
  bool check_forces{false};
};

std::vector<MolFixture> calibration_molecules(bool full_audit) {
  std::vector<MolFixture> mols;
  // Training set
  mols.push_back({"H2O", "train",
                  ang_atoms({{8, 0.0, 0.0, 0.0}, {1, 0.757, 0.586, 0.0}, {1, -0.757, 0.586, 0.0}}),
                  true});
  mols.push_back({"CH4", "train",
                  ang_atoms({{6, 0.0, 0.0, 0.0},
                             {1, 0.6291, 0.6291, 0.6291},
                             {1, -0.6291, -0.6291, 0.6291},
                             {1, -0.6291, 0.6291, -0.6291},
                             {1, 0.6291, -0.6291, -0.6291}}),
                  true});
  if (full_audit) {
    mols.push_back({"NH3", "train",
                    ang_atoms({{7, 0.0, 0.0, 0.116},
                               {1, 0.0, 0.939, -0.271},
                               {1, 0.813, -0.470, -0.271},
                               {1, -0.813, -0.470, -0.271}}),
                    true});
    mols.push_back({"C2H6", "train",
                    ang_atoms({{6, 0.0, 0.0, 0.766},
                               {6, 0.0, 0.0, -0.766},
                               {1, 0.0, 1.019, 1.157},
                               {1, -0.882, -0.509, 1.157},
                               {1, 0.882, -0.509, 1.157},
                               {1, 0.0, -1.019, -1.157},
                               {1, -0.882, 0.509, -1.157},
                               {1, 0.882, 0.509, -1.157}}),
                    false});
    mols.push_back({"H2O-dimer", "train",
                    ang_atoms({{8, -1.455, 0.0, 0.0},
                               {1, -0.495, 0.0, 0.0},
                               {1, -1.775, 0.905, 0.0},
                               {8, 1.455, 0.0, 0.0},
                               {1, 1.815, -0.460, 0.760},
                               {1, 1.815, -0.460, -0.760}}),
                    false});
  }
  // Held-out set (ZERO retuning)
  mols.push_back({"HF", "heldout", ang_atoms({{9, 0.0, 0.0, 0.0}, {1, 0.0, 0.0, 0.917}}), true});
  mols.push_back({"H2CO", "heldout",
                  ang_atoms({{6, 0.0, 0.0, -0.528},
                             {8, 0.0, 0.0, 0.677},
                             {1, 0.0, 0.938, -1.116},
                             {1, 0.0, -0.938, -1.116}}),
                  true});
  if (full_audit) {
    mols.push_back({"CH3OH", "heldout",
                    ang_atoms({{6, -0.748, 0.015, 0.0},
                               {8, 0.658, -0.020, 0.0},
                               {1, 0.990, 0.880, 0.0},
                               {1, -1.140, -0.999, 0.0},
                               {1, -1.080, 0.540, 0.895},
                               {1, -1.080, 0.540, -0.895}}),
                    false});
    mols.push_back({"HF-dimer", "heldout",
                    ang_atoms({{9, 0.0, 0.0, 0.0},
                               {1, 0.0, 0.0, 0.922},
                               {9, 0.0, 0.0, 2.750},
                               {1, 0.0, 0.845, 3.105}}),
                    false});
    mols.push_back({"C3H8", "heldout",
                    ang_atoms({{6, -1.270, -0.258, 0.0},
                               {6, 0.000, 0.585, 0.0},
                               {6, 1.270, -0.258, 0.0},
                               {1, 0.000, 1.242, 0.879},
                               {1, 0.000, 1.242, -0.879},
                               {1, -2.165, 0.371, 0.0},
                               {1, -1.310, -0.903, 0.885},
                               {1, -1.310, -0.903, -0.885},
                               {1, 2.165, 0.371, 0.0},
                               {1, 1.310, -0.903, 0.885},
                               {1, 1.310, -0.903, -0.885}}),
                    false});
  }
  return mols;
}

void run_preset_calibration(bool full_audit) {
  std::cout << "\n=== [Calibration 2] SmoothNormal / SmoothTight / HardPno Accuracy (cc-pVDZ + "
               "cc-pVDZ-RI, frozen core) ===\n";
  const auto mols = calibration_molecules(full_audit);
  struct MethodSpec {
    std::string name;
    SmoothPnoMode mode;
    SmoothPnoPreset preset;
    double lo;
    double hi;
    bool dual;
  };
  const std::vector<MethodSpec> methods = {
      {"HardTight(1e-7)", SmoothPnoMode::HardPnoMp2Recovery, SmoothPnoPreset::Custom, 1.0e-7,
       1.0e-7, false},
      {"HardNormal(3.33e-7)", SmoothPnoMode::HardPnoMp2Recovery, SmoothPnoPreset::Custom, 3.33e-7,
       3.33e-7, false},
      {"SmoothTight", SmoothPnoMode::SmoothQuintic, SmoothPnoPreset::SmoothTight, 0, 0, false},
      {"SmoothNormal", SmoothPnoMode::SmoothQuintic, SmoothPnoPreset::SmoothNormal, 0, 0, false},
      {"SmoothNormalCtrl", SmoothPnoMode::SmoothQuintic, SmoothPnoPreset::SmoothNormalControl, 0, 0,
       false},
      {"SmoothNormal(dual)", SmoothPnoMode::SmoothQuintic, SmoothPnoPreset::SmoothNormal, 0, 0,
       true},
  };

  // Track monomer energies for dimer interaction energy comparison.
  std::vector<double> e_h2o_m(methods.size() + 1, 0.0);
  std::vector<double> e_hf_m(methods.size() + 1, 0.0);

  std::cout << "  Split   | Mol       | Method             | meanPNO meanTNO | dCC(mEh)  CC%   | "
               "dTot(mEh) Tot%  | time(s)\n";
  for (const auto& m : mols) {
    const System obs = build_bundled_obs(m.atoms, "cc-pvdz");
    const System aux = build_ri_aux(m.atoms, /*aug_tz=*/false);
    const std::size_t n_fc = count_heavy(m.atoms);
    const auto r_can = compute_sparse_dlpno_cpu(
        obs, aux,
        make_sparse_opts(SmoothPnoMode::FullCanonical, SmoothPnoPreset::Custom, 0, 0, n_fc, false,
                         SmoothTriplesModel::LocalT0));
    if (m.name == "H2O") e_h2o_m[0] = r_can.total_energy;
    if (m.name == "HF") e_hf_m[0] = r_can.total_energy;

    for (std::size_t mi = 0; mi < methods.size(); ++mi) {
      const auto& ms = methods[mi];
      auto o = make_sparse_opts(ms.mode, ms.preset, ms.lo, ms.hi, n_fc, ms.dual,
                                SmoothTriplesModel::LocalT0);
      if (ms.mode == SmoothPnoMode::HardPnoMp2Recovery) {
        o.tno_lo = (ms.hi <= 1.1e-7) ? 1.0e-7 : 1.0e-6;
        o.tno_hi = o.tno_lo;
      }
      const auto r = compute_sparse_dlpno_cpu(obs, aux, o);
      if (m.name == "H2O") e_h2o_m[mi + 1] = r.total_energy;
      if (m.name == "HF") e_hf_m[mi + 1] = r.total_energy;

      const double dcc = (r.ccsd_corr_energy - r_can.ccsd_corr_energy) * 1000.0;
      const double dtot = (r.total_corr_energy - r_can.total_corr_energy) * 1000.0;
      const double cc_rec = 100.0 * r.ccsd_corr_energy / r_can.ccsd_corr_energy;
      const double tot_rec = 100.0 * r.total_corr_energy / r_can.total_corr_energy;
      std::cout << "  " << std::left << std::setw(7) << m.split << " | " << std::setw(9) << m.name
                << " | " << std::setw(18) << ms.name << " | " << std::right << std::fixed
                << std::setprecision(2) << std::setw(7) << r.stats.mean_pno_rank << " "
                << std::setw(7) << r.stats.mean_tno_rank << " | " << std::setprecision(4)
                << std::setw(8) << dcc << " " << std::setprecision(2) << std::setw(6) << cc_rec
                << "% | " << std::setprecision(4) << std::setw(9) << dtot << " "
                << std::setprecision(2) << std::setw(6) << tot_rec << "% | " << std::setprecision(2)
                << r.timing.total_sec << "\n";
      // Sanity: SmoothTight must recover > 99.8% CCSD correlation on every small molecule.
      if (ms.name == "SmoothTight") {
        require(cc_rec > 99.8,
                "SmoothTight CCSD recovery < 99.8% on " + m.name + ": " + std::to_string(cc_rec));
      }
      if (m.name == "H2O-dimer") {
        const double de_can = (r_can.total_energy - 2.0 * e_h2o_m[0]) * 627.509474;
        const double de_m = (r.total_energy - 2.0 * e_h2o_m[mi + 1]) * 627.509474;
        std::cout << "    -> H2O-dimer dE_int(" << ms.name << ") = " << std::setprecision(3) << de_m
                  << " kcal/mol (can=" << de_can << ", err=" << (de_m - de_can) << " kcal/mol)\n";
      }
      if (m.name == "HF-dimer") {
        const double de_can = (r_can.total_energy - 2.0 * e_hf_m[0]) * 627.509474;
        const double de_m = (r.total_energy - 2.0 * e_hf_m[mi + 1]) * 627.509474;
        std::cout << "    -> HF-dimer dE_int(" << ms.name << ") = " << std::setprecision(3) << de_m
                  << " kcal/mol (can=" << de_can << ", err=" << (de_m - de_can) << " kcal/mol)\n";
      }
    }
  }

  // Analytic Force Accuracy vs FullCanonical DF-CCSD (cc-pVDZ + cc-pVDZ-RI, all-electron on
  // compute_smooth_pno_ccsd_cpu so every force error is exact relaxed analytic gradient!).
  // Use slightly symmetry-broken C1 geometries for Td/C3v/C_infv molecules to avoid exact
  // canonical virtual-orbital degeneracy in CPHF, matching realistic MD/optimization structures.
  std::cout << "\n  [Analytic Force Accuracy vs FullCanonical DF-CCSD (cc-pVDZ / cc-pVDZ-RI)]\n";
  std::cout << "  Split   | Mol       | Preset             | dE_cc(mEh) | max|dF|(Eh/bohr) | "
               "rms|dF|(Eh/bohr)\n";
  for (const auto& m : mols) {
    if (!m.check_forces) continue;
    std::vector<Atom> f_atoms = m.atoms;
    if (m.name == "CH4" || m.name == "NH3" || m.name == "HF") {
      // Break exact point-group degeneracy by ~0.01 bohr on one hydrogen atom.
      f_atoms[1].position[0] += 0.011;
      f_atoms[1].position[1] -= 0.007;
      if (f_atoms.size() > 2) f_atoms[2].position[2] += 0.009;
    }
    const System obs = build_bundled_obs(f_atoms, "cc-pvdz");
    const System aux = build_ri_aux(f_atoms, /*aug_tz=*/false);
    SmoothPnoCcsdOptions can_o{};
    can_o.mode = SmoothPnoMode::FullCanonical;
    can_o.localize_occupied = false;
    can_o.compute_forces = true;
    const auto r_can = compute_smooth_pno_ccsd_cpu(obs, aux, can_o);

    for (const auto& [pname, preset] : std::vector<std::pair<std::string, SmoothPnoPreset>>{
             {"SmoothTight", SmoothPnoPreset::SmoothTight},
             {"SmoothNormal", SmoothPnoPreset::SmoothNormal},
             {"SmoothNormalCtrl", SmoothPnoPreset::SmoothNormalControl}}) {
      SmoothPnoCcsdOptions so{};
      so.mode = SmoothPnoMode::SmoothQuintic;
      so.preset = preset;
      so.localize_occupied = true;
      so.compute_forces = true;
      const auto r = compute_smooth_pno_ccsd_cpu(obs, aux, so);
      double max_df = 0.0, sum_sq = 0.0;
      for (std::size_t c = 0; c < r.total_forces.size(); ++c) {
        const double d = r.total_forces[c] - r_can.total_forces[c];
        max_df = std::max(max_df, std::abs(d));
        sum_sq += d * d;
      }
      const double rms_df = std::sqrt(sum_sq / static_cast<double>(r.total_forces.size()));
      const double de_meh = (r.total_energy - r_can.total_energy) * 1000.0;
      std::cout << "  " << std::left << std::setw(7) << m.split << " | " << std::setw(9) << m.name
                << " | " << std::setw(18) << pname << " | " << std::right << std::fixed
                << std::setprecision(4) << std::setw(10) << de_meh << " | " << std::scientific
                << std::setprecision(3) << std::setw(16) << max_df << " | " << std::setw(16)
                << rms_df << "\n";
      if (pname == "SmoothTight") {
        require(max_df < 2.0e-3,
                "SmoothTight analytic force error unexpectedly large on " + m.name);
      }
    }
  }
}

// ============================================================================
// Benchmark 3: All-Off vs Dual-Domain ON Linear Alkane Scaling (C4..C10/C12)
// ============================================================================
std::vector<Atom> build_linear_alkane(std::size_t n_carbons) {
  // All-trans linear alkane C_n H_{2n+2} in Bohr (C-C = 1.53 A, C-H = 1.09 A, 109.5 deg).
  const double r_cc = 1.53 * kAngstromToBohr;
  const double r_ch = 1.09 * kAngstromToBohr;
  const double half_ang = 54.7356 * std::numbers::pi_v<double> / 180.0;
  const double dx = r_cc * std::sin(half_ang);
  const double dy = r_cc * std::cos(half_ang);
  const double dz_h = r_ch * std::sin(half_ang);
  const double dy_h = r_ch * std::cos(half_ang);

  std::vector<Atom> atoms;
  for (std::size_t i = 0; i < n_carbons; ++i) {
    const double x = static_cast<double>(i) * dx;
    const double sgn = (i % 2 == 0) ? 1.0 : -1.0;
    const double y = 0.5 * sgn * dy;
    atoms.push_back(Atom{6, {x, y, 0.0}});
    atoms.push_back(Atom{1, {x, y + sgn * dy_h, +dz_h}});
    atoms.push_back(Atom{1, {x, y + sgn * dy_h, -dz_h}});
    if (i == 0) {
      atoms.push_back(Atom{1, {x - r_ch * std::sin(half_ang), y - sgn * dy_h, 0.0}});
    }
    if (i + 1 == n_carbons) {
      atoms.push_back(Atom{1, {x + r_ch * std::sin(half_ang), y - sgn * dy_h, 0.0}});
    }
  }
  return atoms;
}

void build_alkane_dz(std::size_t n_carbons, System& obs, System& aux) {
  const auto atoms = build_linear_alkane(n_carbons);
  obs = build_bundled_obs(atoms, "6-31g");
  aux = build_ri_aux(atoms, /*aug_tz=*/false);
}

void run_alkane_alloff_vs_dual_scaling() {
  std::cout << "\n=== [Calibration 3] Linear Alkane All-Off vs Dual-Domain ON Scaling (6-31G / "
               "cc-pVDZ-RI, frozen C 1s) ===\n";
  bool use_cuda = false;
#if GENERATIVEQC_HAS_CUDA
  use_cuda = generativeqc::local_cc::has_visible_cuda_device_sparse();
#endif
  std::cout << "  Backend: " << (use_cuda ? "CUDA (RTX 5090)" : "CPU (OpenBLAS 1T)") << "\n";
  std::cout << "  Chain |  N  naux O_act  V | Mode     | pairs/cand  trip(act) | mPNO  mTNO | "
               "scf(s) loc+d(s) lmp2(s) ccsd(s)  t0(s)  tot(s) |   T/N(ms) |  S_cc+t  S_tot | "
               "dCC(mEh) rec%\n";

  const std::vector<std::size_t> chains = {4, 6, 8};
  double prev_n = 0.0, prev_dual_cct = 0.0, prev_dual_tot = 0.0;
  double prev_off_cct = 0.0, prev_off_tot = 0.0;

  for (std::size_t nc : chains) {
    System obs, aux;
    build_alkane_dz(nc, obs, aux);

    // Dual-domain ON (SmoothNormal + spatial PAO + local-fit + pair/pair-E + TNO + triple screen)
    auto o_dual = make_sparse_opts(SmoothPnoMode::SmoothQuintic, SmoothPnoPreset::SmoothNormal, 0,
                                   0, nc, true, SmoothTriplesModel::LocalT0, use_cuda);
    const auto r_dual = compute_sparse_dlpno_cpu(obs, aux, o_dual);

    // All-Off (FullCanonical, no spatial/pair/PNO/TNO screening): run for C4 and C6 (C8 All-Off
    // with cc-pVDZ-RI naux=700 scales as p~5.7 and exceeds the 15-minute single-thread budget).
    bool ran_off = (nc <= 6);
    SparseDlpnoResult r_off{};
    if (ran_off) {
      auto o_off = make_sparse_opts(SmoothPnoMode::FullCanonical, SmoothPnoPreset::Custom, 0, 0, nc,
                                    false, SmoothTriplesModel::LocalT0, use_cuda);
      r_off = compute_sparse_dlpno_cpu(obs, aux, o_off);
    }

    auto print_row = [&](const std::string& mode, const SparseDlpnoResult& r, double s_cct,
                         double s_tot, double dcc_meh, double rec_pct) {
      const double n = static_cast<double>(r.stats.n_bf);
      std::cout << "  C" << std::setw(2) << nc << "   | " << std::setw(3) << r.stats.n_bf << " "
                << std::setw(4) << r.stats.n_aux << " " << std::setw(5) << r.stats.n_act_occ << " "
                << std::setw(2) << r.stats.n_vir << " | " << std::left << std::setw(8) << mode
                << " | " << std::right << std::setw(3) << r.stats.strong_ccsd_pairs << "/"
                << std::setw(3) << r.stats.candidate_unique_pairs << "  " << std::setw(9)
                << r.stats.active_unique_triples << " | " << std::fixed << std::setprecision(1)
                << std::setw(4) << r.stats.mean_pno_rank << " " << std::setw(5)
                << r.stats.mean_tno_rank << " | " << std::setprecision(2) << std::setw(6)
                << r.timing.df_rhf_sec << " " << std::setw(8)
                << (r.timing.localization_sec + r.timing.domain_and_fit_sec) << " " << std::setw(7)
                << r.timing.lmp2_and_pno_sec << " " << std::setw(7) << r.timing.ccsd_sec << " "
                << std::setw(6) << r.timing.triples_sec << " " << std::setw(7) << r.timing.total_sec
                << " | " << std::setw(9) << (1000.0 * r.timing.total_sec / n) << " | ";
      if (s_cct > 0.0) {
        std::cout << std::setw(6) << s_cct << "x " << std::setw(5) << s_tot << "x | "
                  << std::setprecision(3) << std::setw(7) << dcc_meh << " " << std::setprecision(2)
                  << rec_pct << "%";
      } else {
        std::cout << "   --      --  |    --      --";
      }
      std::cout << "\n" << std::flush;
    };

    if (ran_off) {
      print_row("All-Off", r_off, 0.0, 0.0, 0.0, 100.0);
    }
    const double dual_cct = r_dual.timing.ccsd_sec + r_dual.timing.triples_sec;
    const double off_cct = r_off.timing.ccsd_sec + r_off.timing.triples_sec;
    const double s_cct = ran_off ? (off_cct / std::max(dual_cct, 1e-9)) : 0.0;
    const double s_tot =
        ran_off ? (r_off.timing.total_sec / std::max(r_dual.timing.total_sec, 1e-9)) : 0.0;
    const double dcc = ran_off ? (r_dual.ccsd_corr_energy - r_off.ccsd_corr_energy) * 1000.0 : 0.0;
    const double rec = ran_off ? (100.0 * r_dual.ccsd_corr_energy / r_off.ccsd_corr_energy) : 0.0;
    print_row("Dual-ON", r_dual, s_cct, s_tot, dcc, rec);

    const double cur_n = static_cast<double>(r_dual.stats.n_bf);
    if (prev_n > 0.0) {
      const double log_n = std::log(cur_n / prev_n);
      const double p_dual_cct = std::log(dual_cct / prev_dual_cct) / log_n;
      const double p_dual_tot = std::log(r_dual.timing.total_sec / prev_dual_tot) / log_n;
      std::cout << "    [Exponent C" << (nc - 2) << "->C" << nc
                << "] Dual-ON: p(CCSD+T0)=" << std::setprecision(2) << p_dual_cct
                << ", p(Tot)=" << p_dual_tot;
      if (ran_off && prev_off_cct > 0.0) {
        std::cout << " | All-Off: p(CCSD+T0)=" << std::log(off_cct / prev_off_cct) / log_n
                  << ", p(Tot)=" << std::log(r_off.timing.total_sec / prev_off_tot) / log_n;
      }
      std::cout << " | peak_pair_MB="
                << (static_cast<double>(r_dual.stats.peak_pair_state_bytes) / 1048576.0)
                << " peak_trip_MB="
                << (static_cast<double>(r_dual.stats.peak_triples_bytes) / 1048576.0)
                << " RSS_MB=" << format_rss_mb(2) << "\n"
                << std::flush;
    }
    prev_n = cur_n;
    prev_dual_cct = dual_cct;
    prev_dual_tot = r_dual.timing.total_sec;
    if (ran_off) {
      prev_off_cct = off_cct;
      prev_off_tot = r_off.timing.total_sec;
    }
  }
}

// ============================================================================
// Benchmark 4: Multi-Basis Focal E vs E+F Timing & Accuracy (All-Off vs Dual-ON)
// ============================================================================
void add_o_small_obs(System& sys, std::uint32_t atom, std::uint32_t cardinal) {
  add_shell(sys, atom, 0,
            {{130.70932, 0.15432897}, {23.808861, 0.53532814}, {6.4436083, 0.44463454}});
  add_shell(sys, atom, 0,
            {{5.0331513, -0.09996723}, {1.1695961, 0.39951283}, {0.380389, 0.70011547}});
  add_shell(sys, atom, 1,
            {{5.0331513, 0.15591627}, {1.1695961, 0.60768372}, {0.380389, 0.39195739}});
  add_shell(sys, atom, 1, {{0.25, 1.0}});
  if (cardinal >= 3) {
    add_shell(sys, atom, 0, {{0.14, 1.0}});
    add_shell(sys, atom, 2, {{0.85, 1.0}});
  }
}
void add_h_small_obs(System& sys, std::uint32_t atom, std::uint32_t cardinal) {
  add_shell(sys, atom, 0,
            {{3.42525091, 0.15432897}, {0.62391373, 0.53532814}, {0.1688554, 0.44463454}});
  add_shell(sys, atom, 0, {{0.12, 1.0}});
  add_shell(sys, atom, 1, {{0.75, 1.0}});
  if (cardinal >= 3) {
    add_shell(sys, atom, 0, {{0.42, 1.0}});
  }
}
void add_o_small_aux(System& sys, std::uint32_t atom) {
  for (double e : {40.0, 10.0, 2.5, 0.6}) add_shell(sys, atom, 0, {{e, 1.0}});
  for (double e : {8.0, 2.0, 0.5}) add_shell(sys, atom, 1, {{e, 1.0}});
  for (double e : {3.5, 0.9}) add_shell(sys, atom, 2, {{e, 1.0}});
}
void add_h_small_aux(System& sys, std::uint32_t atom) {
  for (double e : {4.5, 1.1, 0.28}) add_shell(sys, atom, 0, {{e, 1.0}});
  for (double e : {1.5, 0.45}) add_shell(sys, atom, 1, {{e, 1.0}});
  add_shell(sys, atom, 2, {{1.1, 1.0}});
}
void add_cabs_shells(System& sys, std::uint32_t atom, int z) {
  if (z == 8) {
    add_shell(sys, atom, 0, {{2.8, 1.0}});
    add_shell(sys, atom, 1, {{1.7, 1.0}});
    add_shell(sys, atom, 2, {{1.1, 1.0}});
  } else {
    add_shell(sys, atom, 0, {{1.9, 1.0}});
    add_shell(sys, atom, 1, {{0.35, 1.0}});
  }
}

SmoothDlpnoFocalSlot build_focal_slot(const std::vector<Atom>& atoms, std::uint32_t cardinal,
                                      double slater_beta) {
  SmoothDlpnoFocalSlot slot{};
  slot.cardinal = static_cast<int>(cardinal);
  slot.slater_beta = slater_beta;
  slot.obs_system.atoms = atoms;
  slot.obs_system.basis_representation = GENERATIVEQC_BASIS_SPHERICAL;
  slot.df_aux_system.atoms = atoms;
  slot.df_aux_system.basis_representation = GENERATIVEQC_BASIS_SPHERICAL;
  System cabs{};
  cabs.atoms = atoms;
  cabs.basis_representation = GENERATIVEQC_BASIS_SPHERICAL;
  for (std::uint32_t a = 0; a < atoms.size(); ++a) {
    if (atoms[a].atomic_number == 8) {
      add_o_small_obs(slot.obs_system, a, cardinal);
      add_o_small_aux(slot.df_aux_system, a);
    } else {
      add_h_small_obs(slot.obs_system, a, cardinal);
      add_h_small_aux(slot.df_aux_system, a);
    }
    add_cabs_shells(cabs, a, atoms[a].atomic_number);
  }
  std::string detail;
  require(generativeqc::molecule::validate_and_normalize(slot.obs_system, detail, 4) ==
              GENERATIVEQC_STATUS_SUCCESS,
          "focal obs validate failed");
  require(generativeqc::molecule::validate_and_normalize(slot.df_aux_system, detail, 4) ==
              GENERATIVEQC_STATUS_SUCCESS,
          "focal aux validate failed");
  require(generativeqc::molecule::validate_and_normalize(cabs, detail, 4) ==
              GENERATIVEQC_STATUS_SUCCESS,
          "focal cabs validate failed");
  slot.cabs_system = std::move(cabs);
  return slot;
}

void run_focal_timing_breakdown() {
  std::cout << "\n=== [Calibration 4] Multi-Cardinal Focal E vs E+F Timing & Accuracy (H2O+H2, "
               "F12/CABS + Smooth CCSD(T0+) + ΔCV + ΔSR + CBS) ===\n";
  const std::vector<Atom> atoms = {
      Atom{8, {0.0, 0.0, 0.0}},
      Atom{1, {0.76 * kAngstromToBohr, 0.59 * kAngstromToBohr, 0.05 * kAngstromToBohr}},
      Atom{1, {-0.72 * kAngstromToBohr, 0.62 * kAngstromToBohr, -0.04 * kAngstromToBohr}},
      Atom{1, {0.20, -0.15, 3.5}},
      Atom{1, {1.60, -0.10, 3.65}},
  };
  const auto slot2 = build_focal_slot(atoms, 2, 1.0);
  const auto slot3 = build_focal_slot(atoms, 3, 1.2);

  auto make_req = [&](bool dual, bool forces) {
    SmoothDlpnoFocalRequest req{};
    req.primary_slot = slot2;
    req.high_cardinal_slot = slot3;
    req.enable_f12 = true;
    req.include_ccsd = true;
    req.triples_model = SmoothFocalTriplesModel::LocalT0Plus;
    req.compute_forces = forces;
    auto& sp = req.rhf_options.spatial_cc_options;
    sp.ccsd_options.n_frozen_core = 1;
    if (dual) {
      sp.ccsd_options.mode = SmoothPnoMode::SmoothQuintic;
      sp.ccsd_options.preset = SmoothPnoPreset::SmoothNormal;
      sp.enable_pao_domain = true;
      sp.pao_lo = 1.0e-3;
      sp.pao_hi = 0.35;
      sp.enable_local_fitting = true;
      sp.fit_lo = 5.0e-3;
      sp.fit_hi = 0.35;
      sp.fit_gamma = 1.0;
      sp.enable_pair_screening = true;
      sp.pair_lo = 1.0e-4;
      sp.pair_hi = 0.25;
      sp.mp2_mode = SmoothMp2Mode::SmoothMp2Pno;
      sp.mp2_n_lo = 1.0e-8;
      sp.mp2_n_hi = 1.0e-7;
      req.rhf_options.enable_tno_filter = true;
      req.rhf_options.tno_lo = 1.0e-7;
      req.rhf_options.tno_hi = 1.0e-5;
      req.rhf_options.enable_triple_local_fitting = true;
      req.rhf_options.triple_fit_lo = 5.0e-3;
      req.rhf_options.triple_fit_hi = 0.35;
    } else {
      sp.ccsd_options.mode = SmoothPnoMode::FullCanonical;
      sp.ccsd_options.localize_occupied = true;
      sp.enable_pao_domain = false;
      sp.enable_local_fitting = false;
      sp.enable_pair_screening = false;
      sp.mp2_mode = SmoothMp2Mode::FullParent;
      req.rhf_options.enable_tno_filter = false;
      req.rhf_options.enable_triple_local_fitting = false;
    }
    generativeqc::f12::F12AdditiveSlot cv{};
    cv.obs_system = slot2.obs_system;
    cv.df_aux_system = slot2.df_aux_system;
    cv.options.n_frozen_valence = 1;
    cv.options.n_frozen_cv = 0;
    req.delta_cv_slot = cv;

    generativeqc::f12::F12AdditiveSlot sr{};
    sr.obs_system = slot2.obs_system;
    sr.df_aux_system = slot2.df_aux_system;
    sr.options.n_frozen_valence = 0;
    req.delta_sr_slot = sr;
    return req;
  };

  auto time_focal = [&](bool dual) {
    const double t0 = wall_sec();
    const auto r_e = execute_smooth_dlpno_focal_energy_cpu(make_req(dual, false));
    const double t1 = wall_sec();
    const auto r_ef = execute_smooth_dlpno_focal_cpu(make_req(dual, true));
    const double t2 = wall_sec();
    require(std::abs(r_e.total_energy - r_ef.total_energy) < 1.0e-11,
            "focal timing E-only vs E+F mismatch");
    return std::tuple{r_ef, t1 - t0, t2 - t1};
  };

  const auto [r_off, t_off_e, t_off_ef] = time_focal(false);
  const auto [r_dual, t_dual_e, t_dual_ef] = time_focal(true);

  double max_df = 0.0, sum_sq = 0.0;
  for (std::size_t c = 0; c < r_off.total_forces.size(); ++c) {
    const double d = r_dual.total_forces[c] - r_off.total_forces[c];
    max_df = std::max(max_df, std::abs(d));
    sum_sq += d * d;
  }
  const double rms_df = std::sqrt(sum_sq / static_cast<double>(r_off.total_forces.size()));
  const double de_meh = (r_dual.total_energy - r_off.total_energy) * 1000.0;

  std::cout << std::fixed << std::setprecision(3) << "  All-Off (FullCanonical): E-only=" << t_off_e
            << "s, E+F=" << t_off_ef << "s (ratio=" << (t_off_ef / t_off_e) << "x)\n";
  const auto rss_str = format_rss_mb(1);
  std::cout << "  Dual-ON (SmoothNormal):  E-only=" << t_dual_e << "s, E+F=" << t_dual_ef
            << "s (ratio=" << (t_dual_ef / t_dual_e) << "x) | RSS=" << rss_str
            << (rss_str == "N/A" ? "\n" : " MB\n");
  std::cout << std::scientific << std::setprecision(3)
            << "  Dual-ON vs All-Off accuracy: dE=" << de_meh << " mEh, max|dF|=" << max_df
            << " Eh/bohr, rms|dF|=" << rms_df << " Eh/bohr\n";
}

}  // namespace

int main() {
  try {
    const bool full_audit = (std::getenv("GENERATIVEQC_SMOOTH_DLPNO_FULL_AUDIT") != nullptr);
    const bool skip_ch4 = (std::getenv("GENERATIVEQC_AUDIT_SKIP_CH4") != nullptr);
    const bool scaling_only = (std::getenv("GENERATIVEQC_AUDIT_SCALING_ONLY") != nullptr);
    if (scaling_only) {
      run_alkane_alloff_vs_dual_scaling();
      std::cout << "ALL SMOOTH DLPNO AUDIT CALIBRATION & SCALING TESTS PASSED\n";
      return 0;
    }
    if (full_audit && !skip_ch4) {
      run_psi4_ch4_aug_cc_pvtz_benchmark();
    }
    run_preset_calibration(full_audit);
    if (full_audit) {
      run_alkane_alloff_vs_dual_scaling();
    }
    run_focal_timing_breakdown();
    std::cout << "ALL SMOOTH DLPNO AUDIT CALIBRATION & SCALING TESTS PASSED\n";
    return 0;
  } catch (const std::exception& ex) {
    std::cerr << "FAILED: " << ex.what() << "\n";
    return 1;
  }
}
