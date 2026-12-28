// Regression test suite for #3602 PR 1:
//   - §2 Unified frozen-core contract across primary, ΔCV, and ΔSR (Cases 1-6 via C ABI v2)
//     and non-F12 triples slot with cabs_system == NULL.
//   - §3a Reference Kállay (T+) using conventional DF-CCSD amplitudes + MP2-F12 q_i weights
//     for both RHF and UHF (energies, per-orbital (M_i, F_i, E_i^(T), q_i), distinctness vs
//     F12-coupled (T+), and two-step Richardson FD forces <= 1e-8 Eh/bohr), plus the
//     zero-denominator contract (structurally inactive vs active zero denominator).
//   - §6 Versioned C ABI v2 diagnostic report handle (all 4 sanity-gate states, per-slot
//     stability/warm-start/split-HF records, shell-character NaI frozen indices/boundary gaps,
//     (T+) model & per-orbital decomposition, and independent consecutive/concurrent handles).

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "core/types.hpp"
#include "generativeqc/f12.h"
#include "generativeqc/generativeqc.h"
#include "integrals/ecp_f12_catalog.hpp"
#include "molecule/basis.hpp"
#include "posthf/f12_ccsd.hpp"
#include "posthf/f12_corrections.hpp"
#include "posthf/f12_focal.hpp"
#include "posthf/f12_molecular.hpp"

namespace {

using namespace generativeqc;
using namespace generativeqc::f12;

void require(bool condition, const std::string& message) {
  if (!condition) {
    throw std::runtime_error("test_f12_3602_part1 failure: " + message);
  }
}

void require_near(double actual, double expected, double tol, const std::string& label) {
  const double err = std::abs(actual - expected);
  if (!std::isfinite(actual) || !std::isfinite(expected) || err > tol) {
    std::ostringstream oss;
    oss << std::scientific << std::setprecision(12) << "test_f12_3602_part1 mismatch for " << label
        << ": actual=" << actual << " expected=" << expected << " err=" << err << " tol=" << tol;
    throw std::runtime_error(oss.str());
  }
}

core::System make_system(std::vector<core::Atom> atoms, std::vector<core::Shell> shells,
                         int charge = 0, int multiplicity = 1) {
  core::System sys{};
  sys.atoms = std::move(atoms);
  sys.shells = std::move(shells);
  sys.basis_representation = core::kSphericalBasis;
  sys.charge = charge;
  sys.multiplicity = multiplicity;
  std::string detail;
  require(molecule::validate_and_normalize(sys, detail, 4) == GENERATIVEQC_STATUS_SUCCESS,
          "validate_and_normalize failed: " + detail);
  return sys;
}

core::System shift_coord(const core::System& sys, std::size_t coord, double delta) {
  core::System out = sys;
  out.atoms[coord / 3].position[coord % 3] += delta;
  return out;
}

// RAII wrappers for C API handles so every test path cleans up cleanly even on throw.
struct ScopedContext {
  generativeqc_context* ptr{nullptr};
  explicit ScopedContext(generativeqc_backend backend = GENERATIVEQC_BACKEND_CPU_REFERENCE) {
    generativeqc_context_descriptor desc{};
    desc.struct_size = sizeof(desc);
    desc.abi_version = GENERATIVEQC_ABI_VERSION;
    desc.backend = backend;
    desc.device_id = 0;
    require(
        generativeqc_context_create(&desc, &ptr) == GENERATIVEQC_STATUS_SUCCESS && ptr != nullptr,
        "generativeqc_context_create failed");
  }
  ~ScopedContext() {
    if (ptr != nullptr) {
      generativeqc_context_destroy(ptr);
    }
  }
  ScopedContext(const ScopedContext&) = delete;
  ScopedContext& operator=(const ScopedContext&) = delete;
};

struct ScopedSystem {
  generativeqc_system* ptr{nullptr};
  ScopedSystem() = default;
  ScopedSystem(generativeqc_context* ctx, const core::System& sys) {
    std::vector<generativeqc_atom> atoms;
    atoms.reserve(sys.atoms.size());
    std::vector<int32_t> core_electrons;
    core_electrons.reserve(sys.atoms.size());
    for (const auto& a : sys.atoms) {
      generativeqc_atom ca{};
      ca.atomic_number = a.atomic_number;
      ca.x = a.position[0];
      ca.y = a.position[1];
      ca.z = a.position[2];
      atoms.push_back(ca);
      core_electrons.push_back(a.ecp_core);
    }
    std::vector<generativeqc_shell> shells;
    std::vector<generativeqc_primitive> prims;
    for (const auto& sh : sys.shells) {
      generativeqc_shell csh{};
      csh.atom_index = sh.atom_index;
      csh.angular_momentum = sh.angular_momentum;
      csh.primitive_offset = static_cast<uint32_t>(prims.size());
      csh.primitive_count = static_cast<uint32_t>(sh.primitives.size());
      shells.push_back(csh);
      for (const auto& p : sh.primitives) {
        prims.push_back(generativeqc_primitive{p.exponent, p.coefficient});
      }
    }
    generativeqc_system_descriptor desc{};
    desc.struct_size = sizeof(desc);
    desc.abi_version = GENERATIVEQC_ABI_VERSION;
    desc.atoms = atoms.data();
    desc.atom_count = static_cast<uint32_t>(atoms.size());
    desc.shells = shells.data();
    desc.shell_count = static_cast<uint32_t>(shells.size());
    desc.primitives = prims.data();
    desc.primitive_count = static_cast<uint32_t>(prims.size());
    desc.charge = sys.charge;
    desc.multiplicity = sys.multiplicity;
    desc.basis_representation = GENERATIVEQC_BASIS_SPHERICAL;

    if (sys.ecp_terms.empty()) {
      require(generativeqc_system_create(ctx, &desc, &ptr) == GENERATIVEQC_STATUS_SUCCESS &&
                  ptr != nullptr,
              "generativeqc_system_create failed");
    } else {
      std::vector<generativeqc_ecp_term> terms;
      terms.reserve(sys.ecp_terms.size() + sys.atoms.size());
      std::vector<bool> has_local(sys.atoms.size(), false);
      for (const auto& t : sys.ecp_terms) {
        generativeqc_ecp_term ct{};
        ct.atom_index = t.atom_index;
        ct.channel = t.channel;
        ct.power = t.power;
        ct.exponent = t.exponent;
        ct.coefficient = t.coefficient;
        if (t.channel == -1 && t.atom_index < has_local.size()) {
          has_local[t.atom_index] = true;
        }
        terms.push_back(ct);
      }
      for (uint32_t a = 0; a < static_cast<uint32_t>(sys.atoms.size()); ++a) {
        if (core_electrons[a] > 0 && !has_local[a]) {
          // BSE/NWChem convention: zero-coefficient local channel (-1) for MDF ECPs.
          terms.push_back(generativeqc_ecp_term{a, -1, 2, 1.0, 0.0});
        }
      }
      const auto st = generativeqc_system_create_ecp(ctx, &desc, core_electrons.data(),
                                                     terms.data(), terms.size(), &ptr);
      require(st == GENERATIVEQC_STATUS_SUCCESS && ptr != nullptr,
              std::string("generativeqc_system_create_ecp failed (status=") +
                  std::to_string(static_cast<int>(st)) +
                  ", detail=" + generativeqc_context_last_error(ctx) + ")");
    }
  }
  ~ScopedSystem() {
    if (ptr != nullptr) {
      generativeqc_system_destroy(ptr);
    }
  }
  ScopedSystem(const ScopedSystem&) = delete;
  ScopedSystem& operator=(const ScopedSystem&) = delete;
};

struct ScopedReport {
  generativeqc_f12_focal_report_v1* ptr{nullptr};
  ~ScopedReport() {
    if (ptr != nullptr) {
      generativeqc_f12_focal_report_destroy_v1(ptr);
    }
  }
  ScopedReport() = default;
  ScopedReport(const ScopedReport&) = delete;
  ScopedReport& operator=(const ScopedReport&) = delete;
};

generativeqc_f12_basis_slot_v1 make_c_basis_slot(const generativeqc_system* obs,
                                                 const generativeqc_system* cabs,
                                                 const generativeqc_system* aux,
                                                 const generativeqc_system* jk, int32_t cardinal,
                                                 double beta) {
  generativeqc_f12_basis_slot_v1 s{};
  s.struct_size = sizeof(s);
  s.abi_version = GENERATIVEQC_ABI_VERSION;
  s.orbital_system = obs;
  s.cabs_system = cabs;
  s.auxiliary_system = aux;
  s.jk_auxiliary_system = jk;
  s.cardinal = cardinal;
  s.slater_beta = beta;
  return s;
}

generativeqc_f12_additive_slot_v1 make_c_additive_slot(const generativeqc_system* obs,
                                                       const generativeqc_system* aux,
                                                       const generativeqc_system* jk) {
  generativeqc_f12_additive_slot_v1 s{};
  s.struct_size = sizeof(s);
  s.abi_version = GENERATIVEQC_ABI_VERSION;
  s.orbital_system = obs;
  s.auxiliary_system = aux;
  s.jk_auxiliary_system = jk;
  s.x2c_variant = GENERATIVEQC_F12_X2C_DLU_MOLECULAR_R;
  return s;
}

generativeqc_f12_focal_request_v2 make_c_request_v2() {
  generativeqc_f12_focal_request_v2 req{};
  req.struct_size = sizeof(req);
  req.abi_version = GENERATIVEQC_ABI_VERSION;
  req.base.struct_size = sizeof(req.base);
  req.base.abi_version = GENERATIVEQC_ABI_VERSION;
  return req;
}

generativeqc_f12_focal_result_v1 make_c_result_v1() {
  generativeqc_f12_focal_result_v1 out{};
  out.struct_size = sizeof(out);
  out.abi_version = GENERATIVEQC_ABI_VERSION;
  return out;
}

generativeqc_f12_focal_report_summary_v1 read_summary(
    const generativeqc_f12_focal_report_v1* report) {
  generativeqc_f12_focal_report_summary_v1 sum{};
  sum.struct_size = sizeof(sum);
  sum.abi_version = GENERATIVEQC_ABI_VERSION;
  require(generativeqc_f12_focal_report_get_summary_v1(report, &sum) == GENERATIVEQC_STATUS_SUCCESS,
          "get_summary_v1 failed");
  return sum;
}

struct CompactWater {
  core::System obs_d;
  core::System obs_t;
  core::System obs_ord_d;
  core::System cabs_d;
  core::System cabs_t;
  core::System ri_aux;
  core::System jk_aux;
};

CompactWater build_water(int charge, int multiplicity, double stretch_scale = 1.0) {
  const std::vector<core::Atom> atoms{
      {8, {0.0, 0.0, 0.0}, 0},
      {1, {0.0, 1.43 * stretch_scale, 1.11 * stretch_scale}, 0},
      {1, {0.0, -1.43 * stretch_scale, 1.11 * stretch_scale}, 0},
  };
  const std::vector<core::Shell> obs_base{
      {0, 0, {{130.70932, 0.15432897}, {23.808861, 0.53532814}, {6.4436083, 0.44463454}}},
      {0, 0, {{5.0331513, -0.09996723}, {1.1695961, 0.39951283}, {0.3803890, 0.70011547}}},
      {0, 1, {{5.0331513, 0.15591627}, {1.1695961, 0.60768372}, {0.3803890, 0.39195739}}},
      {1, 0, {{3.4252509, 0.15432897}, {0.6239137, 0.53532814}, {0.1688554, 0.44463454}}},
      {2, 0, {{3.4252509, 0.15432897}, {0.6239137, 0.53532814}, {0.1688554, 0.44463454}}},
  };
  auto obs_d_sh = obs_base;
  obs_d_sh.push_back({1, 0, {{0.45, 1.0}}});
  obs_d_sh.push_back({2, 0, {{0.45, 1.0}}});

  auto obs_t_sh = obs_d_sh;
  obs_t_sh.push_back({0, 1, {{0.22, 1.0}}});

  auto obs_ord_d_sh = obs_base;
  obs_ord_d_sh.push_back({1, 0, {{0.52, 1.0}}});
  obs_ord_d_sh.push_back({2, 0, {{0.52, 1.0}}});

  const std::vector<core::Shell> cabs_d_sh{
      {0, 0, {{14.0, 1.0}}}, {0, 1, {{1.8, 1.0}}}, {1, 0, {{1.4, 1.0}}}, {2, 0, {{1.4, 1.0}}}};
  const std::vector<core::Shell> cabs_t_sh{
      {0, 0, {{14.0, 1.0}}}, {0, 1, {{2.1, 1.0}}}, {1, 0, {{1.5, 1.0}}}, {2, 0, {{1.5, 1.0}}}};

  const std::vector<core::Shell> jk_sh{
      {0, 0, {{90.0, 1.0}}}, {0, 0, {{18.0, 1.0}}}, {0, 0, {{3.6, 1.0}}},  {0, 0, {{0.72, 1.0}}},
      {0, 1, {{6.5, 1.0}}},  {0, 1, {{1.6, 1.0}}},  {0, 1, {{0.42, 1.0}}}, {0, 2, {{2.6, 1.0}}},
      {1, 0, {{8.5, 1.0}}},  {1, 0, {{1.9, 1.0}}},  {1, 0, {{0.42, 1.0}}}, {1, 1, {{1.25, 1.0}}},
      {2, 0, {{8.5, 1.0}}},  {2, 0, {{1.9, 1.0}}},  {2, 0, {{0.42, 1.0}}}, {2, 1, {{1.25, 1.0}}},
  };
  const std::vector<core::Shell> ri_sh{
      {0, 0, {{72.0, 1.0}}}, {0, 0, {{14.5, 1.0}}}, {0, 0, {{2.9, 1.0}}},  {0, 0, {{0.58, 1.0}}},
      {0, 1, {{5.4, 1.0}}},  {0, 1, {{1.35, 1.0}}}, {0, 1, {{0.35, 1.0}}}, {0, 2, {{2.2, 1.0}}},
      {0, 2, {{0.62, 1.0}}}, {1, 0, {{7.2, 1.0}}},  {1, 0, {{1.6, 1.0}}},  {1, 0, {{0.36, 1.0}}},
      {1, 1, {{1.05, 1.0}}}, {2, 0, {{7.2, 1.0}}},  {2, 0, {{1.6, 1.0}}},  {2, 0, {{0.36, 1.0}}},
      {2, 1, {{1.05, 1.0}}},
  };

  CompactWater w{};
  w.obs_d = make_system(atoms, obs_d_sh, charge, multiplicity);
  w.obs_t = make_system(atoms, obs_t_sh, charge, multiplicity);
  w.obs_ord_d = make_system(atoms, obs_ord_d_sh, charge, multiplicity);
  w.cabs_d = make_system(atoms, cabs_d_sh, charge, multiplicity);
  w.cabs_t = make_system(atoms, cabs_t_sh, charge, multiplicity);
  w.ri_aux = make_system(atoms, ri_sh, charge, multiplicity);
  w.jk_aux = make_system(atoms, jk_sh, charge, multiplicity);
  return w;
}

struct CompactNaI {
  core::System obs;
  core::System cabs;
  core::System aux;
};

CompactNaI build_nai() {
  const std::vector<core::Atom> atoms{
      {11, {0.0, 0.0, 0.0}, 0},
      {53, {0.0, 0.0, 5.123901680068793}, 0},
  };
  const std::vector<core::Shell> obs_shells{
      // Na (Z=11, all-electron: 1s, 2s, 2p, 3s, 3p)
      {0, 0, {{342.0, 0.15}, {62.0, 0.53}, {16.5, 0.44}}},
      {0, 0, {{8.2, -0.15}, {2.1, 0.55}, {0.72, 0.55}}},
      {0, 0, {{0.18, 1.0}}},
      {0, 0, {{0.055, 1.0}}},
      {0, 1, {{12.5, 0.25}, {3.4, 0.55}, {1.05, 0.40}}},
      {0, 1, {{0.28, 1.0}}},
      {0, 1, {{0.075, 1.0}}},
      // I (Z=53, ECP28MDF -> 25 electrons: 4s, 4p, 4d, 5s, 5p)
      {1, 0, {{14.2, 0.45}, {4.8, 0.60}}},
      {1, 0, {{1.55, 1.0}}},
      {1, 0, {{0.42, 1.0}}},
      {1, 0, {{0.14, 1.0}}},
      {1, 1, {{10.5, 0.45}, {3.2, 0.60}}},
      {1, 1, {{1.05, 1.0}}},
      {1, 1, {{0.31, 1.0}}},
      {1, 1, {{0.10, 1.0}}},
      {1, 2, {{5.2, 0.55}, {1.85, 0.50}}},
      {1, 2, {{0.68, 1.0}}},
      {1, 2, {{0.22, 1.0}}},
  };
  const std::vector<core::Shell> cabs_shells{
      {0, 0, {{1.2, 1.0}}}, {0, 1, {{0.9, 1.0}}}, {1, 0, {{2.5, 1.0}}},
      {1, 1, {{2.0, 1.0}}}, {1, 2, {{1.2, 1.0}}},
  };
  const std::vector<core::Shell> aux_shells{
      {0, 0, {{220.0, 1.0}}}, {0, 0, {{45.0, 1.0}}}, {0, 0, {{10.0, 1.0}}}, {0, 0, {{2.4, 1.0}}},
      {0, 0, {{0.55, 1.0}}},  {0, 0, {{0.14, 1.0}}}, {0, 1, {{14.0, 1.0}}}, {0, 1, {{3.6, 1.0}}},
      {0, 1, {{0.95, 1.0}}},  {0, 1, {{0.22, 1.0}}}, {0, 2, {{3.2, 1.0}}},  {0, 2, {{0.8, 1.0}}},
      {1, 0, {{18.0, 1.0}}},  {1, 0, {{5.2, 1.0}}},  {1, 0, {{1.6, 1.0}}},  {1, 0, {{0.45, 1.0}}},
      {1, 0, {{0.14, 1.0}}},  {1, 1, {{12.0, 1.0}}}, {1, 1, {{3.2, 1.0}}},  {1, 1, {{0.9, 1.0}}},
      {1, 1, {{0.25, 1.0}}},  {1, 2, {{5.5, 1.0}}},  {1, 2, {{1.7, 1.0}}},  {1, 2, {{0.5, 1.0}}},
  };
  CompactNaI nai{};
  nai.obs = make_system(atoms, obs_shells, 0, 1);
  nai.cabs = make_system(atoms, cabs_shells, 0, 1);
  nai.aux = make_system(atoms, aux_shells, 0, 1);
  require(integrals::attach_small_core_mdf_ecp(nai.obs) == 1,
          "failed to attach ECP28MDF to I in NaI");
  return nai;
}

std::vector<uint64_t> read_slot_frozen_indices(const generativeqc_f12_focal_report_v1* report,
                                               size_t slot_idx, uint32_t is_beta) {
  size_t count = 0;
  require(generativeqc_f12_focal_report_get_slot_frozen_indices_v1(
              report, slot_idx, is_beta, 0, nullptr, &count) == GENERATIVEQC_STATUS_SUCCESS,
          "get_slot_frozen_indices_v1 size query failed");
  std::vector<uint64_t> out(count, 0);
  if (count > 0) {
    require(
        generativeqc_f12_focal_report_get_slot_frozen_indices_v1(
            report, slot_idx, is_beta, count, out.data(), &count) == GENERATIVEQC_STATUS_SUCCESS,
        "get_slot_frozen_indices_v1 copy failed");
  }
  return out;
}

// ============================================================================
// 1. #3602 §2: Unified frozen-core contract Cases 1-6 + NULL CABS on non-F12 (T)
// ============================================================================
void test_section2_frozen_core_contract_and_null_cabs() {
  ScopedContext ctx;
  const auto w = build_water(0, 1);
  ScopedSystem obs_d(ctx.ptr, w.obs_d);
  ScopedSystem obs_ord_d(ctx.ptr, w.obs_ord_d);
  ScopedSystem cabs_d(ctx.ptr, w.cabs_d);
  ScopedSystem ri_aux(ctx.ptr, w.ri_aux);
  ScopedSystem jk_aux(ctx.ptr, w.jk_aux);

  const auto primary = make_c_basis_slot(obs_d.ptr, cabs_d.ptr, ri_aux.ptr, jk_aux.ptr, 2, 0.9);

  // Case 1 & Case 2: Primary VALENCE_FC, ΔCV & ΔSR default COUNT(0) -> inherit primary valence FC.
  {
    auto cv = make_c_additive_slot(obs_d.ptr, ri_aux.ptr, jk_aux.ptr);
    cv.frozen_core_policy = GENERATIVEQC_F12_FROZEN_CORE_COUNT;
    cv.n_frozen_valence = 0;
    cv.cv_frozen_core_policy = GENERATIVEQC_F12_FROZEN_CORE_ALL_ACTIVE;

    auto sr = make_c_additive_slot(obs_d.ptr, jk_aux.ptr, nullptr);
    sr.frozen_core_policy = GENERATIVEQC_F12_FROZEN_CORE_COUNT;
    sr.n_frozen_valence = 0;

    auto req = make_c_request_v2();
    req.base.primary_slot = &primary;
    req.base.delta_cv_slot = &cv;
    req.base.delta_sr_slot = &sr;
    req.base.frozen_core_policy = GENERATIVEQC_F12_FROZEN_CORE_VALENCE;

    auto out = make_c_result_v1();
    ScopedReport rep;
    require(generativeqc_f12_focal_execute_v2(ctx.ptr, &req, &out, 0, nullptr, 0, nullptr, nullptr,
                                              &rep.ptr) == GENERATIVEQC_STATUS_SUCCESS,
            "§2 Cases 1 & 2 (ΔCV/ΔSR COUNT(0) inheriting primary VALENCE_FC) must succeed");
    const auto sum = read_summary(rep.ptr);
    require(sum.slot_count == 4, "expected 4 slots (primary, delta_cv, delta_sr_nr, delta_sr_x2c)");
    for (size_t i = 0; i < sum.slot_count; ++i) {
      generativeqc_f12_focal_slot_report_v1 sr_rec{};
      sr_rec.struct_size = sizeof(sr_rec);
      sr_rec.abi_version = GENERATIVEQC_ABI_VERSION;
      require(generativeqc_f12_focal_report_get_slot_v1(rep.ptr, i, &sr_rec) ==
                  GENERATIVEQC_STATUS_SUCCESS,
              "get_slot_v1 failed");
      const auto idx = read_slot_frozen_indices(rep.ptr, i, 0);
      require(idx == std::vector<uint64_t>{0},
              std::string("slot ") + sr_rec.slot_name + " must inherit frozen index {0}");
    }
  }

  // Case 3: Primary VALENCE_FC, ΔCV or ΔSR explicitly ALL_ACTIVE -> rejected.
  for (bool test_sr : {false, true}) {
    auto add = make_c_additive_slot(obs_d.ptr, test_sr ? jk_aux.ptr : ri_aux.ptr,
                                    test_sr ? nullptr : jk_aux.ptr);
    add.frozen_core_policy = GENERATIVEQC_F12_FROZEN_CORE_ALL_ACTIVE;
    auto req = make_c_request_v2();
    req.base.primary_slot = &primary;
    req.base.frozen_core_policy = GENERATIVEQC_F12_FROZEN_CORE_VALENCE;
    if (test_sr) {
      req.base.delta_sr_slot = &add;
    } else {
      req.base.delta_cv_slot = &add;
    }
    auto out = make_c_result_v1();
    ScopedReport rep;
    const auto st = generativeqc_f12_focal_execute_v2(ctx.ptr, &req, &out, 0, nullptr, 0, nullptr,
                                                      nullptr, &rep.ptr);
    require(st == GENERATIVEQC_STATUS_INVALID_ARGUMENT && rep.ptr == nullptr,
            std::string("§2 Case 3: explicit ALL_ACTIVE on ") + (test_sr ? "ΔSR" : "ΔCV") +
                " must be rejected against primary VALENCE_FC");
  }

  // Case 4: Primary VALENCE_FC (n=1), ΔCV or ΔSR explicitly COUNT(2) -> rejected.
  for (bool test_sr : {false, true}) {
    auto add = make_c_additive_slot(obs_d.ptr, test_sr ? jk_aux.ptr : ri_aux.ptr,
                                    test_sr ? nullptr : jk_aux.ptr);
    add.frozen_core_policy = GENERATIVEQC_F12_FROZEN_CORE_COUNT;
    add.n_frozen_valence = 2;
    auto req = make_c_request_v2();
    req.base.primary_slot = &primary;
    req.base.frozen_core_policy = GENERATIVEQC_F12_FROZEN_CORE_VALENCE;
    if (test_sr) {
      req.base.delta_sr_slot = &add;
    } else {
      req.base.delta_cv_slot = &add;
    }
    auto out = make_c_result_v1();
    const auto st = generativeqc_f12_focal_execute_v2(ctx.ptr, &req, &out, 0, nullptr, 0, nullptr,
                                                      nullptr, nullptr);
    require(st == GENERATIVEQC_STATUS_INVALID_ARGUMENT,
            std::string("§2 Case 4: explicit COUNT(2) on ") + (test_sr ? "ΔSR" : "ΔCV") +
                " must be rejected against primary VALENCE_FC");

    // Case 4b: Primary VALENCE_FC (n=1), explicit numeric COUNT(1) matches count by coincidence
    // -> must still be rejected rather than silently accepting a numeric override.
    add.n_frozen_valence = 1;
    const auto st_same = generativeqc_f12_focal_execute_v2(ctx.ptr, &req, &out, 0, nullptr, 0,
                                                           nullptr, nullptr, nullptr);
    require(st_same == GENERATIVEQC_STATUS_INVALID_ARGUMENT,
            std::string("§2 Case 4b: explicit COUNT(1) on ") + (test_sr ? "ΔSR" : "ΔCV") +
                " must be rejected against primary VALENCE_FC even when counts coincide");

    // Case 4c: Numeric primary (n=0), explicit named ALL_ACTIVE on additive slot -> rejected.
    add.frozen_core_policy = GENERATIVEQC_F12_FROZEN_CORE_ALL_ACTIVE;
    add.n_frozen_valence = 0;
    req.base.frozen_core_policy = GENERATIVEQC_F12_FROZEN_CORE_COUNT;
    req.base.n_frozen_core = 0;
    const auto st_named_on_num = generativeqc_f12_focal_execute_v2(ctx.ptr, &req, &out, 0, nullptr,
                                                                   0, nullptr, nullptr, nullptr);
    require(st_named_on_num == GENERATIVEQC_STATUS_INVALID_ARGUMENT,
            std::string("§2 Case 4c: named policy on ") + (test_sr ? "ΔSR" : "ΔCV") +
                " must be rejected against numeric primary COUNT(0)");
  }

  // Case 5: Primary VALENCE_FC, ΔCV or ΔSR explicitly VALENCE_FC_SPD -> rejected.
  for (bool test_sr : {false, true}) {
    auto add = make_c_additive_slot(obs_d.ptr, test_sr ? jk_aux.ptr : ri_aux.ptr,
                                    test_sr ? nullptr : jk_aux.ptr);
    add.frozen_core_policy = GENERATIVEQC_F12_FROZEN_CORE_VALENCE_SPD;
    auto req = make_c_request_v2();
    req.base.primary_slot = &primary;
    req.base.frozen_core_policy = GENERATIVEQC_F12_FROZEN_CORE_VALENCE;
    if (test_sr) {
      req.base.delta_sr_slot = &add;
    } else {
      req.base.delta_cv_slot = &add;
    }
    auto out = make_c_result_v1();
    const auto st = generativeqc_f12_focal_execute_v2(ctx.ptr, &req, &out, 0, nullptr, 0, nullptr,
                                                      nullptr, nullptr);
    require(st == GENERATIVEQC_STATUS_INVALID_ARGUMENT,
            std::string("§2 Case 5: mismatched VALENCE_FC_SPD on ") + (test_sr ? "ΔSR" : "ΔCV") +
                " must be rejected against primary VALENCE_FC");
  }

  // Case 6 & §6 Group 3: NaI (Na + I ECP28MDF) with primary VALENCE_FC_SPD + shell-character
  // selection; ΔCV & ΔSR explicitly restate VALENCE_FC_SPD (while C ABI additive slot has no
  // per-slot shell-character flag) -> must propagate shell-character selection & exact resolved
  // frozen orbital indices across primary, delta_cv, delta_sr_nr, and delta_sr_x2c!
  {
    const auto nai = build_nai();
    ScopedSystem nai_obs(ctx.ptr, nai.obs);
    ScopedSystem nai_cabs(ctx.ptr, nai.cabs);
    ScopedSystem nai_aux(ctx.ptr, nai.aux);

    const auto nai_primary =
        make_c_basis_slot(nai_obs.ptr, nai_cabs.ptr, nai_aux.ptr, nullptr, 3, 1.0);
    auto nai_cv = make_c_additive_slot(nai_obs.ptr, nai_aux.ptr, nullptr);
    nai_cv.frozen_core_policy = GENERATIVEQC_F12_FROZEN_CORE_VALENCE_SPD;
    nai_cv.cv_frozen_core_policy = GENERATIVEQC_F12_FROZEN_CORE_CV_ACTIVE;
    auto nai_sr = make_c_additive_slot(nai_obs.ptr, nai_aux.ptr, nullptr);
    nai_sr.frozen_core_policy = GENERATIVEQC_F12_FROZEN_CORE_VALENCE_SPD;

    auto req = make_c_request_v2();
    req.base.primary_slot = &nai_primary;
    req.base.delta_cv_slot = &nai_cv;
    req.base.delta_sr_slot = &nai_sr;
    req.base.frozen_core_policy = GENERATIVEQC_F12_FROZEN_CORE_VALENCE_SPD;
    req.base.flags = GENERATIVEQC_F12_FOCAL_SHELL_CHARACTER_FROZEN_CORE;

    auto out = make_c_result_v1();
    ScopedReport rep;
    require(generativeqc_f12_focal_execute_v2(ctx.ptr, &req, &out, 0, nullptr, 0, nullptr, nullptr,
                                              &rep.ptr) == GENERATIVEQC_STATUS_SUCCESS,
            "§2 Case 6: NaI VALENCE_FC_SPD + shell-character propagation must succeed");
    const auto sum = read_summary(rep.ptr);
    require(sum.slot_count == 4, "NaI must report 4 slots (primary, delta_cv, delta_sr_nr/x2c)");
    std::vector<uint64_t> primary_frozen;
    for (size_t i = 0; i < sum.slot_count; ++i) {
      generativeqc_f12_focal_slot_report_v1 rec{};
      rec.struct_size = sizeof(rec);
      rec.abi_version = GENERATIVEQC_ABI_VERSION;
      require(generativeqc_f12_focal_report_get_slot_v1(rep.ptr, i, &rec) ==
                  GENERATIVEQC_STATUS_SUCCESS,
              "NaI get_slot_v1 failed");
      require(rec.frozen_selection_method == GENERATIVEQC_F12_FROZEN_SELECT_SHELL_CHARACTER_POLICY,
              std::string("NaI slot ") + rec.slot_name + " must use shell-character selection");
      require(rec.has_boundary_shell_gap == 1 && rec.boundary_shell_gap_eh > 0.05,
              std::string("NaI slot ") + rec.slot_name + " must report boundary gap > 0.05 Eh");
      const auto idx = read_slot_frozen_indices(rep.ptr, i, 0);
      require(idx.size() == 10,
              std::string("NaI slot ") + rec.slot_name + " must freeze 10 core orbitals");
      if (i == 0) {
        primary_frozen = idx;
      } else {
        require(idx == primary_frozen,
                std::string("NaI slot ") + rec.slot_name +
                    " must match primary resolved frozen orbital indices exactly");
      }
    }
  }

  // Non-F12 triples_slot with cabs_system == NULL must match explicit cabs_system to < 1e-13!
  {
    const auto t_null = make_c_basis_slot(obs_ord_d.ptr, nullptr, ri_aux.ptr, jk_aux.ptr, 2, 0.9);
    const auto t_with =
        make_c_basis_slot(obs_ord_d.ptr, cabs_d.ptr, ri_aux.ptr, jk_aux.ptr, 2, 0.9);

    auto req_null = make_c_request_v2();
    req_null.base.primary_slot = &primary;
    req_null.base.triples_slot = &t_null;
    req_null.base.triples_model = GENERATIVEQC_F12_TRIPLES_CONVENTIONAL_T;
    req_null.base.n_frozen_core = 1;
    req_null.base.flags = GENERATIVEQC_F12_FOCAL_COMPUTE_FORCES;

    auto req_with = req_null;
    req_with.base.triples_slot = &t_with;

    auto out_null = make_c_result_v1();
    auto out_with = make_c_result_v1();
    std::array<double, 9> f_null{}, f_with{};
    require(generativeqc_f12_focal_execute_v2(ctx.ptr, &req_null, &out_null, 0, nullptr, 9,
                                              f_null.data(), nullptr,
                                              nullptr) == GENERATIVEQC_STATUS_SUCCESS,
            "non-F12 triples_slot with cabs_system == NULL must succeed");
    require(generativeqc_f12_focal_execute_v2(ctx.ptr, &req_with, &out_with, 0, nullptr, 9,
                                              f_with.data(), nullptr,
                                              nullptr) == GENERATIVEQC_STATUS_SUCCESS,
            "non-F12 triples_slot with explicit cabs_system must succeed");
    require_near(out_null.triples_energy, out_with.triples_energy, 1.0e-13,
                 "NULL CABS vs explicit CABS non-F12 (T) energy");
    require_near(out_null.total_energy, out_with.total_energy, 1.0e-13,
                 "NULL CABS vs explicit CABS total energy");
    for (std::size_t c = 0; c < 9; ++c) {
      require_near(f_null[c], f_with[c], 1.0e-12,
                   "NULL CABS vs explicit CABS force[" + std::to_string(c) + "]");
    }
  }

  std::cout << "[PASS] §2 Frozen-core contract Cases 1-6 (incl. NaI shell-character) & NULL CABS "
               "non-F12 (T) parity\n";
}

// ============================================================================
// 2. #3602 §3a: Reference Kállay (T+) (RHF & UHF) + FD forces + zero-denominator
// ============================================================================
void test_section3a_tplus_conventional_amplitudes_and_zero_denom() {
  // 2a. Zero-denominator contract on compute_tplus_correction_cpu:
  //     (i) structurally inactive orbital is skipped cleanly;
  //     (ii) active orbital with M_i == 0.0 (even when F_i == E_i^(T) == 0.0) is rejected.
  {
    const std::array<double, 3> mp2{-0.04, 0.0, -0.05};
    const std::array<double, 3> f12{-0.01, 0.0, -0.02};
    const std::array<double, 3> trip{-0.002, 0.0, -0.003};
    const std::array<bool, 3> inactive_ok{false, true, false};
    const auto ok = compute_tplus_correction_cpu(mp2, f12, trip, inactive_ok);
    const double expected =
        ((-0.04 - 0.01) / -0.04) * (-0.002) + ((-0.05 - 0.02) / -0.05) * (-0.003);
    require_near(ok.energy, expected, 1.0e-14, "structurally inactive (T+) skipped cleanly");
    require(
        ok.mp2_cotangent[1] == 0.0 && ok.f12_cotangent[1] == 0.0 && ok.triples_cotangent[1] == 0.0,
        "inactive orbital cotangents must be zero");

    const std::array<bool, 3> all_active{false, false, false};
    bool threw_zero_denom = false;
    try {
      (void)compute_tplus_correction_cpu(mp2, f12, trip, all_active);
    } catch (const std::invalid_argument&) {
      threw_zero_denom = true;
    }
    require(threw_zero_denom,
            "active orbital with M_i == 0.0 (even when F_i == E_i^(T) == 0.0) must be rejected");
  }

  // 2b. Compact RHF H2O & UHF H2O+ Kállay (T+) with conventional DF-CCSD amplitudes:
  //     verify per-orbital ordered (M_i, F_i, E_i^(T), q_i), distinctness vs F12-coupled (T+),
  //     exact analytic vs two-step Richardson FD forces (<= 1e-8 Eh/bohr) for BOTH same-slot
  //     and independent triples_slot!
  for (bool is_uhf : {false, true}) {
    const std::string tag = is_uhf ? "UHF H2O+" : "RHF H2O";
    const auto w = build_water(is_uhf ? 1 : 0, is_uhf ? 2 : 1);

    // Same-slot: primary_slot + ccsd_slot with TPlusConventionalAmplitudes vs TPlus vs ConvT.
    auto make_focal_req = [&](const CompactWater& wf, F12TriplesModel model, bool indep_t_slot,
                              bool forces) {
      F12FocalRequest req{};
      req.primary_slot = F12BasisSlot{wf.obs_d, wf.cabs_d, wf.ri_aux, wf.jk_aux, 2, 0.9};
      if (indep_t_slot) {
        req.triples_slot = F12BasisSlot{wf.obs_ord_d, wf.cabs_d, wf.ri_aux, wf.jk_aux, 2, 0.9};
        req.triples_enable_f12 = true;
      } else {
        req.ccsd_slot = F12BasisSlot{wf.obs_d, wf.cabs_d, wf.ri_aux, wf.jk_aux, 2, 0.9};
        req.ccsd_enable_f12 = true;
      }
      req.triples_model = model;
      req.n_frozen_core = 1;
      req.unrestricted = is_uhf;
      req.compute_forces = forces;
      return req;
    };

    const auto res_ref = execute_f12_focal_cpu(
        make_focal_req(w, F12TriplesModel::TPlusConventionalAmplitudes, false, false));
    const auto res_f12 =
        execute_f12_focal_cpu(make_focal_req(w, F12TriplesModel::TPlus, false, false));
    const auto res_conv =
        execute_f12_focal_cpu(make_focal_req(w, F12TriplesModel::ConventionalT, false, false));

    require(
        res_ref.effective_triples_model == F12EffectiveTriplesModel::TPlusConventionalAmplitudes,
        tag + " effective_triples_model must be TPlusConventionalAmplitudes");
    require(res_f12.effective_triples_model == F12EffectiveTriplesModel::TPlusF12CoupledAmplitudes,
            tag + " F12-coupled (T+) effective_triples_model mismatch");
    require(res_conv.effective_triples_model == F12EffectiveTriplesModel::ConventionalT,
            tag + " conventional (T) effective_triples_model mismatch");
    // Same-slot ΔCCSD-F12b must stay unchanged between TPlusConventionalAmplitudes and TPlus!
    require_near(res_ref.delta_ccsd_f12b_energy, res_f12.delta_ccsd_f12b_energy, 1.0e-12,
                 tag + " same-slot ΔCCSD-F12b unchanged");
    // Conventional-amplitude (T+) must be genuinely distinct from F12-coupled (T+) and (T)!
    require(std::abs(res_ref.triples_energy - res_f12.triples_energy) > 1.0e-7,
            tag + " reference (T+) must differ from F12-coupled (T+)");
    require(std::abs(res_ref.triples_energy - res_conv.triples_energy) > 1.0e-5,
            tag + " reference (T+) must differ from unscaled (T)");

    // Verify per-orbital (M_i, F_i, E_i^(T), q_i) identities in exact orbital order!
    const std::size_t expected_na = 4;  // H2O/H2O+ 5 alpha - 1 frozen = 4
    const std::size_t expected_nb = is_uhf ? 3 : 0;
    require(res_ref.tplus_mp2_occ_alpha.size() == expected_na &&
                res_ref.tplus_f12_occ_alpha.size() == expected_na &&
                res_ref.tplus_triples_occ_alpha.size() == expected_na &&
                res_ref.tplus_scale_factors_alpha.size() == expected_na,
            tag + " alpha (T+) vector sizes mismatch");
    require(res_ref.tplus_mp2_occ_beta.size() == expected_nb &&
                res_ref.tplus_f12_occ_beta.size() == expected_nb &&
                res_ref.tplus_triples_occ_beta.size() == expected_nb &&
                res_ref.tplus_scale_factors_beta.size() == expected_nb,
            tag + " beta (T+) vector sizes mismatch");

    double sum_e = 0.0;
    for (std::size_t i = 0; i < expected_na; ++i) {
      const double q = (res_ref.tplus_mp2_occ_alpha[i] + res_ref.tplus_f12_occ_alpha[i]) /
                       res_ref.tplus_mp2_occ_alpha[i];
      require_near(res_ref.tplus_scale_factors_alpha[i], q, 1.0e-13,
                   tag + " alpha q_" + std::to_string(i));
      sum_e += q * res_ref.tplus_triples_occ_alpha[i];
    }
    for (std::size_t i = 0; i < expected_nb; ++i) {
      const double q = (res_ref.tplus_mp2_occ_beta[i] + res_ref.tplus_f12_occ_beta[i]) /
                       res_ref.tplus_mp2_occ_beta[i];
      require_near(res_ref.tplus_scale_factors_beta[i], q, 1.0e-13,
                   tag + " beta q_" + std::to_string(i));
      sum_e += q * res_ref.tplus_triples_occ_beta[i];
    }
    require_near(sum_e, res_ref.triples_energy, 1.0e-13, tag + " sum q_i E_i^(T) == E_(T+)");

    // Two-step Richardson FD check on analytic forces (<= 1e-8 Eh/bohr) for BOTH same-slot
    // and independent triples_slot (representative O-z and H-y coordinates).
    for (bool indep_t : {false, true}) {
      const auto f_res = execute_f12_focal_cpu(
          make_focal_req(w, F12TriplesModel::TPlusConventionalAmplitudes, indep_t, true));
      auto eval_energy = [&](std::size_t coord, double delta) {
        CompactWater ws = w;
        ws.obs_d = shift_coord(w.obs_d, coord, delta);
        ws.obs_ord_d = shift_coord(w.obs_ord_d, coord, delta);
        ws.cabs_d = shift_coord(w.cabs_d, coord, delta);
        ws.ri_aux = shift_coord(w.ri_aux, coord, delta);
        ws.jk_aux = shift_coord(w.jk_aux, coord, delta);
        return execute_f12_focal_cpu(
                   make_focal_req(ws, F12TriplesModel::TPlusConventionalAmplitudes, indep_t, false))
            .total_energy;
      };
      constexpr double h = 2.0e-4;
      double max_fd_err = 0.0;
      for (std::size_t coord : {std::size_t{2}, std::size_t{4}}) {
        const double ep1 = eval_energy(coord, h);
        const double em1 = eval_energy(coord, -h);
        const double ep2 = eval_energy(coord, 2.0 * h);
        const double em2 = eval_energy(coord, -2.0 * h);
        const double d1 = -(ep1 - em1) / (2.0 * h);
        const double d2 = -(ep2 - em2) / (4.0 * h);
        const double f_rich = (4.0 * d1 - d2) / 3.0;
        const double err = std::abs(f_res.total_forces[coord] - f_rich);
        max_fd_err = std::max(max_fd_err, err);
        require_near(
            f_res.total_forces[coord], f_rich, 1.0e-8,
            tag + (indep_t ? " indep" : " same-slot") + " (T+) FD coord=" + std::to_string(coord));
      }
      std::cout << "[PASS] §3a " << tag << (indep_t ? " (indep triples_slot)" : " (same-slot)")
                << " Kállay (T+) E_(T+)=" << std::fixed << std::setprecision(9)
                << f_res.triples_energy << " Eh, Richardson FD max|ΔF|=" << std::scientific
                << std::setprecision(2) << max_fd_err << " Eh/bohr\n";
    }
  }
}

struct CompactCn {
  core::System obs;
  core::System cabs;
  core::System aux;
};

CompactCn build_cn_doublet() {
  const std::vector<core::Atom> atoms{
      {6, {0.0, 0.0, 0.0}, 0},
      {7, {0.0, 0.0, 2.55}, 0},
  };
  const std::vector<core::Shell> obs_sh{
      {0, 0, {{71.616837, 0.15432897}, {13.045096, 0.53532814}, {3.5305122, 0.44463454}}},
      {0, 0, {{2.9412494, -0.09996723}, {0.6834831, 0.39951283}, {0.2222899, 0.70011547}}},
      {0, 1, {{2.9412494, 0.15591627}, {0.6834831, 0.60768372}, {0.2222899, 0.39195739}}},
      {0, 1, {{0.18, 1.0}}},
      {1, 0, {{99.106169, 0.15432897}, {18.052312, 0.53532814}, {4.8856602, 0.44463454}}},
      {1, 0, {{3.7804559, -0.09996723}, {0.8784966, 0.39951283}, {0.2857144, 0.70011547}}},
      {1, 1, {{3.7804559, 0.15591627}, {0.8784966, 0.60768372}, {0.2857144, 0.39195739}}},
      {1, 1, {{0.24, 1.0}}},
  };
  const std::vector<core::Shell> cabs_sh{
      {0, 0, {{1.8, 1.0}}}, {0, 1, {{1.4, 1.0}}}, {0, 2, {{0.9, 1.0}}},
      {1, 0, {{2.2, 1.0}}}, {1, 1, {{1.7, 1.0}}}, {1, 2, {{1.1, 1.0}}},
  };
  const std::vector<core::Shell> aux_sh{
      {0, 0, {{45.0, 1.0}}}, {0, 0, {{10.0, 1.0}}}, {0, 0, {{2.4, 1.0}}},  {0, 0, {{0.55, 1.0}}},
      {0, 1, {{6.0, 1.0}}},  {0, 1, {{1.6, 1.0}}},  {0, 1, {{0.40, 1.0}}}, {0, 2, {{2.0, 1.0}}},
      {1, 0, {{62.0, 1.0}}}, {1, 0, {{14.0, 1.0}}}, {1, 0, {{3.2, 1.0}}},  {1, 0, {{0.72, 1.0}}},
      {1, 1, {{8.0, 1.0}}},  {1, 1, {{2.1, 1.0}}},  {1, 1, {{0.52, 1.0}}}, {1, 2, {{2.6, 1.0}}},
  };
  CompactCn cn{};
  cn.obs = make_system(atoms, obs_sh, 0, 2);
  cn.cabs = make_system(atoms, cabs_sh, 0, 2);
  cn.aux = make_system(atoms, aux_sh, 0, 2);
  return cn;
}

// ============================================================================
// 3. #3602 §6: C ABI v2 diagnostics (4 sanity states, slots, (T+), lifetime)
// ============================================================================
void test_section6_c_abi_v2_diagnostics_and_lifetime() {
  ScopedContext ctx;
  const auto w_eq = build_water(0, 1, 1.0);
  const auto cn = build_cn_doublet();
  const auto w_uhf = build_water(1, 2, 1.0);

  ScopedSystem eq_obs_d(ctx.ptr, w_eq.obs_d);
  ScopedSystem eq_obs_t(ctx.ptr, w_eq.obs_t);
  ScopedSystem eq_cabs_d(ctx.ptr, w_eq.cabs_d);
  ScopedSystem eq_cabs_t(ctx.ptr, w_eq.cabs_t);
  ScopedSystem eq_ri(ctx.ptr, w_eq.ri_aux);
  ScopedSystem eq_jk(ctx.ptr, w_eq.jk_aux);

  ScopedSystem cn_obs(ctx.ptr, cn.obs);
  ScopedSystem cn_cabs(ctx.ptr, cn.cabs);
  ScopedSystem cn_aux(ctx.ptr, cn.aux);

  ScopedSystem uhf_obs_d(ctx.ptr, w_uhf.obs_d);
  ScopedSystem uhf_obs_t(ctx.ptr, w_uhf.obs_t);
  ScopedSystem uhf_cabs_d(ctx.ptr, w_uhf.cabs_d);
  ScopedSystem uhf_cabs_t(ctx.ptr, w_uhf.cabs_t);
  ScopedSystem uhf_ri(ctx.ptr, w_uhf.ri_aux);
  ScopedSystem uhf_jk(ctx.ptr, w_uhf.jk_aux);

  // Group 1: All 4 sanity-gate states (passed, warning-only, quarantined, unexecuted).
  {
    const auto eq_p = make_c_basis_slot(eq_obs_d.ptr, eq_cabs_d.ptr, eq_ri.ptr, eq_jk.ptr, 2, 0.9);
    const auto cn_p = make_c_basis_slot(cn_obs.ptr, cn_cabs.ptr, cn_aux.ptr, nullptr, 2, 0.9);

    // 1a. Passed (clean equilibrium RHF H2O + CCSD) + check_statuses include unexecuted checks
    //     (e.g. external stability / ΔSR not requested).
    auto req_pass = make_c_request_v2();
    req_pass.base.primary_slot = &eq_p;
    req_pass.base.ccsd_slot = &eq_p;
    req_pass.base.n_frozen_core = 1;
    auto out_pass = make_c_result_v1();
    ScopedReport rep_pass;
    require(
        generativeqc_f12_focal_execute_v2(ctx.ptr, &req_pass, &out_pass, 0, nullptr, 0, nullptr,
                                          nullptr, &rep_pass.ptr) == GENERATIVEQC_STATUS_SUCCESS,
        "v2 passed state call failed");
    const auto sum_pass = read_summary(rep_pass.ptr);
    require(sum_pass.sanity_passed == 1 && sum_pass.sanity_quarantined == 0 &&
                sum_pass.quarantine_reason_count == 0,
            "clean equilibrium H2O must pass sanity gates without quarantine");
    require(sum_pass.check_status_count > 0, "check_status_count must be populated");

    bool saw_executed = false;
    bool saw_unexecuted_with_missing = false;
    for (size_t i = 0; i < sum_pass.check_status_count; ++i) {
      generativeqc_f12_sanity_check_status_v1 cs{};
      cs.struct_size = sizeof(cs);
      cs.abi_version = GENERATIVEQC_ABI_VERSION;
      require(generativeqc_f12_focal_report_get_check_status_v1(rep_pass.ptr, i, &cs) ==
                  GENERATIVEQC_STATUS_SUCCESS,
              "get_check_status_v1 failed");
      require(cs.check_name != nullptr && std::strlen(cs.check_name) > 0,
              "check_name must be non-empty");
      if (cs.executed != 0) {
        saw_executed = true;
      } else if (cs.missing_inputs != nullptr && std::strlen(cs.missing_inputs) > 0) {
        saw_unexecuted_with_missing = true;
      }
    }
    require(saw_executed && saw_unexecuted_with_missing,
            "sanity ledger must expose both executed checks and unexecuted checks with "
            "missing_inputs");

    // 1b. Warning-only (CN doublet raises D1 > 0.05 without quarantine threshold).
    auto req_warn = make_c_request_v2();
    req_warn.base.primary_slot = &cn_p;
    req_warn.base.ccsd_slot = &cn_p;
    req_warn.base.n_frozen_core = 2;
    req_warn.base.flags = GENERATIVEQC_F12_FOCAL_UNRESTRICTED;
    req_warn.base.d1_quarantine_threshold = 0.0;
    auto out_warn = make_c_result_v1();
    ScopedReport rep_warn;
    require(
        generativeqc_f12_focal_execute_v2(ctx.ptr, &req_warn, &out_warn, 0, nullptr, 0, nullptr,
                                          nullptr, &rep_warn.ptr) == GENERATIVEQC_STATUS_SUCCESS,
        "v2 warning-only state call failed");
    const auto sum_warn = read_summary(rep_warn.ptr);
    require(out_warn.d1_diagnostic > 0.05, "CN doublet fixture must have D1 > 0.05, got " +
                                               std::to_string(out_warn.d1_diagnostic));
    require(sum_warn.sanity_passed == 1 && sum_warn.sanity_quarantined == 0 &&
                sum_warn.warning_count > 0 && sum_warn.quarantine_reason_count == 0,
            "warning-only state must have sanity_passed=1, warnings>0, quarantine_reasons=0");
    const char* warn_msg = generativeqc_f12_focal_report_get_sanity_message_v1(
        rep_warn.ptr, GENERATIVEQC_F12_SANITY_LIST_WARNINGS, 0);
    require(warn_msg != nullptr && std::strlen(warn_msg) > 0,
            "warning message at index 0 must be non-empty");
    require(
        generativeqc_f12_focal_report_get_sanity_message_v1(
            rep_warn.ptr, GENERATIVEQC_F12_SANITY_LIST_WARNINGS, sum_warn.warning_count) == nullptr,
        "out-of-range sanity message index must return NULL");

    // 1c. Quarantined (same stretched H2O with opt-in d1_quarantine_threshold below actual D1).
    auto req_quar = req_warn;
    req_quar.base.d1_quarantine_threshold = 0.02;
    auto out_quar = make_c_result_v1();
    ScopedReport rep_quar;
    require(
        generativeqc_f12_focal_execute_v2(ctx.ptr, &req_quar, &out_quar, 0, nullptr, 0, nullptr,
                                          nullptr, &rep_quar.ptr) == GENERATIVEQC_STATUS_SUCCESS,
        "v2 quarantined state call failed");
    const auto sum_quar = read_summary(rep_quar.ptr);
    require(sum_quar.sanity_passed == 0 && sum_quar.sanity_quarantined == 1 &&
                sum_quar.quarantine_reason_count > 0 && sum_quar.gate_d_hard_count > 0,
            "quarantined state must set sanity_quarantined=1 and populate quarantine_reasons");
    const char* quar_msg = generativeqc_f12_focal_report_get_sanity_message_v1(
        rep_quar.ptr, GENERATIVEQC_F12_SANITY_LIST_QUARANTINE_REASONS, 0);
    require(quar_msg != nullptr && std::strlen(quar_msg) > 0,
            "quarantine reason message at index 0 must be non-empty");

    // Verify consecutive report handles (rep_pass, rep_warn, rep_quar) remain completely
    // independent and unaliased while all three are alive simultaneously!
    require(read_summary(rep_pass.ptr).sanity_passed == 1 &&
                read_summary(rep_pass.ptr).warning_count == 0,
            "consecutive handle rep_pass was mutated by subsequent calls");
    require(read_summary(rep_warn.ptr).sanity_passed == 1 &&
                read_summary(rep_warn.ptr).warning_count > 0 &&
                read_summary(rep_warn.ptr).sanity_quarantined == 0,
            "consecutive handle rep_warn was mutated by subsequent calls");
  }

  // Group 2 & Group 4: Full UHF layered call exposing per-slot stability/warm-start/split-HF
  // across primary, high_cardinal, ccsd, delta_cv, delta_sr_nr, delta_sr_x2c + UHF HOMO_alpha/beta
  // + (T+) effective model & ordered alpha/beta vectors via C ABI v2.
  {
    const auto p_slot =
        make_c_basis_slot(uhf_obs_d.ptr, uhf_cabs_d.ptr, uhf_ri.ptr, uhf_jk.ptr, 2, 0.9);
    const auto hi_slot =
        make_c_basis_slot(uhf_obs_t.ptr, uhf_cabs_t.ptr, uhf_ri.ptr, uhf_jk.ptr, 3, 1.0);
    auto cv_slot = make_c_additive_slot(uhf_obs_d.ptr, uhf_ri.ptr, uhf_jk.ptr);
    cv_slot.n_frozen_valence = 1;
    cv_slot.n_frozen_cv = 0;
    auto sr_slot = make_c_additive_slot(uhf_obs_d.ptr, uhf_jk.ptr, nullptr);
    sr_slot.n_frozen_valence = 1;

    auto req = make_c_request_v2();
    req.base.primary_slot = &p_slot;
    req.base.high_cardinal_slot = &hi_slot;
    req.base.ccsd_slot = &p_slot;
    req.base.delta_cv_slot = &cv_slot;
    req.base.delta_sr_slot = &sr_slot;
    req.base.triples_model = GENERATIVEQC_F12_TRIPLES_TPLUS_CONVENTIONAL_AMPLITUDES;
    req.base.n_frozen_core = 1;
    req.base.flags = GENERATIVEQC_F12_FOCAL_UNRESTRICTED;

    auto out = make_c_result_v1();
    ScopedReport rep;
    require(generativeqc_f12_focal_execute_v2(ctx.ptr, &req, &out, 0, nullptr, 0, nullptr, nullptr,
                                              &rep.ptr) == GENERATIVEQC_STATUS_SUCCESS,
            "UHF full layered C ABI v2 call failed");

    const auto sum = read_summary(rep.ptr);
    require(sum.has_spin_resolved_homo == 1 && std::isfinite(sum.homo_alpha) &&
                std::isfinite(sum.homo_beta) && sum.homo_alpha != sum.homo_beta,
            "UHF report must expose distinct spin-resolved homo_alpha and homo_beta");
    require(sum.effective_triples_model ==
                GENERATIVEQC_F12_EFFECTIVE_TRIPLES_TPLUS_CONVENTIONAL_AMPLITUDES,
            "effective_triples_model enum mismatch");
    require(std::string(sum.effective_triples_model_name) == "tplus_conventional_amplitudes",
            "effective_triples_model_name mismatch");
    require(std::string(sum.tplus_decomposition_slot) == "triples" &&
                std::abs(sum.tplus_decomposition_weight - 1.0) < 1e-12,
            "tplus_decomposition_slot/weight mismatch for single triples slot");
    require(sum.slot_count == 6,
            "expected 6 slot records (primary, high_cardinal, ccsd, delta_cv, delta_sr_nr/x2c)");

    std::map<std::string, generativeqc_f12_focal_slot_report_v1> slots;
    for (size_t i = 0; i < sum.slot_count; ++i) {
      generativeqc_f12_focal_slot_report_v1 rec{};
      rec.struct_size = sizeof(rec);
      rec.abi_version = GENERATIVEQC_ABI_VERSION;
      require(generativeqc_f12_focal_report_get_slot_v1(rep.ptr, i, &rec) ==
                  GENERATIVEQC_STATUS_SUCCESS,
              "get_slot_v1 failed");
      slots[rec.slot_name] = rec;
    }
    for (const char* name :
         {"primary", "high_cardinal", "ccsd", "delta_cv", "delta_sr_nr", "delta_sr_x2c"}) {
      require(slots.count(name) == 1, std::string("missing slot report: ") + name);
      const auto& s = slots[name];
      require(s.stability_checked == 1 && s.has_df_hf_energy == 1 && std::isfinite(s.df_hf_energy),
              std::string("slot ") + name + " must have stability_checked and df_hf_energy");
      if (std::string(name) == "primary") {
        require(s.warm_started == 0 && s.projection_min_singular_value == 0.0 &&
                    s.projection_min_singular_value_beta == 0.0,
                "primary non-warm-started slot must gate projection singular values to 0.0");
      } else {
        require(s.warm_started == 1 && s.projection_min_singular_value > 0.9 &&
                    s.projection_min_singular_value_beta > 0.9,
                std::string("secondary slot ") + name + " must report real projection singulars");
      }
      if (std::string(name) == "primary" || std::string(name) == "high_cardinal" ||
          std::string(name) == "ccsd") {
        require(s.has_hf_cabs_energy == 1 && std::abs(s.hf_cabs_energy - s.df_hf_energy) > 1.0e-6,
                std::string("F12 slot ") + name + " must expose split df_hf vs hf_cabs energies");
      }
    }

    // Verify spin-resolved ordered (T+) arrays via C ABI v2!
    require(sum.tplus_alpha_count == 4 && sum.tplus_beta_count == 3,
            "UHF H2O+ (T+) counts must be (4 alpha, 3 beta)");
    std::vector<double> ma(4), fa(4), ta(4), qa(4);
    std::vector<double> mb(3), fb(3), tb(3), qb(3);
    size_t na_out = 0, nb_out = 0;
    require(generativeqc_f12_focal_report_get_tplus_orbitals_v1(rep.ptr, 0, 4, ma.data(), fa.data(),
                                                                ta.data(), qa.data(), &na_out) ==
                    GENERATIVEQC_STATUS_SUCCESS &&
                na_out == 4,
            "get_tplus_orbitals_v1 alpha failed");
    require(generativeqc_f12_focal_report_get_tplus_orbitals_v1(rep.ptr, 1, 3, mb.data(), fb.data(),
                                                                tb.data(), qb.data(), &nb_out) ==
                    GENERATIVEQC_STATUS_SUCCESS &&
                nb_out == 3,
            "get_tplus_orbitals_v1 beta failed");
    double reassembled_tplus = 0.0;
    for (size_t i = 0; i < 4; ++i) {
      require_near(qa[i], (ma[i] + fa[i]) / ma[i], 1.0e-13, "C ABI alpha q_i");
      reassembled_tplus += qa[i] * ta[i];
    }
    for (size_t i = 0; i < 3; ++i) {
      require_near(qb[i], (mb[i] + fb[i]) / mb[i], 1.0e-13, "C ABI beta q_i");
      reassembled_tplus += qb[i] * tb[i];
    }
    require_near(reassembled_tplus, out.triples_energy, 1.0e-13,
                 "C ABI v2 (T+) sum q_i E_i^(T) == triples_energy");
  }

  // Concurrent calls on separate contexts returning independent handles without aliasing.
  {
    std::array<generativeqc_f12_focal_report_v1*, 2> reports{nullptr, nullptr};
    std::array<double, 2> energies{0.0, 0.0};
    std::array<std::string, 2> errors;

    auto worker = [&](int idx) {
      try {
        ScopedContext tctx;
        const auto wf = build_water(idx == 1 ? 1 : 0, idx == 1 ? 2 : 1);
        ScopedSystem o(tctx.ptr, wf.obs_d);
        ScopedSystem c(tctx.ptr, wf.cabs_d);
        ScopedSystem r(tctx.ptr, wf.ri_aux);
        ScopedSystem j(tctx.ptr, wf.jk_aux);
        const auto ps = make_c_basis_slot(o.ptr, c.ptr, r.ptr, j.ptr, 2, 0.9);
        auto req = make_c_request_v2();
        req.base.primary_slot = &ps;
        req.base.ccsd_slot = &ps;
        req.base.triples_model = (idx == 0)
                                     ? GENERATIVEQC_F12_TRIPLES_CONVENTIONAL_T
                                     : GENERATIVEQC_F12_TRIPLES_TPLUS_CONVENTIONAL_AMPLITUDES;
        req.base.n_frozen_core = 1;
        req.base.flags = (idx == 1) ? GENERATIVEQC_F12_FOCAL_UNRESTRICTED : 0u;
        auto out = make_c_result_v1();
        const auto st = generativeqc_f12_focal_execute_v2(tctx.ptr, &req, &out, 0, nullptr, 0,
                                                          nullptr, nullptr, &reports[idx]);
        require(st == GENERATIVEQC_STATUS_SUCCESS && reports[idx] != nullptr,
                "concurrent v2 execute failed");
        energies[idx] = out.total_energy;
      } catch (const std::exception& ex) {
        errors[idx] = ex.what();
      }
    };

    std::thread t0(worker, 0);
    std::thread t1(worker, 1);
    t0.join();
    t1.join();

    // Ensure cleanup even if an assertion fails below; avoid double-free if handles alias.
    ScopedReport r0, r1;
    r0.ptr = reports[0];
    if (reports[1] != reports[0]) {
      r1.ptr = reports[1];
    }
    require(errors[0].empty() && errors[1].empty(),
            "concurrent thread error: " + errors[0] + " | " + errors[1]);
    require(reports[0] != reports[1] && r0.ptr != nullptr && r1.ptr != nullptr,
            "concurrent report handles must be distinct allocations");
    const auto s0 = read_summary(r0.ptr);
    const auto s1 = read_summary(r1.ptr);
    require(s0.effective_triples_model == GENERATIVEQC_F12_EFFECTIVE_TRIPLES_CONVENTIONAL_T &&
                s0.has_spin_resolved_homo == 0 && s0.tplus_alpha_count == 0,
            "concurrent RHF report handle corrupted");
    require(s1.effective_triples_model ==
                    GENERATIVEQC_F12_EFFECTIVE_TRIPLES_TPLUS_CONVENTIONAL_AMPLITUDES &&
                s1.has_spin_resolved_homo == 1 && s1.tplus_alpha_count == 4 &&
                s1.tplus_beta_count == 3,
            "concurrent UHF report handle corrupted");
    require(std::abs(energies[0] - energies[1]) > 0.1, "concurrent RHF vs UHF energies distinct");
  }

  // Enforced v2 host memory budget: tiny 1-byte budget must fail before panel allocation.
  {
    const auto wf = build_water(0, 1);
    ScopedSystem o(ctx.ptr, wf.obs_d);
    ScopedSystem c(ctx.ptr, wf.cabs_d);
    ScopedSystem r(ctx.ptr, wf.ri_aux);
    ScopedSystem j(ctx.ptr, wf.jk_aux);
    const auto ps = make_c_basis_slot(o.ptr, c.ptr, r.ptr, j.ptr, 2, 0.9);
    auto req = make_c_request_v2();
    req.base.primary_slot = &ps;
    req.host_memory_budget_bytes = 1;
    auto out = make_c_result_v1();
    ScopedReport rep;
    const auto st = generativeqc_f12_focal_execute_v2(ctx.ptr, &req, &out, 0, nullptr, 0, nullptr,
                                                      nullptr, &rep.ptr);
    require(st == GENERATIVEQC_STATUS_OUT_OF_MEMORY && rep.ptr == nullptr,
            "host_memory_budget_bytes=1 must return GENERATIVEQC_STATUS_OUT_OF_MEMORY");
  }

  // NULL-safe destroy.
  generativeqc_f12_focal_report_destroy_v1(nullptr);
  std::cout << "[PASS] §6 C ABI v2 diagnostics (4 sanity states, 6 slots, UHF HOMO, (T+), "
               "consecutive & concurrent handle lifetimes)\n";
}

void test_reference_geometry_uhf_continuity() {
  const auto water = build_water(1, 2);
  ScopedContext ctx;
  constexpr std::size_t displaced_coord = 4;
  std::array<double, 9> positions{};
  for (std::size_t atom = 0; atom < water.obs_t.atoms.size(); ++atom) {
    std::copy_n(water.obs_t.atoms[atom].position.begin(), 3, positions.begin() + 3 * atom);
  }
  generativeqc_f12_focal_uhf_reference_v1 reference{sizeof(reference),
                                                    GENERATIVEQC_ABI_VERSION,
                                                    positions.data(),
                                                    positions.size(),
                                                    0.0,
                                                    0.0,
                                                    0.0,
                                                    1.0e-8,
                                                    0.99};
  std::array<double, 9> center_force{};
  const auto evaluate = [&](double shift, bool center,
                            generativeqc_status expected = GENERATIVEQC_STATUS_SUCCESS,
                            uint64_t host_budget = 0, uint64_t device_budget = 0) {
    ScopedSystem obs_d(ctx.ptr, shift_coord(water.obs_d, displaced_coord, shift));
    ScopedSystem obs_t(ctx.ptr, shift_coord(water.obs_t, displaced_coord, shift));
    ScopedSystem cabs_d(ctx.ptr, shift_coord(water.cabs_d, displaced_coord, shift));
    ScopedSystem cabs_t(ctx.ptr, shift_coord(water.cabs_t, displaced_coord, shift));
    ScopedSystem aux(ctx.ptr, shift_coord(water.ri_aux, displaced_coord, shift));
    ScopedSystem jk(ctx.ptr, shift_coord(water.jk_aux, displaced_coord, shift));
    const auto primary = make_c_basis_slot(obs_t.ptr, cabs_t.ptr, aux.ptr, jk.ptr, 3, 1.0);
    const auto low_ccsd = make_c_basis_slot(obs_d.ptr, cabs_d.ptr, aux.ptr, jk.ptr, 2, 0.9);
    auto req = make_c_request_v2();
    req.base.primary_slot = &primary;
    req.base.ccsd_slot = &low_ccsd;
    req.base.high_ccsd_slot = &primary;
    req.base.flags = GENERATIVEQC_F12_FOCAL_UNRESTRICTED;
    req.host_memory_budget_bytes = host_budget;
    req.device_memory_budget_bytes = device_budget;
    auto out = make_c_result_v1();
    ScopedReport report;
    if (center) {
      req.base.flags |= GENERATIVEQC_F12_FOCAL_COMPUTE_FORCES;
      require(generativeqc_f12_focal_execute_v2(ctx.ptr, &req, &out, 0, nullptr,
                                                center_force.size(), center_force.data(), nullptr,
                                                &report.ptr) == GENERATIVEQC_STATUS_SUCCESS,
              "cold analytic UHF center failed");
    } else {
      generativeqc_f12_focal_uhf_reference_result_v1 tracked{};
      tracked.struct_size = sizeof(tracked);
      tracked.abi_version = GENERATIVEQC_ABI_VERSION;
      tracked.df_hf_energy = 123.0;
      const auto status = generativeqc_f12_focal_execute_with_uhf_reference_v1(
          ctx.ptr, &req, &reference, &out, 0, nullptr, &tracked, &report.ptr);
      if (expected != GENERATIVEQC_STATUS_SUCCESS) {
        require(status == expected && report.ptr == nullptr && tracked.df_hf_energy == 123.0 &&
                    out.component_count == 0,
                "rejected focal reference request had an unexpected status or published an output");
        return 0.0;
      }
      require(status == GENERATIVEQC_STATUS_SUCCESS,
              std::string("seeded UHF displacement failed: ") +
                  generativeqc_context_last_error(ctx.ptr));
      require_near(tracked.df_hf_energy, reference.df_hf_energy, 1e-8, "replayed DF-UHF energy");
      require_near(tracked.homo_alpha, reference.homo_alpha, 1e-8, "replayed alpha HOMO");
      require_near(tracked.homo_beta, reference.homo_beta, 1e-8, "replayed beta HOMO");
      require(tracked.occupied_overlap_alpha >= 0.99 && tracked.occupied_overlap_beta >= 0.99,
              "converged UHF displacement must retain both occupied spaces");
    }
    generativeqc_f12_focal_slot_report_v1 slot{};
    slot.struct_size = sizeof(slot);
    slot.abi_version = GENERATIVEQC_ABI_VERSION;
    require(generativeqc_f12_focal_report_get_slot_v1(report.ptr, 0, &slot) ==
                    GENERATIVEQC_STATUS_SUCCESS &&
                std::string(slot.slot_name) == "primary" && slot.warm_started == (center ? 0u : 1u),
            "primary F12 warm start telemetry differs");
    if (center) {
      const auto summary = read_summary(report.ptr);
      reference.df_hf_energy = slot.df_hf_energy;
      reference.homo_alpha = summary.homo_alpha;
      reference.homo_beta = summary.homo_beta;
    } else {
      const auto summary = read_summary(report.ptr);
      require(generativeqc_f12_focal_report_get_slot_v1(report.ptr, summary.slot_count - 1,
                                                        &slot) == GENERATIVEQC_STATUS_SUCCESS &&
                  std::string(slot.slot_name) == "high_ccsd" && slot.warm_started == 1,
              "the fused primary/high CCSD slot must report the same reference projection");
    }
    return out.total_energy;
  };
  evaluate(0.0, true);
  const auto force = [&](double step) {
    const double plus = evaluate(step, false);
    const double minus = evaluate(-step, false);
    return -(plus - minus) / (2.0 * step);
  };
  const double coarse = force(0.0016);
  const double fine = force(0.0008);
  require(std::abs((4.0 * fine - coarse) / 3.0 - center_force[displaced_coord]) < 1e-8,
          "projected UHF focal Richardson force differs from its analytic center");
  reference.df_hf_energy += 1e-3;
  evaluate(0.0008, false, GENERATIVEQC_STATUS_NUMERICAL_FAILURE);
  reference.df_hf_energy -= 1e-3;
  reference.minimum_occupied_overlap = 1.0;
  evaluate(0.0008, false, GENERATIVEQC_STATUS_NUMERICAL_FAILURE);
  evaluate(0.0008, false, GENERATIVEQC_STATUS_INVALID_ARGUMENT, 1, 0);
  evaluate(0.0008, false, GENERATIVEQC_STATUS_INVALID_ARGUMENT, 0, 1);
  std::cout << "[PASS] UHF focal reference projection, rejection, and Richardson forces\n";
}

}  // namespace

int main() {
  try {
    test_section2_frozen_core_contract_and_null_cabs();
    test_section3a_tplus_conventional_amplitudes_and_zero_denom();
    test_section6_c_abi_v2_diagnostics_and_lifetime();
    test_reference_geometry_uhf_continuity();
    std::cout << "All #3602 PR 1 (§2 frozen-core, §3a Kállay (T+), §6 C ABI v2) tests passed!\n";
    return 0;
  } catch (const std::exception& ex) {
    std::cerr << "FAILED: " << ex.what() << "\n";
    return 1;
  }
}
