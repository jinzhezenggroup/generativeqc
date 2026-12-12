// End-to-end versioned C ABI v3 qualification test for Dual-Domain Smooth DLPNO F12 focal
// execution (#3621 §3b):
//   1. Unchanged backward-compatibility of existing v1/v2 callers & v3 canonical (smooth=NULL).
//   2. Strict INVALID_ARGUMENT / ABI_MISMATCH fail-closed validation on v3 & smooth_dlpno options.
//   3. Closed-shell RHF two-cardinal Smooth DLPNO pair-local F12b + (T+) + local ΔCV (E-only &
//      E+F) parity against C++ execute_f12_focal_cpu + full generativeqc_f12_focal_report_v1
//      diagnostics (sanity, stability, warm-start, frozen indices, (T+) orbitals, Smooth report).
//   4. Open-shell UHF two-cardinal Smooth DLPNO pair-local F12b + (T+) (E-only & E+F) parity
//      against C++ execute_f12_focal_cpu + spin-resolved HOMO, UHF warm-start, & alpha/beta (T+).
//   5. Live CUDA context Smooth DLPNO focal (E-only & E+F, RHF & UHF) parity against C++
//      execute_f12_focal_cuda_device + per-stage GPU backend & CUDA telemetry reporting.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/types.hpp"
#include "generativeqc/f12.h"
#include "generativeqc/generativeqc.h"
#include "molecule/basis.hpp"
#include "posthf/f12_focal.hpp"

#if GENERATIVEQC_HAS_CUDA
#include <cuda_runtime_api.h>
#endif

namespace {

using namespace generativeqc;
using namespace generativeqc::f12;

void require(bool cond, const std::string& msg) {
  if (!cond) throw std::runtime_error("test_f12_3621_smooth_dlpno_c_abi failure: " + msg);
}

void require_near(double actual, double expected, double tol, const std::string& label) {
  const double err = std::abs(actual - expected);
  if (!std::isfinite(actual) || !std::isfinite(expected) || err > tol) {
    std::ostringstream oss;
    oss << std::scientific << std::setprecision(12) << label << ": actual=" << actual
        << " expected=" << expected << " err=" << err << " tol=" << tol;
    throw std::runtime_error(oss.str());
  }
}

double max_abs_diff(const std::vector<double>& a, const std::vector<double>& b) {
  require(a.size() == b.size(), "vector size mismatch");
  double m = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    require(std::isfinite(a[i]) && std::isfinite(b[i]), "non-finite value in force comparison");
    m = std::max(m, std::abs(a[i] - b[i]));
  }
  return m;
}

core::System make_raw_system(std::vector<core::Atom> atoms, std::vector<core::Shell> shells,
                             int charge, int mult) {
  core::System sys{};
  sys.atoms = std::move(atoms);
  sys.shells = std::move(shells);
  sys.basis_representation = core::kSphericalBasis;
  sys.charge = charge;
  sys.multiplicity = mult;
  return sys;
}

core::System normalize_for_cpp(core::System sys) {
  std::string detail;
  require(molecule::validate_and_normalize(sys, detail, 4) == GENERATIVEQC_STATUS_SUCCESS,
          "validate_and_normalize failed: " + detail);
  return sys;
}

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
    if (ptr != nullptr) generativeqc_context_destroy(ptr);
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
    for (const auto& a : sys.atoms) {
      atoms.push_back(
          generativeqc_atom{a.atomic_number, a.position[0], a.position[1], a.position[2]});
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
    require(generativeqc_system_create(ctx, &desc, &ptr) == GENERATIVEQC_STATUS_SUCCESS &&
                ptr != nullptr,
            "generativeqc_system_create failed");
  }
  ~ScopedSystem() {
    if (ptr != nullptr) generativeqc_system_destroy(ptr);
  }
  ScopedSystem(const ScopedSystem&) = delete;
  ScopedSystem& operator=(const ScopedSystem&) = delete;
};

struct ScopedReport {
  generativeqc_f12_focal_report_v1* ptr{nullptr};
  ~ScopedReport() {
    if (ptr != nullptr) generativeqc_f12_focal_report_destroy_v1(ptr);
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
                                                       const generativeqc_system* jk,
                                                       uint64_t n_frz_val, uint64_t n_frz_cv) {
  generativeqc_f12_additive_slot_v1 s{};
  s.struct_size = sizeof(s);
  s.abi_version = GENERATIVEQC_ABI_VERSION;
  s.orbital_system = obs;
  s.auxiliary_system = aux;
  s.jk_auxiliary_system = jk;
  s.n_frozen_valence = n_frz_val;
  s.n_frozen_cv = n_frz_cv;
  s.x2c_variant = GENERATIVEQC_F12_X2C_DLU_MOLECULAR_R;
  return s;
}

generativeqc_f12_focal_request_v3 make_c_request_v3() {
  generativeqc_f12_focal_request_v3 req{};
  req.struct_size = sizeof(req);
  req.abi_version = GENERATIVEQC_ABI_VERSION;
  req.base.struct_size = sizeof(req.base);
  req.base.abi_version = GENERATIVEQC_ABI_VERSION;
  req.base.base.struct_size = sizeof(req.base.base);
  req.base.base.abi_version = GENERATIVEQC_ABI_VERSION;
  return req;
}

generativeqc_f12_focal_smooth_dlpno_options_v1 make_c_smooth_opts() {
  generativeqc_f12_focal_smooth_dlpno_options_v1 sm{};
  sm.struct_size = sizeof(sm);
  sm.abi_version = GENERATIVEQC_ABI_VERSION;
  return sm;
}

generativeqc_f12_focal_result_v1 make_c_result_v1() {
  generativeqc_f12_focal_result_v1 out{};
  out.struct_size = sizeof(out);
  out.abi_version = GENERATIVEQC_ABI_VERSION;
  return out;
}

struct TwoCardinalFixture {
  core::System obs_d, obs_t, cabs_d, cabs_t, aux_corr, aux_jk;
};

TwoCardinalFixture build_asymmetric_fixture(bool open_shell_nh2) {
  // Asymmetric bent geometry (distinct bond lengths) to prevent symmetry degeneracy under both
  // OpenBLAS and scalar Jacobi providers.
  const int z_heavy = open_shell_nh2 ? 7 : 8;
  const int mult = open_shell_nh2 ? 2 : 1;
  const std::vector<core::Atom> atoms{
      {z_heavy, {0.0, 0.0, 0.0}, 0},
      {1, {1.50, 0.0, 1.12}, 0},
      {1, {-1.38, 0.14, 1.18}, 0},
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
  obs_t_sh.push_back({0, 1, {{0.24, 1.0}}});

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
  TwoCardinalFixture f{};
  f.obs_d = make_raw_system(atoms, obs_d_sh, 0, mult);
  f.obs_t = make_raw_system(atoms, obs_t_sh, 0, mult);
  f.cabs_d = make_raw_system(atoms, cabs_d_sh, 0, mult);
  f.cabs_t = make_raw_system(atoms, cabs_t_sh, 0, mult);
  f.aux_corr = make_raw_system(atoms, ri_sh, 0, mult);
  f.aux_jk = make_raw_system(atoms, jk_sh, 0, mult);
  return f;
}

void test_v1_v2_backward_compat_and_v3_canonical() {
  std::cout << "[Test 1] Backward compatibility of v1/v2 & v3 canonical (smooth_dlpno=NULL)...\n";
  const auto fx = build_asymmetric_fixture(false);
  ScopedContext ctx(GENERATIVEQC_BACKEND_CPU_REFERENCE);
  ScopedSystem obs_d(ctx.ptr, fx.obs_d), obs_t(ctx.ptr, fx.obs_t);
  ScopedSystem cabs_d(ctx.ptr, fx.cabs_d), cabs_t(ctx.ptr, fx.cabs_t);
  ScopedSystem aux(ctx.ptr, fx.aux_corr), jk(ctx.ptr, fx.aux_jk);

  const auto s_lo = make_c_basis_slot(obs_d.ptr, cabs_d.ptr, aux.ptr, jk.ptr, 2, 1.0);
  const auto s_hi = make_c_basis_slot(obs_t.ptr, cabs_t.ptr, aux.ptr, jk.ptr, 3, 1.1);

  auto req_v3 = make_c_request_v3();
  req_v3.base.base.primary_slot = &s_lo;
  req_v3.base.base.high_cardinal_slot = &s_hi;
  req_v3.base.base.n_frozen_core = 1;
  req_v3.base.base.flags = GENERATIVEQC_F12_FOCAL_COMPUTE_FORCES;
  req_v3.smooth_dlpno = nullptr;

  auto out_v1 = make_c_result_v1();
  auto out_v2 = make_c_result_v1();
  auto out_v3 = make_c_result_v1();
  std::vector<double> f_v1(9, 0.0), f_v2(9, 0.0), f_v3(9, 0.0);
  ScopedReport rep_v2, rep_v3;

  require(generativeqc_f12_focal_execute_v1(ctx.ptr, &req_v3.base.base, &out_v1, 0, nullptr, 9,
                                            f_v1.data(), nullptr) == GENERATIVEQC_STATUS_SUCCESS,
          "v1 execute failed");
  require(
      generativeqc_f12_focal_execute_v2(ctx.ptr, &req_v3.base, &out_v2, 0, nullptr, 9, f_v2.data(),
                                        nullptr, &rep_v2.ptr) == GENERATIVEQC_STATUS_SUCCESS,
      "v2 execute failed");
  require(generativeqc_f12_focal_execute_v3(ctx.ptr, &req_v3, &out_v3, 0, nullptr, 9, f_v3.data(),
                                            nullptr, &rep_v3.ptr) == GENERATIVEQC_STATUS_SUCCESS,
          "v3 canonical execute failed");

  require_near(out_v1.total_energy, out_v2.total_energy, 1.0e-14, "v1 vs v2 E_tot");
  require_near(out_v3.total_energy, out_v2.total_energy, 1.0e-14, "v3 vs v2 E_tot");
  require(max_abs_diff(f_v1, f_v2) < 1.0e-14, "v1 vs v2 forces");
  require(max_abs_diff(f_v3, f_v2) < 1.0e-14, "v3 vs v2 forces");
  require(out_v1.component_count == out_v2.component_count &&
              out_v3.component_count == out_v2.component_count,
          "v1/v2/v3 component_count mismatch");

  generativeqc_f12_focal_smooth_dlpno_report_v1 sm_rep{};
  sm_rep.struct_size = sizeof(sm_rep);
  sm_rep.abi_version = GENERATIVEQC_ABI_VERSION;
  require(generativeqc_f12_focal_report_get_smooth_dlpno_v1(rep_v3.ptr, &sm_rep) ==
              GENERATIVEQC_STATUS_SUCCESS,
          "get_smooth_dlpno_v1 failed on canonical report");
  require(sm_rep.used_smooth_dlpno == 0u && sm_rep.is_pair_local_f12 == 0u,
          "canonical v3 report must record used_smooth_dlpno == 0");
  std::cout << "  1 PASS: v1/v2/v3-canonical E_tot=" << std::setprecision(10) << out_v3.total_energy
            << " max|dF|=" << std::scientific << max_abs_diff(f_v3, f_v2) << "\n";
}

void test_validation_and_fail_closed_contracts() {
  std::cout << "[Test 2] INVALID_ARGUMENT & ABI_MISMATCH fail-closed validation...\n";
  const auto fx = build_asymmetric_fixture(false);
  ScopedContext ctx(GENERATIVEQC_BACKEND_CPU_REFERENCE);
  ScopedSystem obs_d(ctx.ptr, fx.obs_d), cabs_d(ctx.ptr, fx.cabs_d), aux(ctx.ptr, fx.aux_corr);
  const auto s_lo = make_c_basis_slot(obs_d.ptr, cabs_d.ptr, aux.ptr, nullptr, 2, 1.0);

  auto out = make_c_result_v1();
  auto req = make_c_request_v3();
  req.base.base.primary_slot = &s_lo;

  // NULL context / request / output.
  require(generativeqc_f12_focal_execute_v3(nullptr, &req, &out, 0, nullptr, 0, nullptr, nullptr,
                                            nullptr) == GENERATIVEQC_STATUS_INVALID_ARGUMENT,
          "NULL context must return INVALID_ARGUMENT");
  require(generativeqc_f12_focal_execute_v3(ctx.ptr, nullptr, &out, 0, nullptr, 0, nullptr, nullptr,
                                            nullptr) == GENERATIVEQC_STATUS_INVALID_ARGUMENT,
          "NULL request must return INVALID_ARGUMENT");
  require(generativeqc_f12_focal_execute_v3(ctx.ptr, &req, nullptr, 0, nullptr, 0, nullptr, nullptr,
                                            nullptr) == GENERATIVEQC_STATUS_INVALID_ARGUMENT,
          "NULL output must return INVALID_ARGUMENT");

  // ABI mismatch on v3 request, embedded v2 base, and smooth_dlpno options.
  {
    auto bad_v3 = req;
    bad_v3.struct_size = sizeof(bad_v3) - 4;
    require(generativeqc_f12_focal_execute_v3(ctx.ptr, &bad_v3, &out, 0, nullptr, 0, nullptr,
                                              nullptr, nullptr) == GENERATIVEQC_STATUS_ABI_MISMATCH,
            "bad v3 struct_size must return ABI_MISMATCH");

    auto bad_v2 = req;
    bad_v2.base.abi_version = GENERATIVEQC_ABI_VERSION + 99;
    require(generativeqc_f12_focal_execute_v3(ctx.ptr, &bad_v2, &out, 0, nullptr, 0, nullptr,
                                              nullptr, nullptr) == GENERATIVEQC_STATUS_ABI_MISMATCH,
            "bad v2 abi_version must return ABI_MISMATCH");

    auto bad_sm = make_c_smooth_opts();
    bad_sm.struct_size = 8;
    auto r = req;
    r.smooth_dlpno = &bad_sm;
    require(generativeqc_f12_focal_execute_v3(ctx.ptr, &r, &out, 0, nullptr, 0, nullptr, nullptr,
                                              nullptr) == GENERATIVEQC_STATUS_ABI_MISMATCH,
            "bad smooth_dlpno struct_size must return ABI_MISMATCH");
  }

  // Unknown flags, nonzero reserved, options without ENABLED, NaN, negative, inverted windows.
  auto expect_invalid_smooth = [&](const generativeqc_f12_focal_smooth_dlpno_options_v1& sm,
                                   const char* label) {
    auto r = req;
    r.smooth_dlpno = &sm;
    const auto st = generativeqc_f12_focal_execute_v3(ctx.ptr, &r, &out, 0, nullptr, 0, nullptr,
                                                      nullptr, nullptr);
    require(st == GENERATIVEQC_STATUS_INVALID_ARGUMENT, std::string(label) +
                                                            ": expected INVALID_ARGUMENT, got " +
                                                            std::to_string(static_cast<int>(st)));
    require(std::strlen(generativeqc_context_last_error(ctx.ptr)) > 0,
            std::string(label) + ": expected non-empty last_error");
  };

  {
    auto sm = make_c_smooth_opts();
    sm.flags = GENERATIVEQC_F12_SMOOTH_DLPNO_ENABLED | (1u << 30);
    expect_invalid_smooth(sm, "unknown smooth flag");
  }
  {
    auto sm = make_c_smooth_opts();
    sm.flags = GENERATIVEQC_F12_SMOOTH_DLPNO_ENABLED;
    sm.reserved = 1u;
    expect_invalid_smooth(sm, "nonzero reserved");
  }
  {
    auto sm = make_c_smooth_opts();
    sm.flags = GENERATIVEQC_F12_SMOOTH_DLPNO_USE_PAIR_LOCAL_F12;  // missing ENABLED!
    expect_invalid_smooth(sm, "flags without ENABLED");
  }
  {
    auto sm = make_c_smooth_opts();
    sm.pno_n_lo = 1.0e-6;  // nonzero window without ENABLED!
    expect_invalid_smooth(sm, "window without ENABLED");
  }
  {
    auto sm = make_c_smooth_opts();
    sm.flags = GENERATIVEQC_F12_SMOOTH_DLPNO_ENABLED;
    sm.pno_n_lo = std::numeric_limits<double>::quiet_NaN();
    expect_invalid_smooth(sm, "NaN pno_n_lo");
  }
  {
    auto sm = make_c_smooth_opts();
    sm.flags = GENERATIVEQC_F12_SMOOTH_DLPNO_ENABLED;
    sm.fit_gamma = -1.0;
    expect_invalid_smooth(sm, "negative fit_gamma");
  }
  {
    auto sm = make_c_smooth_opts();
    sm.flags = GENERATIVEQC_F12_SMOOTH_DLPNO_ENABLED;
    sm.pno_n_lo = 1.0e-4;
    sm.pno_n_hi = 1.0e-5;
    expect_invalid_smooth(sm, "inverted pno window");
  }
  {
    // Conflicting base.n_frozen_core vs smooth_dlpno.n_frozen_core -> INVALID_ARGUMENT from C++.
    auto sm = make_c_smooth_opts();
    sm.flags =
        GENERATIVEQC_F12_SMOOTH_DLPNO_ENABLED | GENERATIVEQC_F12_SMOOTH_DLPNO_USE_PAIR_LOCAL_F12;
    sm.n_frozen_core = 2;
    auto r = req;
    r.base.base.n_frozen_core = 1;
    r.smooth_dlpno = &sm;
    require(generativeqc_f12_focal_execute_v3(ctx.ptr, &r, &out, 0, nullptr, 0, nullptr, nullptr,
                                              nullptr) == GENERATIVEQC_STATUS_INVALID_ARGUMENT,
            "conflicting n_frozen_core must return INVALID_ARGUMENT");
  }
  {
    // Non-NULL force buffer on energy-only call & overlapping buffers on force call.
    auto sm = make_c_smooth_opts();
    sm.flags =
        GENERATIVEQC_F12_SMOOTH_DLPNO_ENABLED | GENERATIVEQC_F12_SMOOTH_DLPNO_USE_PAIR_LOCAL_F12;
    auto r = req;
    r.smooth_dlpno = &sm;
    std::vector<double> buf(36, 0.0);
    require(generativeqc_f12_focal_execute_v3(ctx.ptr, &r, &out, 0, nullptr, 9, buf.data(), nullptr,
                                              nullptr) == GENERATIVEQC_STATUS_INVALID_ARGUMENT,
            "force buffer on energy-only v3 must return INVALID_ARGUMENT");
    r.base.base.flags = GENERATIVEQC_F12_FOCAL_COMPUTE_FORCES;
    require(
        generativeqc_f12_focal_execute_v3(ctx.ptr, &r, &out, 4, nullptr, 9, buf.data(), buf.data(),
                                          nullptr) == GENERATIVEQC_STATUS_INVALID_ARGUMENT,
        "overlapping total_forces/component_forces must return INVALID_ARGUMENT");
  }
  {
    // UHF triples + enable_triple_local_fitting must fail closed with INVALID_ARGUMENT (both via
    // unrestricted flag and via open-shell multiplicity > 1).
    auto sm = make_c_smooth_opts();
    sm.flags = GENERATIVEQC_F12_SMOOTH_DLPNO_ENABLED |
               GENERATIVEQC_F12_SMOOTH_DLPNO_ENABLE_TRIPLE_LOCAL_FITTING;
    auto r = req;
    r.base.base.flags = GENERATIVEQC_F12_FOCAL_UNRESTRICTED;
    r.base.base.ccsd_slot = r.base.base.primary_slot;
    r.base.base.triples_model = GENERATIVEQC_F12_TRIPLES_TPLUS;
    r.smooth_dlpno = &sm;
    require(generativeqc_f12_focal_execute_v3(ctx.ptr, &r, &out, 0, nullptr, 0, nullptr, nullptr,
                                              nullptr) == GENERATIVEQC_STATUS_INVALID_ARGUMENT,
            "UHF triples with enable_triple_local_fitting must return INVALID_ARGUMENT");

    const auto fx_nh2 = build_asymmetric_fixture(true);
    ScopedSystem obs_nh2(ctx.ptr, fx_nh2.obs_d), cabs_nh2(ctx.ptr, fx_nh2.cabs_d),
        aux_nh2(ctx.ptr, fx_nh2.aux_corr);
    const auto slot_nh2 =
        make_c_basis_slot(obs_nh2.ptr, cabs_nh2.ptr, aux_nh2.ptr, nullptr, 2, 1.0);
    auto r_mult = req;
    r_mult.base.base.primary_slot = &slot_nh2;
    r_mult.base.base.ccsd_slot = &slot_nh2;
    r_mult.base.base.triples_model = GENERATIVEQC_F12_TRIPLES_TPLUS;
    r_mult.smooth_dlpno = &sm;
    require(
        generativeqc_f12_focal_execute_v3(ctx.ptr, &r_mult, &out, 0, nullptr, 0, nullptr, nullptr,
                                          nullptr) == GENERATIVEQC_STATUS_INVALID_ARGUMENT,
        "open-shell multiplicity > 1 with enable_triple_local_fitting must return "
        "INVALID_ARGUMENT");
  }
  {
    // NULL / ABI mismatch on report getter.
    generativeqc_f12_focal_smooth_dlpno_report_v1 sm_rep{};
    require(generativeqc_f12_focal_report_get_smooth_dlpno_v1(nullptr, &sm_rep) ==
                GENERATIVEQC_STATUS_INVALID_ARGUMENT,
            "NULL report on get_smooth_dlpno_v1 must return INVALID_ARGUMENT");
  }
  std::cout << "  2 PASS: all INVALID_ARGUMENT & ABI_MISMATCH checks verified.\n";
}

void run_parity_case(const char* label, bool open_shell_nh2, bool use_cuda, bool compute_forces,
                     bool with_delta_cv) {
  const auto fx = build_asymmetric_fixture(open_shell_nh2);
  ScopedContext ctx(use_cuda ? GENERATIVEQC_BACKEND_CUDA : GENERATIVEQC_BACKEND_CPU_REFERENCE);
  ScopedSystem obs_d(ctx.ptr, fx.obs_d), obs_t(ctx.ptr, fx.obs_t);
  ScopedSystem cabs_d(ctx.ptr, fx.cabs_d), cabs_t(ctx.ptr, fx.cabs_t);
  ScopedSystem aux(ctx.ptr, fx.aux_corr), jk(ctx.ptr, fx.aux_jk);

  const auto s_lo = make_c_basis_slot(obs_d.ptr, cabs_d.ptr, aux.ptr, jk.ptr, 2, 1.0);
  const auto s_hi = make_c_basis_slot(obs_t.ptr, cabs_t.ptr, aux.ptr, jk.ptr, 3, 1.1);
  const auto s_cv = make_c_additive_slot(obs_d.ptr, aux.ptr, jk.ptr, 1, 0);

  auto sm = make_c_smooth_opts();
  sm.flags = GENERATIVEQC_F12_SMOOTH_DLPNO_ENABLED |
             GENERATIVEQC_F12_SMOOTH_DLPNO_USE_PAIR_LOCAL_F12 |
             GENERATIVEQC_F12_SMOOTH_DLPNO_ENABLE_PAIR_SCREENING |
             GENERATIVEQC_F12_SMOOTH_DLPNO_ENABLE_PAO_DOMAIN |
             GENERATIVEQC_F12_SMOOTH_DLPNO_ENABLE_LOCAL_FITTING |
             GENERATIVEQC_F12_SMOOTH_DLPNO_ENABLE_LOCAL_CABS |
             GENERATIVEQC_F12_SMOOTH_DLPNO_ENABLE_MP2_PNO;
  if (with_delta_cv) sm.flags |= GENERATIVEQC_F12_SMOOTH_DLPNO_USE_LOCAL_DELTA_CV;
  sm.pair_lo = 0.01;
  sm.pair_hi = 0.35;
  sm.pao_lo = 0.05;
  sm.pao_hi = 0.40;
  sm.fit_lo = 0.05;
  sm.fit_hi = 0.40;
  sm.fit_gamma = 1.0;
  sm.cabs_lo = 0.05;
  sm.cabs_hi = 0.40;
  sm.mp2_n_lo = 1.0e-7;
  sm.mp2_n_hi = 5.0e-5;
  sm.pno_n_lo = 1.0e-5;
  sm.pno_n_hi = 2.0e-3;

  auto req_c = make_c_request_v3();
  req_c.base.host_memory_budget_bytes = 2ULL << 30;
  req_c.base.device_memory_budget_bytes = 2ULL << 30;
  req_c.base.base.primary_slot = &s_lo;
  req_c.base.base.high_cardinal_slot = &s_hi;
  req_c.base.base.ccsd_slot = &s_lo;
  if (with_delta_cv) req_c.base.base.delta_cv_slot = &s_cv;
  req_c.base.base.triples_model = GENERATIVEQC_F12_TRIPLES_TPLUS;
  req_c.base.base.n_frozen_core = 1;
  req_c.base.base.flags = (compute_forces ? GENERATIVEQC_F12_FOCAL_COMPUTE_FORCES : 0u) |
                          (open_shell_nh2 ? GENERATIVEQC_F12_FOCAL_UNRESTRICTED : 0u);
  req_c.smooth_dlpno = &sm;

  // Build identical C++ request (single-normalized) for exact parity verification.
  const auto cpp_obs_d = normalize_for_cpp(fx.obs_d);
  const auto cpp_obs_t = normalize_for_cpp(fx.obs_t);
  const auto cpp_cabs_d = normalize_for_cpp(fx.cabs_d);
  const auto cpp_cabs_t = normalize_for_cpp(fx.cabs_t);
  const auto cpp_aux_corr = normalize_for_cpp(fx.aux_corr);
  const auto cpp_aux_jk = normalize_for_cpp(fx.aux_jk);
  F12FocalRequest cpp_req{};
  cpp_req.primary_slot = F12BasisSlot{cpp_obs_d, cpp_cabs_d, cpp_aux_corr, cpp_aux_jk, 2, 1.0};
  cpp_req.high_cardinal_slot =
      F12BasisSlot{cpp_obs_t, cpp_cabs_t, cpp_aux_corr, cpp_aux_jk, 3, 1.1};
  cpp_req.ccsd_slot = cpp_req.primary_slot;
  if (with_delta_cv) {
    F12AdditiveSlot cv{};
    cv.obs_system = cpp_obs_d;
    cv.df_aux_system = cpp_aux_corr;
    cv.df_jk_aux_system = cpp_aux_jk;
    cv.options.n_frozen_valence = 1;
    cv.options.n_frozen_cv = 0;
    cpp_req.delta_cv_slot = cv;
  }
  cpp_req.triples_model = F12TriplesModel::TPlus;
  cpp_req.n_frozen_core = 1;
  cpp_req.compute_forces = compute_forces;
  cpp_req.unrestricted = open_shell_nh2;
  cpp_req.host_memory_budget_bytes = 2ULL << 30;
  cpp_req.device_memory_budget_bytes = 2ULL << 30;
  cpp_req.smooth_dlpno.enabled = true;
  cpp_req.smooth_dlpno.use_pair_local_f12 = true;
  cpp_req.smooth_dlpno.enable_pair_screening = true;
  cpp_req.smooth_dlpno.pair_lo = 0.01;
  cpp_req.smooth_dlpno.pair_hi = 0.35;
  cpp_req.smooth_dlpno.enable_pao_domain = true;
  cpp_req.smooth_dlpno.pao_lo = 0.05;
  cpp_req.smooth_dlpno.pao_hi = 0.40;
  cpp_req.smooth_dlpno.enable_local_fitting = true;
  cpp_req.smooth_dlpno.fit_lo = 0.05;
  cpp_req.smooth_dlpno.fit_hi = 0.40;
  cpp_req.smooth_dlpno.fit_gamma = 1.0;
  cpp_req.smooth_dlpno.enable_local_cabs = true;
  cpp_req.smooth_dlpno.cabs_lo = 0.05;
  cpp_req.smooth_dlpno.cabs_hi = 0.40;
  cpp_req.smooth_dlpno.enable_mp2_pno = true;
  cpp_req.smooth_dlpno.mp2_n_lo = 1.0e-7;
  cpp_req.smooth_dlpno.mp2_n_hi = 5.0e-5;
  cpp_req.smooth_dlpno.pno_n_lo = 1.0e-5;
  cpp_req.smooth_dlpno.pno_n_hi = 2.0e-3;
  cpp_req.smooth_dlpno.use_local_delta_cv = with_delta_cv;

  const std::size_t max_comp = 10;
  std::vector<generativeqc_f12_focal_component_v1> c_comps(max_comp);
  std::vector<double> c_tot_f(compute_forces ? 9 : 0, 0.0);
  std::vector<double> c_comp_f(compute_forces ? (max_comp * 9) : 0, 0.0);
  auto out_c = make_c_result_v1();
  ScopedReport rep;

  const auto st = generativeqc_f12_focal_execute_v3(
      ctx.ptr, &req_c, &out_c, max_comp, c_comps.data(), compute_forces ? 9 : 0,
      compute_forces ? c_tot_f.data() : nullptr, compute_forces ? c_comp_f.data() : nullptr,
      &rep.ptr);
  require(st == GENERATIVEQC_STATUS_SUCCESS && rep.ptr != nullptr,
          std::string(label) + ": execute_v3 failed: " + generativeqc_context_last_error(ctx.ptr));

  F12FocalResult cpp_res{};
  if (use_cuda) {
#if GENERATIVEQC_HAS_CUDA
    cpp_res = execute_f12_focal_cuda_device(cpp_req, 0);
#endif
  } else {
    cpp_res = execute_f12_focal_cpu(cpp_req);
  }

  require_near(out_c.total_energy, cpp_res.total_energy, 1.0e-13, std::string(label) + " E_tot");
  require_near(out_c.hf_cabs_energy, cpp_res.hf_cabs_energy, 1.0e-13,
               std::string(label) + " E_hf_cabs");
  require_near(out_c.mp2_f12_corr_energy, cpp_res.mp2_f12_corr_energy, 1.0e-13,
               std::string(label) + " E_mp2_f12");
  require_near(out_c.delta_ccsd_f12b_energy, cpp_res.delta_ccsd_f12b_energy, 1.0e-13,
               std::string(label) + " E_dCC");
  require_near(out_c.triples_energy, cpp_res.triples_energy, 1.0e-13,
               std::string(label) + " E_triples");
  require_near(out_c.delta_cv_energy, cpp_res.delta_cv_energy, 1.0e-13,
               std::string(label) + " E_dCV");
  require(out_c.component_count == cpp_res.components.size(),
          std::string(label) + ": component_count mismatch");
  require(out_c.is_unrestricted == (open_shell_nh2 ? 1u : 0u),
          std::string(label) + ": is_unrestricted mismatch");
  require(out_c.backends.overall_backend == cpp_res.execution_backends.overall_backend &&
              out_c.backends.energy_backend == cpp_res.execution_backends.energy_backend,
          std::string(label) + ": execution_backends mismatch");

  for (std::size_t k = 0; k < out_c.component_count; ++k) {
    require(std::string(c_comps[k].name) == cpp_res.components[k].name,
            std::string(label) + ": component name mismatch");
    require_near(c_comps[k].weight, cpp_res.components[k].weight, 1.0e-14,
                 std::string(label) + " comp weight");
    require_near(c_comps[k].energy, cpp_res.components[k].energy, 1.0e-13,
                 std::string(label) + " comp energy");
    require(c_comps[k].cardinal == cpp_res.components[k].cardinal &&
                c_comps[k].n_obs_ao == cpp_res.components[k].n_obs_ao,
            std::string(label) + ": component cardinal/n_obs_ao mismatch");
  }
  double dF = 0.0;
  if (compute_forces) {
    dF = max_abs_diff(c_tot_f, cpp_res.total_forces);
    require(dF < 1.0e-13, std::string(label) + ": total_forces parity mismatch");
    for (std::size_t k = 0; k < out_c.component_count; ++k) {
      std::vector<double> cf(c_comp_f.begin() + static_cast<std::ptrdiff_t>(k * 9),
                             c_comp_f.begin() + static_cast<std::ptrdiff_t>((k + 1) * 9));
      require(max_abs_diff(cf, cpp_res.components[k].forces) < 1.0e-13,
              std::string(label) + ": component_forces parity mismatch");
    }
  }

  // Verify full generativeqc_f12_focal_report_v1 diagnostics!
  generativeqc_f12_focal_report_summary_v1 sum{};
  sum.struct_size = sizeof(sum);
  sum.abi_version = GENERATIVEQC_ABI_VERSION;
  require(
      generativeqc_f12_focal_report_get_summary_v1(rep.ptr, &sum) == GENERATIVEQC_STATUS_SUCCESS,
      std::string(label) + ": get_summary_v1 failed");
  require(sum.sanity_passed == (cpp_res.sanity_report.passed ? 1u : 0u),
          std::string(label) + ": sanity_passed mismatch");
  require(sum.n_valence_electrons > 0 && sum.check_status_count > 0,
          std::string(label) + ": expected populated sanity ledger");
  require(sum.effective_triples_model == GENERATIVEQC_F12_EFFECTIVE_TRIPLES_TPLUS_F12_COUPLED,
          std::string(label) + ": expected TPLUS_F12_COUPLED");
  require(sum.tplus_alpha_count > 0, std::string(label) + ": expected alpha (T+) arrays");
  if (open_shell_nh2) {
    require(sum.has_spin_resolved_homo == 1u && sum.tplus_beta_count > 0 && sum.slot_count >= 2,
            std::string(label) + ": expected UHF HOMO, beta (T+), and >=2 slot reports");
  }

  // Read sanity check status ledger entry 0.
  generativeqc_f12_sanity_check_status_v1 chk{};
  chk.struct_size = sizeof(chk);
  chk.abi_version = GENERATIVEQC_ABI_VERSION;
  require(generativeqc_f12_focal_report_get_check_status_v1(rep.ptr, 0, &chk) ==
                  GENERATIVEQC_STATUS_SUCCESS &&
              chk.check_name != nullptr,
          std::string(label) + ": get_check_status_v1 failed");

  // Read upper-cardinal slot warm-start & frozen indices when slot_count >= 2.
  if (sum.slot_count >= 2) {
    generativeqc_f12_focal_slot_report_v1 sl{};
    sl.struct_size = sizeof(sl);
    sl.abi_version = GENERATIVEQC_ABI_VERSION;
    require(
        generativeqc_f12_focal_report_get_slot_v1(rep.ptr, 1, &sl) == GENERATIVEQC_STATUS_SUCCESS,
        std::string(label) + ": get_slot_v1(1) failed");
    require(sl.warm_started == 1u && sl.projection_min_singular_value > 0.5,
            std::string(label) + ": expected warm-started upper cardinal slot");
    if (open_shell_nh2) {
      require(sl.projection_min_singular_value_beta > 0.5,
              std::string(label) + ": expected UHF beta projection singular value > 0.5");
    }
    uint64_t frz_idx[4] = {};
    size_t frz_cnt = 0;
    require(generativeqc_f12_focal_report_get_slot_frozen_indices_v1(
                rep.ptr, 0, 0, 4, frz_idx, &frz_cnt) == GENERATIVEQC_STATUS_SUCCESS &&
                frz_cnt == 1 && frz_idx[0] == 0,
            std::string(label) + ": expected frozen index {0}");
  }

  // Read per-orbital (T+) vectors.
  std::vector<double> m_a(sum.tplus_alpha_count, 0.0), f_a(sum.tplus_alpha_count, 0.0),
      t_a(sum.tplus_alpha_count, 0.0), q_a(sum.tplus_alpha_count, 0.0);
  size_t cnt_a = 0;
  require(generativeqc_f12_focal_report_get_tplus_orbitals_v1(
              rep.ptr, 0, sum.tplus_alpha_count, m_a.data(), f_a.data(), t_a.data(), q_a.data(),
              &cnt_a) == GENERATIVEQC_STATUS_SUCCESS &&
              cnt_a == sum.tplus_alpha_count,
          std::string(label) + ": get_tplus_orbitals_v1(alpha) failed");
  if (open_shell_nh2) {
    std::vector<double> m_b(sum.tplus_beta_count, 0.0), f_b(sum.tplus_beta_count, 0.0),
        t_b(sum.tplus_beta_count, 0.0), q_b(sum.tplus_beta_count, 0.0);
    size_t cnt_b = 0;
    require(generativeqc_f12_focal_report_get_tplus_orbitals_v1(
                rep.ptr, 1, sum.tplus_beta_count, m_b.data(), f_b.data(), t_b.data(), q_b.data(),
                &cnt_b) == GENERATIVEQC_STATUS_SUCCESS &&
                cnt_b == sum.tplus_beta_count,
            std::string(label) + ": get_tplus_orbitals_v1(beta) failed");
  }

  // Read Smooth DLPNO report telemetry.
  generativeqc_f12_focal_smooth_dlpno_report_v1 sm_rep{};
  sm_rep.struct_size = sizeof(sm_rep);
  sm_rep.abi_version = GENERATIVEQC_ABI_VERSION;
  require(generativeqc_f12_focal_report_get_smooth_dlpno_v1(rep.ptr, &sm_rep) ==
              GENERATIVEQC_STATUS_SUCCESS,
          std::string(label) + ": get_smooth_dlpno_v1 failed");
  require(sm_rep.used_smooth_dlpno == 1u && sm_rep.is_pair_local_f12 == 1u &&
              sm_rep.used_local_delta_cv == (with_delta_cv ? 1u : 0u) &&
              sm_rep.pao_domain_active == 1u && sm_rep.mp2_pno_active == 1u &&
              sm_rep.cc_pno_active == 1u && std::strlen(sm_rep.method_identity) > 0 &&
              std::strlen(sm_rep.low_order_model_identity) > 0 && sm_rep.correlation_work > 0,
          std::string(label) + ": Smooth DLPNO report provenance mismatch");
  if (use_cuda) {
    require(out_c.backends.energy_backend == GENERATIVEQC_BACKEND_CUDA ||
                out_c.backends.energy_backend == GENERATIVEQC_BACKEND_HYBRID_CUDA,
            std::string(label) + ": expected CUDA or HYBRID_CUDA energy_backend");
    require(sm_rep.cuda_forward_batches > 0,
            std::string(label) + ": expected positive cuda_forward_batches");
    if (compute_forces) {
      require(sm_rep.cuda_reverse_batches > 0,
              std::string(label) + ": expected positive cuda_reverse_batches");
    }
  }

  std::cout << "  PASS [" << label << "]: E_tot=" << std::fixed << std::setprecision(8)
            << out_c.total_energy << std::scientific << std::setprecision(2)
            << " |dE|=" << std::abs(out_c.total_energy - cpp_res.total_energy) << " max|dF|=" << dF
            << " method=" << sm_rep.method_identity
            << " gpu_batches=" << sm_rep.cuda_forward_batches << "/" << sm_rep.cuda_reverse_batches
            << "\n";
}

}  // namespace

int main(int argc, char** argv) {
  bool cpu_only = false;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--cpu-only") == 0) cpu_only = true;
  }
  try {
    test_v1_v2_backward_compat_and_v3_canonical();
    test_validation_and_fail_closed_contracts();

    std::cout << "[Test 3] RHF Smooth DLPNO focal C ABI v3 vs C++ on CPU (E-only & E+F)...\n";
    run_parity_case("CPU-RHF-Eonly", false, false, false, true);
    run_parity_case("CPU-RHF-E+F", false, false, true, true);

    std::cout << "[Test 4] UHF Smooth DLPNO focal C ABI v3 vs C++ on CPU (E-only & E+F)...\n";
    run_parity_case("CPU-UHF-Eonly", true, false, false, false);
    run_parity_case("CPU-UHF-E+F", true, false, true, false);

#if GENERATIVEQC_HAS_CUDA
    int dev_count = 0;
    if (!cpu_only && cudaGetDeviceCount(&dev_count) == cudaSuccess && dev_count > 0) {
      std::cout << "[Test 5] Live CUDA Smooth DLPNO focal C ABI v3 vs C++ (RHF & UHF)...\n";
      run_parity_case("CUDA-RHF-Eonly", false, true, false, true);
      run_parity_case("CUDA-RHF-E+F", false, true, true, true);
      run_parity_case("CUDA-UHF-Eonly", true, true, false, false);
      run_parity_case("CUDA-UHF-E+F", true, true, true, false);
    } else {
      std::cout << "[Test 5] Skipping CUDA C ABI v3 check (no CUDA device visible).\n";
    }
#endif

    std::cout << "ALL test_f12_3621_smooth_dlpno_c_abi checks PASSED.\n";
    return 0;
  } catch (const std::exception& ex) {
    std::cerr << "FAILED: " << ex.what() << "\n";
    return 1;
  }
}
