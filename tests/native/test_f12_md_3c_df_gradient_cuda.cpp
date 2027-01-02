#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/types.hpp"
#include "integrals/df_f12_cuda.hpp"
#include "integrals/f12_geminal.hpp"
#include "integrals/s_integrals.hpp"
#include "molecule/basis.hpp"

namespace {

using namespace generativeqc;

void require(bool cond, const std::string& msg) {
  if (!cond) throw std::runtime_error("FAIL: " + msg);
}

double max_abs_diff(const std::vector<double>& a, const std::vector<double>& b) {
  require(a.size() == b.size(), "vector size mismatch");
  double mx = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    require(std::isfinite(a[i]) && std::isfinite(b[i]), "non-finite value in comparison");
    const double d = std::abs(a[i] - b[i]);
    require(std::isfinite(d), "non-finite diff");
    mx = std::max(mx, d);
  }
  return mx;
}

struct ScopedEnvVar {
  std::string name;
  std::string old_val;
  bool had_old{false};
  ScopedEnvVar(const char* n, const char* v) : name(n) {
    if (const char* cur = std::getenv(n); cur != nullptr) {
      had_old = true;
      old_val = cur;
    }
#ifdef _WIN32
    _putenv_s(n, v);
#else
    ::setenv(n, v, 1);
#endif
  }
  ~ScopedEnvVar() {
#ifdef _WIN32
    _putenv_s(name.c_str(), had_old ? old_val.c_str() : "");
#else
    if (had_old) {
      ::setenv(name.c_str(), old_val.c_str(), 1);
    } else {
      ::unsetenv(name.c_str());
    }
#endif
  }
};

core::Shell make_shell(std::uint32_t atom_index, std::uint32_t l,
                       std::initializer_list<std::pair<double, double>> prims) {
  core::Shell sh{};
  sh.atom_index = atom_index;
  sh.angular_momentum = l;
  for (const auto& [e, c] : prims) {
    sh.primitives.push_back(core::Primitive{e, c});
  }
  return sh;
}

void build_l6_systems(core::BasisRepresentation repr, core::System& orb_sys,
                      core::System& aux_sys) {
  orb_sys = {};
  orb_sys.basis_representation = repr;
  orb_sys.atoms = {
      core::Atom{8, {0.0, 0.0, 0.0}},
      core::Atom{1, {0.0, 1.43, 1.11}},
      core::Atom{1, {0.0, -1.43, 1.11}},
  };
  orb_sys.shells.push_back(make_shell(0, 0, {{18.5, 0.4}, {2.7, 0.6}}));
  orb_sys.shells.push_back(make_shell(0, 1, {{4.2, 0.55}, {0.95, 0.45}}));
  orb_sys.shells.push_back(make_shell(0, 2, {{1.8, 1.0}}));
  orb_sys.shells.push_back(make_shell(0, 3, {{1.35, 1.0}}));
  orb_sys.shells.push_back(make_shell(0, 4, {{1.15, 1.0}}));
  orb_sys.shells.push_back(make_shell(1, 0, {{3.4, 0.5}, {0.62, 0.5}}));
  orb_sys.shells.push_back(make_shell(1, 1, {{1.1, 1.0}}));
  orb_sys.shells.push_back(make_shell(2, 2, {{0.85, 1.0}}));

  aux_sys = {};
  aux_sys.basis_representation = repr;
  aux_sys.atoms = orb_sys.atoms;
  aux_sys.shells.push_back(make_shell(0, 0, {{12.0, 1.0}}));
  aux_sys.shells.push_back(make_shell(0, 1, {{5.1, 1.0}}));
  aux_sys.shells.push_back(make_shell(0, 2, {{2.6, 1.0}}));
  aux_sys.shells.push_back(make_shell(0, 3, {{2.0, 1.0}}));
  aux_sys.shells.push_back(make_shell(0, 4, {{1.7, 1.0}}));
  aux_sys.shells.push_back(make_shell(0, 5, {{1.5, 1.0}}));
  aux_sys.shells.push_back(make_shell(0, 6, {{1.3, 1.0}}));
  aux_sys.shells.push_back(make_shell(1, 0, {{4.5, 1.0}}));
  aux_sys.shells.push_back(make_shell(1, 2, {{1.4, 1.0}}));
  aux_sys.shells.push_back(make_shell(2, 1, {{1.9, 1.0}}));
  aux_sys.shells.push_back(make_shell(2, 3, {{1.1, 1.0}}));

  std::string detail;
  require(molecule::validate_and_normalize(orb_sys, detail, 6) == GENERATIVEQC_STATUS_SUCCESS,
          "validate orb_sys: " + detail);
  require(molecule::validate_and_normalize(aux_sys, detail, 6) == GENERATIVEQC_STATUS_SUCCESS,
          "validate aux_sys: " + detail);
  require(integrals::supports_df_i_cuda(orb_sys, aux_sys), "supports_df_i_cuda(l<=6)");
}

void test_l6_md_weighted_derivatives_and_slabbing() {
  integrals::FittedSlater fit{};
  require(integrals::make_fitted_slater(
              1.0, integrals::SlaterFitNormalization::negative_exponential_over_beta, fit),
          "make_fitted_slater");

  const std::array<integrals::GeminalProduct, 4> ops = {
      integrals::GeminalProduct::factor,
      integrals::GeminalProduct::factor_over_distance,
      integrals::GeminalProduct::product,
      integrals::GeminalProduct::gradient_product,
  };

  for (core::BasisRepresentation repr : {core::kSphericalBasis, core::kCartesianBasis}) {
    core::System orb_sys, aux_sys;
    build_l6_systems(repr, orb_sys, aux_sys);
    const std::size_t nbf = molecule::ao_count(orb_sys);
    const std::size_t naux = molecule::ao_count(aux_sys);

    std::vector<double> mw(naux * naux, 0.0);
    std::vector<double> tw(nbf * nbf * naux, 0.0);
    for (std::size_t k = 0; k < mw.size(); ++k)
      mw[k] = std::sin(0.19 * static_cast<double>(k + 1)) * 0.1;
    for (std::size_t k = 0; k < tw.size(); ++k)
      tw[k] = std::cos(0.13 * static_cast<double>(k + 1)) * 0.05;

    const auto g_coul_cpu =
        integrals::contract_weighted_density_fitting_derivative(orb_sys, aux_sys, mw, tw);
    const auto g_coul_gpu =
        integrals::contract_weighted_density_fitting_derivative_cuda(0, orb_sys, aux_sys, mw, tw);
    const double err_c = max_abs_diff(g_coul_gpu, g_coul_cpu);
    require(err_c < 1.0e-10, "l<=6 Coulomb weighted deriv parity err=" + std::to_string(err_c));

    // Force multi-slab streaming under a valid per-shell budget (Sph: 1.3 MB, Cart: 3.2 MB,
    // fitting the largest l=6 shell while splitting the 11 aux shells across >= 4 slabs).
    const char* valid_multi_slab_budget = (repr == core::kSphericalBasis) ? "1300000" : "3200000";
    {
      ScopedEnvVar tight_slab("GQC_DF_3C_MAX_SLAB_BYTES", valid_multi_slab_budget);
      const auto g_coul_slab =
          integrals::contract_weighted_density_fitting_derivative_cuda(0, orb_sys, aux_sys, mw, tw);
      const double err_slab = max_abs_diff(g_coul_slab, g_coul_gpu);
      require(err_slab < 1.0e-13,
              "Coulomb multi-slab vs unslabbed err=" + std::to_string(err_slab));
    }

    for (int op_i = 0; op_i < 4; ++op_i) {
      const auto g_f12_cpu = integrals::contract_weighted_f12_density_fitting_derivative(
          orb_sys, aux_sys, ops[op_i], fit, fit, mw, tw);
      const auto g_f12_gpu = integrals::contract_weighted_f12_density_fitting_derivative_cuda(
          0, orb_sys, aux_sys, ops[op_i], fit, mw, tw);
      const double err_f = max_abs_diff(g_f12_gpu, g_f12_cpu);
      require(err_f < 1.0e-10,
              "l<=6 F12 op=" + std::to_string(op_i) + " deriv err=" + std::to_string(err_f));
      if (repr == core::kSphericalBasis && op_i == 3) {
        ScopedEnvVar tight_slab("GQC_DF_3C_MAX_SLAB_BYTES", valid_multi_slab_budget);
        const auto g_f12_slab = integrals::contract_weighted_f12_density_fitting_derivative_cuda(
            0, orb_sys, aux_sys, ops[op_i], fit, mw, tw);
        const double err_fslab = max_abs_diff(g_f12_slab, g_f12_gpu);
        require(err_fslab < 1.0e-13,
                "F12 grad_prod multi-slab vs unslabbed err=" + std::to_string(err_fslab));
      }
    }

    // Verify Forward path right after Derivative path under the same tight budget
    // (ensuring retained derivative task buffers are released and never blow the budget).
    {
      ScopedEnvVar tight_slab("GQC_DF_3C_MAX_SLAB_BYTES", valid_multi_slab_budget);
      const auto fwd_tight =
          integrals::build_density_fitting_integrals_cuda(0, orb_sys, aux_sys, false, true);
      const auto fwd_cpu = integrals::build_density_fitting_integrals(orb_sys, aux_sys, false, 0.0);
      require(max_abs_diff(fwd_tight.three_center, fwd_cpu.three_center) < 1.0e-11,
              "Forward after Derivative tight-budget parity");
    }

    // Adversarial budget test: 65536 B is smaller than even a single auxiliary shell; must fail
    // closed.
    {
      ScopedEnvVar impossible_slab("GQC_DF_3C_MAX_SLAB_BYTES", "65536");
      bool threw_coul = false;
      try {
        (void)integrals::contract_weighted_density_fitting_derivative_cuda(0, orb_sys, aux_sys, {},
                                                                           tw);
      } catch (const std::runtime_error&) {
        threw_coul = true;
      }
      require(threw_coul,
              "expected fail-closed throw when single aux shell exceeds 65536 B budget");

      bool threw_fwd = false;
      try {
        (void)integrals::build_density_fitting_integrals_cuda(0, orb_sys, aux_sys, false, true);
      } catch (const std::runtime_error&) {
        threw_fwd = true;
      }
      require(threw_fwd, "expected fail-closed throw on Forward when single shell exceeds 65536 B");

      // Leading-whitespace negative and zero budgets must be rejected (never wrapped to
      // UINT64_MAX).
      for (const char* bad_env : {" -1", "-1", "0", " 1048576", "100abc"}) {
        ScopedEnvVar malformed("GQC_DF_3C_MAX_SLAB_BYTES", bad_env);
        bool threw_inv = false;
        try {
          (void)integrals::contract_weighted_density_fitting_derivative_cuda(0, orb_sys, aux_sys,
                                                                             {}, tw);
        } catch (const std::invalid_argument&) {
          threw_inv = true;
        }
        require(threw_inv, std::string("expected invalid_argument for GQC_DF_3C_MAX_SLAB_BYTES='") +
                               bad_env + "'");
      }
    }
  }
  std::cout << "[PASS] l<=6 Coulomb & 4-op F12 MD weighted derivs (sph & cart + valid multi-slab + "
               "fail-closed budgets)\n";

  // Static+dynamic shmem boundary regression: (la=5, lb=5 | lc=3) has 48,960 B dynamic + static
  // exceeding 49,152 B default 48 KiB block limit; ensure_md_dyn_shmem must opt in via attributes.
  {
    core::System h_orb{};
    h_orb.basis_representation = core::kSphericalBasis;
    h_orb.atoms = {core::Atom{8, {0.0, 0.0, 0.0}}, core::Atom{1, {0.0, 1.43, 1.11}}};
    h_orb.shells.push_back(make_shell(0, 5, {{0.85, 1.0}}));
    h_orb.shells.push_back(make_shell(1, 5, {{0.70, 1.0}}));
    core::System f_aux{};
    f_aux.basis_representation = core::kSphericalBasis;
    f_aux.atoms = h_orb.atoms;
    f_aux.shells.push_back(make_shell(0, 3, {{1.10, 1.0}}));
    f_aux.shells.push_back(make_shell(1, 3, {{0.95, 1.0}}));
    std::string detail;
    require(molecule::validate_and_normalize(h_orb, detail, 6) == GENERATIVEQC_STATUS_SUCCESS,
            "validate h_orb: " + detail);
    require(molecule::validate_and_normalize(f_aux, detail, 6) == GENERATIVEQC_STATUS_SUCCESS,
            "validate f_aux: " + detail);
    const std::size_t nh = molecule::ao_count(h_orb);
    const std::size_t nf = molecule::ao_count(f_aux);
    std::vector<double> zero_mw(nf * nf, 0.0);
    std::vector<double> tw(nh * nh * nf, 0.0);
    for (std::size_t k = 0; k < tw.size(); ++k) tw[k] = std::sin(0.11 * static_cast<double>(k + 1));

    const auto g_coul_gpu =
        integrals::contract_weighted_density_fitting_derivative_cuda(0, h_orb, f_aux, {}, tw);
    const auto g_coul_cpu =
        integrals::contract_weighted_density_fitting_derivative(h_orb, f_aux, zero_mw, tw);
    require(max_abs_diff(g_coul_gpu, g_coul_cpu) < 1.0e-10,
            "(5,5|3) Coulomb 3c weighted deriv shmem boundary parity");
    const auto g_f12_gpu = integrals::contract_weighted_f12_density_fitting_derivative_cuda(
        0, h_orb, f_aux, integrals::GeminalProduct::factor, fit, {}, tw);
    const auto g_f12_cpu = integrals::contract_weighted_f12_density_fitting_derivative(
        h_orb, f_aux, integrals::GeminalProduct::factor, fit, fit, zero_mw, tw);
    require(max_abs_diff(g_f12_gpu, g_f12_cpu) < 1.0e-10,
            "(5,5|3) F12 3c weighted deriv shmem boundary parity");
    std::cout << "[PASS] (5,5|3) 48.96 KiB dynamic+static shmem boundary 3c deriv parity\n";
  }

  // High-L off-center MD DD R-table parity: (5,5|6) at pc=2.5 a0 (M=17, T~8..42).
  {
    core::System hl_orb{};
    hl_orb.basis_representation = core::kSphericalBasis;
    hl_orb.atoms = {core::Atom{6, {0.0, 0.0, 0.0}}, core::Atom{7, {0.0, 0.0, 2.5}}};
    hl_orb.shells.push_back(make_shell(0, 5, {{1.2, 0.6}, {4.5, 0.4}}));
    hl_orb.shells.push_back(make_shell(1, 5, {{1.5, 1.0}}));
    core::System hl_aux{};
    hl_aux.basis_representation = core::kSphericalBasis;
    hl_aux.atoms = hl_orb.atoms;
    hl_aux.shells.push_back(make_shell(0, 6, {{1.8, 1.0}}));
    hl_aux.shells.push_back(make_shell(1, 6, {{6.5, 1.0}}));
    std::string detail;
    require(molecule::validate_and_normalize(hl_orb, detail, 6) == GENERATIVEQC_STATUS_SUCCESS,
            "validate hl_orb: " + detail);
    require(molecule::validate_and_normalize(hl_aux, detail, 6) == GENERATIVEQC_STATUS_SUCCESS,
            "validate hl_aux: " + detail);
    const std::size_t no = molecule::ao_count(hl_orb), na = molecule::ao_count(hl_aux);
    std::vector<double> mw(na * na, 0.0), tw(no * no * na, 0.0);
    for (std::size_t k = 0; k < mw.size(); ++k) mw[k] = std::sin(0.13 * static_cast<double>(k + 1));
    for (std::size_t k = 0; k < tw.size(); ++k) tw[k] = std::cos(0.07 * static_cast<double>(k + 1));

    const auto gc_gpu =
        integrals::contract_weighted_density_fitting_derivative_cuda(0, hl_orb, hl_aux, mw, tw);
    const auto gc_cpu =
        integrals::contract_weighted_density_fitting_derivative(hl_orb, hl_aux, mw, tw);
    const double err_gc = max_abs_diff(gc_gpu, gc_cpu);
    require(err_gc < 1.0e-10, "(5,5|6) Coulomb deriv DD R-table err=" + std::to_string(err_gc));

    double worst_f12 = 0.0;
    for (int op_i = 0; op_i < 4; ++op_i) {
      const auto gf_gpu = integrals::contract_weighted_f12_density_fitting_derivative_cuda(
          0, hl_orb, hl_aux, ops[op_i], fit, mw, tw);
      const auto gf_cpu = integrals::contract_weighted_f12_density_fitting_derivative(
          hl_orb, hl_aux, ops[op_i], fit, fit, mw, tw);
      const double ef = max_abs_diff(gf_gpu, gf_cpu);
      require(ef < 1.0e-10, "(5,5|6) F12 op=" + std::to_string(op_i) +
                                " deriv DD R-table err=" + std::to_string(ef));
      worst_f12 = std::max(worst_f12, ef);
    }
    std::cout << "[PASS] (5,5|6) off-center pc=2.5 DD R-table deriv parity: coul=" << err_gc
              << " f12_max=" << worst_f12 << "\n";

    // Adversarial: negative Slater exponent z < 0 with rho + z > 0 must fail closed on DD path.
    integrals::FittedSlater neg_fit = fit;
    neg_fit.exponent[0] = -0.1;
    for (int op_i = 0; op_i < 4; ++op_i) {
      bool threw_dd_neg = false;
      try {
        (void)integrals::contract_weighted_f12_density_fitting_derivative_cuda(
            0, hl_orb, hl_aux, ops[op_i], neg_fit, mw, tw);
      } catch (const std::exception&) {
        threw_dd_neg = true;
      }
      require(threw_dd_neg,
              "expected fail-closed throw on negative Slater exponent z<0 in DD path op=" +
                  std::to_string(op_i));
    }
    std::cout << "[PASS] negative Slater exponent z<0 (rho+z>0) rejected fail-closed on DD path\n";
  }

  // Fail-closed non-finite weight rejection (NaN and +Inf must throw, including on same-atom
  // single-atom systems where all 2c/3c tasks have aa == ab == ac).
  {
    core::System orb_sys, aux_sys;
    build_l6_systems(core::kSphericalBasis, orb_sys, aux_sys);
    const std::size_t nbf = molecule::ao_count(orb_sys);
    const std::size_t naux = molecule::ao_count(aux_sys);
    for (double bad :
         {std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity()}) {
      std::vector<double> bad_mw(naux * naux, 0.0);
      bad_mw[0] = bad;
      bool threw_m = false;
      try {
        (void)integrals::contract_weighted_density_fitting_derivative_cuda(0, orb_sys, aux_sys,
                                                                           bad_mw, {});
      } catch (const std::exception&) {
        threw_m = true;
      }
      require(threw_m, "expected fail-closed throw on non-finite metric weight");

      std::vector<double> bad_tw(nbf * nbf * naux, 0.0);
      bad_tw[0] = bad;
      bool threw_t = false;
      try {
        (void)integrals::contract_weighted_f12_density_fitting_derivative_cuda(
            0, orb_sys, aux_sys, integrals::GeminalProduct::gradient_product, fit, {}, bad_tw);
      } catch (const std::exception&) {
        threw_t = true;
      }
      require(threw_t, "expected fail-closed throw on non-finite 3c weight");
    }

    // Negative Slater exponent z < 0 (rho + z > 0) must also fail closed on low-L FP64 path.
    integrals::FittedSlater neg_fit = fit;
    neg_fit.exponent[0] = -0.1;
    std::vector<double> nz_mw(naux * naux, 0.1), nz_tw(nbf * nbf * naux, 0.1);
    for (int op_i = 0; op_i < 4; ++op_i) {
      bool threw_fp64_neg = false;
      try {
        (void)integrals::contract_weighted_f12_density_fitting_derivative_cuda(
            0, orb_sys, aux_sys, ops[op_i], neg_fit, nz_mw, nz_tw);
      } catch (const std::exception&) {
        threw_fp64_neg = true;
      }
      require(threw_fp64_neg,
              "expected fail-closed throw on negative Slater exponent z<0 in FP64 path op=" +
                  std::to_string(op_i));
    }

    // Single-atom system: every 2c (aa==ac) and 3c (aa==ab==ac) task is same-atom;
    // injecting NaN/+Inf weights must still fail closed rather than silently returning 0.
    core::System sa_orb{}, sa_aux{};
    sa_orb.basis_representation = core::kSphericalBasis;
    sa_orb.atoms = {core::Atom{8, {0.0, 0.0, 0.0}}};
    sa_orb.shells.push_back(make_shell(0, 0, {{2.5, 1.0}}));
    sa_orb.shells.push_back(make_shell(0, 1, {{1.2, 1.0}}));
    sa_aux.basis_representation = core::kSphericalBasis;
    sa_aux.atoms = sa_orb.atoms;
    sa_aux.shells.push_back(make_shell(0, 0, {{3.0, 1.0}}));
    sa_aux.shells.push_back(make_shell(0, 2, {{1.5, 1.0}}));
    std::string detail;
    require(molecule::validate_and_normalize(sa_orb, detail, 6) == GENERATIVEQC_STATUS_SUCCESS,
            "validate sa_orb: " + detail);
    require(molecule::validate_and_normalize(sa_aux, detail, 6) == GENERATIVEQC_STATUS_SUCCESS,
            "validate sa_aux: " + detail);
    const std::size_t snb = molecule::ao_count(sa_orb), sna = molecule::ao_count(sa_aux);
    for (double bad :
         {std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity()}) {
      std::vector<double> smw(sna * sna, 0.0), stw(snb * snb * sna, 0.0);
      smw[0] = bad;
      stw[0] = bad;
      bool threw_sm = false, threw_st = false;
      try {
        (void)integrals::contract_weighted_density_fitting_derivative_cuda(0, sa_orb, sa_aux, smw,
                                                                           {});
      } catch (const std::exception&) {
        threw_sm = true;
      }
      try {
        (void)integrals::contract_weighted_f12_density_fitting_derivative_cuda(
            0, sa_orb, sa_aux, integrals::GeminalProduct::factor, fit, {}, stw);
      } catch (const std::exception&) {
        threw_st = true;
      }
      require(threw_sm && threw_st,
              "expected fail-closed throw on same-atom non-finite metric/3c weight");
    }
    std::cout
        << "[PASS] fail-closed non-finite (incl. same-atom) & negative-z rejection verified\n";
  }

  // Adversarial: direct center-B derivative (no -(dA+dC) cancellation). Because 3c pairs use
  // lower-triangle sa >= sb, place shell 0 (sb, kernel center B) at x=1 with beta=1e-18 and
  // shell 1 (sa, kernel center A) at x=0 with alpha=1, aux shell 2 (sc) at x=-1 with gamma=1.
  // With weight 1e25, |w*dBx| ~ 5.55e-6 while |dBx / dAx| ~ 7.87e-18 (where -(dA+dC) cancels to 0).
  {
    core::System cancel_orb{}, cancel_aux{};
    cancel_orb.basis_representation = core::kSphericalBasis;
    cancel_orb.atoms = {
        core::Atom{1, {1.0, 0.0, 0.0}},   // atom 0 -> shell 0 (sb, kernel center B, beta=1e-18)
        core::Atom{1, {0.0, 0.0, 0.0}},   // atom 1 -> shell 1 (sa, kernel center A, alpha=1)
        core::Atom{1, {-1.0, 0.0, 0.0}},  // atom 2 -> aux shell (sc, kernel center C, gamma=1)
    };
    cancel_orb.shells.push_back(make_shell(0, 0, {{1.0e-18, 1.0}}));
    cancel_orb.shells.push_back(make_shell(1, 0, {{1.0, 1.0}}));
    cancel_aux.basis_representation = core::kSphericalBasis;
    cancel_aux.atoms = cancel_orb.atoms;
    cancel_aux.shells.push_back(make_shell(2, 0, {{1.0, 1.0}}));
    std::string detail;
    require(molecule::validate_and_normalize(cancel_orb, detail, 6) == GENERATIVEQC_STATUS_SUCCESS,
            "validate cancel_orb: " + detail);
    require(molecule::validate_and_normalize(cancel_aux, detail, 6) == GENERATIVEQC_STATUS_SUCCESS,
            "validate cancel_aux: " + detail);
    constexpr double kPi = 3.14159265358979323846;
    constexpr double alpha = 1.0, beta = 1.0e-18, gamma = 1.0;
    constexpr double w_val = 1.0e25;
    std::vector<double> w3(4, 0.0);
    w3[2] = w_val;  // (sa=1, sb=0 | sc=0)
    const auto g_gpu = integrals::contract_weighted_density_fitting_derivative_cuda(
        0, cancel_orb, cancel_aux, {}, w3);
    for (double v : g_gpu) require(std::isfinite(v), "non-finite direct dB gradient");
    // Exact closed-form analytic d/dB_x for L2-normalized s-Gaussians at A=0, B=1, C=-1:
    const double ra = std::pow(2.0 * alpha / kPi, 0.75);
    const double rb = std::pow(2.0 * beta / kPi, 0.75);
    const double rc = std::pow(2.0 * gamma / kPi, 0.75);
    const double p = alpha + beta;
    const double rho = (p * gamma) / (p + gamma);
    const double pc_x = (beta / p) - (-1.0);
    const double T = rho * pc_x * pc_x;
    const double F0 = 0.5 * std::sqrt(kPi / T) * std::erf(std::sqrt(T));
    const double F1 = (F0 - std::exp(-T)) / (2.0 * T);
    const double scale = ra * rb * rc *
                         (2.0 * std::pow(kPi, 2.5) / (p * gamma * std::sqrt(p + gamma))) *
                         std::exp(-(alpha * beta / p));
    const double expected_dBx =
        w_val * scale *
        (2.0 * (alpha * beta / p) * (-1.0) * F0 - 2.0 * rho * pc_x * (beta / p) * F1);
    const double rel_err_dB = std::abs(g_gpu[0] - expected_dBx) / std::abs(expected_dBx);
    require(std::abs(g_gpu[0]) > 1.0e-6 && rel_err_dB < 1.0e-12,
            "direct dBx cancellation regression failed: got=" + std::to_string(g_gpu[0]) +
                " expected=" + std::to_string(expected_dBx) +
                " rel_err=" + std::to_string(rel_err_dB));
    std::cout << "[PASS] direct dB cancellation regression (beta=1e-18, w=1e25): dBx=" << g_gpu[0]
              << " rel_err=" << rel_err_dB << "\n";
  }

  // Adversarial: extreme high-exponent normalized 2c s-shells (alpha=gamma=1e132) where naive
  // inv_pref underflows to 0 while balanced/log-space scale remains finite and exact.
  {
    core::System hi_orb{}, hi_aux{};
    hi_orb.basis_representation = core::kSphericalBasis;
    hi_orb.atoms = {
        core::Atom{1, {0.0, 0.0, 0.0}},
        core::Atom{1, {0.0, 0.0, 1.0}},
    };
    hi_orb.shells.push_back(make_shell(0, 0, {{1.0, 1.0}}));
    hi_aux.basis_representation = core::kSphericalBasis;
    hi_aux.atoms = hi_orb.atoms;
    hi_aux.shells.push_back(make_shell(0, 0, {{1.0e132, 1.0}}));
    hi_aux.shells.push_back(make_shell(1, 0, {{1.0e132, 1.0}}));
    std::string detail;
    require(molecule::validate_and_normalize(hi_orb, detail, 6) == GENERATIVEQC_STATUS_SUCCESS,
            "validate hi_orb: " + detail);
    require(molecule::validate_and_normalize(hi_aux, detail, 6) == GENERATIVEQC_STATUS_SUCCESS,
            "validate hi_aux: " + detail);
    std::vector<double> mw(4, 0.0);
    mw[1] = 1.0;
    const auto g_hi =
        integrals::contract_weighted_density_fitting_derivative_cuda(0, hi_orb, hi_aux, mw, {});
    // For two unit-normalized tight s-functions at R=1 a0: V(R) = (2/pi)^(3/2) * 2*pi^(5/2) /
    // (alpha*gamma*sqrt(alpha+gamma)) * (alpha*gamma)^(3/4) * ... -> dV/dR_z = (2*pi)^(3/2) /
    // (2*alpha)^(3/2) * ... exact asymptotic point-charge limit is -Q_a Q_c / R^2 where
    // Q_s = (2*pi/alpha)^(3/4) * (2*alpha/pi)^(3/4) ... wait: Q_s = (2*pi/alpha)^(3/4) for
    // L2-normalized Gaussian -> Q_a * Q_c = (2*pi/1e132)^(3/2) ~ 1.57e-197 (non-zero finite!).
    // With alpha=gamma=1e132, dV/dZ_0 = +Q_a Q_c / R^2 > 0!
    require(std::isfinite(g_hi[2]) && g_hi[2] > 0.0,
            "alpha=gamma=1e132 2c metric derivative must remain finite non-zero (got " +
                std::to_string(g_hi[2]) + ")");
    const double q_each = std::pow(2.0 * 3.14159265358979323846 / 1.0e132, 0.75);
    const double expected_dz0 = q_each * q_each;  // +Q_a Q_c / R^2 at R=1, z_0=0, z_1=1
    const double rel_err = std::abs(g_hi[2] - expected_dz0) / expected_dz0;
    require(rel_err < 1.0e-12,
            "alpha=gamma=1e132 2c metric analytic rel_err=" + std::to_string(rel_err));
    std::cout << "[PASS] extreme exponent 2c scale (alpha=gamma=1e132): dZ0=" << g_hi[2]
              << " rel_err=" << rel_err << "\n";
  }

  // Adversarial: many low-L s-shells before a high-L i-shell under tight budget just above the
  // single i-shell minimum must NOT falsely reject the i-shell.
  {
    core::System mix_orb{}, mix_aux{};
    mix_orb.basis_representation = core::kSphericalBasis;
    mix_orb.atoms = {core::Atom{8, {0.0, 0.0, 0.0}}, core::Atom{1, {0.0, 0.0, 1.5}}};
    mix_orb.shells.push_back(make_shell(0, 0, {{3.0, 1.0}}));
    mix_orb.shells.push_back(make_shell(0, 1, {{1.5, 1.0}}));
    mix_orb.shells.push_back(make_shell(1, 2, {{1.0, 1.0}}));
    mix_aux.basis_representation = core::kSphericalBasis;
    mix_aux.atoms = mix_orb.atoms;
    for (int k = 0; k < 20; ++k) {
      mix_aux.shells.push_back(make_shell(k & 1, 0, {{1.0 + 0.2 * k, 1.0}}));
    }
    mix_aux.shells.push_back(make_shell(0, 6, {{1.3, 1.0}}));
    std::string detail;
    require(molecule::validate_and_normalize(mix_orb, detail, 6) == GENERATIVEQC_STATUS_SUCCESS,
            "validate mix_orb: " + detail);
    require(molecule::validate_and_normalize(mix_aux, detail, 6) == GENERATIVEQC_STATUS_SUCCESS,
            "validate mix_aux: " + detail);
    const std::size_t mo = molecule::ao_count(mix_orb), ma = molecule::ao_count(mix_aux);
    std::vector<double> mtw(mo * mo * ma, 0.0);
    for (std::size_t k = 0; k < mtw.size(); ++k)
      mtw[k] = std::sin(0.09 * static_cast<double>(k + 1));
    const auto g_ref =
        integrals::contract_weighted_density_fitting_derivative_cuda(0, mix_orb, mix_aux, {}, mtw);
    // Budget just above 1 i-shell + PackedSystemData (~123.3 KB) and strictly below the un-seeded
    // 20x s + i combined peak (~154.6 KB): 20 s-shells cannot starve the trailing i-shell.
    ScopedEnvVar tight_mix("GQC_DF_3C_MAX_SLAB_BYTES", "151000");
    const auto g_mix =
        integrals::contract_weighted_density_fitting_derivative_cuda(0, mix_orb, mix_aux, {}, mtw);
    require(max_abs_diff(g_mix, g_ref) < 1.0e-13, "s-then-i tight-budget slab parity");
    std::cout
        << "[PASS] 20x s-shell before i-shell tight-budget (151 KB) non-starvation verified\n";
  }
}

}  // namespace

int main() {
  int dev_count = 0;
  const cudaError_t dev_err = cudaGetDeviceCount(&dev_count);
  if (dev_err == cudaErrorNoDevice || (dev_err == cudaSuccess && dev_count == 0)) {
    std::cout << "[SKIP] No CUDA GPU detected; skipping MD 3c DF gradient CUDA checks.\n";
    return 77;
  }
  if (dev_err != cudaSuccess || dev_count < 0) {
    std::cerr << "[FAIL] cudaGetDeviceCount failed (" << static_cast<int>(dev_err)
              << "): " << cudaGetErrorString(dev_err) << "\n";
    return 1;
  }
  test_l6_md_weighted_derivatives_and_slabbing();
  std::cout << "ALL MD 3c DF weighted derivative CHECKS PASSED!\n";
  return 0;
}
