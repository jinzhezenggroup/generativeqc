#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#if GENERATIVEQC_HAS_CUDA
#include <cuda_runtime.h>
#endif

#include "core/types.hpp"
#include "integrals/ecp_f12_catalog.hpp"
#include "integrals/s_integrals.hpp"
#include "integrals/x2c_1e.hpp"
#include "molecule/basis.hpp"
#include "posthf/f12_corrections.hpp"
#include "posthf/f12_focal.hpp"
#include "posthf/f12_molecular.hpp"
#include "solver/orbital_stability.hpp"

namespace {

void require(bool condition, const std::string& message) {
  if (!condition) {
    throw std::runtime_error("test_f12_3588_part4_focal failure: " + message);
  }
}

void require_near(double actual, double expected, double tol, const std::string& label) {
  const double err = std::abs(actual - expected);
  if (!std::isfinite(actual) || !std::isfinite(expected) || err > tol) {
    std::ostringstream oss;
    oss << std::scientific << std::setprecision(12) << "test_f12_3588_part4_focal mismatch for "
        << label << ": actual=" << actual << " expected=" << expected << " err=" << err
        << " tol=" << tol;
    throw std::runtime_error(oss.str());
  }
}

generativeqc::core::System make_system(std::vector<generativeqc::core::Atom> atoms,
                                       std::vector<generativeqc::core::Shell> shells,
                                       generativeqc::core::BasisRepresentation rep, int charge = 0,
                                       int multiplicity = 1) {
  generativeqc::core::System sys{};
  sys.atoms = std::move(atoms);
  sys.shells = std::move(shells);
  sys.basis_representation = rep;
  sys.charge = charge;
  sys.multiplicity = multiplicity;
  std::string detail;
  require(
      generativeqc::molecule::validate_and_normalize(sys, detail, 4) == GENERATIVEQC_STATUS_SUCCESS,
      "validate_and_normalize failed: " + detail);
  return sys;
}

generativeqc::core::System shift_coord(const generativeqc::core::System& sys, std::size_t coord,
                                       double delta) {
  generativeqc::core::System out = sys;
  out.atoms[coord / 3].position[coord % 3] += delta;
  return out;
}

// Build compact H2O / H2O+ OBS, CABS, JKFit, and RIFIT basis sets at lower and upper cardinals
// so full layered CBS (T/Q low-order + D/T ΔCCSD-F12b + D/T ordinary (T) + ΔCV + ΔSR) runs in
// seconds while exercising genuinely distinct bases on every slot.
struct CompactWaterBasisFamily {
  generativeqc::core::System obs_d;
  generativeqc::core::System obs_t;
  generativeqc::core::System obs_q;
  generativeqc::core::System obs_ord_d;
  generativeqc::core::System obs_ord_t;
  generativeqc::core::System cabs_d;
  generativeqc::core::System cabs_t;
  generativeqc::core::System cabs_q;
  generativeqc::core::System jk_aux;
  generativeqc::core::System ri_aux;
};

CompactWaterBasisFamily build_water_family(int charge, int multiplicity) {
  const std::vector<generativeqc::core::Atom> atoms{
      {8, {0.0, 0.0, 0.0}, 0},
      {1, {0.0, 1.43, 1.11}, 0},
      {1, {0.0, -1.43, 1.11}, 0},
  };
  const std::vector<generativeqc::core::Shell> obs_base{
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

  auto obs_q_sh = obs_t_sh;
  obs_q_sh.push_back({0, 0, {{0.19, 1.0}}});

  // Distinct ordinary orbital bases for independent (T) slots (shifted exponents vs F12 OBS).
  auto obs_ord_d_sh = obs_base;
  obs_ord_d_sh.push_back({1, 0, {{0.52, 1.0}}});
  obs_ord_d_sh.push_back({2, 0, {{0.52, 1.0}}});

  auto obs_ord_t_sh = obs_ord_d_sh;
  obs_ord_t_sh.push_back({0, 1, {{0.27, 1.0}}});

  const std::vector<generativeqc::core::Shell> cabs_d_sh{
      {0, 0, {{14.0, 1.0}}}, {0, 1, {{1.8, 1.0}}}, {1, 0, {{1.4, 1.0}}}, {2, 0, {{1.4, 1.0}}}};
  const std::vector<generativeqc::core::Shell> cabs_t_sh{
      {0, 0, {{14.0, 1.0}}}, {0, 1, {{2.1, 1.0}}}, {1, 0, {{1.5, 1.0}}}, {2, 0, {{1.5, 1.0}}}};
  const std::vector<generativeqc::core::Shell> cabs_q_sh{
      {0, 0, {{16.0, 1.0}}}, {0, 1, {{2.4, 1.0}}}, {1, 0, {{1.7, 1.0}}}, {2, 0, {{1.7, 1.0}}}};

  // Distinct JKFit vs RIFIT auxiliary sets.
  const std::vector<generativeqc::core::Shell> jk_sh{
      {0, 0, {{90.0, 1.0}}}, {0, 0, {{18.0, 1.0}}}, {0, 0, {{3.6, 1.0}}},  {0, 0, {{0.72, 1.0}}},
      {0, 1, {{6.5, 1.0}}},  {0, 1, {{1.6, 1.0}}},  {0, 1, {{0.42, 1.0}}}, {0, 2, {{2.6, 1.0}}},
      {1, 0, {{8.5, 1.0}}},  {1, 0, {{1.9, 1.0}}},  {1, 0, {{0.42, 1.0}}}, {1, 1, {{1.25, 1.0}}},
      {2, 0, {{8.5, 1.0}}},  {2, 0, {{1.9, 1.0}}},  {2, 0, {{0.42, 1.0}}}, {2, 1, {{1.25, 1.0}}},
  };
  const std::vector<generativeqc::core::Shell> ri_sh{
      {0, 0, {{72.0, 1.0}}}, {0, 0, {{14.5, 1.0}}}, {0, 0, {{2.9, 1.0}}},  {0, 0, {{0.58, 1.0}}},
      {0, 1, {{5.4, 1.0}}},  {0, 1, {{1.35, 1.0}}}, {0, 1, {{0.35, 1.0}}}, {0, 2, {{2.2, 1.0}}},
      {0, 2, {{0.62, 1.0}}}, {1, 0, {{7.2, 1.0}}},  {1, 0, {{1.6, 1.0}}},  {1, 0, {{0.36, 1.0}}},
      {1, 1, {{1.05, 1.0}}}, {2, 0, {{7.2, 1.0}}},  {2, 0, {{1.6, 1.0}}},  {2, 0, {{0.36, 1.0}}},
      {2, 1, {{1.05, 1.0}}},
  };

  CompactWaterBasisFamily f{};
  f.obs_d = make_system(atoms, obs_d_sh, generativeqc::core::kSphericalBasis, charge, multiplicity);
  f.obs_t = make_system(atoms, obs_t_sh, generativeqc::core::kSphericalBasis, charge, multiplicity);
  f.obs_q = make_system(atoms, obs_q_sh, generativeqc::core::kSphericalBasis, charge, multiplicity);
  f.obs_ord_d =
      make_system(atoms, obs_ord_d_sh, generativeqc::core::kSphericalBasis, charge, multiplicity);
  f.obs_ord_t =
      make_system(atoms, obs_ord_t_sh, generativeqc::core::kSphericalBasis, charge, multiplicity);
  f.cabs_d =
      make_system(atoms, cabs_d_sh, generativeqc::core::kSphericalBasis, charge, multiplicity);
  f.cabs_t =
      make_system(atoms, cabs_t_sh, generativeqc::core::kSphericalBasis, charge, multiplicity);
  f.cabs_q =
      make_system(atoms, cabs_q_sh, generativeqc::core::kSphericalBasis, charge, multiplicity);
  f.jk_aux = make_system(atoms, jk_sh, generativeqc::core::kSphericalBasis, charge, multiplicity);
  f.ri_aux = make_system(atoms, ri_sh, generativeqc::core::kSphericalBasis, charge, multiplicity);
  return f;
}

// 1. Test 2.1a: independent lower/upper basis slots for ΔCCSD-F12b and ordinary (T), inverse-power
//    vs exponential HF extrapolation equivalence on T/Q, explicit weight overrides, distinct JKFit
//    in ΔCV, shared fit in ΔSR, exact analytic vs Richardson FD forces, and full gate ledger.
void test_2_1a_layered_independent_cc_triples_and_weights() {
  using namespace generativeqc::f12;
  const auto fam = build_water_family(0, 1);

  F12FocalRequest req{};
  req.primary_slot = F12BasisSlot{fam.obs_t, fam.cabs_t, fam.ri_aux, fam.jk_aux, 3, 1.0};
  req.high_cardinal_slot = F12BasisSlot{fam.obs_q, fam.cabs_q, fam.ri_aux, fam.jk_aux, 4, 1.0};
  req.hf_cbs_law = F12HfExtrapolationLaw::InversePower;
  req.hf_cbs_exponent = 5.0;
  req.corr_cbs_exponent = 3.0;

  req.ccsd_slot = F12BasisSlot{fam.obs_d, fam.cabs_d, fam.ri_aux, fam.jk_aux, 2, 0.9};
  req.high_ccsd_slot = F12BasisSlot{fam.obs_t, fam.cabs_t, fam.ri_aux, fam.jk_aux, 3, 1.0};
  req.ccsd_enable_f12 = true;
  req.ccsd_cbs_exponent = 3.0;

  req.triples_slot = F12BasisSlot{fam.obs_ord_d, fam.cabs_d, fam.ri_aux, fam.jk_aux, 2, 0.9};
  req.high_triples_slot = F12BasisSlot{fam.obs_ord_t, fam.cabs_t, fam.ri_aux, fam.jk_aux, 3, 1.0};
  req.triples_enable_f12 = false;
  req.triples_model = F12TriplesModel::ConventionalT;
  req.triples_cbs_exponent = 3.0;

  F12CorrectionOptions cv_opts{};
  cv_opts.n_frozen_valence = 1;
  cv_opts.n_frozen_cv = 0;
  req.delta_cv_slot = F12AdditiveSlot{fam.obs_t, fam.ri_aux, cv_opts, fam.jk_aux};

  F12CorrectionOptions sr_opts{};
  sr_opts.n_frozen_valence = 1;
  sr_opts.x2c.variant = generativeqc::integrals::X2c1eVariant::DluMolecularR;
  req.delta_sr_slot = F12AdditiveSlot{fam.obs_t, fam.jk_aux, sr_opts, std::nullopt};

  req.n_frozen_core = 1;
  req.compute_forces = true;

  const auto res = execute_f12_focal_cpu(req);

  // Verify all 10 component records and exact linear reassembly of energy and forces.
  std::map<std::string, F12FocalComponentRecord> by_name;
  for (const auto& comp : res.components) {
    by_name[comp.name] = comp;
  }
  const std::vector<std::string> expected_names{
      "hf_cabs_low",       "hf_cabs_high",        "mp2_f12_corr_low",
      "mp2_f12_corr_high", "delta_ccsd_f12b_low", "delta_ccsd_f12b_high",
      "triples_low",       "triples_high",        "delta_cv",
      "delta_sr"};
  require(res.components.size() == expected_names.size(),
          "expected 10 component records for full layered focal request");
  for (const auto& name : expected_names) {
    require(by_name.count(name) == 1, "missing focal component record: " + name);
  }

  // On T/Q (n1=3, n2=4), InversePower(p=5) must yield exact weights matching alpha = 5*ln(4/3).
  const double expected_w_hf_hi = 1.0 / (1.0 - std::pow(3.0 / 4.0, 5.0));
  const double expected_w_hf_lo = 1.0 - expected_w_hf_hi;
  const double expected_w_dt_hi = 1.0 / (1.0 - std::pow(2.0 / 3.0, 3.0));
  const double expected_w_dt_lo = 1.0 - expected_w_dt_hi;
  require_near(by_name["hf_cabs_low"].weight, expected_w_hf_lo, 1.0e-14, "hf_cabs_low weight");
  require_near(by_name["hf_cabs_high"].weight, expected_w_hf_hi, 1.0e-14, "hf_cabs_high weight");
  require_near(by_name["delta_ccsd_f12b_low"].weight, expected_w_dt_lo, 1.0e-14, "cc_low weight");
  require_near(by_name["delta_ccsd_f12b_high"].weight, expected_w_dt_hi, 1.0e-14, "cc_hi weight");
  require_near(by_name["triples_low"].weight, expected_w_dt_lo, 1.0e-14, "triples_low weight");
  require_near(by_name["triples_high"].weight, expected_w_dt_hi, 1.0e-14, "triples_high weight");

  // The absolute tolerance is below one ULP of this total. Collect the
  // product and addition errors independently of the runtime GEMM backend.
  double reassembled_e = 0.0;
  double rounding = 0.0;
  std::vector<double> reassembled_f(9, 0.0);
  for (const auto& comp : res.components) {
    const double term = comp.weight * comp.energy;
    const double sum = reassembled_e + term;
    rounding += std::fma(comp.weight, comp.energy, -term);
    rounding += std::abs(reassembled_e) >= std::abs(term) ? (reassembled_e - sum) + term
                                                          : (term - sum) + reassembled_e;
    reassembled_e = sum;
    for (std::size_t c = 0; c < 9; ++c) {
      reassembled_f[c] += comp.weight * comp.forces[c];
    }
  }
  require_near(res.total_energy, reassembled_e + rounding, 1.0e-14,
               "layered focal reassembled energy");
  for (std::size_t c = 0; c < 9; ++c) {
    require_near(res.total_forces[c], reassembled_f[c], 1.0e-14,
                 "layered focal reassembled force[" + std::to_string(c) + "]");
  }

  // Verify T/Q Exponential(alpha=5*ln(4/3)) and explicit hf_cbs_weights match InversePower(5).
  F12FocalRequest req_exp = req;
  req_exp.compute_forces = false;
  req_exp.ccsd_slot.reset();
  req_exp.high_ccsd_slot.reset();
  req_exp.triples_slot.reset();
  req_exp.high_triples_slot.reset();
  req_exp.triples_model = F12TriplesModel::None;
  req_exp.delta_cv_slot.reset();
  req_exp.delta_sr_slot.reset();
  req_exp.hf_cbs_law = F12HfExtrapolationLaw::Exponential;
  req_exp.hf_cbs_alpha = 5.0 * std::log(4.0 / 3.0);
  const auto res_exp = execute_f12_focal_cpu(req_exp);
  require_near(res_exp.hf_cabs_energy, res.hf_cabs_energy, 1.0e-13,
               "T/Q exp(5*ln(4/3)) == InversePower(5) HF+CABS");

  F12FocalRequest req_w = req_exp;
  req_w.hf_cbs_weights = std::array<double, 2>{expected_w_hf_lo, expected_w_hf_hi};
  const auto res_w = execute_f12_focal_cpu(req_w);
  require_near(res_w.hf_cabs_energy, res.hf_cabs_energy, 1.0e-13,
               "explicit hf_cbs_weights == InversePower(5) HF+CABS");

  // Verify analytic forces against 4-point Richardson FD across all slots (including ΔCV/ΔSR
  // continuity states in slot_continuity_states!).
  const std::vector<std::size_t> fd_coords{2, 4, 5};
  const auto fd = evaluate_focal_richardson_fd_forces_cpu(req, fd_coords, 5.0e-4, 0.99);
  double max_fd_err = 0.0;
  for (std::size_t c : fd_coords) {
    max_fd_err = std::max(max_fd_err, std::abs(res.total_forces[c] - fd.forces[c]));
  }
  require(max_fd_err < 1.0e-8,
          "layered focal analytic vs Richardson FD force mismatch: " + std::to_string(max_fd_err));

  // Verify continuity states cover all 9 SCF references (primary, high_cardinal, ccsd, high_ccsd,
  // triples, high_triples, delta_cv, delta_sr_nr, delta_sr_x2c).
  require(res.slot_continuity_states.size() == 9,
          "expected 9 slot_continuity_states (including delta_cv, delta_sr_nr, delta_sr_x2c)");
  require(res.sanity_report.n_valence_electrons == 8,
          "H2O frozen-core=1 must report 8 active valence electrons, got " +
              std::to_string(res.sanity_report.n_valence_electrons));

  // Verify executed check ledger covers every layered Gate A/B/C/D check.
  std::map<std::string, F12FocalSanityCheckStatus> checks;
  for (const auto& st : res.sanity_report.check_statuses) {
    checks[st.check_name] = st;
  }
  for (const std::string& req_check :
       {"gate_a_hf_monotonicity_dtq", "gate_a_mp2_f12_monotonicity_tq", "gate_b_ordT_step_dt",
        "gate_b_ordT_mp2_ratio_t", "gate_b_cc_inc_step_dt", "gate_b_hf_ord_vs_f12_d",
        "gate_b_hf_ord_vs_f12_t", "gate_c_cabs_sign_D", "gate_c_cabs_sign_T", "gate_c_cabs_sign_Q",
        "gate_d_multireference_d1", "gate_d_multireference_t2", "gate_d_spin_contamination"}) {
    require(checks.count(req_check) == 1 && checks[req_check].executed,
            "layered focal check was not executed: " + req_check);
  }
  // Single-slot request must report skipped checks with non-empty missing_inputs.
  F12FocalRequest single_req{};
  single_req.primary_slot = req.primary_slot;
  single_req.n_frozen_core = 1;
  const auto single_res = execute_f12_focal_cpu(single_req);
  bool saw_skipped_with_reason = false;
  for (const auto& st : single_res.sanity_report.check_statuses) {
    if (st.check_name == "gate_a_hf_monotonicity_dtq") {
      require(
          !st.executed && !st.missing_inputs.empty(),
          "single-slot request must mark gate_a_hf_monotonicity_dtq skipped with missing_inputs");
      saw_skipped_with_reason = true;
    }
  }
  require(saw_skipped_with_reason, "missing gate_a_hf_monotonicity_dtq status entry");

  // Verify selectable same-slot triples model is retained when triples_slot is unset.
  F12FocalRequest same_slot_req{};
  same_slot_req.primary_slot = req.primary_slot;
  same_slot_req.ccsd_slot = req.ccsd_slot;
  same_slot_req.ccsd_enable_f12 = true;
  same_slot_req.triples_model = F12TriplesModel::TPlus;
  same_slot_req.n_frozen_core = 1;
  const auto same_slot_res = execute_f12_focal_cpu(same_slot_req);
  require(std::isfinite(same_slot_res.triples_energy) && same_slot_res.triples_energy < 0.0,
          "retained same-slot TPlus triples must remain active when triples_slot is unset");

  std::cout << "[PASS] 2.1a layered independent ΔCCSD-F12b + ordinary (T) + weights + FD max_err="
            << std::scientific << std::setprecision(3) << max_fd_err << " Eh/bohr\n";
}

// 2. Test 2.1a: distinct JKFit vs RIFIT auxiliary systems in CPU (RHF & UHF) and CUDA (RHF)
//    ΔCV and ΔSR energies and exact analytic forces vs central FD.
void test_2_1a_separate_jk_ri_additive_corrections() {
  using namespace generativeqc::f12;
  const auto rhf_fam = build_water_family(0, 1);
  const auto uhf_fam = build_water_family(1, 2);

  auto verify_cv_sr = [&](const CompactWaterBasisFamily& fam, bool uhf, const char* tag) {
    F12CorrectionOptions cv_opts{};
    cv_opts.n_frozen_valence = 1;
    cv_opts.n_frozen_cv = 0;
    cv_opts.unrestricted = uhf;
    cv_opts.compute_forces = true;
    cv_opts.df_jk_aux_system = &fam.jk_aux;

    const auto cv = compute_delta_cv_df_mp2_cpu(fam.obs_t, fam.ri_aux, cv_opts);
    // Confirm separate JKFit actually changes HF/ΔCV relative to using RIFIT for both.
    F12CorrectionOptions cv_shared_opts = cv_opts;
    cv_shared_opts.df_jk_aux_system = nullptr;
    cv_shared_opts.compute_forces = false;
    const auto cv_shared = compute_delta_cv_df_mp2_cpu(fam.obs_t, fam.ri_aux, cv_shared_opts);
    require(std::abs(cv.hf_energy - cv_shared.hf_energy) > 1.0e-5,
            std::string(tag) + " separate JKFit must genuinely change HF reference energy");

    // Verify ΔCV analytic forces against central FD on representative coordinates.
    const double h = 5.0e-4;
    double max_cv_fd = 0.0;
    for (std::size_t c : {2UL, 4UL, 5UL}) {
      F12CorrectionOptions eo = cv_opts;
      eo.compute_forces = false;
      const auto jk_p = shift_coord(fam.jk_aux, c, h);
      const auto jk_m = shift_coord(fam.jk_aux, c, -h);
      eo.df_jk_aux_system = &jk_p;
      const double ep = compute_delta_cv_df_mp2_cpu(shift_coord(fam.obs_t, c, h),
                                                    shift_coord(fam.ri_aux, c, h), eo)
                            .delta_cv_energy;
      eo.df_jk_aux_system = &jk_m;
      const double em = compute_delta_cv_df_mp2_cpu(shift_coord(fam.obs_t, c, -h),
                                                    shift_coord(fam.ri_aux, c, -h), eo)
                            .delta_cv_energy;
      const double f_fd = -(ep - em) / (2.0 * h);
      max_cv_fd = std::max(max_cv_fd, std::abs(cv.delta_cv_forces[c] - f_fd));
    }
    require(max_cv_fd < 1.0e-7,
            std::string(tag) + " separate-JK ΔCV FD mismatch: " + std::to_string(max_cv_fd));

    // Verify ΔSR with separate JKFit vs central FD.
    F12CorrectionOptions sr_opts{};
    sr_opts.n_frozen_valence = 1;
    sr_opts.unrestricted = uhf;
    sr_opts.compute_forces = true;
    sr_opts.df_jk_aux_system = &fam.jk_aux;
    sr_opts.x2c.variant = generativeqc::integrals::X2c1eVariant::DluMolecularR;
    const auto sr = compute_delta_sr_df_mp2_cpu(fam.obs_t, fam.ri_aux, sr_opts);
    double max_sr_fd = 0.0;
    for (std::size_t c : {2UL, 4UL, 5UL}) {
      F12CorrectionOptions eo = sr_opts;
      eo.compute_forces = false;
      const auto jk_p = shift_coord(fam.jk_aux, c, h);
      const auto jk_m = shift_coord(fam.jk_aux, c, -h);
      eo.df_jk_aux_system = &jk_p;
      const double ep = compute_delta_sr_df_mp2_cpu(shift_coord(fam.obs_t, c, h),
                                                    shift_coord(fam.ri_aux, c, h), eo)
                            .delta_sr_total_energy;
      eo.df_jk_aux_system = &jk_m;
      const double em = compute_delta_sr_df_mp2_cpu(shift_coord(fam.obs_t, c, -h),
                                                    shift_coord(fam.ri_aux, c, -h), eo)
                            .delta_sr_total_energy;
      const double f_fd = -(ep - em) / (2.0 * h);
      max_sr_fd = std::max(max_sr_fd, std::abs(sr.delta_sr_total_forces[c] - f_fd));
    }
    require(max_sr_fd < 1.0e-7,
            std::string(tag) + " separate-JK ΔSR FD mismatch: " + std::to_string(max_sr_fd));

    std::cout << "[PASS] 2.1a separate JKFit/RIFIT " << tag << ": ΔCV FD=" << std::scientific
              << std::setprecision(2) << max_cv_fd << " ΔSR FD=" << max_sr_fd << " Eh/bohr\n";

#if GENERATIVEQC_HAS_CUDA
    if (!uhf) {
      int dev_count = 0;
      if (cudaGetDeviceCount(&dev_count) == cudaSuccess && dev_count > 0) {
        const auto cv_gpu = compute_delta_cv_df_mp2_cuda_device(fam.obs_t, fam.ri_aux, 0, cv_opts);
        const auto sr_gpu = compute_delta_sr_df_mp2_cuda_device(fam.obs_t, fam.ri_aux, 0, sr_opts);
        require_near(cv_gpu.delta_cv_energy, cv.delta_cv_energy, 1.0e-11, "CUDA sep-JK ΔCV E");
        require_near(sr_gpu.delta_sr_total_energy, sr.delta_sr_total_energy, 1.0e-11,
                     "CUDA sep-JK ΔSR E");
        for (std::size_t c = 0; c < cv.delta_cv_forces.size(); ++c) {
          require_near(cv_gpu.delta_cv_forces[c], cv.delta_cv_forces[c], 1.0e-10,
                       "CUDA sep-JK ΔCV F");
          require_near(sr_gpu.delta_sr_total_forces[c], sr.delta_sr_total_forces[c], 1.0e-10,
                       "CUDA sep-JK ΔSR F");
        }
        std::cout
            << "[PASS] 2.1a CUDA separate JKFit/RIFIT ΔCV & ΔSR energy+force parity < 1e-10\n";
      }
    }
#endif
  };

  verify_cv_sr(rhf_fam, false, "RHF H2O");
  verify_cv_sr(uhf_fam, true, "UHF H2O+");
}

// 3. Test 2.2a: 0.05 Eh shell-gap guard on archived NaI+/NaBr spectra and live Löwdin
//    shell-character frozen-core recovery on native NaI / NaI+ (Na + I ECP28MDF).
void test_2_2a_frozen_core_shell_gap_and_character() {
  using namespace generativeqc::f12;

  // Archived DF-HF occupied spectra from #3588 Section 2.2 / nax_df_hf_spectra.json.
  // Case A: NaI+ doublet equilibrium DZ (r = 5.123902 bohr) — prefix n_frozen=10 splits I 4d!
  const std::vector<double> nai_plus_alpha{
      -40.712329888626755, -7.938287421055193,  -5.77872789858885,   -5.756539936200996,
      -5.754291380270899,  -3.0307686664983464, -2.502455975226196,  -2.497177424678977,
      -2.494875128419928,  -2.4775406868551597, -2.4774254762682393, -1.7549546284919986,
      -1.7535457990939722, -1.7531341040168882, -1.1145805521051102, -0.641393036227735,
      -0.6047787250286687, -0.5837093559726086};
  const std::vector<double> nai_plus_beta{
      -40.71240377573173,  -7.930061098592958,  -5.757079355171458,  -5.755115315175729,
      -5.752759327064684,  -3.0309369327729243, -2.490400322628651,  -2.4878212300972122,
      -2.4855369567108885, -2.476658447874062,  -2.476611587819011,  -1.755197137225987,
      -1.7534303273618497, -1.7532250329998116, -1.0244215106207832, -0.5851557571626285,
      -0.5629746516009435};
  const auto gap_a = check_frozen_core_shell_gap_cpu(nai_plus_alpha, 10, 18, 0.05, false, "alpha");
  const auto gap_b = check_frozen_core_shell_gap_cpu(nai_plus_beta, 10, 17, 0.05, false, "beta");
  require(!gap_a.passed && std::abs(gap_a.boundary_gap_eh - 1.152105869e-4) < 1.0e-9,
          "NaI+ alpha gap must fail at 1.1521e-4 Eh");
  require(gap_a.nearest_below == 6 && gap_a.nearest_above == 11,
          "NaI+ alpha nearest admissible counts must be 6 and 11");
  require(!gap_b.passed && std::abs(gap_b.boundary_gap_eh - 4.686005505e-5) < 1.0e-9,
          "NaI+ beta gap must fail at 4.6860e-5 Eh");
  bool threw_nai = false;
  try {
    (void)check_frozen_core_shell_gap_cpu(nai_plus_alpha, 10, 18, 0.05, true, "alpha");
  } catch (const std::invalid_argument& ex) {
    threw_nai = std::string(ex.what()).find("splits a near-degenerate shell") != std::string::npos;
  }
  require(threw_nai, "strict 0.05 Eh shell-gap guard must reject NaI+ prefix cut n_frozen=10");

  // Case B: NaBr neutral equilibrium DZ (r = 4.728167 bohr) — passes (gap = 0.181448 Eh).
  const std::vector<double> nabr_eq{
      -40.51017882882279,   -9.71426201627736,   -7.462780045886458,  -7.461312469462275,
      -7.461312469462234,   -3.013704087683263,  -3.0132141007475464, -3.0132141007475304,
      -3.0120171076322615,  -3.012017107632146,  -2.830569196679278,  -1.5534178081616454,
      -1.5533250562995056,  -1.5533250562993104, -0.911144381963652,  -0.3493539387897115,
      -0.32945430898171396, -0.32945430898158734};
  const auto gap_nabr = check_frozen_core_shell_gap_cpu(nabr_eq, 10, 18, 0.05, true, "rhf");
  require(gap_nabr.passed && std::abs(gap_nabr.boundary_gap_eh - 0.181447911) < 1.0e-6,
          "NaBr equilibrium n_frozen=10 must pass with gap 0.181448 Eh");

  // Case C: Stretched NaBr (2*r_e = 9.456333 bohr) counterexample — boundary cuts Br 3d (1.38e-13).
  std::vector<double> nabr_stretched = nabr_eq;
  nabr_stretched[5] = -3.05;  // Na 2s drops below Br 3d on stretching
  nabr_stretched[6] = -2.83867277;
  nabr_stretched[7] = -2.83860271;
  nabr_stretched[8] = -2.83860271;
  nabr_stretched[9] = -2.838395419129208;
  nabr_stretched[10] = -2.838395419129070;
  const auto gap_str = check_frozen_core_shell_gap_cpu(nabr_stretched, 10, 18, 0.05, false, "rhf");
  require(!gap_str.passed && gap_str.boundary_gap_eh < 1.0e-10,
          "stretched NaBr cut through Br 3d must be rejected");

  // Live native NaI (Na + I ECP28MDF) SCF + shell-character frozen-core recovery!
  const std::vector<generativeqc::core::Atom> nai_atoms{
      {11, {0.0, 0.0, 0.0}, 0},
      {53, {0.0, 0.0, 5.123901680068793}, 0},
  };
  // Compact spherical Na + I(ECP28MDF) orbital and DF auxiliary basis sets reproducing the
  // Na 2s < I 4d level inversion at equilibrium!
  const std::vector<generativeqc::core::Shell> nai_obs_shells{
      // Na (Z=11, all-electron: 1s, 2s, 2p, 3s, 3p):
      {0, 0, {{342.0, 0.15}, {62.0, 0.53}, {16.5, 0.44}}},
      {0, 0, {{8.2, -0.15}, {2.1, 0.55}, {0.72, 0.55}}},
      {0, 0, {{0.18, 1.0}}},
      {0, 0, {{0.055, 1.0}}},
      {0, 1, {{12.5, 0.25}, {3.4, 0.55}, {1.05, 0.40}}},
      {0, 1, {{0.28, 1.0}}},
      {0, 1, {{0.075, 1.0}}},
      // I (Z=53, ECP28MDF -> 25 electrons: 4s, 4p, 4d, 5s, 5p):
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
  const std::vector<generativeqc::core::Shell> nai_aux_shells{
      {0, 0, {{220.0, 1.0}}}, {0, 0, {{45.0, 1.0}}}, {0, 0, {{10.0, 1.0}}}, {0, 0, {{2.4, 1.0}}},
      {0, 0, {{0.55, 1.0}}},  {0, 0, {{0.14, 1.0}}}, {0, 1, {{14.0, 1.0}}}, {0, 1, {{3.6, 1.0}}},
      {0, 1, {{0.95, 1.0}}},  {0, 1, {{0.22, 1.0}}}, {0, 2, {{3.2, 1.0}}},  {0, 2, {{0.8, 1.0}}},
      {1, 0, {{18.0, 1.0}}},  {1, 0, {{5.2, 1.0}}},  {1, 0, {{1.6, 1.0}}},  {1, 0, {{0.45, 1.0}}},
      {1, 0, {{0.14, 1.0}}},  {1, 1, {{12.0, 1.0}}}, {1, 1, {{3.2, 1.0}}},  {1, 1, {{0.9, 1.0}}},
      {1, 1, {{0.25, 1.0}}},  {1, 2, {{5.5, 1.0}}},  {1, 2, {{1.7, 1.0}}},  {1, 2, {{0.5, 1.0}}},
  };
  auto nai_obs = make_system(nai_atoms, nai_obs_shells, generativeqc::core::kSphericalBasis, 0, 1);
  auto nai_aux = make_system(nai_atoms, nai_aux_shells, generativeqc::core::kSphericalBasis, 0, 1);
  require(generativeqc::integrals::attach_small_core_mdf_ecp(nai_obs) == 1,
          "failed to attach ECP28MDF to I in NaI");

  // Run DF-RHF on NaI via ΔCV with ValenceFrozenCoreSpd + shell-character selection!
  F12CorrectionOptions cv_shell_opts{};
  cv_shell_opts.frozen_core_policy = F12FrozenCorePolicy::ValenceFrozenCoreSpd;
  cv_shell_opts.cv_frozen_core_policy = F12FrozenCorePolicy::CoreValenceActive;
  cv_shell_opts.use_shell_character_frozen_core = true;
  cv_shell_opts.compute_forces = false;
  const auto cv_nai = compute_delta_cv_df_mp2_cpu(nai_obs, nai_aux, cv_shell_opts);
  require(cv_nai.n_frozen_valence == 10 && cv_nai.n_frozen_cv == 1,
          "NaI ValenceFrozenCoreSpd must freeze 10 orbitals (Na 1s + I 4s4p4d) and CV freeze 1 "
          "(Na 1s)");
  require(cv_nai.frozen_cv_indices == std::vector<std::size_t>{0},
          "NaI CV frozen core must be {0} (Na 1s)");
  require(std::isfinite(cv_nai.delta_cv_energy) && cv_nai.delta_cv_energy < 0.0,
          "NaI ΔCV energy must be finite and negative");

  // Also test ΔSR on NaI with DLU-molecular-R + shell-character selection on BOTH NR and X2C!
  F12CorrectionOptions sr_shell_opts{};
  sr_shell_opts.frozen_core_policy = F12FrozenCorePolicy::ValenceFrozenCoreSpd;
  sr_shell_opts.use_shell_character_frozen_core = true;
  sr_shell_opts.compute_forces = false;
  sr_shell_opts.x2c.variant = generativeqc::integrals::X2c1eVariant::DluMolecularR;
  const auto sr_nai = compute_delta_sr_df_mp2_cpu(nai_obs, nai_aux, sr_shell_opts);
  require(sr_nai.frozen_indices_nonrel.size() == 10 && sr_nai.frozen_indices_x2c.size() == 10,
          "NaI ΔSR must track 10 shell-character core orbitals on both NR and X2C references");
  require(std::isfinite(sr_nai.delta_sr_total_energy), "NaI ΔSR must be finite");

  // Verify subset guard rejects non-subset CV frozen indices.
  F12CorrectionOptions bad_subset{};
  bad_subset.frozen_valence_indices = {0};
  bad_subset.frozen_cv_indices = {1};
  bad_subset.frozen_core_min_shell_gap_eh = 0.0;
  bad_subset.compute_forces = false;
  const auto h2o_fam = build_water_family(0, 1);
  bool threw_subset = false;
  try {
    (void)compute_delta_cv_df_mp2_cpu(h2o_fam.obs_t, h2o_fam.ri_aux, bad_subset);
  } catch (const std::invalid_argument&) {
    threw_subset = true;
  }
  require(threw_subset, "ΔCV must reject frozen_cv_indices that are not a subset of valence core");

  std::cout << "[PASS] 2.2a 0.05 Eh shell-gap guard (NaI+/NaBr) & live NaI shell-character core "
               "selection (NR/X2C + CV subset)\n";
}

// 4. Test 2.2b: UHF α/β warm-start, UHF internal stability downhill restart, real UHF <S^2>,
//    active valence electron count, per-slot stability records, and opt-in D1 quarantine.
void test_2_2b_uhf_warm_start_stability_spin_and_d1_quarantine() {
  using namespace generativeqc::f12;

  // 4a. Frozen-core UHF focal on H2O+ (doublet, n_frozen=1 -> 7 active valence electrons).
  const auto fam = build_water_family(1, 2);
  F12FocalRequest req{};
  req.primary_slot = F12BasisSlot{fam.obs_t, fam.cabs_t, fam.ri_aux, fam.jk_aux, 3, 1.0};
  req.high_cardinal_slot = F12BasisSlot{fam.obs_q, fam.cabs_q, fam.ri_aux, fam.jk_aux, 4, 1.0};
  req.ccsd_slot = F12BasisSlot{fam.obs_d, fam.cabs_d, fam.ri_aux, fam.jk_aux, 2, 0.9};
  req.ccsd_enable_f12 = true;
  req.triples_model = F12TriplesModel::ConventionalT;
  F12CorrectionOptions cv_opts{};
  cv_opts.n_frozen_valence = 1;
  cv_opts.n_frozen_cv = 0;
  req.delta_cv_slot = F12AdditiveSlot{fam.obs_t, fam.ri_aux, cv_opts, fam.jk_aux};
  F12CorrectionOptions sr_opts{};
  sr_opts.n_frozen_valence = 1;
  sr_opts.x2c.variant = generativeqc::integrals::X2c1eVariant::DluMolecularR;
  req.delta_sr_slot = F12AdditiveSlot{fam.obs_t, fam.jk_aux, sr_opts, std::nullopt};
  req.n_frozen_core = 1;
  req.unrestricted = true;
  req.cross_basis_warm_start = true;
  req.enforce_internal_stability = true;
  req.compute_forces = false;

  const auto res = execute_f12_focal_cpu(req);
  require(res.is_unrestricted, "H2O+ focal must execute as UHF");
  require(
      res.diagnostics.s_squared > 0.749 && res.diagnostics.s_squared < 1.0,
      "H2O+ UHF <S^2> must be physically ~0.75+, got " + std::to_string(res.diagnostics.s_squared));
  require(res.diagnostics.spin_contamination >= -1.0e-12,
          "H2O+ UHF spin contamination must be nonnegative");
  require(res.sanity_report.n_valence_electrons == 7,
          "H2O+ frozen=1 must have 7 active valence electrons (5+4-2), got " +
              std::to_string(res.sanity_report.n_valence_electrons));
  require(res.diagnostics.slot_stability_reports.size() == 6,
          "expected 6 per-slot stability records (primary, high_cardinal, ccsd, delta_cv, "
          "delta_sr_nr, delta_sr_x2c)");
  for (const auto& sr : res.diagnostics.slot_stability_reports) {
    require(sr.stability_checked && sr.internal_stability.has_value(),
            "slot " + sr.slot_name + " must report actual UHF stability check");
    if (sr.slot_name == "primary") {
      require(!sr.warm_started && sr.projection_min_singular_value == 0.0 &&
                  sr.projection_min_singular_value_beta == 0.0,
              "primary non-warm-started slot must gate projection singular values to 0.0");
    } else {
      require(sr.warm_started && sr.projection_min_singular_value > 0.9 &&
                  sr.projection_min_singular_value_beta > 0.9,
              "UHF secondary slot " + sr.slot_name + " must use alpha/beta warm-start projection");
    }
  }
  require(res.slot_continuity_states.size() == 6,
          "expected 6 continuity states (primary, high_cardinal, ccsd, delta_cv, delta_sr_nr, "
          "delta_sr_x2c)");
  {
    const F12FocalSlotContinuityState* nr_st = nullptr;
    const F12FocalSlotContinuityState* x2c_st = nullptr;
    for (const auto& st : res.slot_continuity_states) {
      if (st.slot_name == "delta_sr_nr") nr_st = &st;
      if (st.slot_name == "delta_sr_x2c") x2c_st = &st;
    }
    const F12FocalSlotStabilityRecord* x2c_rec = nullptr;
    for (const auto& sr : res.diagnostics.slot_stability_reports) {
      if (sr.slot_name == "delta_sr_x2c") x2c_rec = &sr;
    }
    require(nr_st != nullptr && x2c_st != nullptr && x2c_rec != nullptr,
            "missing delta_sr_nr / delta_sr_x2c continuity or stability records");
    const double ref_sigma_a =
        check_same_root_continuity_cpu(req.delta_sr_slot->obs_system, nr_st->mo_coefficients_obs,
                                       nr_st->n_occ, 0, req.delta_sr_slot->obs_system,
                                       x2c_st->mo_coefficients_obs, 0, 0.99, false)
            .min_occupied_singular_value;
    const double ref_sigma_b =
        check_same_root_continuity_cpu(
            req.delta_sr_slot->obs_system, nr_st->mo_coefficients_obs_beta, nr_st->n_occ_beta, 0,
            req.delta_sr_slot->obs_system, x2c_st->mo_coefficients_obs_beta, 0, 0.99, false)
            .min_occupied_singular_value;
    require_near(x2c_rec->projection_min_singular_value, ref_sigma_a, 1.0e-12,
                 "delta_sr_x2c alpha projection_min_singular_value must match real SVD");
    require_near(x2c_rec->projection_min_singular_value_beta, ref_sigma_b, 1.0e-12,
                 "delta_sr_x2c beta projection_min_singular_value must match real SVD");
    require(x2c_rec->projection_min_singular_value < 1.0 &&
                x2c_rec->projection_min_singular_value_beta < 1.0,
            "delta_sr_x2c SVD singular values must reflect real X2C relaxation (< 1.0)");
  }

  // 4b. UHF internal stability downhill restart on stretched singlet H2 (r = 3.5 bohr).
  const std::vector<generativeqc::core::Atom> h2_atoms{
      {1, {0.0, 0.0, 0.0}, 0},
      {1, {0.0, 0.0, 3.5}, 0},
  };
  const std::vector<generativeqc::core::Shell> h2_obs_sh{
      {0, 0, {{3.4252509, 0.15432897}, {0.6239137, 0.53532814}, {0.1688554, 0.44463454}}},
      {0, 0, {{0.45, 1.0}}},
      {1, 0, {{3.4252509, 0.15432897}, {0.6239137, 0.53532814}, {0.1688554, 0.44463454}}},
      {1, 0, {{0.45, 1.0}}},
  };
  const std::vector<generativeqc::core::Shell> h2_cabs_sh{{0, 0, {{1.8, 1.0}}},
                                                          {1, 0, {{1.8, 1.0}}}};
  const std::vector<generativeqc::core::Shell> h2_aux_sh{
      {0, 0, {{6.0, 1.0}}}, {0, 0, {{1.5, 1.0}}}, {0, 0, {{0.35, 1.0}}},
      {1, 0, {{6.0, 1.0}}}, {1, 0, {{1.5, 1.0}}}, {1, 0, {{0.35, 1.0}}},
  };
  const auto h2_obs = make_system(h2_atoms, h2_obs_sh, generativeqc::core::kSphericalBasis, 0, 1);
  const auto h2_cabs = make_system(h2_atoms, h2_cabs_sh, generativeqc::core::kSphericalBasis, 0, 1);
  const auto h2_aux = make_system(h2_atoms, h2_aux_sh, generativeqc::core::kSphericalBasis, 0, 1);

  MolecularDfMp2F12Options uhf_nostab{};
  uhf_nostab.unrestricted = true;
  uhf_nostab.enforce_internal_stability = false;
  const auto h2_sym = compute_molecular_df_mp2_f12_cpu(h2_obs, h2_cabs, h2_aux, uhf_nostab);

  MolecularDfMp2F12Options uhf_stab{};
  uhf_stab.unrestricted = true;
  uhf_stab.enforce_internal_stability = true;
  const auto h2_bs = compute_molecular_df_mp2_f12_cpu(h2_obs, h2_cabs, h2_aux, uhf_stab);
  require(h2_bs.stability_restarts >= 1,
          "stretched H2 UHF must trigger at least one internal stability downhill restart");
  require(h2_bs.hf_energy < h2_sym.hf_energy - 1.0e-2,
          "stretched H2 UHF stability restart must strictly lower HF energy");
  require(h2_bs.s_squared > 0.5, "broken-symmetry stretched H2 UHF must have <S^2> > 0.5");
  require(h2_bs.internal_stability.has_value() &&
              h2_bs.internal_stability->status ==
                  generativeqc::scf::OrbitalStabilityStatus::CertifiedStable,
          "restarted UHF determinant must be certified internally stable");

  // 4c. Opt-in D1 quarantine cutoff (CN reference D1 = 0.2331).
  F12FocalSanityGateInput cn_in{};
  cn_in.n_valence_electrons = 9;
  cn_in.d1_diagnostic = 0.2331;
  cn_in.max_abs_t2 = 0.0579;
  cn_in.s_squared = 1.1605;
  cn_in.spin_contamination = 0.4105;

  const auto cn_default = evaluate_f12_focal_sanity_gates(cn_in);
  require(cn_default.passed && !cn_default.quarantined,
          "CN (D1=0.2331) must NOT be quarantined when d1_quarantine_threshold is unset");
  require(!cn_default.gate_d_warnings.empty(), "CN must emit Gate D warnings by default");

  cn_in.d1_quarantine_threshold = 0.14;
  const auto cn_strict = evaluate_f12_focal_sanity_gates(cn_in);
  require(!cn_strict.passed && cn_strict.quarantined,
          "CN (D1=0.2331) MUST be quarantined when opt-in d1_quarantine_threshold=0.14 is set");
  require(cn_strict.gate_d_hard_flags.size() == 1,
          "opt-in D1 quarantine must populate gate_d_hard_flags");

  std::cout << "[PASS] 2.2b UHF α/β warm-start, <S^2>=" << std::fixed << std::setprecision(4)
            << res.diagnostics.s_squared
            << ", stretched H2 stability restarts=" << h2_bs.stability_restarts
            << " (dE_HF=" << std::scientific << std::setprecision(2)
            << (h2_bs.hf_energy - h2_sym.hf_energy) << " Eh), opt-in D1 quarantine\n";
}

}  // namespace

int main() {
  try {
    test_2_1a_layered_independent_cc_triples_and_weights();
    test_2_1a_separate_jk_ri_additive_corrections();
    test_2_2a_frozen_core_shell_gap_and_character();
    test_2_2b_uhf_warm_start_stability_spin_and_d1_quarantine();
    std::cout << "All #3588 Part 4 (2.1a, 2.2a, 2.2b) layered focal & diagnostics tests passed!\n";
    return 0;
  } catch (const std::exception& ex) {
    std::cerr << "FAILED: " << ex.what() << "\n";
    return 1;
  }
}
