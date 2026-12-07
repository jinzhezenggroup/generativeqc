#include "posthf/f12_focal.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "integrals/s_integrals.hpp"
#include "molecule/basis.hpp"
#include "posthf/f12_runtime.hpp"
#include "posthf/smooth_dlpno_focal.hpp"
#include "solver/orbital_stability.hpp"

namespace generativeqc::f12 {
namespace {

void shift_system_coord(core::System& sys, std::size_t coord, double delta) {
  const std::size_t atom = coord / 3;
  const std::size_t axis = coord % 3;
  if (atom >= sys.atoms.size()) {
    throw std::invalid_argument("displacement coordinate exceeds atom count");
  }
  sys.atoms[atom].position[axis] += delta;
}

void shift_slot_coord(F12BasisSlot& slot, std::size_t coord, double delta) {
  shift_system_coord(slot.obs_system, coord, delta);
  shift_system_coord(slot.cabs_system, coord, delta);
  shift_system_coord(slot.df_aux_system, coord, delta);
  if (slot.df_jk_aux_system.has_value()) {
    shift_system_coord(*slot.df_jk_aux_system, coord, delta);
  }
}

void shift_additive_slot_coord(F12AdditiveSlot& slot, std::size_t coord, double delta) {
  shift_system_coord(slot.obs_system, coord, delta);
  shift_system_coord(slot.df_aux_system, coord, delta);
}

F12FocalRequest shifted_request(const F12FocalRequest& base, std::size_t coord, double delta) {
  F12FocalRequest req = base;
  req.compute_forces = false;
  shift_slot_coord(req.primary_slot, coord, delta);
  if (req.high_cardinal_slot.has_value()) {
    shift_slot_coord(*req.high_cardinal_slot, coord, delta);
  }
  if (req.ccsd_slot.has_value()) {
    shift_slot_coord(*req.ccsd_slot, coord, delta);
  }
  if (req.high_ccsd_slot.has_value()) {
    shift_slot_coord(*req.high_ccsd_slot, coord, delta);
  }
  if (req.delta_cv_slot.has_value()) {
    shift_additive_slot_coord(*req.delta_cv_slot, coord, delta);
  }
  if (req.delta_sr_slot.has_value()) {
    shift_additive_slot_coord(*req.delta_sr_slot, coord, delta);
  }
  return req;
}

void validate_same_ordered_geometry(const core::System& ref, const core::System& candidate,
                                    const char* label) {
  if (candidate.atoms.size() != ref.atoms.size() || ref.atoms.empty()) {
    throw std::invalid_argument(std::string("focal slot atom count mismatch for ") + label);
  }
  for (std::size_t i = 0; i < ref.atoms.size(); ++i) {
    if (candidate.atoms[i].atomic_number != ref.atoms[i].atomic_number) {
      throw std::invalid_argument(std::string("focal slot atomic ordering/species mismatch for ") +
                                  label);
    }
    for (std::size_t axis = 0; axis < 3; ++axis) {
      const double a = ref.atoms[i].position[axis];
      const double b = candidate.atoms[i].position[axis];
      if (!std::isfinite(a) || !std::isfinite(b) || std::abs(a - b) > 1.0e-12) {
        throw std::invalid_argument(std::string("focal slot geometry mismatch for ") + label);
      }
    }
  }
}

void validate_same_electronic_state(const core::System& ref, const core::System& candidate,
                                    const char* label) {
  if (candidate.charge != ref.charge || candidate.multiplicity != ref.multiplicity) {
    throw std::invalid_argument(std::string("focal slot electronic state (charge/multiplicity) "
                                            "mismatch for ") +
                                label);
  }
}

void validate_f12_slot_geometry(const core::System& ref, const F12BasisSlot& slot,
                                const char* label) {
  validate_same_ordered_geometry(ref, slot.obs_system, label);
  validate_same_electronic_state(ref, slot.obs_system, label);
  validate_same_ordered_geometry(ref, slot.cabs_system, label);
  validate_same_ordered_geometry(ref, slot.df_aux_system, label);
  if (slot.df_jk_aux_system.has_value()) {
    validate_same_ordered_geometry(ref, *slot.df_jk_aux_system, label);
  }
}

void validate_focal_request_geometry(const F12FocalRequest& request) {
  const core::System& ref = request.primary_slot.obs_system;
  if (ref.atoms.empty()) {
    throw std::invalid_argument("F12 focal transaction requires a non-empty molecule");
  }
  validate_f12_slot_geometry(ref, request.primary_slot, "primary_slot");
  if (request.high_cardinal_slot.has_value()) {
    validate_f12_slot_geometry(ref, *request.high_cardinal_slot, "high_cardinal_slot");
  }
  if (request.ccsd_slot.has_value()) {
    validate_f12_slot_geometry(ref, *request.ccsd_slot, "ccsd_slot");
  }
  if (request.high_ccsd_slot.has_value()) {
    validate_f12_slot_geometry(ref, *request.high_ccsd_slot, "high_ccsd_slot");
  }
  if (request.delta_cv_slot.has_value()) {
    validate_same_ordered_geometry(ref, request.delta_cv_slot->obs_system, "delta_cv_slot.obs");
    validate_same_electronic_state(ref, request.delta_cv_slot->obs_system, "delta_cv_slot.obs");
    validate_same_ordered_geometry(ref, request.delta_cv_slot->df_aux_system,
                                   "delta_cv_slot.df_aux");
  }
  if (request.delta_sr_slot.has_value()) {
    validate_same_ordered_geometry(ref, request.delta_sr_slot->obs_system, "delta_sr_slot.obs");
    validate_same_electronic_state(ref, request.delta_sr_slot->obs_system, "delta_sr_slot.obs");
    validate_same_ordered_geometry(ref, request.delta_sr_slot->df_aux_system,
                                   "delta_sr_slot.df_aux");
  }
}

MolecularDfMp2F12Options make_mp2_options(const F12BasisSlot& slot, const F12FocalRequest& req,
                                          bool compute_forces, bool use_uhf,
                                          bool check_external_stability = false) {
  MolecularDfMp2F12Options opts{};
  opts.slater_beta = slot.slater_beta;
  opts.metric_relative_threshold = req.metric_relative_threshold;
  opts.cabs_eigenvalue_threshold = req.cabs_eigenvalue_threshold;
  opts.compute_forces = compute_forces;
  opts.unrestricted = use_uhf || (slot.obs_system.multiplicity != 1);
  opts.df_jk_aux_system = slot.df_jk_aux_system.has_value() ? &(*slot.df_jk_aux_system) : nullptr;
  opts.n_frozen_core = req.n_frozen_core;
  opts.enforce_internal_stability = req.enforce_internal_stability;
  opts.check_external_stability = check_external_stability;
  opts.stability_options = req.stability_options;
  opts.linalg_plan = req.linalg_plan;
  return opts;
}

std::optional<double> finite_opt(const std::optional<double>& value) {
  if (value.has_value() && std::isfinite(*value)) {
    return value;
  }
  return std::nullopt;
}

std::vector<double> try_project_warm_density(const core::System& obs_src,
                                             const std::vector<double>& c_mo_src, std::size_t n_occ,
                                             const core::System& obs_dst,
                                             const tensor::CpuLinalgPlan& plan) {
  try {
    return project_occupied_subspace_density_cpu(obs_src, c_mo_src, n_occ, obs_dst, plan).density;
  } catch (const std::exception&) {
    return {};
  }
}

}  // namespace

CrossBasisProjectionResult project_occupied_subspace_density_cpu(
    const core::System& obs_src, const std::vector<double>& c_mo_src, std::size_t n_occ,
    const core::System& obs_dst, const tensor::CpuLinalgPlan& plan) {
  if (n_occ == 0) {
    throw std::invalid_argument("cross-basis occupied projection requires n_occ > 0");
  }
  validate_same_ordered_geometry(obs_src, obs_dst, "cross_basis_projection");
  const std::size_t n_src_ao = molecule::ao_count(obs_src);
  const auto dst_one_e = integrals::build_integrals(obs_dst, false, false);
  const std::size_t n_dst_ao = dst_one_e.nbf;
  if (n_src_ao == 0 || n_dst_ao == 0 || c_mo_src.size() % n_src_ao != 0) {
    throw std::invalid_argument("source MO coefficient matrix size does not match source OBS AO");
  }
  const std::size_t n_mo_src = c_mo_src.size() / n_src_ao;
  if (n_mo_src < n_occ || n_dst_ao < n_occ) {
    throw std::invalid_argument("insufficient orbitals for cross-basis occupied projection");
  }

  // Extract occupied block C_occ_src [n_src_ao, n_occ].
  std::vector<double> c_occ_src(n_src_ao * n_occ, 0.0);
  for (std::size_t mu = 0; mu < n_src_ao; ++mu) {
    for (std::size_t i = 0; i < n_occ; ++i) {
      c_occ_src[mu * n_occ + i] = c_mo_src[mu * n_mo_src + i];
    }
  }

  // Cross-basis AO overlap S_cross [n_dst_ao, n_src_ao] = <chi_dst | chi_src>.
  std::vector<double> s_cross(n_dst_ao * n_src_ao, 0.0);
  integrals::cross_overlap(obs_dst, obs_src, s_cross);

  // Form RHS = S_cross * C_occ_src [n_dst_ao, n_occ].
  std::vector<double> rhs(n_dst_ao * n_occ, 0.0);
  tensor::cpu_gemm('N', 'N', n_dst_ao, n_occ, n_src_ao, s_cross.data(), c_occ_src.data(),
                   rhs.data(), 1.0, 0.0, plan);

  // Invert S_dst in its linearly independent eigenspace: C_proj = S_dst^+ * RHS.
  std::vector<double> s_dst_sym = dst_one_e.overlap;
  for (std::size_t i = 0; i < n_dst_ao; ++i) {
    for (std::size_t j = i + 1; j < n_dst_ao; ++j) {
      const double sym = 0.5 * (s_dst_sym[i * n_dst_ao + j] + s_dst_sym[j * n_dst_ao + i]);
      s_dst_sym[i * n_dst_ao + j] = sym;
      s_dst_sym[j * n_dst_ao + i] = sym;
    }
  }
  const auto s_eig = tensor::cpu_symmetric_eigen(std::move(s_dst_sym), n_dst_ao, plan);
  const double max_s = s_eig.values.empty() ? 0.0 : s_eig.values.back();
  const double s_cutoff = std::max(1.0e-12, 1.0e-10 * std::max(1.0, max_s));
  std::vector<double> u_t_rhs(n_dst_ao * n_occ, 0.0);
  tensor::cpu_gemm('T', 'N', n_dst_ao, n_occ, n_dst_ao, s_eig.vectors.data(), rhs.data(),
                   u_t_rhs.data(), 1.0, 0.0, plan);
  for (std::size_t k = 0; k < n_dst_ao; ++k) {
    const double inv_s = (s_eig.values[k] > s_cutoff) ? (1.0 / s_eig.values[k]) : 0.0;
    for (std::size_t i = 0; i < n_occ; ++i) {
      u_t_rhs[k * n_occ + i] *= inv_s;
    }
  }
  std::vector<double> c_proj(n_dst_ao * n_occ, 0.0);
  tensor::cpu_gemm('N', 'N', n_dst_ao, n_occ, n_dst_ao, s_eig.vectors.data(), u_t_rhs.data(),
                   c_proj.data(), 1.0, 0.0, plan);

  // Metric Gram matrix G = C_proj^T S_dst C_proj = C_proj^T RHS [n_occ, n_occ].
  // Because C_proj = S_dst^+ RHS and S_dst C_proj = P_dst RHS, G is SPD whenever the
  // projected occupied span retains full rank n_occ in the target basis.
  std::vector<double> s_cproj(n_dst_ao * n_occ, 0.0);
  std::vector<double> gram(n_occ * n_occ, 0.0);
  tensor::cpu_gemm('N', 'N', n_dst_ao, n_occ, n_dst_ao, dst_one_e.overlap.data(), c_proj.data(),
                   s_cproj.data(), 1.0, 0.0, plan);
  tensor::cpu_gemm('T', 'N', n_occ, n_occ, n_dst_ao, c_proj.data(), s_cproj.data(), gram.data(),
                   1.0, 0.0, plan);
  for (std::size_t i = 0; i < n_occ; ++i) {
    for (std::size_t j = i + 1; j < n_occ; ++j) {
      const double sym = 0.5 * (gram[i * n_occ + j] + gram[j * n_occ + i]);
      gram[i * n_occ + j] = sym;
      gram[j * n_occ + i] = sym;
    }
  }
  const auto g_eig = tensor::cpu_symmetric_eigen(std::move(gram), n_occ, plan);
  const double min_eig = g_eig.values.front();
  if (!std::isfinite(min_eig) || min_eig <= 1.0e-10) {
    throw std::runtime_error(
        "cross-basis occupied projection became rank-deficient in target basis (min_eig=" +
        std::to_string(min_eig) + ")");
  }

  // Lowdin orthonormalize: C_occ_dst = C_proj * (U_g diag(lambda^{-1/2}) U_g^T).
  std::vector<double> g_inv_sqrt(n_occ * n_occ, 0.0);
  std::vector<double> u_scaled(n_occ * n_occ, 0.0);
  for (std::size_t i = 0; i < n_occ; ++i) {
    for (std::size_t k = 0; k < n_occ; ++k) {
      u_scaled[i * n_occ + k] = g_eig.vectors[i * n_occ + k] / std::sqrt(g_eig.values[k]);
    }
  }
  tensor::cpu_gemm('N', 'T', n_occ, n_occ, n_occ, u_scaled.data(), g_eig.vectors.data(),
                   g_inv_sqrt.data(), 1.0, 0.0, plan);

  CrossBasisProjectionResult out;
  out.mo_occ_dst.assign(n_dst_ao * n_occ, 0.0);
  tensor::cpu_gemm('N', 'N', n_dst_ao, n_occ, n_occ, c_proj.data(), g_inv_sqrt.data(),
                   out.mo_occ_dst.data(), 1.0, 0.0, plan);
  out.density.assign(n_dst_ao * n_dst_ao, 0.0);
  tensor::cpu_gemm('N', 'T', n_dst_ao, n_dst_ao, n_occ, out.mo_occ_dst.data(),
                   out.mo_occ_dst.data(), out.density.data(), 1.0, 0.0, plan);
  // Symmetrize D_dst to remove floating-point transpose asymmetry.
  for (std::size_t i = 0; i < n_dst_ao; ++i) {
    for (std::size_t j = i + 1; j < n_dst_ao; ++j) {
      const double sym = 0.5 * (out.density[i * n_dst_ao + j] + out.density[j * n_dst_ao + i]);
      out.density[i * n_dst_ao + j] = sym;
      out.density[j * n_dst_ao + i] = sym;
    }
  }
  out.min_singular_value = std::sqrt(std::max(0.0, min_eig));
  out.projection_residual = std::sqrt(std::max(0.0, 1.0 - std::min(1.0, min_eig)));
  return out;
}

F12FocalSanityGateReport evaluate_f12_focal_sanity_gates(const F12FocalSanityGateInput& input) {
  constexpr double kKcalPerHartree = 627.5094740631;
  // Size-intensive zero-reference gate thresholds calibrated across ~1,400 molecules (#3528).
  constexpr double kGateAHfNonmonotonicRatio = 0.02;
  constexpr double kGateAHfStepRatioMax = 0.65;
  constexpr double kGateAHfMinDtEh = 1.0e-4;
  constexpr double kGateAMp2NonmonotonicKcalPerE = 0.02;
  constexpr double kGateBOrdTDiffUpperKcalPerE = 0.0;
  constexpr double kGateBOrdTDiffLowerKcalPerE = -0.60;
  constexpr double kGateBOrdTMp2RatioMax = 0.095;
  constexpr double kGateBOrdTMp2MinDenomEh = 1.0e-3;
  constexpr double kGateBCcIncDiffKcalPerE = 1.0;
  constexpr double kGateBOrdHfDiffWarnKcalPerE = 5.0;
  constexpr double kGateCCabsPositiveKcalPerE = 0.01;
  constexpr double kGateDD1Warn = 0.05;
  constexpr double kGateDMaxT2Warn = 0.12;
  constexpr double kGateDSpinContamWarn = 0.15;

  F12FocalSanityGateReport rep;
  rep.n_valence_electrons = input.n_valence_electrons;
  const double n_ve = static_cast<double>(std::max<std::size_t>(1, input.n_valence_electrons));

  const auto hf_d = finite_opt(input.hf_d);
  const auto hf_t = finite_opt(input.hf_t);
  const auto hf_q = finite_opt(input.hf_q);
  const auto hfc_d = finite_opt(input.hf_cabs_d);
  const auto hfc_t = finite_opt(input.hf_cabs_t);
  const auto hfc_q = finite_opt(input.hf_cabs_q);
  const auto mp2_t = finite_opt(input.mp2_f12_t);
  const auto mp2_q = finite_opt(input.mp2_f12_q);
  const auto cc_d = finite_opt(input.cc_inc_d);
  const auto cc_t = finite_opt(input.cc_inc_t);
  const auto ot_d = finite_opt(input.ord_t_d);
  const auto ot_t = finite_opt(input.ord_t_t);
  const auto hfo_d = finite_opt(input.hf_ord_d);
  const auto hfo_t = finite_opt(input.hf_ord_t);

  // Gate A: SCF & MP2-F12 cross-basis monotonicity.
  if (hf_d.has_value() && hf_t.has_value() && hf_q.has_value()) {
    const double dhf_dt = *hf_t - *hf_d;
    const double dhf_tq = *hf_q - *hf_t;
    const double abs_dt = std::abs(dhf_dt);
    if (abs_dt > kGateAHfMinDtEh) {
      const double ratio = dhf_tq / abs_dt;
      if (dhf_tq > kGateAHfNonmonotonicRatio * abs_dt) {
        const std::string flag = "gate_a_hf_nonmonotonic(ratio=" + std::to_string(ratio) + ")";
        rep.gate_a_hard_flags.push_back(flag);
        rep.quarantine_reasons.push_back(flag);
      } else if (std::abs(ratio) > kGateAHfStepRatioMax) {
        const std::string w =
            "gate_a_hf_slow_convergence(|ratio|=" + std::to_string(std::abs(ratio)) + ")";
        rep.gate_a_warnings.push_back(w);
        rep.warnings.push_back(w);
      }
    }
  }
  if (mp2_t.has_value() && mp2_q.has_value() && input.n_valence_electrons >= 2) {
    const double dmp2_per_e = (*mp2_q - *mp2_t) * kKcalPerHartree / n_ve;
    if (dmp2_per_e > kGateAMp2NonmonotonicKcalPerE) {
      const std::string flag =
          "gate_a_mp2_nonmonotonic(" + std::to_string(dmp2_per_e) + " kcal/mol/e)";
      rep.gate_a_hard_flags.push_back(flag);
      rep.quarantine_reasons.push_back(flag);
    }
  }

  // Gate B: (T) & Delta-CC cross-basis consistency + ordinary vs F12 HF reference cross-check.
  if (ot_d.has_value() && ot_t.has_value() && input.n_valence_electrons >= 3) {
    const double d_ordt_per_e = (*ot_t - *ot_d) * kKcalPerHartree / n_ve;
    if (d_ordt_per_e > kGateBOrdTDiffUpperKcalPerE || d_ordt_per_e < kGateBOrdTDiffLowerKcalPerE) {
      const std::string flag =
          "gate_b_ordT_step_out_of_range(" + std::to_string(d_ordt_per_e) + " kcal/mol/e)";
      rep.gate_b_hard_flags.push_back(flag);
      rep.quarantine_reasons.push_back(flag);
    }
  }
  if (ot_t.has_value() && mp2_t.has_value() && input.n_valence_electrons >= 3 &&
      std::abs(*mp2_t) > kGateBOrdTMp2MinDenomEh) {
    const double ratio = *ot_t / *mp2_t;
    if (ratio < 0.0 || ratio > kGateBOrdTMp2RatioMax) {
      const std::string flag = "gate_b_ordT_mp2_ratio_out_of_range(" + std::to_string(ratio) + ")";
      rep.gate_b_hard_flags.push_back(flag);
      rep.quarantine_reasons.push_back(flag);
    }
  }
  if (cc_d.has_value() && cc_t.has_value() && input.n_valence_electrons >= 2) {
    const double dcc_per_e = std::abs(*cc_t - *cc_d) * kKcalPerHartree / n_ve;
    if (dcc_per_e > kGateBCcIncDiffKcalPerE) {
      const std::string flag = "gate_b_cc_inc_jump(" + std::to_string(dcc_per_e) + " kcal/mol/e)";
      rep.gate_b_hard_flags.push_back(flag);
      rep.quarantine_reasons.push_back(flag);
    }
  }
  if (hfo_d.has_value() && hf_d.has_value()) {
    const double diff_d = (*hfo_d - *hf_d) * kKcalPerHartree / n_ve;
    if (diff_d < -kGateBOrdHfDiffWarnKcalPerE) {
      const std::string w =
          "gate_b_hf_ord_D_below_f12_D(" + std::to_string(diff_d) + " kcal/mol/e)";
      rep.gate_b_warnings.push_back(w);
      rep.warnings.push_back(w);
    }
  }
  if (hfo_t.has_value() && hf_t.has_value()) {
    const double diff_t = (*hfo_t - *hf_t) * kKcalPerHartree / n_ve;
    if (diff_t < -kGateBOrdHfDiffWarnKcalPerE) {
      const std::string w =
          "gate_b_hf_ord_T_below_f12_T(" + std::to_string(diff_t) + " kcal/mol/e)";
      rep.gate_b_warnings.push_back(w);
      rep.warnings.push_back(w);
    }
  }

  // Gate C: CABS singles positivity & soft unbound-anion diagnostic.
  auto check_cabs = [&](const char* card, const std::optional<double>& e_hfc,
                        const std::optional<double>& e_hf) {
    if (e_hfc.has_value() && e_hf.has_value()) {
      const double cabs_per_e = (*e_hfc - *e_hf) * kKcalPerHartree / n_ve;
      if (cabs_per_e > kGateCCabsPositiveKcalPerE) {
        const std::string flag = std::string("gate_c_positive_cabs_") + card + "(" +
                                 std::to_string(cabs_per_e) + " kcal/mol/e)";
        rep.gate_c_hard_flags.push_back(flag);
        rep.quarantine_reasons.push_back(flag);
      }
    }
  };
  check_cabs("D", hfc_d, hf_d);
  check_cabs("T", hfc_t, hf_t);
  check_cabs("Q", hfc_q, hf_q);

  const auto homo = finite_opt(input.homo_energy);
  if (input.charge < 0 && homo.has_value() && *homo > 0.0) {
    rep.hf_unbound_anion = true;
    const std::string w = "hf_unbound_anion(HOMO=" + std::to_string(*homo) + " Eh)";
    rep.gate_c_warnings.push_back(w);
    rep.warnings.push_back(w);
  }

  // Gate D: Multireference, spin contamination, and read-only RHF->UHF external stability flags.
  const auto d1 = finite_opt(input.d1_diagnostic);
  const auto mt2 = finite_opt(input.max_abs_t2);
  const auto sc = finite_opt(input.spin_contamination);
  if (d1.has_value() && *d1 > kGateDD1Warn) {
    const std::string w = "gate_d_multireference_d1(" + std::to_string(*d1) + ")";
    rep.gate_d_warnings.push_back(w);
    rep.warnings.push_back(w);
  }
  if (mt2.has_value() && *mt2 > kGateDMaxT2Warn) {
    const std::string w = "gate_d_multireference_t2(" + std::to_string(*mt2) + ")";
    rep.gate_d_warnings.push_back(w);
    rep.warnings.push_back(w);
  }
  if (sc.has_value() && *sc > kGateDSpinContamWarn) {
    const std::string w = "gate_d_spin_contamination(" + std::to_string(*sc) + ")";
    rep.gate_d_warnings.push_back(w);
    rep.warnings.push_back(w);
  }
  if (input.external_stable.has_value() && !(*input.external_stable)) {
    std::string w = "gate_d_rhf_to_uhf_external_unstable";
    if (input.external_lowest_eigenvalue.has_value() &&
        std::isfinite(*input.external_lowest_eigenvalue)) {
      w += "(lambda=" + std::to_string(*input.external_lowest_eigenvalue) + ")";
    }
    rep.gate_d_warnings.push_back(w);
    rep.warnings.push_back(w);
  }

  rep.quarantined = !rep.quarantine_reasons.empty();
  rep.passed = !rep.quarantined;
  return rep;
}

SameRootDiagnostic check_same_root_continuity_cpu(
    const core::System& obs_ref, const std::vector<double>& c_mo_ref, std::size_t n_occ,
    std::size_t n_cabs_ref, const core::System& obs_disp, const std::vector<double>& c_mo_disp,
    std::size_t n_cabs_disp, double min_sigma_threshold, bool strict,
    const tensor::CpuLinalgPlan& plan) {
  if (n_occ == 0) {
    throw std::invalid_argument("same-root continuity check requires n_occ > 0");
  }
  if (!std::isfinite(min_sigma_threshold) || min_sigma_threshold <= 0.0 ||
      min_sigma_threshold > 1.0) {
    throw std::invalid_argument("min_sigma_threshold must lie in (0, 1]");
  }
  const std::size_t n_obs_ao = integrals::build_integrals(obs_ref, false, false).nbf;
  if (c_mo_ref.size() % n_obs_ao != 0 || c_mo_disp.size() % n_obs_ao != 0) {
    throw std::invalid_argument("MO coefficient matrix size does not match OBS AO count");
  }
  const std::size_t n_mo_ref = c_mo_ref.size() / n_obs_ao;
  const std::size_t n_mo_disp = c_mo_disp.size() / n_obs_ao;
  if (n_mo_ref < n_occ || n_mo_disp < n_occ) {
    throw std::invalid_argument("MO coefficient matrix has fewer columns than n_occ");
  }

  // Build cross-geometry AO overlap S_cross [n_obs_ao, n_obs_ao] = <chi_ref | chi_disp>.
  std::vector<double> s_cross(n_obs_ao * n_obs_ao, 0.0);
  integrals::cross_overlap(obs_ref, obs_disp, s_cross);

  // Extract occupied blocks C_occ_ref, C_occ_disp [n_obs_ao, n_occ] and form M = C_ref^T S C_disp.
  std::vector<double> c_occ_ref(n_obs_ao * n_occ, 0.0);
  std::vector<double> c_occ_disp(n_obs_ao * n_occ, 0.0);
  for (std::size_t mu = 0; mu < n_obs_ao; ++mu) {
    for (std::size_t i = 0; i < n_occ; ++i) {
      c_occ_ref[mu * n_occ + i] = c_mo_ref[mu * n_mo_ref + i];
      c_occ_disp[mu * n_occ + i] = c_mo_disp[mu * n_mo_disp + i];
    }
  }
  std::vector<double> sc(n_obs_ao * n_occ, 0.0);
  std::vector<double> m_occ(n_occ * n_occ, 0.0);
  tensor::cpu_gemm('N', 'N', n_obs_ao, n_occ, n_obs_ao, s_cross.data(), c_occ_disp.data(),
                   sc.data(), 1.0, 0.0, plan);
  tensor::cpu_gemm('T', 'N', n_occ, n_occ, n_obs_ao, c_occ_ref.data(), sc.data(), m_occ.data(), 1.0,
                   0.0, plan);

  // Singular values of M are sqrt(eig(M^T M)).
  std::vector<double> gram(n_occ * n_occ, 0.0);
  tensor::cpu_gemm('T', 'N', n_occ, n_occ, n_occ, m_occ.data(), m_occ.data(), gram.data(), 1.0, 0.0,
                   plan);
  for (std::size_t i = 0; i < n_occ; ++i) {
    for (std::size_t j = i + 1; j < n_occ; ++j) {
      const double sym = 0.5 * (gram[i * n_occ + j] + gram[j * n_occ + i]);
      gram[i * n_occ + j] = sym;
      gram[j * n_occ + i] = sym;
    }
  }
  const auto eig = tensor::cpu_symmetric_eigen(std::move(gram), n_occ, plan);
  const double min_eig = std::max(0.0, eig.values.front());
  const double sigma_min = std::sqrt(min_eig);

  SameRootDiagnostic diag;
  diag.cabs_rank_matched = (n_cabs_ref == n_cabs_disp);
  diag.min_occupied_singular_value = sigma_min;
  diag.passed = diag.cabs_rank_matched && (sigma_min >= min_sigma_threshold);
  if (strict && !diag.passed) {
    throw std::runtime_error(
        "same-root continuity check failed: cabs_rank_ref=" + std::to_string(n_cabs_ref) +
        " cabs_rank_disp=" + std::to_string(n_cabs_disp) +
        " sigma_min=" + std::to_string(sigma_min));
  }
  return diag;
}

F12FocalResult execute_f12_focal_cpu(const F12FocalRequest& request) {
  validate_focal_request_geometry(request);
  const bool use_uhf = request.unrestricted || (request.primary_slot.obs_system.multiplicity != 1);

  // Optional Smooth DLPNO provider dispatch through the unified native local_cc focal engine.
  if (request.smooth_dlpno.enabled) {
    if (request.triples_model == F12TriplesModel::KohnTf12EnergyOnly) {
      throw std::invalid_argument(
          "F12FocalRequest smooth_dlpno provider does not support KohnTf12EnergyOnly; "
          "use None, OrdinaryT, or TPlus");
    }
    auto to_smooth_slot = [](const F12BasisSlot& s) {
      local_cc::SmoothDlpnoFocalSlot out{};
      out.obs_system = s.obs_system;
      if (!s.cabs_system.shells.empty()) {
        out.cabs_system = s.cabs_system;
      }
      out.df_aux_system = s.df_aux_system;
      out.df_jk_aux_system = s.df_jk_aux_system;
      out.cardinal = s.cardinal;
      out.slater_beta = s.slater_beta;
      return out;
    };
    const auto& sd = request.smooth_dlpno;
    local_cc::SmoothDlpnoFocalRequest sreq{};
    sreq.primary_slot = to_smooth_slot(request.primary_slot);
    if (request.high_cardinal_slot.has_value()) {
      sreq.high_cardinal_slot = to_smooth_slot(*request.high_cardinal_slot);
    }
    sreq.hf_cbs_alpha = request.hf_cbs_alpha;
    sreq.corr_cbs_exponent = request.corr_cbs_exponent;
    if (request.ccsd_slot.has_value()) {
      sreq.ccsd_slot = to_smooth_slot(*request.ccsd_slot);
    }
    if (request.high_ccsd_slot.has_value()) {
      sreq.high_ccsd_slot = to_smooth_slot(*request.high_ccsd_slot);
    }
    sreq.enable_f12 = request.ccsd_enable_f12 || !request.primary_slot.cabs_system.shells.empty();
    sreq.include_ccsd = request.ccsd_slot.has_value() || request.high_ccsd_slot.has_value();
    const bool use_tplus = sreq.include_ccsd && (request.triples_model == F12TriplesModel::TPlus) &&
                           request.ccsd_enable_f12;
    if (!sreq.include_ccsd) {
      sreq.triples_model = local_cc::SmoothFocalTriplesModel::None;
    } else if (request.triples_model == F12TriplesModel::ConventionalT ||
               (request.triples_model == F12TriplesModel::TPlus && !request.ccsd_enable_f12)) {
      sreq.triples_model = sd.use_local_t1 ? local_cc::SmoothFocalTriplesModel::LocalT1
                                           : local_cc::SmoothFocalTriplesModel::LocalT0;
    } else if (use_tplus) {
      sreq.triples_model = sd.use_local_t1 ? local_cc::SmoothFocalTriplesModel::LocalT1Plus
                                           : local_cc::SmoothFocalTriplesModel::LocalT0Plus;
    } else {
      sreq.triples_model = local_cc::SmoothFocalTriplesModel::None;
    }
    // Reconcile top-level and Smooth DLPNO frozen-core counts (#3588): reject conflicting nonzero
    // settings and enforce ΔCV core-space compatibility against the effective frozen-core count.
    if (request.n_frozen_core != 0 && sd.n_frozen_core != 0 &&
        request.n_frozen_core != sd.n_frozen_core) {
      throw std::invalid_argument(
          "F12FocalRequest conflicting frozen-core counts: request.n_frozen_core (" +
          std::to_string(request.n_frozen_core) + ") != smooth_dlpno.n_frozen_core (" +
          std::to_string(sd.n_frozen_core) + ")");
    }
    const std::size_t effective_frozen_core =
        sd.n_frozen_core != 0 ? sd.n_frozen_core : request.n_frozen_core;
    if (request.delta_cv_slot.has_value() &&
        request.delta_cv_slot->options.n_frozen_valence != effective_frozen_core) {
      throw std::invalid_argument(
          "F12FocalRequest incompatible core spaces for Smooth DLPNO: "
          "delta_cv_slot.options.n_frozen_valence (" +
          std::to_string(request.delta_cv_slot->options.n_frozen_valence) +
          ") must equal effective frozen-core count (" + std::to_string(effective_frozen_core) +
          ")");
    }
    // Configure RHF & UHF Smooth DLPNO options from F12FocalSmoothDlpnoOptions.
    auto& ro = sreq.rhf_options;
    ro.spatial_cc_options.enable_pao_domain = !sd.full_canonical && sd.enable_pao_domain;
    ro.spatial_cc_options.pao_lo = sd.pao_lo;
    ro.spatial_cc_options.pao_hi = sd.pao_hi;
    ro.spatial_cc_options.enable_local_fitting = !sd.full_canonical && sd.enable_local_fitting;
    ro.spatial_cc_options.fit_lo = sd.fit_lo;
    ro.spatial_cc_options.fit_hi = sd.fit_hi;
    ro.spatial_cc_options.fit_gamma = sd.fit_gamma;
    ro.spatial_cc_options.enable_pair_screening = !sd.full_canonical && sd.enable_pair_screening;
    ro.spatial_cc_options.pair_lo = sd.pair_lo;
    ro.spatial_cc_options.pair_hi = sd.pair_hi;
    ro.spatial_cc_options.mp2_mode = (!sd.full_canonical && sd.enable_mp2_pno)
                                         ? local_cc::SmoothMp2Mode::SmoothMp2Pno
                                         : local_cc::SmoothMp2Mode::FullParent;
    ro.spatial_cc_options.mp2_n_lo = sd.mp2_n_lo;
    ro.spatial_cc_options.mp2_n_hi = sd.mp2_n_hi;
    ro.spatial_cc_options.ccsd_options.mode = sd.full_canonical
                                                  ? local_cc::SmoothPnoMode::FullCanonical
                                                  : local_cc::SmoothPnoMode::SmoothQuintic;
    ro.spatial_cc_options.ccsd_options.n_lo = sd.pno_n_lo;
    ro.spatial_cc_options.ccsd_options.n_hi = sd.pno_n_hi;
    ro.spatial_cc_options.ccsd_options.localize_occupied = sd.localize_occupied;
    ro.spatial_cc_options.ccsd_options.n_frozen_core = effective_frozen_core;
    ro.enable_tno_filter = !sd.full_canonical && sd.enable_tno_filter;
    ro.tno_lo = sd.tno_lo;
    ro.tno_hi = sd.tno_hi;
    ro.enable_triple_screening = !sd.full_canonical && sd.enable_triple_screening;
    ro.triple_lo = sd.triple_lo;
    ro.triple_hi = sd.triple_hi;
    ro.enable_triple_local_fitting = !sd.full_canonical && sd.enable_triple_local_fitting;
    ro.triple_fit_lo = sd.triple_fit_lo;
    ro.triple_fit_hi = sd.triple_fit_hi;
    ro.triple_fit_gamma = sd.triple_fit_gamma;

    auto& uo = sreq.uhf_options;
    uo.mode = sd.full_canonical ? local_cc::SmoothPnoMode::FullCanonical
                                : local_cc::SmoothPnoMode::SmoothQuintic;
    uo.n_lo = sd.pno_n_lo;
    uo.n_hi = sd.pno_n_hi;
    uo.enable_pao_domain = !sd.full_canonical && sd.enable_pao_domain;
    uo.pao_lo = sd.pao_lo;
    uo.pao_hi = sd.pao_hi;
    uo.enable_local_fitting = !sd.full_canonical && sd.enable_local_fitting;
    uo.fit_lo = sd.fit_lo;
    uo.fit_hi = sd.fit_hi;
    uo.fit_gamma = sd.fit_gamma;
    uo.enable_pair_screening = !sd.full_canonical && sd.enable_pair_screening;
    uo.pair_lo = sd.pair_lo;
    uo.pair_hi = sd.pair_hi;
    uo.mp2_mode = (!sd.full_canonical && sd.enable_mp2_pno) ? local_cc::SmoothMp2Mode::SmoothMp2Pno
                                                            : local_cc::SmoothMp2Mode::FullParent;
    uo.mp2_n_lo = sd.mp2_n_lo;
    uo.mp2_n_hi = sd.mp2_n_hi;
    uo.localize_occupied = sd.localize_occupied;
    uo.n_frozen_core = effective_frozen_core;
    uo.enable_tno_filter = !sd.full_canonical && sd.enable_tno_filter;
    uo.tno_lo = sd.tno_lo;
    uo.tno_hi = sd.tno_hi;
    uo.enable_triple_screening = !sd.full_canonical && sd.enable_triple_screening;
    uo.triple_lo = sd.triple_lo;
    uo.triple_hi = sd.triple_hi;

    sreq.force_uhf = request.unrestricted;
    sreq.delta_cv_slot = request.delta_cv_slot;
    sreq.delta_sr_slot = request.delta_sr_slot;
    sreq.compute_forces = request.compute_forces;
    sreq.cross_basis_warm_start = request.cross_basis_warm_start;
    sreq.metric_relative_threshold = request.metric_relative_threshold;
    sreq.cabs_eigenvalue_threshold = request.cabs_eigenvalue_threshold;
    sreq.linalg_plan = request.linalg_plan;

    const auto sres = local_cc::execute_smooth_dlpno_focal_cpu(sreq);
    F12FocalResult out{};
    out.total_energy = sres.total_energy;
    out.total_forces = sres.total_forces;
    out.hf_cabs_energy = sres.hf_cabs_energy;
    out.mp2_f12_corr_energy = sres.local_mp2_f12_energy;
    out.delta_ccsd_f12b_energy = sres.local_cc_increment_energy;
    out.triples_energy = sres.local_triples_energy;
    out.delta_cv_energy = sres.delta_cv_energy;
    out.delta_sr_energy = sres.delta_sr_energy;
    out.is_unrestricted = sres.provenance.is_open_shell_uhf;
    out.used_smooth_dlpno = true;
    out.is_hybrid_f12_conventional_cc = sres.provenance.is_hybrid_f12_conventional_cc;
    out.contraction_work = sres.provenance.contraction_work;
    out.slot_continuity_states = sres.slot_continuity_states;
    if (!out.slot_continuity_states.empty()) {
      const auto& pstate = out.slot_continuity_states.front();
      out.primary_n_occ = pstate.n_occ;
      out.primary_n_occ_beta = pstate.n_occ_beta;
      out.primary_n_cabs = pstate.n_cabs;
      out.primary_n_obs_ao = pstate.n_obs_ao;
      out.primary_mo_coefficients_obs = pstate.mo_coefficients_obs;
      out.primary_mo_coefficients_obs_beta = pstate.mo_coefficients_obs_beta;
    } else if (!sres.provenance.cabs_ranks.empty()) {
      out.primary_n_cabs = sres.provenance.cabs_ranks.front();
    }
    // Honor closed-shell SCF stability controls requested on F12FocalRequest so Smooth dispatch
    // never silently ignores enforce_internal_stability / check_external_stability /
    // stability_options.
    F12FocalSanityGateInput gate_in{};
    gate_in.n_valence_electrons = out.is_unrestricted ? (out.primary_n_occ + out.primary_n_occ_beta)
                                                      : (2 * out.primary_n_occ);
    gate_in.charge = request.primary_slot.obs_system.charge;
    if (!use_uhf && (request.enforce_internal_stability || request.check_external_stability)) {
      scf::DfRhfStabilitySolveOptions scf_opts{};
      scf_opts.metric_relative_threshold = request.metric_relative_threshold;
      scf_opts.check_internal_stability = request.enforce_internal_stability;
      scf_opts.follow_instability = request.enforce_internal_stability;
      scf_opts.check_external_stability = request.check_external_stability;
      scf_opts.stability = request.stability_options;
      scf_opts.stability.linalg_plan = request.linalg_plan;
      scf_opts.linalg_plan = request.linalg_plan;
      const auto solved = scf::run_df_rhf_with_stability_cpu(
          request.primary_slot.obs_system, request.primary_slot.df_aux_system, scf_opts);
      out.diagnostics.homo_energy = solved.homo_energy;
      out.diagnostics.lumo_energy = solved.lumo_energy;
      out.diagnostics.primary_stability_restarts = solved.stability_restarts;
      gate_in.homo_energy = solved.homo_energy;
      if (request.enforce_internal_stability) {
        out.diagnostics.primary_internal_stability = solved.internal_stability;
        const double hf_diff = std::abs(solved.total_energy - sres.primary_hf_energy);
        if (solved.internal_stability.status != scf::OrbitalStabilityStatus::CertifiedStable ||
            !std::isfinite(hf_diff) || hf_diff > 1.0e-7) {
          throw std::runtime_error(
              "F12FocalRequest smooth_dlpno primary RHF root failed internal stability "
              "certification or diverged from stability-verified DF-RHF root (|dE_HF| = " +
              std::to_string(hf_diff) + ")");
        }
      }
      if (solved.external_stability_checked) {
        out.diagnostics.primary_external_stability = solved.external_stability;
        gate_in.external_stable =
            (solved.external_stability.status != scf::OrbitalStabilityStatus::Unstable);
        gate_in.external_lowest_eigenvalue = solved.external_stability.lowest_eigenvalue;
      }
    }
    // Populate cardinal-indexed bare HF, HF+CABS, MP2-F12, and unweighted CC endpoints so Gates A,
    // B, C, and D run on Smooth dispatch rather than returning a default unevaluated pass report.
    auto record_cardinal = [](int cardinal, std::optional<double> hf_bare_e, double hf_cabs_e,
                              double mp2_f12_e, F12FocalSanityGateInput& g) {
      if (cardinal == 2) {
        if (hf_bare_e.has_value()) g.hf_d = *hf_bare_e;
        g.hf_cabs_d = hf_cabs_e;
        g.mp2_f12_d = mp2_f12_e;
      } else if (cardinal == 3) {
        if (hf_bare_e.has_value()) g.hf_t = *hf_bare_e;
        g.hf_cabs_t = hf_cabs_e;
        g.mp2_f12_t = mp2_f12_e;
      } else if (cardinal == 4) {
        if (hf_bare_e.has_value()) g.hf_q = *hf_bare_e;
        g.hf_cabs_q = hf_cabs_e;
        g.mp2_f12_q = mp2_f12_e;
      }
    };
    auto record_cc_inc = [](int cardinal, double cc_inc_e, F12FocalSanityGateInput& g) {
      if (cardinal == 2) {
        g.cc_inc_d = cc_inc_e;
      } else if (cardinal == 3) {
        g.cc_inc_t = cc_inc_e;
      }
    };
    double prim_hf_cabs = 0.0, prim_mp2_f12 = 0.0, hi_hf_cabs = 0.0, hi_mp2_f12 = 0.0;
    bool has_prim_hf = false, has_prim_mp2 = false, has_hi_hf = false, has_hi_mp2 = false;
    double cc_lo_inc = 0.0, cc_hi_inc = 0.0;
    bool has_cc_lo = false, has_cc_hi = false;
    for (const auto& c : sres.components) {
      out.components.push_back(F12FocalComponentRecord{c.name, c.weight, c.energy, c.forces});
      if (c.name == "hf_cabs" || c.name == "hf_cabs_low") {
        prim_hf_cabs = c.energy;
        has_prim_hf = true;
      } else if (c.name == "local_mp2_f12" || c.name == "local_mp2_f12_low") {
        prim_mp2_f12 = c.energy;
        has_prim_mp2 = true;
      } else if (c.name == "hf_cabs_high") {
        hi_hf_cabs = c.energy;
        has_hi_hf = true;
      } else if (c.name == "local_mp2_f12_high") {
        hi_mp2_f12 = c.energy;
        has_hi_mp2 = true;
      } else if (c.name == "local_cc_increment" || c.name == "local_cc_increment_low") {
        cc_lo_inc = c.energy;
        has_cc_lo = true;
      } else if (c.name == "local_cc_increment_high") {
        cc_hi_inc = c.energy;
        has_cc_hi = true;
      }
    }
    if (has_prim_hf && has_prim_mp2) {
      record_cardinal(request.primary_slot.cardinal, sres.primary_hf_energy, prim_hf_cabs,
                      prim_mp2_f12, gate_in);
    }
    if (request.high_cardinal_slot.has_value() && has_hi_hf && has_hi_mp2) {
      record_cardinal(request.high_cardinal_slot->cardinal, sres.high_cardinal_hf_energy,
                      hi_hf_cabs, hi_mp2_f12, gate_in);
    }
    if (has_cc_lo) {
      const int cc_lo_cardinal = request.ccsd_slot.has_value() ? request.ccsd_slot->cardinal
                                                               : request.primary_slot.cardinal;
      record_cc_inc(cc_lo_cardinal, cc_lo_inc, gate_in);
    }
    if (request.high_ccsd_slot.has_value() && has_cc_hi) {
      record_cc_inc(request.high_ccsd_slot->cardinal, cc_hi_inc, gate_in);
    }
    out.sanity_report = evaluate_f12_focal_sanity_gates(gate_in);
    return out;
  }

  if (request.high_ccsd_slot.has_value()) {
    throw std::invalid_argument(
        "F12FocalRequest high_ccsd_slot is only supported when smooth_dlpno.enabled is true");
  }

  // Guard (#3588 Part 1.2): reject incompatible additive ΔCV requests where the valence
  // calculation uses a different frozen-core space than ΔCV's valence branch (e.g., adding a
  // nonzero ΔCV to an all-active valence calculation would double-count core correlation).
  if (request.delta_cv_slot.has_value() &&
      request.delta_cv_slot->options.n_frozen_valence != request.n_frozen_core) {
    throw std::invalid_argument(
        "F12FocalRequest incompatible core spaces: delta_cv_slot.options.n_frozen_valence (" +
        std::to_string(request.delta_cv_slot->options.n_frozen_valence) +
        ") must equal request.n_frozen_core (" + std::to_string(request.n_frozen_core) +
        ") to avoid double-counting or omitting core correlation");
  }

  if (request.compute_forces && request.triples_model == F12TriplesModel::KohnTf12EnergyOnly) {
    throw std::invalid_argument(
        "Köhn (T)-F12 is energy-only; use evaluate_focal_richardson_fd_forces_cpu (#3202/#3206)");
  }

  const std::size_t n_coords = request.primary_slot.obs_system.atoms.size() * 3;
  F12FocalResult out;
  out.is_unrestricted = use_uhf;

  auto push_component = [&](std::string name, double weight, double energy,
                            std::vector<double> forces) {
    if (request.compute_forces && forces.size() != n_coords) {
      throw std::runtime_error("focal component force vector length mismatch for " + name);
    }
    if (!request.compute_forces) {
      forces.assign(n_coords, 0.0);
    }
    out.components.push_back(
        F12FocalComponentRecord{std::move(name), weight, energy, std::move(forces)});
  };

  // Validate CBS parameters up front before launching expensive slot calculations.
  double w_hf_hi = 0.0, w_hf_low = 1.0, w_corr_hi = 0.0, w_corr_low = 1.0;
  if (request.high_cardinal_slot.has_value()) {
    const auto& hi = *request.high_cardinal_slot;
    if (request.primary_slot.cardinal <= 0 || hi.cardinal <= request.primary_slot.cardinal) {
      throw std::invalid_argument(
          "two-point CBS extrapolation requires 0 < primary_slot.cardinal < "
          "high_cardinal_slot.cardinal");
    }
    if (!std::isfinite(request.hf_cbs_alpha) || request.hf_cbs_alpha <= 0.0 ||
        !std::isfinite(request.corr_cbs_exponent) || request.corr_cbs_exponent <= 0.0) {
      throw std::invalid_argument("CBS extrapolation parameters must be finite and positive");
    }
    // Exact linear CBS weights (w_low + w_hi = 1) using cancellation-/overflow-free expm1:
    //   HF+CABS: exp(-alpha * n) -> w_hi = 1 / (1 - exp(-alpha*(n2 - n1)))
    //   Corr:    n^{-p}          -> w_hi = 1 / (1 - (n1 / n2)^p)
    const double n1 = static_cast<double>(request.primary_slot.cardinal);
    const double n2 = static_cast<double>(hi.cardinal);
    const double hf_denom = -std::expm1(-request.hf_cbs_alpha * (n2 - n1));
    const double corr_denom = -std::expm1(request.corr_cbs_exponent * std::log(n1 / n2));
    w_hf_hi = 1.0 / hf_denom;
    w_hf_low = 1.0 - w_hf_hi;
    w_corr_hi = 1.0 / corr_denom;
    w_corr_low = 1.0 - w_corr_hi;
    if (!std::isfinite(w_hf_hi) || !std::isfinite(w_hf_low) || !std::isfinite(w_corr_hi) ||
        !std::isfinite(w_corr_low)) {
      throw std::invalid_argument("CBS extrapolation produced non-finite weights");
    }
  }

  // 1. Primary (or lower-cardinal) HF+CABS & MP2-F12 slot.
  const auto low_opts = make_mp2_options(request.primary_slot, request, request.compute_forces,
                                         use_uhf, !use_uhf && request.check_external_stability);
  const auto low_res = compute_molecular_df_mp2_f12_cpu(
      request.primary_slot.obs_system, request.primary_slot.cabs_system,
      request.primary_slot.df_aux_system, low_opts);
  out.contraction_work += low_res.contraction_work;
  out.primary_n_occ = low_res.n_occ;
  out.primary_n_occ_beta = low_res.is_unrestricted ? low_res.n_occ_beta : 0;
  out.primary_n_cabs = low_res.n_cabs;
  out.primary_n_obs_ao = low_res.n_obs_ao;
  out.primary_mo_coefficients_obs = low_res.mo_coefficients_obs;
  out.primary_mo_coefficients_obs_beta = low_res.mo_coefficients_obs_beta;
  out.diagnostics.homo_energy = low_res.homo_energy;
  out.diagnostics.lumo_energy = low_res.lumo_energy;
  out.diagnostics.s_squared = 0.0;
  out.diagnostics.spin_contamination = 0.0;
  out.diagnostics.primary_stability_restarts = low_res.stability_restarts;
  out.diagnostics.primary_internal_stability = low_res.internal_stability;
  out.diagnostics.primary_external_stability = low_res.external_stability;
  out.slot_continuity_states.push_back(F12FocalSlotContinuityState{
      "primary", low_res.n_occ, low_res.is_unrestricted ? low_res.n_occ_beta : 0, low_res.n_cabs,
      low_res.n_obs_ao, low_res.mo_coefficients_obs, low_res.mo_coefficients_obs_beta});

  F12FocalSanityGateInput gate_in{};
  gate_in.n_valence_electrons = 2 * low_res.n_occ;
  gate_in.charge = request.primary_slot.obs_system.charge;
  gate_in.homo_energy = low_res.homo_energy;
  gate_in.s_squared = 0.0;
  gate_in.spin_contamination = 0.0;
  if (low_res.external_stability.has_value()) {
    gate_in.external_stable =
        (low_res.external_stability->status != scf::OrbitalStabilityStatus::Unstable);
    gate_in.external_lowest_eigenvalue = low_res.external_stability->lowest_eigenvalue;
  }
  auto record_cardinal_low_order = [&](int cardinal, double hf_e, double hf_cabs_e,
                                       double mp2_f12_e) {
    if (cardinal == 2) {
      gate_in.hf_d = hf_e;
      gate_in.hf_cabs_d = hf_cabs_e;
      gate_in.mp2_f12_d = mp2_f12_e;
    } else if (cardinal == 3) {
      gate_in.hf_t = hf_e;
      gate_in.hf_cabs_t = hf_cabs_e;
      gate_in.mp2_f12_t = mp2_f12_e;
    } else if (cardinal == 4) {
      gate_in.hf_q = hf_e;
      gate_in.hf_cabs_q = hf_cabs_e;
      gate_in.mp2_f12_q = mp2_f12_e;
    }
  };

  auto sum_forces = [&](const std::vector<double>& a, const std::vector<double>& b,
                        const char* label) {
    if (request.compute_forces && (a.size() != n_coords || b.size() != n_coords)) {
      throw std::runtime_error(std::string("focal force vector length mismatch for ") + label);
    }
    std::vector<double> s(n_coords, 0.0);
    if (request.compute_forces) {
      for (std::size_t c = 0; c < n_coords; ++c) {
        s[c] = a[c] + b[c];
      }
    }
    return s;
  };

  const double low_hf_cabs_e = low_res.hf_energy + low_res.cabs_singles_energy;
  const double low_mp2_f12_e = low_res.mp2_ordinary_energy + low_res.f12_correction_energy;
  record_cardinal_low_order(request.primary_slot.cardinal, low_res.hf_energy, low_hf_cabs_e,
                            low_mp2_f12_e);
  const auto low_hf_cabs_f =
      sum_forces(low_res.hf_forces, low_res.cabs_singles_forces, "primary hf+cabs");
  const auto low_mp2_f12_f =
      sum_forces(low_res.mp2_ordinary_forces, low_res.f12_correction_forces, "primary mp2+f12");

  if (!request.high_cardinal_slot.has_value()) {
    push_component("hf_cabs", 1.0, low_hf_cabs_e, low_hf_cabs_f);
    push_component("mp2_f12_corr", 1.0, low_mp2_f12_e, low_mp2_f12_f);
    out.hf_cabs_energy = low_hf_cabs_e;
    out.mp2_f12_corr_energy = low_mp2_f12_e;
  } else {
    const auto& hi = *request.high_cardinal_slot;
    auto hi_opts = make_mp2_options(hi, request, request.compute_forces, use_uhf, false);
    if (!use_uhf && request.cross_basis_warm_start) {
      hi_opts.initial_density =
          try_project_warm_density(request.primary_slot.obs_system, low_res.mo_coefficients_obs,
                                   low_res.n_occ, hi.obs_system, request.linalg_plan);
    }
    MolecularDfMp2F12Result hi_res;
    try {
      hi_res = compute_molecular_df_mp2_f12_cpu(hi.obs_system, hi.cabs_system, hi.df_aux_system,
                                                hi_opts);
    } catch (const std::runtime_error&) {
      if (hi_opts.initial_density.empty()) {
        throw;
      }
      hi_opts.initial_density.clear();
      hi_res = compute_molecular_df_mp2_f12_cpu(hi.obs_system, hi.cabs_system, hi.df_aux_system,
                                                hi_opts);
    }
    out.contraction_work += hi_res.contraction_work;
    out.slot_continuity_states.push_back(F12FocalSlotContinuityState{
        "high_cardinal", hi_res.n_occ, hi_res.is_unrestricted ? hi_res.n_occ_beta : 0,
        hi_res.n_cabs, hi_res.n_obs_ao, hi_res.mo_coefficients_obs,
        hi_res.mo_coefficients_obs_beta});

    const double hi_hf_cabs_e = hi_res.hf_energy + hi_res.cabs_singles_energy;
    const double hi_mp2_f12_e = hi_res.mp2_ordinary_energy + hi_res.f12_correction_energy;
    record_cardinal_low_order(hi.cardinal, hi_res.hf_energy, hi_hf_cabs_e, hi_mp2_f12_e);
    const auto hi_hf_cabs_f =
        sum_forces(hi_res.hf_forces, hi_res.cabs_singles_forces, "high_cardinal hf+cabs");
    const auto hi_mp2_f12_f = sum_forces(hi_res.mp2_ordinary_forces, hi_res.f12_correction_forces,
                                         "high_cardinal mp2+f12");

    push_component("hf_cabs_low", w_hf_low, low_hf_cabs_e, low_hf_cabs_f);
    push_component("hf_cabs_high", w_hf_hi, hi_hf_cabs_e, hi_hf_cabs_f);
    push_component("mp2_f12_corr_low", w_corr_low, low_mp2_f12_e, low_mp2_f12_f);
    push_component("mp2_f12_corr_high", w_corr_hi, hi_mp2_f12_e, hi_mp2_f12_f);
    out.hf_cabs_energy = w_hf_low * low_hf_cabs_e + w_hf_hi * hi_hf_cabs_e;
    out.mp2_f12_corr_energy = w_corr_low * low_mp2_f12_e + w_corr_hi * hi_mp2_f12_e;
  }

  // 2. Optional high-level ΔCCSD-F12b + selectable triples slot (#3201/#3202/#3530).
  if (request.ccsd_slot.has_value()) {
    const auto& cs = *request.ccsd_slot;
    MolecularDfCcsdF12Options cc_opts{};
    cc_opts.mp2_f12 = make_mp2_options(cs, request, request.compute_forces, use_uhf, false);
    cc_opts.enable_f12 = request.ccsd_enable_f12;
    cc_opts.triples_model = request.triples_model;
    if (!use_uhf && request.cross_basis_warm_start) {
      cc_opts.mp2_f12.initial_density =
          try_project_warm_density(request.primary_slot.obs_system, low_res.mo_coefficients_obs,
                                   low_res.n_occ, cs.obs_system, request.linalg_plan);
    }
    MolecularDfCcsdF12Result cc_res;
    try {
      cc_res = compute_molecular_df_ccsd_f12b_cpu(cs.obs_system, cs.cabs_system, cs.df_aux_system,
                                                  cc_opts);
    } catch (const std::runtime_error&) {
      if (cc_opts.mp2_f12.initial_density.empty()) {
        throw;
      }
      cc_opts.mp2_f12.initial_density.clear();
      cc_res = compute_molecular_df_ccsd_f12b_cpu(cs.obs_system, cs.cabs_system, cs.df_aux_system,
                                                  cc_opts);
    }
    out.contraction_work += cc_res.contraction_work;
    out.delta_ccsd_f12b_energy = cc_res.delta_ccsd_f12b_energy;
    out.triples_energy = cc_res.triples_energy;
    out.diagnostics.t1_diagnostic = cc_res.t1_diagnostic;
    out.diagnostics.d1_diagnostic = cc_res.d1_diagnostic;
    out.diagnostics.max_abs_t1 = cc_res.max_abs_t1;
    out.diagnostics.max_abs_t2 = cc_res.max_abs_t2;
    gate_in.t1_diagnostic = cc_res.t1_diagnostic;
    gate_in.d1_diagnostic = cc_res.d1_diagnostic;
    gate_in.max_abs_t1 = cc_res.max_abs_t1;
    gate_in.max_abs_t2 = cc_res.max_abs_t2;
    if (cs.cardinal == 2) {
      gate_in.cc_inc_d = cc_res.delta_ccsd_f12b_energy;
      if (!request.ccsd_enable_f12 && request.triples_model == F12TriplesModel::ConventionalT) {
        gate_in.ord_t_d = cc_res.triples_energy;
        gate_in.hf_ord_d = cc_res.hf_energy;
      }
    } else if (cs.cardinal == 3) {
      gate_in.cc_inc_t = cc_res.delta_ccsd_f12b_energy;
      if (!request.ccsd_enable_f12 && request.triples_model == F12TriplesModel::ConventionalT) {
        gate_in.ord_t_t = cc_res.triples_energy;
        gate_in.hf_ord_t = cc_res.hf_energy;
      }
    }
    out.slot_continuity_states.push_back(F12FocalSlotContinuityState{
        "ccsd", cc_res.n_occ, cc_res.is_unrestricted ? cc_res.n_occ_beta : 0, cc_res.n_cabs,
        cc_res.n_obs_ao, cc_res.mo_coefficients_obs, cc_res.mo_coefficients_obs_beta});
    push_component("delta_ccsd_f12b", 1.0, cc_res.delta_ccsd_f12b_energy,
                   cc_res.delta_ccsd_f12b_forces);
    if (request.triples_model != F12TriplesModel::None) {
      push_component("triples", 1.0, cc_res.triples_energy, cc_res.triples_forces);
    }
  }

  // 3. Optional additive ΔCV correction slot (#3205, #3530).
  if (request.delta_cv_slot.has_value()) {
    const auto& cv_slot = *request.delta_cv_slot;
    F12CorrectionOptions cv_opts = cv_slot.options;
    cv_opts.compute_forces = request.compute_forces;
    cv_opts.unrestricted =
        use_uhf || cv_opts.unrestricted || (cv_slot.obs_system.multiplicity != 1);
    cv_opts.linalg_plan = request.linalg_plan;
    if (!cv_opts.unrestricted && request.cross_basis_warm_start &&
        cv_opts.initial_density.empty()) {
      cv_opts.initial_density =
          try_project_warm_density(request.primary_slot.obs_system, low_res.mo_coefficients_obs,
                                   low_res.n_occ, cv_slot.obs_system, request.linalg_plan);
    }
    DeltaCvResult cv_res;
    try {
      cv_res = compute_delta_cv_df_mp2_cpu(cv_slot.obs_system, cv_slot.df_aux_system, cv_opts);
    } catch (const std::runtime_error&) {
      if (cv_opts.initial_density.empty()) {
        throw;
      }
      cv_opts.initial_density.clear();
      cv_res = compute_delta_cv_df_mp2_cpu(cv_slot.obs_system, cv_slot.df_aux_system, cv_opts);
    }
    out.delta_cv_energy = cv_res.delta_cv_energy;
    push_component("delta_cv", 1.0, cv_res.delta_cv_energy, cv_res.delta_cv_forces);
  }

  // 4. Optional additive ΔSR (Full X2C-1e / DLU-X2C-1e + mixed ECP) slot (#3205, #3530).
  if (request.delta_sr_slot.has_value()) {
    const auto& sr_slot = *request.delta_sr_slot;
    F12CorrectionOptions sr_opts = sr_slot.options;
    sr_opts.compute_forces = request.compute_forces;
    sr_opts.unrestricted =
        use_uhf || sr_opts.unrestricted || (sr_slot.obs_system.multiplicity != 1);
    sr_opts.linalg_plan = request.linalg_plan;
    if (!sr_opts.unrestricted && request.cross_basis_warm_start &&
        sr_opts.initial_density.empty()) {
      sr_opts.initial_density =
          try_project_warm_density(request.primary_slot.obs_system, low_res.mo_coefficients_obs,
                                   low_res.n_occ, sr_slot.obs_system, request.linalg_plan);
    }
    DeltaSrResult sr_res;
    try {
      sr_res = compute_delta_sr_df_mp2_cpu(sr_slot.obs_system, sr_slot.df_aux_system, sr_opts);
    } catch (const std::runtime_error&) {
      if (sr_opts.initial_density.empty()) {
        throw;
      }
      sr_opts.initial_density.clear();
      sr_res = compute_delta_sr_df_mp2_cpu(sr_slot.obs_system, sr_slot.df_aux_system, sr_opts);
    }
    out.delta_sr_energy = sr_res.delta_sr_total_energy;
    push_component("delta_sr", 1.0, sr_res.delta_sr_total_energy, sr_res.delta_sr_total_forces);
  }

  // 5. Execute build-time AOT linear focal combination with identical weights on energy and forces.
  const std::size_t n_comp = out.components.size();
  std::vector<double> weights(n_comp, 0.0);
  std::vector<double> comp_e(n_comp, 0.0);
  std::vector<double> comp_f(n_comp * n_coords, 0.0);
  for (std::size_t k = 0; k < n_comp; ++k) {
    weights[k] = out.components[k].weight;
    comp_e[k] = out.components[k].energy;
    std::copy_n(out.components[k].forces.data(), n_coords, comp_f.data() + k * n_coords);
  }
  const auto combined =
      combine_focal_components_cpu(weights, comp_e, comp_f, n_coords, request.linalg_plan);
  out.total_energy = combined.total_energy;
  out.contraction_work += combined.contraction_work;
  if (request.compute_forces) {
    out.total_forces = combined.total_force;
  }
  out.sanity_report = evaluate_f12_focal_sanity_gates(gate_in);
  return out;
}

F12FocalRichardsonFdResult evaluate_focal_richardson_fd_forces_cpu(
    const F12FocalRequest& request, const std::vector<std::size_t>& coords, double step_bohr,
    double min_sigma_threshold) {
  if (!std::isfinite(step_bohr) || step_bohr <= 0.0) {
    throw std::invalid_argument("Richardson FD step_bohr must be finite and positive");
  }
  F12FocalRequest ref_req = request;
  ref_req.compute_forces = false;
  const auto ref = execute_f12_focal_cpu(ref_req);
  if (ref.slot_continuity_states.empty()) {
    throw std::runtime_error(
        "same-root continuity states unavailable for focal Richardson FD request");
  }

  const std::size_t n_coords = request.primary_slot.obs_system.atoms.size() * 3;
  F12FocalRichardsonFdResult out;
  out.reference_energy = ref.total_energy;
  out.forces.assign(n_coords, 0.0);
  out.min_observed_singular_value = 1.0;

  auto eval_disp = [&](std::size_t coord, double delta) -> double {
    const auto dreq = shifted_request(request, coord, delta);
    const auto dres = execute_f12_focal_cpu(dreq);
    if (dres.slot_continuity_states.size() != ref.slot_continuity_states.size()) {
      throw std::runtime_error("same-root continuity slot count mismatch across displacement");
    }
    auto obs_for_slot = [](const F12FocalRequest& req,
                           const std::string& slot_name) -> const core::System& {
      if (slot_name == "primary") return req.primary_slot.obs_system;
      if (slot_name == "high_cardinal" && req.high_cardinal_slot.has_value()) {
        return req.high_cardinal_slot->obs_system;
      }
      if (slot_name == "ccsd" && req.ccsd_slot.has_value()) {
        return req.ccsd_slot->obs_system;
      }
      if (slot_name == "high_ccsd" && req.high_ccsd_slot.has_value()) {
        return req.high_ccsd_slot->obs_system;
      }
      throw std::runtime_error("unknown focal continuity slot: " + slot_name);
    };
    for (std::size_t s = 0; s < ref.slot_continuity_states.size(); ++s) {
      const auto& rs = ref.slot_continuity_states[s];
      const auto& ds = dres.slot_continuity_states[s];
      if (rs.slot_name != ds.slot_name || rs.n_occ != ds.n_occ || rs.n_occ_beta != ds.n_occ_beta) {
        throw std::runtime_error("same-root continuity slot metadata mismatch for " + rs.slot_name);
      }
      const auto diag = check_same_root_continuity_cpu(
          obs_for_slot(request, rs.slot_name), rs.mo_coefficients_obs, rs.n_occ, rs.n_cabs,
          obs_for_slot(dreq, ds.slot_name), ds.mo_coefficients_obs, ds.n_cabs, min_sigma_threshold,
          true, request.linalg_plan);
      out.min_observed_singular_value =
          std::min(out.min_observed_singular_value, diag.min_occupied_singular_value);
      if (rs.n_occ_beta > 0 && !rs.mo_coefficients_obs_beta.empty()) {
        const auto diag_b = check_same_root_continuity_cpu(
            obs_for_slot(request, rs.slot_name), rs.mo_coefficients_obs_beta, rs.n_occ_beta,
            rs.n_cabs, obs_for_slot(dreq, ds.slot_name), ds.mo_coefficients_obs_beta, ds.n_cabs,
            min_sigma_threshold, true, request.linalg_plan);
        out.min_observed_singular_value =
            std::min(out.min_observed_singular_value, diag_b.min_occupied_singular_value);
      }
    }
    out.displacement_evaluations += 1;
    return dres.total_energy;
  };

  for (std::size_t coord : coords) {
    if (coord >= n_coords) {
      throw std::invalid_argument("requested FD coordinate out of range");
    }
    const double em2 = eval_disp(coord, -2.0 * step_bohr);
    const double em1 = eval_disp(coord, -step_bohr);
    const double ep1 = eval_disp(coord, step_bohr);
    const double ep2 = eval_disp(coord, 2.0 * step_bohr);
    out.forces[coord] = -(em2 - 8.0 * em1 + 8.0 * ep1 - ep2) / (12.0 * step_bohr);
  }
  return out;
}

}  // namespace generativeqc::f12
