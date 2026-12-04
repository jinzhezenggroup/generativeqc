#include "posthf/f12_focal.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "integrals/s_integrals.hpp"
#include "posthf/f12_runtime.hpp"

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
                                          bool compute_forces, bool use_uhf) {
  MolecularDfMp2F12Options opts{};
  opts.slater_beta = slot.slater_beta;
  opts.metric_relative_threshold = req.metric_relative_threshold;
  opts.cabs_eigenvalue_threshold = req.cabs_eigenvalue_threshold;
  opts.compute_forces = compute_forces;
  opts.unrestricted = use_uhf || (slot.obs_system.multiplicity != 1);
  opts.df_jk_aux_system = slot.df_jk_aux_system.has_value() ? &(*slot.df_jk_aux_system) : nullptr;
  opts.linalg_plan = req.linalg_plan;
  return opts;
}

}  // namespace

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
  const auto low_opts =
      make_mp2_options(request.primary_slot, request, request.compute_forces, use_uhf);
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
  out.slot_continuity_states.push_back(F12FocalSlotContinuityState{
      "primary", low_res.n_occ, low_res.is_unrestricted ? low_res.n_occ_beta : 0, low_res.n_cabs,
      low_res.n_obs_ao, low_res.mo_coefficients_obs, low_res.mo_coefficients_obs_beta});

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
    const auto hi_opts = make_mp2_options(hi, request, request.compute_forces, use_uhf);
    const auto hi_res =
        compute_molecular_df_mp2_f12_cpu(hi.obs_system, hi.cabs_system, hi.df_aux_system, hi_opts);
    out.contraction_work += hi_res.contraction_work;
    out.slot_continuity_states.push_back(F12FocalSlotContinuityState{
        "high_cardinal", hi_res.n_occ, hi_res.is_unrestricted ? hi_res.n_occ_beta : 0,
        hi_res.n_cabs, hi_res.n_obs_ao, hi_res.mo_coefficients_obs,
        hi_res.mo_coefficients_obs_beta});

    const double hi_hf_cabs_e = hi_res.hf_energy + hi_res.cabs_singles_energy;
    const double hi_mp2_f12_e = hi_res.mp2_ordinary_energy + hi_res.f12_correction_energy;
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
    cc_opts.mp2_f12 = make_mp2_options(cs, request, request.compute_forces, use_uhf);
    cc_opts.enable_f12 = request.ccsd_enable_f12;
    cc_opts.triples_model = request.triples_model;
    const auto cc_res = compute_molecular_df_ccsd_f12b_cpu(cs.obs_system, cs.cabs_system,
                                                           cs.df_aux_system, cc_opts);
    out.contraction_work += cc_res.contraction_work;
    out.delta_ccsd_f12b_energy = cc_res.delta_ccsd_f12b_energy;
    out.triples_energy = cc_res.triples_energy;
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
    const auto cv_res =
        compute_delta_cv_df_mp2_cpu(cv_slot.obs_system, cv_slot.df_aux_system, cv_opts);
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
    const auto sr_res =
        compute_delta_sr_df_mp2_cpu(sr_slot.obs_system, sr_slot.df_aux_system, sr_opts);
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
