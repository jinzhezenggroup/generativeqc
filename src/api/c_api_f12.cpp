#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "api/error.hpp"
#include "api/handles.hpp"
#include "generativeqc/f12.h"
#include "posthf/f12_focal.hpp"
#include "posthf/f12_molecular.hpp"
#include "posthf/f12_runtime.hpp"

struct generativeqc_f12_focal_report_v1 {
  // Private to this diagnostic build. Never borrows SCF or caller storage.
  struct RhfOccupied {
    std::size_t nao, nmo, nocc, ncabs;
    std::vector<double> columns;
  };
  generativeqc::f12::F12FocalSanityGateReport sanity_report;
  generativeqc::f12::F12FocalDiagnostics diagnostics;
  generativeqc::f12::F12EffectiveTriplesModel effective_triples_model{
      generativeqc::f12::F12EffectiveTriplesModel::None};
  std::string kohn_tf12_truncation;
  std::string tplus_decomposition_slot;
  double tplus_decomposition_weight{0.0};
  std::vector<double> tplus_mp2_occ_alpha;
  std::vector<double> tplus_f12_occ_alpha;
  std::vector<double> tplus_triples_occ_alpha;
  std::vector<double> tplus_scale_factors_alpha;
  std::vector<double> tplus_mp2_occ_beta;
  std::vector<double> tplus_f12_occ_beta;
  std::vector<double> tplus_triples_occ_beta;
  std::vector<double> tplus_scale_factors_beta;
  // Smooth DLPNO provenance & telemetry (#3621 §3b):
  bool used_smooth_dlpno{false};
  bool is_hybrid_f12_conventional_cc{false};
  bool is_pair_local_f12{false};
  bool used_local_delta_cv{false};
  bool smooth_pao_domain_active{false};
  bool smooth_mp2_pno_active{false};
  bool smooth_cc_pno_active{false};
  std::string smooth_f12_method_identity;
  std::string smooth_low_order_model_identity;
  double smooth_mean_pao_rank{0.0};
  double smooth_mean_mp2_pno_rank{0.0};
  double smooth_mean_pno_rank{0.0};
  double smooth_mean_local_fit_rank{0.0};
  double smooth_mean_local_cabs_rank{0.0};
  std::size_t smooth_correlation_work{0};
  std::size_t smooth_cuda_forward_batches{0};
  std::size_t smooth_cuda_forward_kernels{0};
  std::size_t smooth_cuda_reverse_batches{0};
  std::size_t smooth_cuda_reverse_kernels{0};
  std::size_t smooth_cuda_h2d_bytes{0};
  std::size_t smooth_cuda_d2h_bytes{0};
  std::size_t smooth_cuda_sync_count{0};
  std::size_t smooth_cuda_peak_device_bytes{0};
  std::size_t external_audit_budget{};
  std::vector<RhfOccupied> rhf_occupied;
};

namespace {

// Only the unbudgeted C request can opt into a separate host workspace.
// Zero, absent reports, UHF, and explicitly capped requests keep the old path.
std::size_t rhf_audit_budget(const generativeqc::f12::F12FocalRequest& req, bool wants_report,
                             const char* flag) noexcept {
  if (!wants_report || !req.check_external_stability || req.unrestricted ||
      req.host_memory_budget_bytes || !flag || std::string_view(flag) != "1")
    return 0;
  return std::size_t{1} << 30;
}

// Only an explicit diagnostic request may retain extra, unbudgeted host data.
// Capture after the entire solve, before publishing any part of the report.
void capture_rhf_occupied(const generativeqc::f12::F12FocalRequest& req,
                          const generativeqc::f12::F12FocalResult& res,
                          generativeqc_f12_focal_report_v1& report) {
  const char* flag = std::getenv("GQC_RHF_AUDIT_OCCUPIED");
  if (!flag || std::string_view(flag) != "1" || res.is_unrestricted || res.used_smooth_dlpno ||
      req.host_memory_budget_bytes != 0) {
    return;
  }
  std::vector<std::pair<std::string_view, int>> expected{{"primary", req.primary_slot.cardinal}};
  if (req.high_cardinal_slot) {
    expected.emplace_back("high_cardinal", req.high_cardinal_slot->cardinal);
  }
  if (req.ccsd_slot) expected.emplace_back("ccsd", req.ccsd_slot->cardinal);
  if (req.high_ccsd_slot) expected.emplace_back("high_ccsd", req.high_ccsd_slot->cardinal);
  if (req.triples_slot) expected.emplace_back("triples", req.triples_slot->cardinal);
  if (req.high_triples_slot) expected.emplace_back("high_triples", req.high_triples_slot->cardinal);
  if (req.delta_cv_slot) expected.emplace_back("delta_cv", 0);
  if (req.delta_sr_slot) {
    expected.emplace_back("delta_sr_nr", 0);
    expected.emplace_back("delta_sr_x2c", 0);
  }
  const auto& states = res.slot_continuity_states;
  const auto& slots = report.diagnostics.slot_stability_reports;
  if (states.size() != expected.size() || slots.size() != expected.size()) {
    throw std::runtime_error("RHF diagnostic slot coverage mismatch");
  }
  std::size_t remaining = (64u << 20) / sizeof(double);
  std::vector<generativeqc_f12_focal_report_v1::RhfOccupied> snapshot;
  snapshot.reserve(expected.size());
  for (std::size_t i = 0; i < expected.size(); ++i) {
    const auto& s = states[i];
    const auto& d = slots[i];
    const auto& c = s.mo_coefficients_obs;
    const auto nao = s.n_obs_ao, nocc = s.n_occ;
    const auto [name, cardinal] = expected[i];
    if (s.slot_name != name || d.slot_name != name || d.cardinal != cardinal || d.is_unrestricted ||
        s.n_occ_beta || !s.mo_coefficients_obs_beta.empty() ||
        !d.frozen_occupied_indices_beta.empty() || !nao || !nocc || c.size() % nao ||
        nocc > remaining / nao) {
      throw std::runtime_error("RHF diagnostic slot identity or capacity mismatch");
    }
    const auto nmo = c.size() / nao;
    if (nmo < nocc || nmo > nao ||
        !std::all_of(c.begin(), c.end(), [](double v) { return std::isfinite(v); })) {
      throw std::runtime_error("Invalid RHF diagnostic MO dimensions or coefficients");
    }
    if (i == 0 && (nao != res.primary_n_obs_ao || nocc != res.primary_n_occ ||
                   s.n_cabs != res.primary_n_cabs || c != res.primary_mo_coefficients_obs)) {
      throw std::runtime_error("RHF diagnostic primary state mismatch");
    }
    std::vector<bool> frozen(nocc, false);
    for (const auto j : d.frozen_occupied_indices) {
      if (j >= nocc || frozen[j]) throw std::runtime_error("Invalid RHF frozen index");
      frozen[j] = true;
    }
    remaining -= nao * nocc;
    snapshot.push_back({nao, nmo, nocc, s.n_cabs, std::vector<double>(nao * nocc)});
    for (std::size_t mu = 0; mu < nao; ++mu) {
      std::copy_n(c.data() + mu * nmo, nocc, snapshot.back().columns.data() + mu * nocc);
    }
  }
  report.rhf_occupied = std::move(snapshot);
}

generativeqc_f12_stability_status to_c_stability_status(
    const std::optional<generativeqc::scf::UhfStabilityResult>& st) noexcept {
  if (!st.has_value()) return GENERATIVEQC_F12_STABILITY_NOT_CHECKED;
  switch (st->status) {
    case generativeqc::scf::OrbitalStabilityStatus::CertifiedStable:
      return GENERATIVEQC_F12_STABILITY_CERTIFIED_STABLE;
    case generativeqc::scf::OrbitalStabilityStatus::Unstable:
      return GENERATIVEQC_F12_STABILITY_UNSTABLE;
    case generativeqc::scf::OrbitalStabilityStatus::InconclusiveSubspaceLimit:
      return GENERATIVEQC_F12_STABILITY_INCONCLUSIVE_SUBSPACE_LIMIT;
  }
  return GENERATIVEQC_F12_STABILITY_NOT_CHECKED;
}

generativeqc_f12_effective_triples_model to_c_effective_triples_model(
    generativeqc::f12::F12EffectiveTriplesModel model) noexcept {
  switch (model) {
    case generativeqc::f12::F12EffectiveTriplesModel::None:
      return GENERATIVEQC_F12_EFFECTIVE_TRIPLES_NONE;
    case generativeqc::f12::F12EffectiveTriplesModel::ConventionalT:
      return GENERATIVEQC_F12_EFFECTIVE_TRIPLES_CONVENTIONAL_T;
    case generativeqc::f12::F12EffectiveTriplesModel::TPlusF12CoupledAmplitudes:
      return GENERATIVEQC_F12_EFFECTIVE_TRIPLES_TPLUS_F12_COUPLED;
    case generativeqc::f12::F12EffectiveTriplesModel::TPlusConventionalAmplitudes:
      return GENERATIVEQC_F12_EFFECTIVE_TRIPLES_TPLUS_CONVENTIONAL_AMPLITUDES;
    case generativeqc::f12::F12EffectiveTriplesModel::KohnTf12EnergyOnly:
      return GENERATIVEQC_F12_EFFECTIVE_TRIPLES_KOHN_TF12_ENERGY_ONLY;
  }
  return GENERATIVEQC_F12_EFFECTIVE_TRIPLES_NONE;
}

generativeqc_f12_frozen_core_selection_method to_c_frozen_selection_method(
    generativeqc::f12::F12FrozenCoreSelectionMethod method) noexcept {
  switch (method) {
    case generativeqc::f12::F12FrozenCoreSelectionMethod::NumericCount:
      return GENERATIVEQC_F12_FROZEN_SELECT_NUMERIC_COUNT;
    case generativeqc::f12::F12FrozenCoreSelectionMethod::EnergyOrderedPolicy:
      return GENERATIVEQC_F12_FROZEN_SELECT_ENERGY_ORDERED_POLICY;
    case generativeqc::f12::F12FrozenCoreSelectionMethod::ShellCharacterPolicy:
      return GENERATIVEQC_F12_FROZEN_SELECT_SHELL_CHARACTER_POLICY;
    case generativeqc::f12::F12FrozenCoreSelectionMethod::ExplicitIndices:
      return GENERATIVEQC_F12_FROZEN_SELECT_EXPLICIT_INDICES;
  }
  return GENERATIVEQC_F12_FROZEN_SELECT_NUMERIC_COUNT;
}

generativeqc_f12_execution_backends_v1 to_c_backends(
    const generativeqc::f12::F12ExecutionBackends& b) noexcept {
  generativeqc_f12_execution_backends_v1 out{};
  out.overall_backend = b.overall_backend;
  out.energy_backend = b.energy_backend;
  out.response_backend = b.response_backend;
  out.force_backend = b.force_backend;
  return out;
}

bool map_frozen_core_policy(generativeqc_f12_frozen_core_policy raw,
                            std::optional<generativeqc::f12::F12FrozenCorePolicy>& out) {
  switch (raw) {
    case GENERATIVEQC_F12_FROZEN_CORE_COUNT:
      out.reset();
      return true;
    case GENERATIVEQC_F12_FROZEN_CORE_ALL_ACTIVE:
      out = generativeqc::f12::F12FrozenCorePolicy::AllActive;
      return true;
    case GENERATIVEQC_F12_FROZEN_CORE_VALENCE:
      out = generativeqc::f12::F12FrozenCorePolicy::ValenceFrozenCore;
      return true;
    case GENERATIVEQC_F12_FROZEN_CORE_VALENCE_SPD:
      out = generativeqc::f12::F12FrozenCorePolicy::ValenceFrozenCoreSpd;
      return true;
    case GENERATIVEQC_F12_FROZEN_CORE_CV_ACTIVE:
      out = generativeqc::f12::F12FrozenCorePolicy::CoreValenceActive;
      return true;
    default:
      return false;
  }
}

bool ranges_overlap(const void* a_ptr, std::size_t a_bytes, const void* b_ptr,
                    std::size_t b_bytes) noexcept {
  if (a_ptr == nullptr || b_ptr == nullptr || a_bytes == 0 || b_bytes == 0) {
    return false;
  }
  const auto a_begin = reinterpret_cast<std::uintptr_t>(a_ptr);
  const auto a_end = a_begin + static_cast<std::uintptr_t>(a_bytes);
  const auto b_begin = reinterpret_cast<std::uintptr_t>(b_ptr);
  const auto b_end = b_begin + static_cast<std::uintptr_t>(b_bytes);
  return a_begin < b_end && b_begin < a_end;
}

bool build_v2_options(const generativeqc_df_mp2_f12_descriptor_v2* descriptor, bool compute_forces,
                      generativeqc::f12::MolecularDfMp2F12Options& options, std::string& err) {
  constexpr uint32_t kKnownFlags = GENERATIVEQC_F12_FLAG_UNRESTRICTED |
                                   GENERATIVEQC_F12_FLAG_SHELL_CHARACTER_FROZEN_CORE |
                                   GENERATIVEQC_F12_FLAG_DISABLE_INTERNAL_STABILITY |
                                   GENERATIVEQC_F12_FLAG_CHECK_EXTERNAL_STABILITY |
                                   GENERATIVEQC_F12_FLAG_DISABLE_SHELL_GAP_GUARD;
  if ((descriptor->flags & ~kKnownFlags) != 0u) {
    err = "DF-MP2-F12 v2 descriptor contains unknown flags";
    return false;
  }
  if (!map_frozen_core_policy(descriptor->frozen_core_policy, options.frozen_core_policy)) {
    err = "DF-MP2-F12 v2 descriptor contains invalid frozen_core_policy";
    return false;
  }
  options.compute_forces = compute_forces;
  options.unrestricted = (descriptor->flags & GENERATIVEQC_F12_FLAG_UNRESTRICTED) != 0u;
  options.use_shell_character_frozen_core =
      (descriptor->flags & GENERATIVEQC_F12_FLAG_SHELL_CHARACTER_FROZEN_CORE) != 0u;
  options.enforce_internal_stability =
      (descriptor->flags & GENERATIVEQC_F12_FLAG_DISABLE_INTERNAL_STABILITY) == 0u;
  options.check_external_stability =
      (descriptor->flags & GENERATIVEQC_F12_FLAG_CHECK_EXTERNAL_STABILITY) != 0u;
  options.n_frozen_core = static_cast<std::size_t>(descriptor->n_frozen_core);
  if (descriptor->jk_auxiliary_system != nullptr) {
    options.df_jk_aux_system = &descriptor->jk_auxiliary_system->data;
  }
  if (!std::isfinite(descriptor->slater_beta) ||
      !std::isfinite(descriptor->metric_relative_threshold) ||
      !std::isfinite(descriptor->cabs_eigenvalue_threshold) ||
      !std::isfinite(descriptor->frozen_core_min_shell_gap_eh) ||
      descriptor->frozen_core_min_shell_gap_eh < 0.0) {
    err = "DF-MP2-F12 v2 descriptor contains non-finite or invalid floating-point option";
    return false;
  }
  if (descriptor->slater_beta != 0.0) {
    options.slater_beta = descriptor->slater_beta;
  }
  if (descriptor->metric_relative_threshold != 0.0) {
    options.metric_relative_threshold = descriptor->metric_relative_threshold;
  }
  if (descriptor->cabs_eigenvalue_threshold != 0.0) {
    options.cabs_eigenvalue_threshold = descriptor->cabs_eigenvalue_threshold;
  }
  if ((descriptor->flags & GENERATIVEQC_F12_FLAG_DISABLE_SHELL_GAP_GUARD) != 0u) {
    options.frozen_core_min_shell_gap_eh = 0.0;
  } else if (descriptor->frozen_core_min_shell_gap_eh != 0.0) {
    options.frozen_core_min_shell_gap_eh = descriptor->frozen_core_min_shell_gap_eh;
  }
  return true;
}

void write_v2_result(const generativeqc::f12::MolecularDfMp2F12Result& res,
                     generativeqc_df_mp2_f12_result_v2* output) noexcept {
  output->backends = to_c_backends(res.execution_backends);
  output->is_unrestricted = res.is_unrestricted ? 1u : 0u;
  output->scf_iterations = static_cast<uint32_t>(res.scf_iterations);
  output->hf_energy = res.hf_energy;
  output->cabs_singles_energy = res.cabs_singles_energy;
  output->mp2_ordinary_energy = res.mp2_ordinary_energy;
  output->f12_correction_energy = res.f12_correction_energy;
  output->total_energy = res.total_energy;
  output->cabs_max_residual = res.cabs_max_residual;
  output->s_squared = res.s_squared;
  output->spin_contamination = res.spin_contamination;
  output->n_occ_alpha = static_cast<uint64_t>(res.is_unrestricted ? res.n_occ_alpha : res.n_occ);
  output->n_occ_beta = static_cast<uint64_t>(res.is_unrestricted ? res.n_occ_beta : res.n_occ);
  output->n_vir_alpha = static_cast<uint64_t>(res.is_unrestricted ? res.n_vir_alpha : res.n_vir);
  output->n_vir_beta = static_cast<uint64_t>(res.is_unrestricted ? res.n_vir_beta : res.n_vir);
  output->n_cabs = static_cast<uint64_t>(res.n_cabs);
  output->n_aux = static_cast<uint64_t>(res.n_aux);
  output->n_aux_jk = static_cast<uint64_t>(res.n_aux_jk);
  output->n_obs_ao = static_cast<uint64_t>(res.n_obs_ao);
  output->n_frozen_core = static_cast<uint64_t>(res.n_frozen_core);
  output->contraction_work = static_cast<uint64_t>(res.contraction_work);
}

bool is_auxiliary_only_system(const generativeqc_system* sys) noexcept {
  return sys != nullptr && (sys->correlation_auxiliary || sys->ks_auxiliary || sys->scf_auxiliary ||
                            sys->f12_auxiliary);
}

generativeqc_status convert_basis_slot(const generativeqc_f12_basis_slot_v1* c_slot,
                                       const char* label, generativeqc::f12::F12BasisSlot& out,
                                       std::string& detail, bool require_cabs = true) {
  if (!generativeqc::api::valid_descriptor(c_slot)) {
    detail = std::string("F12 focal ") + label + " ABI mismatch";
    return GENERATIVEQC_STATUS_ABI_MISMATCH;
  }
  if (c_slot->orbital_system == nullptr || (require_cabs && c_slot->cabs_system == nullptr) ||
      c_slot->auxiliary_system == nullptr) {
    detail = std::string("F12 focal ") + label +
             (require_cabs ? " requires orbital, CABS, and auxiliary systems"
                           : " requires orbital and auxiliary systems");
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  if (is_auxiliary_only_system(c_slot->orbital_system)) {
    detail =
        std::string("F12 focal ") + label + " orbital_system cannot be an auxiliary-only handle";
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  out.obs_system = c_slot->orbital_system->data;
  if (c_slot->cabs_system != nullptr) {
    out.cabs_system = c_slot->cabs_system->data;
  } else {
    out.cabs_system = out.obs_system;
    out.cabs_system.shells.clear();
    out.cabs_system.ecp_terms.clear();
  }
  out.df_aux_system = c_slot->auxiliary_system->data;
  if (c_slot->jk_auxiliary_system != nullptr) {
    out.df_jk_aux_system = c_slot->jk_auxiliary_system->data;
  } else {
    out.df_jk_aux_system.reset();
  }
  if (c_slot->reserved != 0u) {
    detail = std::string("F12 focal ") + label + " reserved field must be zero";
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  if (c_slot->cardinal < 0 || !std::isfinite(c_slot->slater_beta)) {
    detail = std::string("F12 focal ") + label + " has invalid cardinal or slater_beta";
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  out.cardinal = (c_slot->cardinal != 0) ? static_cast<int>(c_slot->cardinal) : 3;
  out.slater_beta = (c_slot->slater_beta != 0.0) ? c_slot->slater_beta : 1.0;
  return GENERATIVEQC_STATUS_SUCCESS;
}

generativeqc_status convert_additive_slot(const generativeqc_f12_additive_slot_v1* c_slot,
                                          const char* label,
                                          generativeqc::f12::F12AdditiveSlot& out,
                                          std::string& detail) {
  if (!generativeqc::api::valid_descriptor(c_slot)) {
    detail = std::string("F12 focal ") + label + " ABI mismatch";
    return GENERATIVEQC_STATUS_ABI_MISMATCH;
  }
  if (c_slot->orbital_system == nullptr || c_slot->auxiliary_system == nullptr) {
    detail = std::string("F12 focal ") + label + " requires orbital and auxiliary systems";
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  if (is_auxiliary_only_system(c_slot->orbital_system)) {
    detail =
        std::string("F12 focal ") + label + " orbital_system cannot be an auxiliary-only handle";
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  out.obs_system = c_slot->orbital_system->data;
  out.df_aux_system = c_slot->auxiliary_system->data;
  if (c_slot->jk_auxiliary_system != nullptr) {
    out.df_jk_aux_system = c_slot->jk_auxiliary_system->data;
  } else {
    out.df_jk_aux_system.reset();
  }
  out.options.n_frozen_valence = static_cast<std::size_t>(c_slot->n_frozen_valence);
  out.options.n_frozen_cv = static_cast<std::size_t>(c_slot->n_frozen_cv);
  if (!map_frozen_core_policy(c_slot->frozen_core_policy, out.options.frozen_core_policy) ||
      !map_frozen_core_policy(c_slot->cv_frozen_core_policy, out.options.cv_frozen_core_policy)) {
    detail = std::string("F12 focal ") + label + " has invalid frozen_core_policy";
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  switch (c_slot->x2c_variant) {
    case GENERATIVEQC_F12_X2C_DLU_LOCAL_R:
      out.options.x2c.variant = generativeqc::integrals::X2c1eVariant::DluLocalR;
      break;
    case GENERATIVEQC_F12_X2C_DLU_MOLECULAR_R:
      out.options.x2c.variant = generativeqc::integrals::X2c1eVariant::DluMolecularR;
      break;
    case GENERATIVEQC_F12_X2C_FULL_1E:
      out.options.x2c.variant = generativeqc::integrals::X2c1eVariant::FullX2c1e;
      break;
    default:
      detail = std::string("F12 focal ") + label + " has invalid x2c_variant";
      return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  if (c_slot->reserved != 0u) {
    detail = std::string("F12 focal ") + label + " reserved field must be zero";
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  if (!std::isfinite(c_slot->metric_relative_threshold) ||
      !std::isfinite(c_slot->speed_of_light_au)) {
    detail = std::string("F12 focal ") + label + " has non-finite threshold or speed_of_light_au";
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  if (c_slot->metric_relative_threshold != 0.0) {
    out.options.metric_relative_threshold = c_slot->metric_relative_threshold;
  }
  if (c_slot->speed_of_light_au != 0.0) {
    out.options.x2c.speed_of_light = c_slot->speed_of_light_au;
  }
  return GENERATIVEQC_STATUS_SUCCESS;
}

std::size_t expected_focal_component_count(const generativeqc_f12_focal_request_v1* request,
                                           bool smooth_enabled = false) noexcept {
  std::size_t count = request->high_cardinal_slot != nullptr ? 4u : 2u;
  const bool has_cc =
      (request->ccsd_slot != nullptr) || (smooth_enabled && request->high_ccsd_slot != nullptr);
  if (has_cc) {
    const std::size_t cc_endpoints = request->high_ccsd_slot != nullptr ? 2u : 1u;
    count += cc_endpoints;
    if (request->triples_slot == nullptr &&
        request->triples_model != GENERATIVEQC_F12_TRIPLES_NONE) {
      count += cc_endpoints;
    }
  }
  if (request->triples_slot != nullptr) {
    count += (request->high_triples_slot != nullptr) ? 2u : 1u;
  }
  if (request->delta_cv_slot != nullptr) count += 1u;
  if (request->delta_sr_slot != nullptr) count += 1u;
  return count;
}

generativeqc_status convert_smooth_dlpno_options(
    const generativeqc_f12_focal_smooth_dlpno_options_v1* c_opts,
    generativeqc::f12::F12FocalSmoothDlpnoOptions& out, std::string& err) {
  out = generativeqc::f12::F12FocalSmoothDlpnoOptions{};
  if (c_opts == nullptr) {
    return GENERATIVEQC_STATUS_SUCCESS;
  }
  if (!generativeqc::api::valid_descriptor(c_opts)) {
    err = "F12 focal smooth_dlpno options ABI mismatch";
    return GENERATIVEQC_STATUS_ABI_MISMATCH;
  }
  if (c_opts->reserved != 0u) {
    err = "F12 focal smooth_dlpno options reserved field must be zero";
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  constexpr uint32_t kKnownSmoothFlags =
      GENERATIVEQC_F12_SMOOTH_DLPNO_ENABLED | GENERATIVEQC_F12_SMOOTH_DLPNO_FULL_CANONICAL |
      GENERATIVEQC_F12_SMOOTH_DLPNO_DISABLE_LOCALIZE_OCCUPIED |
      GENERATIVEQC_F12_SMOOTH_DLPNO_ENABLE_MP2_PNO |
      GENERATIVEQC_F12_SMOOTH_DLPNO_ENABLE_PAO_DOMAIN |
      GENERATIVEQC_F12_SMOOTH_DLPNO_ENABLE_LOCAL_FITTING |
      GENERATIVEQC_F12_SMOOTH_DLPNO_ENABLE_PAIR_SCREENING |
      GENERATIVEQC_F12_SMOOTH_DLPNO_USE_LOCAL_T1 | GENERATIVEQC_F12_SMOOTH_DLPNO_ENABLE_TNO_FILTER |
      GENERATIVEQC_F12_SMOOTH_DLPNO_ENABLE_TRIPLE_SCREENING |
      GENERATIVEQC_F12_SMOOTH_DLPNO_ENABLE_TRIPLE_LOCAL_FITTING |
      GENERATIVEQC_F12_SMOOTH_DLPNO_USE_PAIR_LOCAL_F12 |
      GENERATIVEQC_F12_SMOOTH_DLPNO_ENABLE_LOCAL_CABS |
      GENERATIVEQC_F12_SMOOTH_DLPNO_USE_LOCAL_DELTA_CV;
  if ((c_opts->flags & ~kKnownSmoothFlags) != 0u) {
    err = "F12 focal smooth_dlpno options contains unknown flags";
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  const double all_floats[] = {
      c_opts->pno_n_lo,      c_opts->pno_n_hi,         c_opts->mp2_n_lo,  c_opts->mp2_n_hi,
      c_opts->pao_lo,        c_opts->pao_hi,           c_opts->fit_lo,    c_opts->fit_hi,
      c_opts->fit_gamma,     c_opts->pair_lo,          c_opts->pair_hi,   c_opts->tno_lo,
      c_opts->tno_hi,        c_opts->triple_lo,        c_opts->triple_hi, c_opts->triple_fit_lo,
      c_opts->triple_fit_hi, c_opts->triple_fit_gamma, c_opts->cabs_lo,   c_opts->cabs_hi,
  };
  for (double v : all_floats) {
    if (!std::isfinite(v) || v < 0.0) {
      err = "F12 focal smooth_dlpno options contains non-finite or negative floating-point value";
      return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    }
  }
  const bool enabled = (c_opts->flags & GENERATIVEQC_F12_SMOOTH_DLPNO_ENABLED) != 0u;
  if (!enabled) {
    bool any_nonzero = (c_opts->flags != 0u || c_opts->n_frozen_core != 0u);
    for (double v : all_floats) {
      if (v != 0.0) any_nonzero = true;
    }
    if (any_nonzero) {
      err =
          "F12 focal smooth_dlpno options sets Smooth DLPNO parameters without "
          "GENERATIVEQC_F12_SMOOTH_DLPNO_ENABLED";
      return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    }
    return GENERATIVEQC_STATUS_SUCCESS;
  }

  out.enabled = true;
  out.full_canonical = (c_opts->flags & GENERATIVEQC_F12_SMOOTH_DLPNO_FULL_CANONICAL) != 0u;
  out.localize_occupied =
      (c_opts->flags & GENERATIVEQC_F12_SMOOTH_DLPNO_DISABLE_LOCALIZE_OCCUPIED) == 0u;
  out.n_frozen_core = static_cast<std::size_t>(c_opts->n_frozen_core);
  out.enable_mp2_pno = (c_opts->flags & GENERATIVEQC_F12_SMOOTH_DLPNO_ENABLE_MP2_PNO) != 0u;
  out.enable_pao_domain = (c_opts->flags & GENERATIVEQC_F12_SMOOTH_DLPNO_ENABLE_PAO_DOMAIN) != 0u;
  out.enable_local_fitting =
      (c_opts->flags & GENERATIVEQC_F12_SMOOTH_DLPNO_ENABLE_LOCAL_FITTING) != 0u;
  out.enable_pair_screening =
      (c_opts->flags & GENERATIVEQC_F12_SMOOTH_DLPNO_ENABLE_PAIR_SCREENING) != 0u;
  out.use_local_t1 = (c_opts->flags & GENERATIVEQC_F12_SMOOTH_DLPNO_USE_LOCAL_T1) != 0u;
  out.enable_tno_filter = (c_opts->flags & GENERATIVEQC_F12_SMOOTH_DLPNO_ENABLE_TNO_FILTER) != 0u;
  out.enable_triple_screening =
      (c_opts->flags & GENERATIVEQC_F12_SMOOTH_DLPNO_ENABLE_TRIPLE_SCREENING) != 0u;
  out.enable_triple_local_fitting =
      (c_opts->flags & GENERATIVEQC_F12_SMOOTH_DLPNO_ENABLE_TRIPLE_LOCAL_FITTING) != 0u;
  out.use_pair_local_f12 = (c_opts->flags & GENERATIVEQC_F12_SMOOTH_DLPNO_USE_PAIR_LOCAL_F12) != 0u;
  out.enable_local_cabs = (c_opts->flags & GENERATIVEQC_F12_SMOOTH_DLPNO_ENABLE_LOCAL_CABS) != 0u;
  out.use_local_delta_cv = (c_opts->flags & GENERATIVEQC_F12_SMOOTH_DLPNO_USE_LOCAL_DELTA_CV) != 0u;

  auto apply_window = [&](double raw_lo, double raw_hi, double& dst_lo, double& dst_hi,
                          const char* name) -> bool {
    if (raw_lo == 0.0 && raw_hi == 0.0) return true;
    if (raw_lo != 0.0) dst_lo = raw_lo;
    if (raw_hi != 0.0) dst_hi = raw_hi;
    if (!(dst_lo < dst_hi)) {
      err = std::string("F12 focal smooth_dlpno invalid window ") + name + " (requires lo < hi)";
      return false;
    }
    return true;
  };
  if (!apply_window(c_opts->pno_n_lo, c_opts->pno_n_hi, out.pno_n_lo, out.pno_n_hi, "pno") ||
      !apply_window(c_opts->mp2_n_lo, c_opts->mp2_n_hi, out.mp2_n_lo, out.mp2_n_hi, "mp2_pno") ||
      !apply_window(c_opts->pao_lo, c_opts->pao_hi, out.pao_lo, out.pao_hi, "pao") ||
      !apply_window(c_opts->fit_lo, c_opts->fit_hi, out.fit_lo, out.fit_hi, "fit") ||
      !apply_window(c_opts->pair_lo, c_opts->pair_hi, out.pair_lo, out.pair_hi, "pair") ||
      !apply_window(c_opts->tno_lo, c_opts->tno_hi, out.tno_lo, out.tno_hi, "tno") ||
      !apply_window(c_opts->triple_lo, c_opts->triple_hi, out.triple_lo, out.triple_hi, "triple") ||
      !apply_window(c_opts->triple_fit_lo, c_opts->triple_fit_hi, out.triple_fit_lo,
                    out.triple_fit_hi, "triple_fit") ||
      !apply_window(c_opts->cabs_lo, c_opts->cabs_hi, out.cabs_lo, out.cabs_hi, "cabs")) {
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  if (c_opts->fit_gamma != 0.0) out.fit_gamma = c_opts->fit_gamma;
  if (c_opts->triple_fit_gamma != 0.0) out.triple_fit_gamma = c_opts->triple_fit_gamma;
  return GENERATIVEQC_STATUS_SUCCESS;
}

}  // namespace

extern "C" {

generativeqc_status generativeqc_df_mp2_f12_energy_v1(
    generativeqc_context* context, const generativeqc_df_mp2_f12_descriptor_v1* descriptor,
    generativeqc_df_mp2_f12_result_v1* output) {
  if (context == nullptr) {
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  std::lock_guard<std::recursive_mutex> lock(context->mutex);
  if (descriptor == nullptr || output == nullptr) {
    generativeqc::api::set_detail_nothrow(&context->last_detail,
                                          "DF-MP2-F12 descriptor and output must be non-null");
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  if (!generativeqc::api::valid_descriptor(descriptor) ||
      !generativeqc::api::valid_descriptor(output)) {
    generativeqc::api::set_detail_nothrow(&context->last_detail,
                                          "DF-MP2-F12 descriptor or result ABI mismatch");
    return GENERATIVEQC_STATUS_ABI_MISMATCH;
  }
  if (descriptor->orbital_system == nullptr || descriptor->cabs_system == nullptr ||
      descriptor->auxiliary_system == nullptr) {
    generativeqc::api::set_detail_nothrow(
        &context->last_detail, "DF-MP2-F12 requires orbital, CABS, and DF auxiliary systems");
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  if (is_auxiliary_only_system(descriptor->orbital_system)) {
    generativeqc::api::set_detail_nothrow(
        &context->last_detail, "DF-MP2-F12 orbital_system cannot be an auxiliary-only handle");
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  if (descriptor->orbital_system->data.multiplicity != 1) {
    generativeqc::api::set_detail_nothrow(
        &context->last_detail,
        "generativeqc_df_mp2_f12_energy_v1 is closed-shell only (multiplicity must be 1)");
    return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
  }

  try {
    generativeqc::f12::MolecularDfMp2F12Options options{};
    if (descriptor->slater_beta != 0.0) {
      options.slater_beta = descriptor->slater_beta;
    }
    if (descriptor->metric_relative_threshold != 0.0) {
      options.metric_relative_threshold = descriptor->metric_relative_threshold;
    }
    if (descriptor->cabs_eigenvalue_threshold != 0.0) {
      options.cabs_eigenvalue_threshold = descriptor->cabs_eigenvalue_threshold;
    }

    const bool use_cuda =
        context->state.requested_backend == generativeqc::core::kCudaBackend ||
        context->state.requested_backend == generativeqc::core::kHybridCudaBackend;

    generativeqc::f12::MolecularDfMp2F12Result res{};
    if (use_cuda) {
#if GENERATIVEQC_HAS_CUDA
      res = generativeqc::f12::compute_molecular_df_mp2_f12_cuda_device(
          descriptor->orbital_system->data, descriptor->cabs_system->data,
          descriptor->auxiliary_system->data, context->state.device_id, options);
#else
      generativeqc::api::set_detail_nothrow(
          &context->last_detail, "CUDA DF-MP2-F12 requested on a CPU-only GenerativeQC build");
      return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
#endif
    } else {
      res = generativeqc::f12::compute_molecular_df_mp2_f12_cpu(
          descriptor->orbital_system->data, descriptor->cabs_system->data,
          descriptor->auxiliary_system->data, options);
    }

    output->executed_backend = res.execution_backends.overall_backend;
    output->scf_iterations = static_cast<uint32_t>(res.scf_iterations);
    output->hf_energy = res.hf_energy;
    output->cabs_singles_energy = res.cabs_singles_energy;
    output->mp2_ordinary_energy = res.mp2_ordinary_energy;
    output->f12_correction_energy = res.f12_correction_energy;
    output->total_energy = res.total_energy;
    output->cabs_max_residual = res.cabs_max_residual;
    output->n_occ = static_cast<uint64_t>(res.n_occ);
    output->n_vir = static_cast<uint64_t>(res.n_vir);
    output->n_cabs = static_cast<uint64_t>(res.n_cabs);
    output->n_aux = static_cast<uint64_t>(res.n_aux);
    output->contraction_work = static_cast<uint64_t>(res.contraction_work);
    context->last_detail.clear();
    return GENERATIVEQC_STATUS_SUCCESS;
  } catch (...) {
    return generativeqc::api::map_exception(&context->last_detail);
  }
}

generativeqc_status generativeqc_f12_tplus_v1(size_t channel_count, const double* mp2,
                                              const double* f12_increment, const double* triples,
                                              const uint8_t* inactive,
                                              generativeqc_f12_tplus_result_v1* output) {
  if (output == nullptr) {
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  if (!generativeqc::api::valid_descriptor(output)) {
    return GENERATIVEQC_STATUS_ABI_MISMATCH;
  }
  if (channel_count == 0 || mp2 == nullptr || f12_increment == nullptr || triples == nullptr) {
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  try {
    const std::span<const std::uint8_t> inactive_span =
        inactive != nullptr ? std::span<const std::uint8_t>(inactive, channel_count)
                            : std::span<const std::uint8_t>{};
    const bool need_cotangents = output->mp2_cotangent != nullptr ||
                                 output->f12_cotangent != nullptr ||
                                 output->triples_cotangent != nullptr;
    const auto res = generativeqc::f12::evaluate_tplus_cpu(
        std::span<const double>(mp2, channel_count),
        std::span<const double>(f12_increment, channel_count),
        std::span<const double>(triples, channel_count), inactive_span, need_cotangents);
    output->energy = res.energy;
    output->active_channels = static_cast<uint64_t>(res.active_channels);
    output->contraction_work = static_cast<uint64_t>(res.contraction_work);
    if (output->mp2_cotangent != nullptr) {
      std::copy_n(res.mp2_cotangent.data(), channel_count, output->mp2_cotangent);
    }
    if (output->f12_cotangent != nullptr) {
      std::copy_n(res.f12_cotangent.data(), channel_count, output->f12_cotangent);
    }
    if (output->triples_cotangent != nullptr) {
      std::copy_n(res.triples_cotangent.data(), channel_count, output->triples_cotangent);
    }
    return GENERATIVEQC_STATUS_SUCCESS;
  } catch (...) {
    return generativeqc::api::map_exception(nullptr);
  }
}

generativeqc_status generativeqc_f12_focal_combine_v1(size_t component_count, size_t coord_count,
                                                      const double* weights,
                                                      const double* component_energies,
                                                      const double* component_forces,
                                                      double* total_energy, double* total_force) {
  if (component_count == 0 || coord_count == 0 || weights == nullptr ||
      component_energies == nullptr || component_forces == nullptr || total_energy == nullptr ||
      total_force == nullptr) {
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  if (coord_count > std::numeric_limits<std::size_t>::max() / component_count) {
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  try {
    const auto res = generativeqc::f12::combine_focal_components_cpu(
        std::span<const double>(weights, component_count),
        std::span<const double>(component_energies, component_count),
        std::span<const double>(component_forces, component_count * coord_count), coord_count);
    *total_energy = res.total_energy;
    std::copy_n(res.total_force.data(), coord_count, total_force);
    return GENERATIVEQC_STATUS_SUCCESS;
  } catch (...) {
    return generativeqc::api::map_exception(nullptr);
  }
}

generativeqc_status generativeqc_df_mp2_f12_forces_v1(
    generativeqc_context* context, const generativeqc_df_mp2_f12_descriptor_v1* descriptor,
    size_t force_count, generativeqc_df_mp2_f12_result_v1* output, double* total_forces,
    double* hf_forces, double* cabs_singles_forces, double* mp2_ordinary_forces,
    double* f12_correction_forces) {
  if (context == nullptr) {
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  std::lock_guard<std::recursive_mutex> lock(context->mutex);
  if (descriptor == nullptr || output == nullptr || total_forces == nullptr) {
    generativeqc::api::set_detail_nothrow(
        &context->last_detail, "DF-MP2-F12 forces descriptor, output, and total_forces required");
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  if (!generativeqc::api::valid_descriptor(descriptor) ||
      !generativeqc::api::valid_descriptor(output)) {
    generativeqc::api::set_detail_nothrow(&context->last_detail,
                                          "DF-MP2-F12 descriptor or result ABI mismatch");
    return GENERATIVEQC_STATUS_ABI_MISMATCH;
  }
  if (descriptor->orbital_system == nullptr || descriptor->cabs_system == nullptr ||
      descriptor->auxiliary_system == nullptr) {
    generativeqc::api::set_detail_nothrow(
        &context->last_detail, "DF-MP2-F12 requires orbital, CABS, and DF auxiliary systems");
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  const std::size_t expected_coords = descriptor->orbital_system->data.atoms.size() * 3;
  if (force_count != expected_coords || expected_coords == 0) {
    generativeqc::api::set_detail_nothrow(&context->last_detail,
                                          "DF-MP2-F12 force_count must equal 3 * natoms");
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  if (is_auxiliary_only_system(descriptor->orbital_system)) {
    generativeqc::api::set_detail_nothrow(
        &context->last_detail, "DF-MP2-F12 orbital_system cannot be an auxiliary-only handle");
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  if (descriptor->orbital_system->data.multiplicity != 1) {
    generativeqc::api::set_detail_nothrow(
        &context->last_detail,
        "generativeqc_df_mp2_f12_forces_v1 is closed-shell only (multiplicity must be 1)");
    return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
  }

  // Reject any overlapping non-NULL output force buffers before running or writing outputs.
  {
    const std::array<double*, 5> force_buffers{total_forces, hf_forces, cabs_singles_forces,
                                               mp2_ordinary_forces, f12_correction_forces};
    const std::size_t byte_len = expected_coords * sizeof(double);
    for (std::size_t i = 0; i < force_buffers.size(); ++i) {
      for (std::size_t j = i + 1; j < force_buffers.size(); ++j) {
        if (ranges_overlap(force_buffers[i], byte_len, force_buffers[j], byte_len)) {
          generativeqc::api::set_detail_nothrow(&context->last_detail,
                                                "DF-MP2-F12 force output buffers must be disjoint");
          return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
        }
      }
    }
  }

  try {
    generativeqc::f12::MolecularDfMp2F12Options options{};
    options.compute_forces = true;
    if (descriptor->slater_beta != 0.0) {
      options.slater_beta = descriptor->slater_beta;
    }
    if (descriptor->metric_relative_threshold != 0.0) {
      options.metric_relative_threshold = descriptor->metric_relative_threshold;
    }
    if (descriptor->cabs_eigenvalue_threshold != 0.0) {
      options.cabs_eigenvalue_threshold = descriptor->cabs_eigenvalue_threshold;
    }

    const bool use_cuda =
        context->state.requested_backend == generativeqc::core::kCudaBackend ||
        context->state.requested_backend == generativeqc::core::kHybridCudaBackend;
    generativeqc::f12::MolecularDfMp2F12Result res{};
    if (use_cuda) {
#if GENERATIVEQC_HAS_CUDA
      res = generativeqc::f12::compute_molecular_df_mp2_f12_cuda_device(
          descriptor->orbital_system->data, descriptor->cabs_system->data,
          descriptor->auxiliary_system->data, context->state.device_id, options);
#else
      generativeqc::api::set_detail_nothrow(
          &context->last_detail, "CUDA DF-MP2-F12 requested on a CPU-only GenerativeQC build");
      return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
#endif
    } else {
      res = generativeqc::f12::compute_molecular_df_mp2_f12_cpu(
          descriptor->orbital_system->data, descriptor->cabs_system->data,
          descriptor->auxiliary_system->data, options);
    }

    output->executed_backend = res.execution_backends.overall_backend;
    output->scf_iterations = static_cast<uint32_t>(res.scf_iterations);
    output->hf_energy = res.hf_energy;
    output->cabs_singles_energy = res.cabs_singles_energy;
    output->mp2_ordinary_energy = res.mp2_ordinary_energy;
    output->f12_correction_energy = res.f12_correction_energy;
    output->total_energy = res.total_energy;
    output->cabs_max_residual = res.cabs_max_residual;
    output->n_occ = static_cast<uint64_t>(res.n_occ);
    output->n_vir = static_cast<uint64_t>(res.n_vir);
    output->n_cabs = static_cast<uint64_t>(res.n_cabs);
    output->n_aux = static_cast<uint64_t>(res.n_aux);
    output->contraction_work = static_cast<uint64_t>(res.contraction_work);
    std::copy_n(res.total_forces.data(), expected_coords, total_forces);
    if (hf_forces != nullptr) {
      std::copy_n(res.hf_forces.data(), expected_coords, hf_forces);
    }
    if (cabs_singles_forces != nullptr) {
      std::copy_n(res.cabs_singles_forces.data(), expected_coords, cabs_singles_forces);
    }
    if (mp2_ordinary_forces != nullptr) {
      std::copy_n(res.mp2_ordinary_forces.data(), expected_coords, mp2_ordinary_forces);
    }
    if (f12_correction_forces != nullptr) {
      std::copy_n(res.f12_correction_forces.data(), expected_coords, f12_correction_forces);
    }
    context->last_detail.clear();
    return GENERATIVEQC_STATUS_SUCCESS;
  } catch (...) {
    return generativeqc::api::map_exception(&context->last_detail);
  }
}

generativeqc_status generativeqc_df_mp2_f12_energy_v2(
    generativeqc_context* context, const generativeqc_df_mp2_f12_descriptor_v2* descriptor,
    generativeqc_df_mp2_f12_result_v2* output) {
  if (context == nullptr) {
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  std::lock_guard<std::recursive_mutex> lock(context->mutex);
  if (descriptor == nullptr || output == nullptr) {
    generativeqc::api::set_detail_nothrow(&context->last_detail,
                                          "DF-MP2-F12 v2 descriptor and output must be non-null");
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  if (!generativeqc::api::valid_descriptor(descriptor) ||
      !generativeqc::api::valid_descriptor(output)) {
    generativeqc::api::set_detail_nothrow(&context->last_detail,
                                          "DF-MP2-F12 v2 descriptor or result ABI mismatch");
    return GENERATIVEQC_STATUS_ABI_MISMATCH;
  }
  if (descriptor->orbital_system == nullptr || descriptor->cabs_system == nullptr ||
      descriptor->auxiliary_system == nullptr) {
    generativeqc::api::set_detail_nothrow(
        &context->last_detail, "DF-MP2-F12 v2 requires orbital, CABS, and DF auxiliary systems");
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  if (is_auxiliary_only_system(descriptor->orbital_system)) {
    generativeqc::api::set_detail_nothrow(
        &context->last_detail, "DF-MP2-F12 v2 orbital_system cannot be an auxiliary-only handle");
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }

  try {
    generativeqc::f12::MolecularDfMp2F12Options options{};
    std::string opt_err;
    if (!build_v2_options(descriptor, false, options, opt_err)) {
      generativeqc::api::set_detail_nothrow(&context->last_detail, opt_err.c_str());
      return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    }

    const bool use_cuda =
        context->state.requested_backend == generativeqc::core::kCudaBackend ||
        context->state.requested_backend == generativeqc::core::kHybridCudaBackend;
    generativeqc::f12::MolecularDfMp2F12Result res{};
    if (use_cuda) {
#if GENERATIVEQC_HAS_CUDA
      res = generativeqc::f12::compute_molecular_df_mp2_f12_cuda_device(
          descriptor->orbital_system->data, descriptor->cabs_system->data,
          descriptor->auxiliary_system->data, context->state.device_id, options);
#else
      generativeqc::api::set_detail_nothrow(
          &context->last_detail, "CUDA DF-MP2-F12 requested on a CPU-only GenerativeQC build");
      return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
#endif
    } else {
      res = generativeqc::f12::compute_molecular_df_mp2_f12_cpu(
          descriptor->orbital_system->data, descriptor->cabs_system->data,
          descriptor->auxiliary_system->data, options);
    }

    write_v2_result(res, output);
    context->last_detail.clear();
    return GENERATIVEQC_STATUS_SUCCESS;
  } catch (...) {
    return generativeqc::api::map_exception(&context->last_detail);
  }
}

generativeqc_status generativeqc_df_mp2_f12_forces_v2(
    generativeqc_context* context, const generativeqc_df_mp2_f12_descriptor_v2* descriptor,
    size_t force_count, generativeqc_df_mp2_f12_result_v2* output, double* total_forces,
    double* hf_forces, double* cabs_singles_forces, double* mp2_ordinary_forces,
    double* f12_correction_forces) {
  if (context == nullptr) {
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  std::lock_guard<std::recursive_mutex> lock(context->mutex);
  if (descriptor == nullptr || output == nullptr || total_forces == nullptr) {
    generativeqc::api::set_detail_nothrow(
        &context->last_detail,
        "DF-MP2-F12 v2 forces descriptor, output, and total_forces required");
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  if (!generativeqc::api::valid_descriptor(descriptor) ||
      !generativeqc::api::valid_descriptor(output)) {
    generativeqc::api::set_detail_nothrow(&context->last_detail,
                                          "DF-MP2-F12 v2 descriptor or result ABI mismatch");
    return GENERATIVEQC_STATUS_ABI_MISMATCH;
  }
  if (descriptor->orbital_system == nullptr || descriptor->cabs_system == nullptr ||
      descriptor->auxiliary_system == nullptr) {
    generativeqc::api::set_detail_nothrow(
        &context->last_detail, "DF-MP2-F12 v2 requires orbital, CABS, and DF auxiliary systems");
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  if (is_auxiliary_only_system(descriptor->orbital_system)) {
    generativeqc::api::set_detail_nothrow(
        &context->last_detail, "DF-MP2-F12 v2 orbital_system cannot be an auxiliary-only handle");
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  const std::size_t expected_coords = descriptor->orbital_system->data.atoms.size() * 3;
  if (force_count != expected_coords || expected_coords == 0) {
    generativeqc::api::set_detail_nothrow(&context->last_detail,
                                          "DF-MP2-F12 v2 force_count must equal 3 * natoms");
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  {
    const std::array<double*, 5> force_buffers{total_forces, hf_forces, cabs_singles_forces,
                                               mp2_ordinary_forces, f12_correction_forces};
    const std::size_t byte_len = expected_coords * sizeof(double);
    for (std::size_t i = 0; i < force_buffers.size(); ++i) {
      for (std::size_t j = i + 1; j < force_buffers.size(); ++j) {
        if (ranges_overlap(force_buffers[i], byte_len, force_buffers[j], byte_len)) {
          generativeqc::api::set_detail_nothrow(
              &context->last_detail, "DF-MP2-F12 v2 force output buffers must be disjoint");
          return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
        }
      }
    }
  }

  try {
    generativeqc::f12::MolecularDfMp2F12Options options{};
    std::string opt_err;
    if (!build_v2_options(descriptor, true, options, opt_err)) {
      generativeqc::api::set_detail_nothrow(&context->last_detail, opt_err.c_str());
      return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    }

    const bool use_cuda =
        context->state.requested_backend == generativeqc::core::kCudaBackend ||
        context->state.requested_backend == generativeqc::core::kHybridCudaBackend;
    generativeqc::f12::MolecularDfMp2F12Result res{};
    if (use_cuda) {
#if GENERATIVEQC_HAS_CUDA
      res = generativeqc::f12::compute_molecular_df_mp2_f12_cuda_device(
          descriptor->orbital_system->data, descriptor->cabs_system->data,
          descriptor->auxiliary_system->data, context->state.device_id, options);
#else
      generativeqc::api::set_detail_nothrow(
          &context->last_detail, "CUDA DF-MP2-F12 requested on a CPU-only GenerativeQC build");
      return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
#endif
    } else {
      res = generativeqc::f12::compute_molecular_df_mp2_f12_cpu(
          descriptor->orbital_system->data, descriptor->cabs_system->data,
          descriptor->auxiliary_system->data, options);
    }

    if (res.total_forces.size() != expected_coords ||
        (hf_forces != nullptr && res.hf_forces.size() != expected_coords) ||
        (cabs_singles_forces != nullptr && res.cabs_singles_forces.size() != expected_coords) ||
        (mp2_ordinary_forces != nullptr && res.mp2_ordinary_forces.size() != expected_coords) ||
        (f12_correction_forces != nullptr && res.f12_correction_forces.size() != expected_coords)) {
      generativeqc::api::set_detail_nothrow(
          &context->last_detail, "DF-MP2-F12 v2 returned unexpected force vector length");
      return GENERATIVEQC_STATUS_INTERNAL_ERROR;
    }
    write_v2_result(res, output);
    std::copy_n(res.total_forces.data(), expected_coords, total_forces);
    if (hf_forces != nullptr) {
      std::copy_n(res.hf_forces.data(), expected_coords, hf_forces);
    }
    if (cabs_singles_forces != nullptr) {
      std::copy_n(res.cabs_singles_forces.data(), expected_coords, cabs_singles_forces);
    }
    if (mp2_ordinary_forces != nullptr) {
      std::copy_n(res.mp2_ordinary_forces.data(), expected_coords, mp2_ordinary_forces);
    }
    if (f12_correction_forces != nullptr) {
      std::copy_n(res.f12_correction_forces.data(), expected_coords, f12_correction_forces);
    }
    context->last_detail.clear();
    return GENERATIVEQC_STATUS_SUCCESS;
  } catch (...) {
    return generativeqc::api::map_exception(&context->last_detail);
  }
}

}  // extern "C"

namespace {

generativeqc_status execute_f12_focal_common(
    generativeqc_context* context, const generativeqc_f12_focal_request_v1* request,
    uint64_t host_memory_budget_bytes, uint64_t device_memory_budget_bytes,
    const generativeqc_f12_focal_smooth_dlpno_options_v1* smooth_dlpno,
    generativeqc_f12_focal_result_v1* output, size_t component_capacity,
    generativeqc_f12_focal_component_v1* components, size_t force_count, double* total_forces,
    double* component_forces, generativeqc_f12_focal_report_v1** out_report,
    const generativeqc_f12_focal_uhf_reference_v1* reference = nullptr,
    generativeqc_f12_focal_uhf_reference_result_v1* reference_result = nullptr) {
  if (out_report != nullptr) {
    *out_report = nullptr;
  }
  if (request == nullptr || output == nullptr) {
    generativeqc::api::set_detail_nothrow(&context->last_detail,
                                          "F12 focal request and output must be non-null");
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  if (!generativeqc::api::valid_descriptor(request) ||
      !generativeqc::api::valid_descriptor(output)) {
    generativeqc::api::set_detail_nothrow(&context->last_detail,
                                          "F12 focal request or result ABI mismatch");
    return GENERATIVEQC_STATUS_ABI_MISMATCH;
  }
  if (request->primary_slot == nullptr) {
    generativeqc::api::set_detail_nothrow(&context->last_detail,
                                          "F12 focal request requires non-null primary_slot");
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }

  constexpr uint32_t kKnownFocalFlags =
      GENERATIVEQC_F12_FOCAL_COMPUTE_FORCES | GENERATIVEQC_F12_FOCAL_UNRESTRICTED |
      GENERATIVEQC_F12_FOCAL_CCSD_DISABLE_F12 | GENERATIVEQC_F12_FOCAL_TRIPLES_ENABLE_F12 |
      GENERATIVEQC_F12_FOCAL_SHELL_CHARACTER_FROZEN_CORE |
      GENERATIVEQC_F12_FOCAL_DISABLE_WARM_START |
      GENERATIVEQC_F12_FOCAL_DISABLE_INTERNAL_STABILITY |
      GENERATIVEQC_F12_FOCAL_CHECK_EXTERNAL_STABILITY |
      GENERATIVEQC_F12_FOCAL_DISABLE_SHELL_GAP_GUARD | GENERATIVEQC_F12_FOCAL_USE_HF_CBS_WEIGHTS |
      GENERATIVEQC_F12_FOCAL_USE_CORR_CBS_WEIGHTS | GENERATIVEQC_F12_FOCAL_USE_CCSD_CBS_WEIGHTS |
      GENERATIVEQC_F12_FOCAL_USE_TRIPLES_CBS_WEIGHTS;
  if ((request->flags & ~kKnownFocalFlags) != 0u) {
    generativeqc::api::set_detail_nothrow(&context->last_detail,
                                          "F12 focal request contains unknown flags");
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }

  generativeqc::f12::F12FocalSmoothDlpnoOptions cpp_smooth{};
  {
    std::string smooth_err;
    const auto sm_st = convert_smooth_dlpno_options(smooth_dlpno, cpp_smooth, smooth_err);
    if (sm_st != GENERATIVEQC_STATUS_SUCCESS) {
      generativeqc::api::set_detail_nothrow(&context->last_detail, smooth_err.c_str());
      return sm_st;
    }
  }

  const bool compute_forces = (request->flags & GENERATIVEQC_F12_FOCAL_COMPUTE_FORCES) != 0u;
  const bool ccsd_enable_f12 = (request->flags & GENERATIVEQC_F12_FOCAL_CCSD_DISABLE_F12) == 0u;
  const bool triples_enable_f12 =
      (request->flags & GENERATIVEQC_F12_FOCAL_TRIPLES_ENABLE_F12) != 0u;
  const std::size_t expected_components =
      expected_focal_component_count(request, cpp_smooth.enabled);
  if ((components != nullptr || component_forces != nullptr) &&
      component_capacity < expected_components) {
    generativeqc::api::set_detail_nothrow(
        &context->last_detail,
        "F12 focal component_capacity is smaller than the number of emitted components");
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  if (component_capacity > 0 && components == nullptr && component_forces == nullptr) {
    generativeqc::api::set_detail_nothrow(
        &context->last_detail,
        "F12 focal component_capacity > 0 requires non-null components or component_forces");
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }

  try {
    generativeqc::f12::F12FocalRequest cpp_req{};
    std::string slot_detail;
    auto st = convert_basis_slot(request->primary_slot, "primary_slot", cpp_req.primary_slot,
                                 slot_detail, /*require_cabs=*/true);
    if (st != GENERATIVEQC_STATUS_SUCCESS) {
      generativeqc::api::set_detail_nothrow(&context->last_detail, slot_detail.c_str());
      return st;
    }

    const std::size_t expected_coords = cpp_req.primary_slot.obs_system.atoms.size() * 3;
    if (reference != nullptr) {
      if (reference->positions_bohr == nullptr || reference->position_count != expected_coords) {
        generativeqc::api::set_detail_nothrow(
            &context->last_detail, "F12 focal UHF reference needs 3 * natoms coordinates");
        return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
      }
      auto& ref = cpp_req.uhf_reference.emplace();
      ref.positions_bohr.assign(reference->positions_bohr,
                                reference->positions_bohr + expected_coords);
      ref.df_hf_energy = reference->df_hf_energy;
      ref.homo_alpha = reference->homo_alpha;
      ref.homo_beta = reference->homo_beta;
      ref.energy_tolerance = reference->energy_tolerance;
      ref.minimum_occupied_overlap = reference->minimum_occupied_overlap;
    }
    if (compute_forces) {
      if (total_forces == nullptr || force_count != expected_coords || expected_coords == 0) {
        generativeqc::api::set_detail_nothrow(&context->last_detail,
                                              "F12 focal force request requires non-null "
                                              "total_forces with force_count == 3 * natoms");
        return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
      }
      if (component_forces != nullptr) {
        if (expected_components > 0 &&
            expected_coords >
                std::numeric_limits<std::size_t>::max() / (expected_components * sizeof(double))) {
          generativeqc::api::set_detail_nothrow(&context->last_detail,
                                                "F12 focal component_forces size overflow");
          return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
        }
        const std::size_t total_bytes = expected_coords * sizeof(double);
        const std::size_t comp_bytes = expected_components * expected_coords * sizeof(double);
        if (ranges_overlap(total_forces, total_bytes, component_forces, comp_bytes)) {
          generativeqc::api::set_detail_nothrow(
              &context->last_detail,
              "F12 focal total_forces and component_forces must be disjoint");
          return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
        }
      }
    } else if (total_forces != nullptr || component_forces != nullptr || force_count != 0) {
      generativeqc::api::set_detail_nothrow(
          &context->last_detail,
          "F12 focal energy-only request requires NULL force buffers and force_count == 0");
      return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    }

    auto load_opt_basis = [&](const generativeqc_f12_basis_slot_v1* c_slot, const char* label,
                              std::optional<generativeqc::f12::F12BasisSlot>& dst,
                              bool require_cabs) -> generativeqc_status {
      if (c_slot == nullptr) return GENERATIVEQC_STATUS_SUCCESS;
      generativeqc::f12::F12BasisSlot s{};
      const auto s_st = convert_basis_slot(c_slot, label, s, slot_detail, require_cabs);
      if (s_st != GENERATIVEQC_STATUS_SUCCESS) {
        generativeqc::api::set_detail_nothrow(&context->last_detail, slot_detail.c_str());
        return s_st;
      }
      dst = std::move(s);
      return GENERATIVEQC_STATUS_SUCCESS;
    };
    auto load_opt_additive =
        [&](const generativeqc_f12_additive_slot_v1* c_slot, const char* label,
            std::optional<generativeqc::f12::F12AdditiveSlot>& dst) -> generativeqc_status {
      if (c_slot == nullptr) return GENERATIVEQC_STATUS_SUCCESS;
      generativeqc::f12::F12AdditiveSlot s{};
      const auto s_st = convert_additive_slot(c_slot, label, s, slot_detail);
      if (s_st != GENERATIVEQC_STATUS_SUCCESS) {
        generativeqc::api::set_detail_nothrow(&context->last_detail, slot_detail.c_str());
        return s_st;
      }
      dst = std::move(s);
      return GENERATIVEQC_STATUS_SUCCESS;
    };

    if ((st = load_opt_basis(request->high_cardinal_slot, "high_cardinal_slot",
                             cpp_req.high_cardinal_slot, /*require_cabs=*/true)) !=
        GENERATIVEQC_STATUS_SUCCESS) {
      return st;
    }
    if ((st = load_opt_basis(request->ccsd_slot, "ccsd_slot", cpp_req.ccsd_slot,
                             /*require_cabs=*/ccsd_enable_f12)) != GENERATIVEQC_STATUS_SUCCESS) {
      return st;
    }
    if ((st = load_opt_basis(request->high_ccsd_slot, "high_ccsd_slot", cpp_req.high_ccsd_slot,
                             /*require_cabs=*/ccsd_enable_f12)) != GENERATIVEQC_STATUS_SUCCESS) {
      return st;
    }
    if ((st = load_opt_basis(request->triples_slot, "triples_slot", cpp_req.triples_slot,
                             /*require_cabs=*/triples_enable_f12)) != GENERATIVEQC_STATUS_SUCCESS) {
      return st;
    }
    if ((st = load_opt_basis(request->high_triples_slot, "high_triples_slot",
                             cpp_req.high_triples_slot, /*require_cabs=*/triples_enable_f12)) !=
        GENERATIVEQC_STATUS_SUCCESS) {
      return st;
    }
    if ((st = load_opt_additive(request->delta_cv_slot, "delta_cv_slot", cpp_req.delta_cv_slot)) !=
        GENERATIVEQC_STATUS_SUCCESS) {
      return st;
    }
    if ((st = load_opt_additive(request->delta_sr_slot, "delta_sr_slot", cpp_req.delta_sr_slot)) !=
        GENERATIVEQC_STATUS_SUCCESS) {
      return st;
    }

    switch (request->hf_cbs_law) {
      case GENERATIVEQC_F12_HF_EXTRAP_EXPONENTIAL:
        cpp_req.hf_cbs_law = generativeqc::f12::F12HfExtrapolationLaw::Exponential;
        break;
      case GENERATIVEQC_F12_HF_EXTRAP_INVERSE_POWER:
        cpp_req.hf_cbs_law = generativeqc::f12::F12HfExtrapolationLaw::InversePower;
        break;
      default:
        generativeqc::api::set_detail_nothrow(&context->last_detail,
                                              "F12 focal request has invalid hf_cbs_law");
        return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    }
    switch (request->triples_model) {
      case GENERATIVEQC_F12_TRIPLES_NONE:
        cpp_req.triples_model = generativeqc::f12::F12TriplesModel::None;
        break;
      case GENERATIVEQC_F12_TRIPLES_CONVENTIONAL_T:
        cpp_req.triples_model = generativeqc::f12::F12TriplesModel::ConventionalT;
        break;
      case GENERATIVEQC_F12_TRIPLES_TPLUS:
        cpp_req.triples_model = generativeqc::f12::F12TriplesModel::TPlus;
        break;
      case GENERATIVEQC_F12_TRIPLES_KOHN_TF12_ENERGY_ONLY:
        cpp_req.triples_model = generativeqc::f12::F12TriplesModel::KohnTf12EnergyOnly;
        break;
      case GENERATIVEQC_F12_TRIPLES_TPLUS_CONVENTIONAL_AMPLITUDES:
        cpp_req.triples_model = generativeqc::f12::F12TriplesModel::TPlusConventionalAmplitudes;
        break;
      default:
        generativeqc::api::set_detail_nothrow(&context->last_detail,
                                              "F12 focal request has invalid triples_model");
        return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    }
    if (!map_frozen_core_policy(request->frozen_core_policy, cpp_req.frozen_core_policy)) {
      generativeqc::api::set_detail_nothrow(&context->last_detail,
                                            "F12 focal request has invalid frozen_core_policy");
      return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    }

    cpp_req.compute_forces = compute_forces;
    cpp_req.compute_component_forces = (component_forces != nullptr);
    cpp_req.unrestricted = (request->flags & GENERATIVEQC_F12_FOCAL_UNRESTRICTED) != 0u;
    cpp_req.ccsd_enable_f12 = ccsd_enable_f12;
    cpp_req.triples_enable_f12 = triples_enable_f12;
    cpp_req.use_shell_character_frozen_core =
        (request->flags & GENERATIVEQC_F12_FOCAL_SHELL_CHARACTER_FROZEN_CORE) != 0u;
    cpp_req.cross_basis_warm_start =
        (request->flags & GENERATIVEQC_F12_FOCAL_DISABLE_WARM_START) == 0u;
    cpp_req.enforce_internal_stability =
        (request->flags & GENERATIVEQC_F12_FOCAL_DISABLE_INTERNAL_STABILITY) == 0u;
    cpp_req.check_external_stability =
        (request->flags & GENERATIVEQC_F12_FOCAL_CHECK_EXTERNAL_STABILITY) != 0u;
    cpp_req.n_frozen_core = static_cast<std::size_t>(request->n_frozen_core);
    cpp_req.host_memory_budget_bytes = static_cast<std::size_t>(host_memory_budget_bytes);
    cpp_req.device_memory_budget_bytes = static_cast<std::size_t>(device_memory_budget_bytes);
    cpp_req.smooth_dlpno = cpp_smooth;
    if (cpp_req.smooth_dlpno.enabled && !cpp_req.smooth_dlpno.full_canonical &&
        cpp_req.smooth_dlpno.enable_triple_local_fitting &&
        cpp_req.triples_model != generativeqc::f12::F12TriplesModel::None &&
        (cpp_req.unrestricted || cpp_req.primary_slot.obs_system.multiplicity != 1u)) {
      generativeqc::api::set_detail_nothrow(
          &context->last_detail,
          "F12 focal smooth_dlpno enable_triple_local_fitting is not supported on UHF triples "
          "requests");
      return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    }

    cpp_req.stability_options.external_bound_bytes =
        rhf_audit_budget(cpp_req, out_report != nullptr, std::getenv("GQC_RHF_AUDIT_BOUND"));

    if (!std::isfinite(request->hf_cbs_alpha) || !std::isfinite(request->hf_cbs_exponent) ||
        !std::isfinite(request->corr_cbs_exponent) || !std::isfinite(request->ccsd_cbs_exponent) ||
        !std::isfinite(request->triples_cbs_exponent) ||
        !std::isfinite(request->metric_relative_threshold) ||
        !std::isfinite(request->cabs_eigenvalue_threshold) ||
        !std::isfinite(request->frozen_core_min_shell_gap_eh) ||
        request->frozen_core_min_shell_gap_eh < 0.0 ||
        !std::isfinite(request->d1_quarantine_threshold) ||
        request->d1_quarantine_threshold < 0.0) {
      generativeqc::api::set_detail_nothrow(
          &context->last_detail,
          "F12 focal request contains non-finite or invalid floating-point option");
      return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    }
    if (request->hf_cbs_alpha != 0.0) cpp_req.hf_cbs_alpha = request->hf_cbs_alpha;
    if (request->hf_cbs_exponent != 0.0) cpp_req.hf_cbs_exponent = request->hf_cbs_exponent;
    if (request->corr_cbs_exponent != 0.0) cpp_req.corr_cbs_exponent = request->corr_cbs_exponent;
    if (request->ccsd_cbs_exponent != 0.0) cpp_req.ccsd_cbs_exponent = request->ccsd_cbs_exponent;
    if (request->triples_cbs_exponent != 0.0) {
      cpp_req.triples_cbs_exponent = request->triples_cbs_exponent;
    }
    if ((request->flags & GENERATIVEQC_F12_FOCAL_USE_HF_CBS_WEIGHTS) != 0u) {
      if (!std::isfinite(request->hf_cbs_weights[0]) ||
          !std::isfinite(request->hf_cbs_weights[1])) {
        generativeqc::api::set_detail_nothrow(&context->last_detail,
                                              "F12 focal hf_cbs_weights must be finite");
        return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
      }
      cpp_req.hf_cbs_weights =
          std::array<double, 2>{request->hf_cbs_weights[0], request->hf_cbs_weights[1]};
    }
    if ((request->flags & GENERATIVEQC_F12_FOCAL_USE_CORR_CBS_WEIGHTS) != 0u) {
      if (!std::isfinite(request->corr_cbs_weights[0]) ||
          !std::isfinite(request->corr_cbs_weights[1])) {
        generativeqc::api::set_detail_nothrow(&context->last_detail,
                                              "F12 focal corr_cbs_weights must be finite");
        return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
      }
      cpp_req.corr_cbs_weights =
          std::array<double, 2>{request->corr_cbs_weights[0], request->corr_cbs_weights[1]};
    }
    if ((request->flags & GENERATIVEQC_F12_FOCAL_USE_CCSD_CBS_WEIGHTS) != 0u) {
      if (!std::isfinite(request->ccsd_cbs_weights[0]) ||
          !std::isfinite(request->ccsd_cbs_weights[1])) {
        generativeqc::api::set_detail_nothrow(&context->last_detail,
                                              "F12 focal ccsd_cbs_weights must be finite");
        return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
      }
      cpp_req.ccsd_cbs_weights =
          std::array<double, 2>{request->ccsd_cbs_weights[0], request->ccsd_cbs_weights[1]};
    }
    if ((request->flags & GENERATIVEQC_F12_FOCAL_USE_TRIPLES_CBS_WEIGHTS) != 0u) {
      if (!std::isfinite(request->triples_cbs_weights[0]) ||
          !std::isfinite(request->triples_cbs_weights[1])) {
        generativeqc::api::set_detail_nothrow(&context->last_detail,
                                              "F12 focal triples_cbs_weights must be finite");
        return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
      }
      cpp_req.triples_cbs_weights =
          std::array<double, 2>{request->triples_cbs_weights[0], request->triples_cbs_weights[1]};
    }
    if (request->metric_relative_threshold != 0.0) {
      cpp_req.metric_relative_threshold = request->metric_relative_threshold;
    }
    if (request->cabs_eigenvalue_threshold != 0.0) {
      cpp_req.cabs_eigenvalue_threshold = request->cabs_eigenvalue_threshold;
    }
    if ((request->flags & GENERATIVEQC_F12_FOCAL_DISABLE_SHELL_GAP_GUARD) != 0u) {
      cpp_req.frozen_core_min_shell_gap_eh = 0.0;
    } else if (request->frozen_core_min_shell_gap_eh != 0.0) {
      cpp_req.frozen_core_min_shell_gap_eh = request->frozen_core_min_shell_gap_eh;
    }
    if (cpp_req.delta_cv_slot.has_value()) {
      cpp_req.delta_cv_slot->options.frozen_core_min_shell_gap_eh =
          cpp_req.frozen_core_min_shell_gap_eh;
    }
    if (cpp_req.delta_sr_slot.has_value()) {
      cpp_req.delta_sr_slot->options.frozen_core_min_shell_gap_eh =
          cpp_req.frozen_core_min_shell_gap_eh;
    }
    if (request->d1_quarantine_threshold > 0.0) {
      cpp_req.d1_quarantine_threshold = request->d1_quarantine_threshold;
    }

    const bool use_cuda =
        context->state.requested_backend == generativeqc::core::kCudaBackend ||
        context->state.requested_backend == generativeqc::core::kHybridCudaBackend;
    generativeqc::f12::F12FocalResult res{};
    if (use_cuda) {
#if GENERATIVEQC_HAS_CUDA
      res = generativeqc::f12::execute_f12_focal_cuda_device(cpp_req, context->state.device_id);
#else
      generativeqc::api::set_detail_nothrow(
          &context->last_detail, "CUDA F12 focal requested on a CPU-only GenerativeQC build");
      return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
#endif
    } else {
      res = generativeqc::f12::execute_f12_focal_cpu(cpp_req);
    }

    if ((components != nullptr || component_forces != nullptr) &&
        component_capacity < res.components.size()) {
      generativeqc::api::set_detail_nothrow(
          &context->last_detail,
          "F12 focal component_capacity insufficient for emitted components");
      return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    }
    if (reference_result != nullptr && !res.uhf_reference) {
      generativeqc::api::set_detail_nothrow(
          &context->last_detail, "F12 focal UHF reference diagnostics were not returned");
      return GENERATIVEQC_STATUS_INTERNAL_ERROR;
    }

    std::unique_ptr<generativeqc_f12_focal_report_v1> report;
    if (out_report != nullptr) {
      report = std::make_unique<generativeqc_f12_focal_report_v1>();
      report->sanity_report = res.sanity_report;
      report->diagnostics = res.diagnostics;
      report->external_audit_budget = cpp_req.stability_options.external_bound_bytes;
      capture_rhf_occupied(cpp_req, res, *report);
      report->effective_triples_model = res.effective_triples_model;
      report->kohn_tf12_truncation = res.kohn_tf12_truncation;
      report->tplus_decomposition_slot = res.tplus_decomposition_slot;
      report->tplus_decomposition_weight = res.tplus_decomposition_weight;
      report->tplus_mp2_occ_alpha = res.tplus_mp2_occ_alpha;
      report->tplus_f12_occ_alpha = res.tplus_f12_occ_alpha;
      report->tplus_triples_occ_alpha = res.tplus_triples_occ_alpha;
      report->tplus_scale_factors_alpha = res.tplus_scale_factors_alpha;
      report->tplus_mp2_occ_beta = res.tplus_mp2_occ_beta;
      report->tplus_f12_occ_beta = res.tplus_f12_occ_beta;
      report->tplus_triples_occ_beta = res.tplus_triples_occ_beta;
      report->tplus_scale_factors_beta = res.tplus_scale_factors_beta;
      report->used_smooth_dlpno = res.used_smooth_dlpno;
      report->is_hybrid_f12_conventional_cc = res.is_hybrid_f12_conventional_cc;
      report->is_pair_local_f12 = res.is_pair_local_f12;
      report->used_local_delta_cv = res.used_local_delta_cv;
      report->smooth_pao_domain_active = res.smooth_pao_domain_active;
      report->smooth_mp2_pno_active = res.smooth_mp2_pno_active;
      report->smooth_cc_pno_active = res.smooth_cc_pno_active;
      report->smooth_f12_method_identity = res.smooth_f12_method_identity;
      report->smooth_low_order_model_identity = res.smooth_low_order_model_identity;
      report->smooth_mean_pao_rank = res.smooth_mean_pao_rank;
      report->smooth_mean_mp2_pno_rank = res.smooth_mean_mp2_pno_rank;
      report->smooth_mean_pno_rank = res.smooth_mean_pno_rank;
      report->smooth_mean_local_fit_rank = res.smooth_mean_local_fit_rank;
      report->smooth_mean_local_cabs_rank = res.smooth_mean_local_cabs_rank;
      report->smooth_correlation_work = res.smooth_correlation_work;
      report->smooth_cuda_forward_batches = res.smooth_cuda_forward_batches;
      report->smooth_cuda_forward_kernels = res.smooth_cuda_forward_kernels;
      report->smooth_cuda_reverse_batches = res.smooth_cuda_reverse_batches;
      report->smooth_cuda_reverse_kernels = res.smooth_cuda_reverse_kernels;
      report->smooth_cuda_h2d_bytes = res.smooth_cuda_h2d_bytes;
      report->smooth_cuda_d2h_bytes = res.smooth_cuda_d2h_bytes;
      report->smooth_cuda_sync_count = res.smooth_cuda_sync_count;
      report->smooth_cuda_peak_device_bytes = res.smooth_cuda_peak_device_bytes;
    }

    output->backends = to_c_backends(res.execution_backends);
    output->is_unrestricted = res.is_unrestricted ? 1u : 0u;
    output->sanity_passed = res.sanity_report.passed ? 1u : 0u;
    output->sanity_quarantined = res.sanity_report.quarantined ? 1u : 0u;
    output->has_ccsd_diagnostics = res.diagnostics.d1_diagnostic.has_value() ? 1u : 0u;
    output->total_energy = res.total_energy;
    output->hf_cabs_energy = res.hf_cabs_energy;
    output->mp2_f12_corr_energy = res.mp2_f12_corr_energy;
    output->delta_ccsd_f12b_energy = res.delta_ccsd_f12b_energy;
    output->triples_energy = res.triples_energy;
    output->delta_cv_energy = res.delta_cv_energy;
    output->delta_sr_energy = res.delta_sr_energy;
    output->homo_energy = res.diagnostics.homo_energy;
    output->lumo_energy = res.diagnostics.lumo_energy;
    output->s_squared = res.diagnostics.s_squared;
    output->spin_contamination = res.diagnostics.spin_contamination;
    output->t1_diagnostic = res.diagnostics.t1_diagnostic.value_or(0.0);
    output->d1_diagnostic = res.diagnostics.d1_diagnostic.value_or(0.0);
    output->max_abs_t1 = res.diagnostics.max_abs_t1.value_or(0.0);
    output->max_abs_t2 = res.diagnostics.max_abs_t2.value_or(0.0);
    output->primary_n_occ_alpha = static_cast<uint64_t>(res.primary_n_occ);
    output->primary_n_occ_beta =
        static_cast<uint64_t>(res.is_unrestricted ? res.primary_n_occ_beta : res.primary_n_occ);
    output->primary_n_cabs = static_cast<uint64_t>(res.primary_n_cabs);
    output->primary_n_obs_ao = static_cast<uint64_t>(res.primary_n_obs_ao);
    output->contraction_work = static_cast<uint64_t>(res.contraction_work);
    output->component_count = res.components.size();

    if (components != nullptr) {
      for (std::size_t k = 0; k < res.components.size(); ++k) {
        const auto& src = res.components[k];
        auto& dst = components[k];
        std::memset(&dst, 0, sizeof(dst));
        std::snprintf(dst.name, sizeof(dst.name), "%s", src.name.c_str());
        dst.weight = src.weight;
        dst.energy = src.energy;
        dst.cardinal = static_cast<int32_t>(src.cardinal);
        dst.n_obs_ao = static_cast<uint64_t>(src.n_obs_ao);
        dst.n_cabs = static_cast<uint64_t>(src.n_cabs);
        dst.n_aux = static_cast<uint64_t>(src.n_aux);
        dst.n_aux_jk = static_cast<uint64_t>(src.n_aux_jk);
        dst.backends = to_c_backends(src.execution_backends);
      }
    }
    if (compute_forces) {
      if (res.total_forces.size() != expected_coords) {
        generativeqc::api::set_detail_nothrow(&context->last_detail,
                                              "F12 focal returned unexpected total_forces length");
        return GENERATIVEQC_STATUS_INTERNAL_ERROR;
      }
      if (component_forces != nullptr) {
        for (std::size_t k = 0; k < res.components.size(); ++k) {
          if (res.components[k].forces.size() != expected_coords) {
            generativeqc::api::set_detail_nothrow(
                &context->last_detail, "F12 focal returned unexpected component force length");
            return GENERATIVEQC_STATUS_INTERNAL_ERROR;
          }
        }
      }
      std::copy_n(res.total_forces.data(), expected_coords, total_forces);
      if (component_forces != nullptr) {
        for (std::size_t k = 0; k < res.components.size(); ++k) {
          std::copy_n(res.components[k].forces.data(), expected_coords,
                      component_forces + k * expected_coords);
        }
      }
    }
    if (out_report != nullptr) {
      *out_report = report.release();
    }
    if (reference_result != nullptr) {
      const auto& ref = *res.uhf_reference;
      reference_result->df_hf_energy = ref.df_hf_energy;
      reference_result->homo_alpha = ref.homo_alpha;
      reference_result->homo_beta = ref.homo_beta;
      reference_result->s_squared = ref.s_squared;
      reference_result->occupied_overlap_alpha = ref.occupied_overlap_alpha;
      reference_result->occupied_overlap_beta = ref.occupied_overlap_beta;
    }
    context->last_detail.clear();
    return GENERATIVEQC_STATUS_SUCCESS;
  } catch (...) {
    return generativeqc::api::map_exception(&context->last_detail);
  }
}

}  // namespace

extern "C" {

generativeqc_status generativeqc_f12_focal_execute_v1(
    generativeqc_context* context, const generativeqc_f12_focal_request_v1* request,
    generativeqc_f12_focal_result_v1* output, size_t component_capacity,
    generativeqc_f12_focal_component_v1* components, size_t force_count, double* total_forces,
    double* component_forces) {
  if (context == nullptr) {
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  std::lock_guard<std::recursive_mutex> lock(context->mutex);
  return execute_f12_focal_common(context, request, 0u, 0u, nullptr, output, component_capacity,
                                  components, force_count, total_forces, component_forces, nullptr);
}

generativeqc_status generativeqc_f12_focal_execute_v2(
    generativeqc_context* context, const generativeqc_f12_focal_request_v2* request,
    generativeqc_f12_focal_result_v1* output, size_t component_capacity,
    generativeqc_f12_focal_component_v1* components, size_t force_count, double* total_forces,
    double* component_forces, generativeqc_f12_focal_report_v1** out_report) {
  if (out_report != nullptr) {
    *out_report = nullptr;
  }
  if (context == nullptr) {
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  std::lock_guard<std::recursive_mutex> lock(context->mutex);
  if (request == nullptr || output == nullptr) {
    generativeqc::api::set_detail_nothrow(&context->last_detail,
                                          "F12 focal v2 request and output must be non-null");
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  if (!generativeqc::api::valid_descriptor(request)) {
    generativeqc::api::set_detail_nothrow(&context->last_detail,
                                          "F12 focal v2 request ABI mismatch");
    return GENERATIVEQC_STATUS_ABI_MISMATCH;
  }
  return execute_f12_focal_common(context, &request->base, request->host_memory_budget_bytes,
                                  request->device_memory_budget_bytes, nullptr, output,
                                  component_capacity, components, force_count, total_forces,
                                  component_forces, out_report);
}

generativeqc_status generativeqc_f12_focal_execute_v3(
    generativeqc_context* context, const generativeqc_f12_focal_request_v3* request,
    generativeqc_f12_focal_result_v1* output, size_t component_capacity,
    generativeqc_f12_focal_component_v1* components, size_t force_count, double* total_forces,
    double* component_forces, generativeqc_f12_focal_report_v1** out_report) {
  if (out_report != nullptr) {
    *out_report = nullptr;
  }
  if (context == nullptr) {
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  std::lock_guard<std::recursive_mutex> lock(context->mutex);
  if (request == nullptr || output == nullptr) {
    generativeqc::api::set_detail_nothrow(&context->last_detail,
                                          "F12 focal v3 request and output must be non-null");
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  if (!generativeqc::api::valid_descriptor(request) ||
      !generativeqc::api::valid_descriptor(&request->base)) {
    generativeqc::api::set_detail_nothrow(&context->last_detail,
                                          "F12 focal v3 request ABI mismatch");
    return GENERATIVEQC_STATUS_ABI_MISMATCH;
  }
  return execute_f12_focal_common(
      context, &request->base.base, request->base.host_memory_budget_bytes,
      request->base.device_memory_budget_bytes, request->smooth_dlpno, output, component_capacity,
      components, force_count, total_forces, component_forces, out_report);
}

generativeqc_status generativeqc_f12_focal_execute_with_uhf_reference_v1(
    generativeqc_context* context, const generativeqc_f12_focal_request_v2* request,
    const generativeqc_f12_focal_uhf_reference_v1* reference,
    generativeqc_f12_focal_result_v1* output, size_t component_capacity,
    generativeqc_f12_focal_component_v1* components,
    generativeqc_f12_focal_uhf_reference_result_v1* reference_result,
    generativeqc_f12_focal_report_v1** out_report) {
  if (out_report != nullptr) {
    *out_report = nullptr;
  }
  if (context == nullptr) {
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  std::lock_guard<std::recursive_mutex> lock(context->mutex);
  if (request == nullptr || reference == nullptr || output == nullptr ||
      reference_result == nullptr) {
    generativeqc::api::set_detail_nothrow(
        &context->last_detail, "F12 focal UHF reference request and outputs must be non-null");
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  if (!generativeqc::api::valid_descriptor(request) ||
      !generativeqc::api::valid_descriptor(reference) ||
      !generativeqc::api::valid_descriptor(reference_result)) {
    generativeqc::api::set_detail_nothrow(&context->last_detail,
                                          "F12 focal UHF reference ABI mismatch");
    return GENERATIVEQC_STATUS_ABI_MISMATCH;
  }
  return execute_f12_focal_common(context, &request->base, request->host_memory_budget_bytes,
                                  request->device_memory_budget_bytes, nullptr, output,
                                  component_capacity, components, 0, nullptr, nullptr, out_report,
                                  reference, reference_result);
}

void generativeqc_f12_focal_report_destroy_v1(generativeqc_f12_focal_report_v1* report) {
  delete report;
}

generativeqc_status generativeqc_f12_focal_report_get_summary_v1(
    const generativeqc_f12_focal_report_v1* report,
    generativeqc_f12_focal_report_summary_v1* summary) {
  if (report == nullptr || summary == nullptr) {
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  if (!generativeqc::api::valid_descriptor(summary)) {
    return GENERATIVEQC_STATUS_ABI_MISMATCH;
  }
  const uint32_t saved_size = summary->struct_size;
  const uint32_t saved_abi = summary->abi_version;
  std::memset(summary, 0, sizeof(*summary));
  summary->struct_size = saved_size;
  summary->abi_version = saved_abi;
  summary->sanity_passed = report->sanity_report.passed ? 1u : 0u;
  summary->sanity_quarantined = report->sanity_report.quarantined ? 1u : 0u;
  summary->hf_unbound_anion = report->sanity_report.hf_unbound_anion ? 1u : 0u;
  summary->has_primary_external_stability =
      report->diagnostics.primary_external_stability.has_value() ? 1u : 0u;
  summary->primary_external_stability_status =
      to_c_stability_status(report->diagnostics.primary_external_stability);
  summary->primary_external_lowest_eigenvalue =
      report->diagnostics.primary_external_stability.has_value()
          ? report->diagnostics.primary_external_stability->lowest_eigenvalue
          : 0.0;
  summary->has_spin_resolved_homo = report->diagnostics.has_spin_resolved_homo ? 1u : 0u;
  summary->n_valence_electrons = static_cast<uint64_t>(report->sanity_report.n_valence_electrons);
  summary->homo_alpha = report->diagnostics.homo_alpha;
  summary->homo_beta = report->diagnostics.homo_beta;
  summary->effective_triples_model = to_c_effective_triples_model(report->effective_triples_model);
  std::snprintf(
      summary->effective_triples_model_name, sizeof(summary->effective_triples_model_name), "%s",
      generativeqc::f12::f12_effective_triples_model_name(report->effective_triples_model));
  std::snprintf(summary->kohn_tf12_truncation, sizeof(summary->kohn_tf12_truncation), "%s",
                report->kohn_tf12_truncation.c_str());
  std::snprintf(summary->tplus_decomposition_slot, sizeof(summary->tplus_decomposition_slot), "%s",
                report->tplus_decomposition_slot.c_str());
  summary->tplus_decomposition_weight = report->tplus_decomposition_weight;
  summary->quarantine_reason_count = report->sanity_report.quarantine_reasons.size();
  summary->warning_count = report->sanity_report.warnings.size();
  summary->gate_a_hard_count = report->sanity_report.gate_a_hard_flags.size();
  summary->gate_a_warning_count = report->sanity_report.gate_a_warnings.size();
  summary->gate_b_hard_count = report->sanity_report.gate_b_hard_flags.size();
  summary->gate_b_warning_count = report->sanity_report.gate_b_warnings.size();
  summary->gate_c_hard_count = report->sanity_report.gate_c_hard_flags.size();
  summary->gate_c_warning_count = report->sanity_report.gate_c_warnings.size();
  summary->gate_d_hard_count = report->sanity_report.gate_d_hard_flags.size();
  summary->gate_d_warning_count = report->sanity_report.gate_d_warnings.size();
  summary->check_status_count = report->sanity_report.check_statuses.size();
  summary->slot_count = report->diagnostics.slot_stability_reports.size();
  summary->tplus_alpha_count = report->tplus_triples_occ_alpha.size();
  summary->tplus_beta_count = report->tplus_triples_occ_beta.size();
  return GENERATIVEQC_STATUS_SUCCESS;
}

const char* generativeqc_f12_focal_report_get_sanity_message_v1(
    const generativeqc_f12_focal_report_v1* report, generativeqc_f12_sanity_list_kind list_kind,
    size_t index) {
  if (report == nullptr) return nullptr;
  const std::vector<std::string>* vec = nullptr;
  switch (list_kind) {
    case GENERATIVEQC_F12_SANITY_LIST_QUARANTINE_REASONS:
      vec = &report->sanity_report.quarantine_reasons;
      break;
    case GENERATIVEQC_F12_SANITY_LIST_WARNINGS:
      vec = &report->sanity_report.warnings;
      break;
    case GENERATIVEQC_F12_SANITY_LIST_GATE_A_HARD:
      vec = &report->sanity_report.gate_a_hard_flags;
      break;
    case GENERATIVEQC_F12_SANITY_LIST_GATE_A_WARNINGS:
      vec = &report->sanity_report.gate_a_warnings;
      break;
    case GENERATIVEQC_F12_SANITY_LIST_GATE_B_HARD:
      vec = &report->sanity_report.gate_b_hard_flags;
      break;
    case GENERATIVEQC_F12_SANITY_LIST_GATE_B_WARNINGS:
      vec = &report->sanity_report.gate_b_warnings;
      break;
    case GENERATIVEQC_F12_SANITY_LIST_GATE_C_HARD:
      vec = &report->sanity_report.gate_c_hard_flags;
      break;
    case GENERATIVEQC_F12_SANITY_LIST_GATE_C_WARNINGS:
      vec = &report->sanity_report.gate_c_warnings;
      break;
    case GENERATIVEQC_F12_SANITY_LIST_GATE_D_HARD:
      vec = &report->sanity_report.gate_d_hard_flags;
      break;
    case GENERATIVEQC_F12_SANITY_LIST_GATE_D_WARNINGS:
      vec = &report->sanity_report.gate_d_warnings;
      break;
    default:
      return nullptr;
  }
  if (index >= vec->size()) return nullptr;
  return (*vec)[index].c_str();
}

generativeqc_status generativeqc_f12_focal_report_get_check_status_v1(
    const generativeqc_f12_focal_report_v1* report, size_t index,
    generativeqc_f12_sanity_check_status_v1* out_status) {
  if (report == nullptr || out_status == nullptr) {
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  if (!generativeqc::api::valid_descriptor(out_status)) {
    return GENERATIVEQC_STATUS_ABI_MISMATCH;
  }
  if (index >= report->sanity_report.check_statuses.size()) {
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  const auto& src = report->sanity_report.check_statuses[index];
  out_status->executed = src.executed ? 1u : 0u;
  out_status->passed = src.passed ? 1u : 0u;
  out_status->check_name = src.check_name.c_str();
  out_status->missing_inputs = src.missing_inputs.c_str();
  out_status->detail = src.detail.c_str();
  return GENERATIVEQC_STATUS_SUCCESS;
}

generativeqc_status generativeqc_f12_focal_report_get_slot_v1(
    const generativeqc_f12_focal_report_v1* report, size_t slot_index,
    generativeqc_f12_focal_slot_report_v1* out_slot) {
  if (report == nullptr || out_slot == nullptr) {
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  if (!generativeqc::api::valid_descriptor(out_slot)) {
    return GENERATIVEQC_STATUS_ABI_MISMATCH;
  }
  if (slot_index >= report->diagnostics.slot_stability_reports.size()) {
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  const auto& src = report->diagnostics.slot_stability_reports[slot_index];
  const uint32_t saved_size = out_slot->struct_size;
  const uint32_t saved_abi = out_slot->abi_version;
  std::memset(out_slot, 0, sizeof(*out_slot));
  out_slot->struct_size = saved_size;
  out_slot->abi_version = saved_abi;
  out_slot->slot_name = src.slot_name.c_str();
  out_slot->cardinal = static_cast<int32_t>(src.cardinal);
  out_slot->is_unrestricted = src.is_unrestricted ? 1u : 0u;
  out_slot->warm_started = src.warm_started ? 1u : 0u;
  out_slot->stability_checked = src.stability_checked ? 1u : 0u;
  out_slot->internal_stability_status = to_c_stability_status(src.internal_stability);
  out_slot->has_df_hf_energy = src.has_df_hf_energy ? 1u : 0u;
  out_slot->has_hf_cabs_energy = src.has_hf_cabs_energy ? 1u : 0u;
  out_slot->frozen_selection_method = to_c_frozen_selection_method(src.frozen_selection_method);
  out_slot->has_boundary_shell_gap = src.has_boundary_shell_gap ? 1u : 0u;
  out_slot->stability_restarts = static_cast<uint64_t>(src.stability_restarts);
  out_slot->projection_min_singular_value =
      src.warm_started ? src.projection_min_singular_value : 0.0;
  out_slot->projection_min_singular_value_beta =
      (src.warm_started && src.is_unrestricted) ? src.projection_min_singular_value_beta : 0.0;
  out_slot->internal_lowest_eigenvalue =
      src.internal_stability.has_value() ? src.internal_stability->lowest_eigenvalue : 0.0;
  out_slot->df_hf_energy = src.has_df_hf_energy ? src.df_hf_energy : 0.0;
  out_slot->hf_cabs_energy = src.has_hf_cabs_energy ? src.hf_cabs_energy : 0.0;
  out_slot->boundary_shell_gap_eh = src.has_boundary_shell_gap ? src.boundary_shell_gap_eh : 0.0;
  out_slot->frozen_alpha_count = src.frozen_occupied_indices.size();
  out_slot->frozen_beta_count = src.is_unrestricted ? src.frozen_occupied_indices_beta.size() : 0u;
  return GENERATIVEQC_STATUS_SUCCESS;
}

generativeqc_status generativeqc_f12_focal_report_get_slot_frozen_indices_v1(
    const generativeqc_f12_focal_report_v1* report, size_t slot_index, uint32_t is_beta,
    size_t capacity, uint64_t* out_indices, size_t* out_count) {
  if (report == nullptr) {
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  if (slot_index >= report->diagnostics.slot_stability_reports.size()) {
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  const auto& src = report->diagnostics.slot_stability_reports[slot_index];
  const auto& vec =
      (is_beta != 0u) ? src.frozen_occupied_indices_beta : src.frozen_occupied_indices;
  if (out_count != nullptr) {
    *out_count = vec.size();
  }
  if (out_indices != nullptr) {
    if (capacity < vec.size()) {
      return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    }
    for (std::size_t i = 0; i < vec.size(); ++i) {
      out_indices[i] = static_cast<uint64_t>(vec[i]);
    }
  } else if (capacity > 0) {
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  return GENERATIVEQC_STATUS_SUCCESS;
}

// Read only the evidence retained by this report. No state is shared between
// requests, and the original Davidson verdict remains separately observable.
GENERATIVEQC_API generativeqc_status generativeqc_f12_focal_report_get_rhf_bound_v1(
    const generativeqc_f12_focal_report_v1* report, size_t capacity, double* dst) noexcept {
  using Bound = generativeqc::scf::RhfExternalBound;
  using Status = generativeqc::scf::OrbitalStabilityStatus;
  if (!report || !dst || capacity < 15) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  const auto& ext = report->diagnostics.primary_external_stability;
  if (!report->external_audit_budget || !ext ||
      ext->external_bound.outcome == Bound::Outcome::Disabled)
    return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
  const auto& b = ext->external_bound;
  const auto& s = *ext;
  const std::array<double, 15> record{static_cast<double>(b.outcome),
                                      static_cast<double>(b.dimension),
                                      static_cast<double>(b.workspace_bytes),
                                      static_cast<double>(report->external_audit_budget),
                                      static_cast<double>(b.pivot),
                                      b.skew,
                                      b.reconstruction,
                                      b.rounding,
                                      b.lower,
                                      static_cast<double>(s.total_rotation_dim),
                                      static_cast<double>(s.searched_subspace_dim),
                                      static_cast<double>(s.hessian_actions),
                                      s.lowest_eigenvalue,
                                      s.residual_norm,
                                      static_cast<double>(to_c_stability_status(ext))};
  if (!std::all_of(record.begin(), record.end(), [](double v) { return std::isfinite(v); }))
    return GENERATIVEQC_STATUS_INTERNAL_ERROR;
  if (b.outcome == Bound::Outcome::Positive &&
      (s.status != Status::InconclusiveSubspaceLimit || s.full_space_certified || !b.dimension ||
       b.dimension != s.total_rotation_dim || !s.searched_subspace_dim ||
       s.searched_subspace_dim > s.total_rotation_dim || !s.hessian_actions ||
       s.lowest_eigenvalue <= 0. || s.residual_norm < 0. || b.pivot || !b.workspace_bytes ||
       b.workspace_bytes > report->external_audit_budget || b.skew < 0. || b.skew > 1e-9 ||
       b.reconstruction < 0. || b.rounding < 0. || b.lower <= 0. ||
       b.lower != 1e-4 - b.rounding - b.reconstruction ||
       b.lower > s.lowest_eigenvalue + s.residual_norm))
    return GENERATIVEQC_STATUS_INTERNAL_ERROR;
  std::copy(record.begin(), record.end(), dst);
  return GENERATIVEQC_STATUS_SUCCESS;
}

// Private diagnostic C entry point. Query with (0, nullptr), then copy AO-major
// FP64 occupied columns. All five metadata outputs must be present and distinct.
// No outputs are written on failure. Frozen indices use the existing slot getter.
GENERATIVEQC_API generativeqc_status generativeqc_f12_focal_report_get_rhf_occupied_diag_v1(
    const generativeqc_f12_focal_report_v1* report, size_t slot_index, size_t capacity,
    double* values, size_t* n_obs_ao, size_t* n_mo, size_t* n_occ, size_t* n_cabs,
    size_t* count) noexcept {
  if (!report || slot_index >= report->diagnostics.slot_stability_reports.size()) {
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  if (report->rhf_occupied.empty()) return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
  if (slot_index >= report->rhf_occupied.size()) return GENERATIVEQC_STATUS_INTERNAL_ERROR;
  const auto& s = report->rhf_occupied[slot_index];
  if (values ? capacity < s.columns.size() : capacity != 0) {
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  const std::array<size_t*, 5> fields{n_obs_ao, n_mo, n_occ, n_cabs, count};
  for (size_t i = 0; i < fields.size(); ++i) {
    if (!fields[i]) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    if (values) {
      const auto data = reinterpret_cast<std::uintptr_t>(values);
      const auto field = reinterpret_cast<std::uintptr_t>(fields[i]);
      if (field >= data ? field - data < s.columns.size() * sizeof(double)
                        : data - field < sizeof(size_t)) {
        return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
      }
    }
    for (size_t j = 0; j < i; ++j) {
      if (fields[i] == fields[j]) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    }
  }
  if (values) std::copy(s.columns.begin(), s.columns.end(), values);
  *n_obs_ao = s.nao;
  *n_mo = s.nmo;
  *n_occ = s.nocc;
  *n_cabs = s.ncabs;
  *count = s.columns.size();
  return GENERATIVEQC_STATUS_SUCCESS;
}

generativeqc_status generativeqc_f12_focal_report_get_tplus_orbitals_v1(
    const generativeqc_f12_focal_report_v1* report, uint32_t is_beta, size_t capacity,
    double* out_mp2_occ, double* out_f12_occ, double* out_triples_occ, double* out_scale_factors,
    size_t* out_count) {
  if (report == nullptr) {
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  const bool beta = (is_beta != 0u);
  const auto& mp2 = beta ? report->tplus_mp2_occ_beta : report->tplus_mp2_occ_alpha;
  const auto& f12 = beta ? report->tplus_f12_occ_beta : report->tplus_f12_occ_alpha;
  const auto& trip = beta ? report->tplus_triples_occ_beta : report->tplus_triples_occ_alpha;
  const auto& scale = beta ? report->tplus_scale_factors_beta : report->tplus_scale_factors_alpha;
  const std::size_t n = trip.size();
  if (out_count != nullptr) {
    *out_count = n;
  }
  const bool any_buf = (out_mp2_occ != nullptr || out_f12_occ != nullptr ||
                        out_triples_occ != nullptr || out_scale_factors != nullptr);
  if (any_buf) {
    if (capacity < n) {
      return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    }
    if (out_mp2_occ != nullptr && mp2.size() == n) std::copy_n(mp2.data(), n, out_mp2_occ);
    if (out_f12_occ != nullptr && f12.size() == n) std::copy_n(f12.data(), n, out_f12_occ);
    if (out_triples_occ != nullptr && trip.size() == n) {
      std::copy_n(trip.data(), n, out_triples_occ);
    }
    if (out_scale_factors != nullptr && scale.size() == n) {
      std::copy_n(scale.data(), n, out_scale_factors);
    }
  } else if (capacity > 0) {
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  return GENERATIVEQC_STATUS_SUCCESS;
}

generativeqc_status generativeqc_f12_focal_report_get_smooth_dlpno_v1(
    const generativeqc_f12_focal_report_v1* report,
    generativeqc_f12_focal_smooth_dlpno_report_v1* out_smooth) {
  if (report == nullptr || out_smooth == nullptr) {
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  if (!generativeqc::api::valid_descriptor(out_smooth)) {
    return GENERATIVEQC_STATUS_ABI_MISMATCH;
  }
  const uint32_t saved_size = out_smooth->struct_size;
  const uint32_t saved_abi = out_smooth->abi_version;
  std::memset(out_smooth, 0, sizeof(*out_smooth));
  out_smooth->struct_size = saved_size;
  out_smooth->abi_version = saved_abi;
  out_smooth->used_smooth_dlpno = report->used_smooth_dlpno ? 1u : 0u;
  out_smooth->is_hybrid_f12_conventional_cc = report->is_hybrid_f12_conventional_cc ? 1u : 0u;
  out_smooth->is_pair_local_f12 = report->is_pair_local_f12 ? 1u : 0u;
  out_smooth->used_local_delta_cv = report->used_local_delta_cv ? 1u : 0u;
  out_smooth->pao_domain_active = report->smooth_pao_domain_active ? 1u : 0u;
  out_smooth->mp2_pno_active = report->smooth_mp2_pno_active ? 1u : 0u;
  out_smooth->cc_pno_active = report->smooth_cc_pno_active ? 1u : 0u;
  std::snprintf(out_smooth->method_identity, sizeof(out_smooth->method_identity), "%s",
                report->smooth_f12_method_identity.c_str());
  std::snprintf(out_smooth->low_order_model_identity, sizeof(out_smooth->low_order_model_identity),
                "%s", report->smooth_low_order_model_identity.c_str());
  out_smooth->mean_pao_rank = report->smooth_mean_pao_rank;
  out_smooth->mean_mp2_pno_rank = report->smooth_mean_mp2_pno_rank;
  out_smooth->mean_pno_rank = report->smooth_mean_pno_rank;
  out_smooth->mean_local_fit_rank = report->smooth_mean_local_fit_rank;
  out_smooth->mean_local_cabs_rank = report->smooth_mean_local_cabs_rank;
  out_smooth->correlation_work = static_cast<uint64_t>(report->smooth_correlation_work);
  out_smooth->cuda_forward_batches = static_cast<uint64_t>(report->smooth_cuda_forward_batches);
  out_smooth->cuda_forward_kernels = static_cast<uint64_t>(report->smooth_cuda_forward_kernels);
  out_smooth->cuda_reverse_batches = static_cast<uint64_t>(report->smooth_cuda_reverse_batches);
  out_smooth->cuda_reverse_kernels = static_cast<uint64_t>(report->smooth_cuda_reverse_kernels);
  out_smooth->cuda_h2d_bytes = static_cast<uint64_t>(report->smooth_cuda_h2d_bytes);
  out_smooth->cuda_d2h_bytes = static_cast<uint64_t>(report->smooth_cuda_d2h_bytes);
  out_smooth->cuda_sync_count = static_cast<uint64_t>(report->smooth_cuda_sync_count);
  out_smooth->cuda_peak_device_bytes = static_cast<uint64_t>(report->smooth_cuda_peak_device_bytes);
  return GENERATIVEQC_STATUS_SUCCESS;
}

}  // extern "C"
