#include "posthf/smooth_dlpno_focal.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "generativeqc/generativeqc.hpp"
#include "integrals/s_integrals.hpp"
#include "molecule/basis.hpp"
#include "posthf/f12_corrections.hpp"
#include "posthf/f12_molecular.hpp"
#include "posthf/f12_runtime.hpp"
#include "posthf/smooth_dlpno_internal.hpp"
#include "posthf/smooth_dlpno_local_f12.hpp"

namespace generativeqc::local_cc {
namespace {

SmoothTriplesModel parent_triples_model(SmoothFocalTriplesModel m) noexcept {
  switch (m) {
    case SmoothFocalTriplesModel::None:
      return SmoothTriplesModel::None;
    case SmoothFocalTriplesModel::LocalT0:
    case SmoothFocalTriplesModel::LocalT0Plus:
      return SmoothTriplesModel::LocalT0;
    case SmoothFocalTriplesModel::LocalT1:
    case SmoothFocalTriplesModel::LocalT1Plus:
      return SmoothTriplesModel::LocalT1;
  }
  return SmoothTriplesModel::None;
}

bool is_tplus_model(SmoothFocalTriplesModel m) noexcept {
  return m == SmoothFocalTriplesModel::LocalT0Plus || m == SmoothFocalTriplesModel::LocalT1Plus;
}

void validate_same_geometry(const core::System& ref, const core::System& cand, const char* label) {
  if (ref.atoms.empty() || cand.atoms.size() != ref.atoms.size()) {
    throw std::invalid_argument(std::string("SmoothDlpnoFocal atom count mismatch for ") + label);
  }
  for (std::size_t i = 0; i < ref.atoms.size(); ++i) {
    if (cand.atoms[i].atomic_number != ref.atoms[i].atomic_number) {
      throw std::invalid_argument(std::string("SmoothDlpnoFocal atomic species mismatch for ") +
                                  label);
    }
    for (int axis = 0; axis < 3; ++axis) {
      const double a = ref.atoms[i].position[axis];
      const double b = cand.atoms[i].position[axis];
      if (!std::isfinite(a) || !std::isfinite(b) || std::abs(a - b) > 1.0e-12) {
        throw std::invalid_argument(std::string("SmoothDlpnoFocal geometry mismatch for ") + label);
      }
    }
  }
}

int effective_electron_count(const core::System& sys) {
  if (sys.electron_count > 0) return sys.electron_count;
  int z_sum = 0;
  for (const auto& a : sys.atoms) z_sum += (a.atomic_number - a.ecp_core);
  return z_sum - sys.charge;
}

void validate_slot(const core::System& ref, const SmoothDlpnoFocalSlot& slot, const char* label) {
  validate_same_geometry(ref, slot.obs_system, label);
  validate_same_geometry(ref, slot.df_aux_system, label);
  if (slot.obs_system.multiplicity != ref.multiplicity ||
      effective_electron_count(slot.obs_system) != effective_electron_count(ref)) {
    throw std::invalid_argument(
        std::string(
            "SmoothDlpnoFocal electronic state (multiplicity/electron_count) mismatch for ") +
        label);
  }
  if (slot.cabs_system.has_value()) {
    validate_same_geometry(ref, *slot.cabs_system, label);
  }
  if (slot.df_jk_aux_system.has_value()) {
    validate_same_geometry(ref, *slot.df_jk_aux_system, label);
  }
  if (slot.cardinal < 1) {
    throw std::invalid_argument(std::string("SmoothDlpnoFocal cardinal must be >= 1 for ") + label);
  }
}

std::pair<double, double> compute_smooth_two_point_cbs_weights(
    int low_cardinal, int high_cardinal, bool exponential_law, double param,
    const std::optional<std::array<double, 2>>& explicit_weights, const char* label) {
  if (explicit_weights.has_value()) {
    const double w_lo = (*explicit_weights)[0];
    const double w_hi = (*explicit_weights)[1];
    if (!std::isfinite(w_lo) || !std::isfinite(w_hi)) {
      throw std::invalid_argument(std::string(label) + ": explicit CBS weights must be finite");
    }
    return {w_lo, w_hi};
  }
  if (low_cardinal <= 0 || high_cardinal <= low_cardinal) {
    throw std::invalid_argument(std::string(label) +
                                ": two-point CBS extrapolation requires 0 < low_cardinal < "
                                "high_cardinal");
  }
  if (!std::isfinite(param) || param <= 0.0) {
    throw std::invalid_argument(std::string(label) +
                                ": CBS extrapolation parameter must be finite and positive");
  }
  const double n1 = static_cast<double>(low_cardinal);
  const double n2 = static_cast<double>(high_cardinal);
  const double denom =
      exponential_law ? -std::expm1(-param * (n2 - n1)) : -std::expm1(param * std::log(n1 / n2));
  if (!std::isfinite(denom) || denom <= 0.0) {
    throw std::invalid_argument(std::string(label) + ": CBS denominator is non-finite");
  }
  const double w_hi = 1.0 / denom;
  const double w_lo = 1.0 - w_hi;
  if (!std::isfinite(w_lo) || !std::isfinite(w_hi)) {
    throw std::invalid_argument(std::string(label) + ": CBS weights overflowed");
  }
  return {w_lo, w_hi};
}

bool same_obs_basis(const core::System& a, const core::System& b) {
  if (a.basis_representation != b.basis_representation || a.shells.size() != b.shells.size()) {
    return false;
  }
  for (std::size_t i = 0; i < a.shells.size(); ++i) {
    const auto& sa = a.shells[i];
    const auto& sb = b.shells[i];
    if (sa.atom_index != sb.atom_index || sa.angular_momentum != sb.angular_momentum ||
        sa.primitives.size() != sb.primitives.size()) {
      return false;
    }
    for (std::size_t p = 0; p < sa.primitives.size(); ++p) {
      if (sa.primitives[p].exponent != sb.primitives[p].exponent ||
          sa.primitives[p].coefficient != sb.primitives[p].coefficient) {
        return false;
      }
    }
  }
  return true;
}

enum class SlotSeedPolicy {
  InheritCaller,  // Keep rhf_options initial_density as supplied by caller.
  UseProjected,   // Seed slot with driver-projected cross-basis density.
  ForceCold,      // Clear inherited primary initial_density for a clean cold start.
};

struct SlotEval {
  int cardinal{0};
  double hf_energy{0.0};
  double hf_cabs_e{0.0};
  double mp2_local_e{0.0};
  double f12_inc_e{0.0};
  double mp2_f12_e{0.0};
  double cc_inc_e{0.0};
  double triples_e{0.0};
  f12::F12EffectiveTriplesModel effective_triples_model{f12::F12EffectiveTriplesModel::None};
  double tplus_scale{1.0};
  std::vector<double> tplus_orbital_scales;
  std::vector<double> tplus_mp2_occ;
  std::vector<double> tplus_f12_occ;
  std::vector<double> tplus_triples_occ;
  std::vector<double> tplus_orbital_scales_beta;
  std::vector<double> tplus_mp2_occ_beta;
  std::vector<double> tplus_f12_occ_beta;
  std::vector<double> tplus_triples_occ_beta;
  double tplus_c_mp2{0.0};
  double tplus_c_f12{0.0};
  double tplus_c_t{0.0};
  double homo_energy{0.0};
  double lumo_energy{0.0};
  double homo_alpha{0.0};
  double homo_beta{0.0};
  bool has_spin_resolved_homo{false};
  double s_squared{0.0};
  double spin_contamination{0.0};
  std::vector<std::size_t> frozen_occupied_indices;
  std::vector<std::size_t> frozen_occupied_indices_beta;
  bool has_boundary_shell_gap{false};
  double boundary_shell_gap_eh{0.0};
  std::string initial_guess_mode{"cold_start"};
  bool warm_started{false};
  double proj_sv_a{0.0};
  double proj_sv_b{0.0};
  std::string warm_fallback_reason;
  std::size_t n_occ{0};
  std::size_t n_occ_beta{0};
  std::size_t n_frozen_core{0};
  std::size_t n_obs_ao{0};
  std::size_t cabs_rank{0};
  std::size_t n_aux{0};
  std::size_t n_aux_jk{0};
  std::vector<double> mo_coefficients_obs;
  std::vector<double> mo_coefficients_obs_beta;
  double same_root_hf_diff{0.0};
  double same_root_subspace_error{0.0};
  std::vector<double> hf_cabs_f;
  std::vector<double> mp2_local_f;
  std::vector<double> f12_inc_f;
  std::vector<double> mp2_f12_f;
  std::vector<double> cc_inc_f;
  std::vector<double> triples_f;
  bool used_f12{false};
  bool used_pair_local_f12{false};
  bool pao_domain_active{false};
  bool mp2_pno_active{false};
  bool cc_pno_active{false};
  double mean_pao_rank{0.0};
  double mean_mp2_pno_rank{0.0};
  double mean_pno_rank{0.0};
  double mean_local_fit_rank{0.0};
  double mean_local_cabs_rank{0.0};
  std::string solver_identity;
  std::string low_order_model_identity;
  std::string backend_name{"cpu"};
  f12::F12ExecutionBackends execution_backends{};
  std::string cc_backend_name;
  f12::F12ExecutionBackends cc_execution_backends{};
  bool has_cc_backend{false};
  bool has_split_triples_meta{false};
  std::string triples_solver_identity;
  std::string triples_backend_name{"cpu"};
  f12::F12ExecutionBackends triples_execution_backends{};
  SmoothPairLocalF12TimingBreakdown cc_pass_timing{};
  SmoothPairLocalF12TimingBreakdown triples_timing{};
  std::size_t work{0};
  std::size_t corr_work{0};
  SmoothPairLocalF12TimingBreakdown timing{};
  std::size_t cuda_forward_batches{0};
  std::size_t cuda_forward_kernels{0};
  std::size_t cuda_reverse_batches{0};
  std::size_t cuda_reverse_kernels{0};
  std::size_t cuda_h2d_bytes{0};
  std::size_t cuda_d2h_bytes{0};
  std::size_t cuda_sync_count{0};
  std::size_t cuda_peak_device_bytes{0};
};

std::string backend_name_from_enum(core::Backend b) {
  if (b == core::kCudaBackend) return "cuda";
  if (b == core::kHybridCudaBackend) return "hybrid_cuda";
  return "cpu";
}

core::Backend merge_smooth_backend(core::Backend a, core::Backend b) noexcept {
  if (a == b) return a;
  if (a == core::kHybridCudaBackend || b == core::kHybridCudaBackend) {
    return core::kHybridCudaBackend;
  }
  if ((a == core::kCudaBackend && b == core::kCpuReferenceBackend) ||
      (a == core::kCpuReferenceBackend && b == core::kCudaBackend)) {
    return core::kHybridCudaBackend;
  }
  return core::kHybridCudaBackend;
}

f12::F12ExecutionBackends merge_smooth_exec_backends(const f12::F12ExecutionBackends& a,
                                                     const f12::F12ExecutionBackends& b,
                                                     bool compute_forces) noexcept {
  f12::F12ExecutionBackends out{};
  out.energy_backend = merge_smooth_backend(a.energy_backend, b.energy_backend);
  out.response_backend = merge_smooth_backend(a.response_backend, b.response_backend);
  out.force_backend = compute_forces ? merge_smooth_backend(a.force_backend, b.force_backend)
                                     : core::kCpuReferenceBackend;
  out.overall_backend = merge_smooth_backend(a.overall_backend, b.overall_backend);
  return out;
}

void add_local_f12_timing(SmoothPairLocalF12TimingBreakdown& dst,
                          const SmoothPairLocalF12TimingBreakdown& src) {
  dst.df_rhf_session_sec += src.df_rhf_session_sec;
  dst.cabs_singles_sec += src.cabs_singles_sec;
  dst.domain_and_fit_sec += src.domain_and_fit_sec;
  dst.mp2_f12_sec += src.mp2_f12_sec;
  dst.ccsd_f12_sec += src.ccsd_f12_sec;
  dst.triples_sec += src.triples_sec;
  dst.reverse_mp2_f12_sec += src.reverse_mp2_f12_sec;
  dst.reverse_ccsd_lambda_sec += src.reverse_ccsd_lambda_sec;
  dst.reverse_cphf_sec += src.reverse_cphf_sec;
}

std::vector<double> extract_active_occ_mo(const std::vector<double>& c_mo, std::size_t nbf,
                                          std::size_t n_mo_full, std::size_t n_frz,
                                          std::size_t n_act) {
  std::vector<double> out(nbf * n_act, 0.0);
  for (std::size_t mu = 0; mu < nbf; ++mu) {
    for (std::size_t i = 0; i < n_act; ++i) {
      out[mu * n_act + i] = c_mo[mu * n_mo_full + (n_frz + i)];
    }
  }
  return out;
}

SlotEval eval_slot(const SmoothDlpnoFocalSlot& slot, const SmoothDlpnoFocalRequest& req,
                   bool run_ccsd, SmoothFocalTriplesModel t_model, bool use_uhf,
                   bool compute_forces, bool contribute_f12_energy, bool slot_enable_f12,
                   bool triples_only_slot = false,
                   SlotSeedPolicy seed_policy = SlotSeedPolicy::InheritCaller,
                   const std::vector<double>* warm_density = nullptr, bool use_cuda = false,
                   int device_id = 0, const std::vector<double>* warm_density_beta = nullptr) {
  (void)use_cuda;
  (void)device_id;
  const std::size_t ncoord = slot.obs_system.atoms.size() * 3;
  SlotEval out{};
  out.cardinal = slot.cardinal;
  out.n_aux = molecule::ao_count(slot.df_aux_system);
  out.n_aux_jk =
      slot.df_jk_aux_system.has_value() ? molecule::ao_count(*slot.df_jk_aux_system) : out.n_aux;
  if (compute_forces) {
    out.hf_cabs_f.assign(ncoord, 0.0);
    out.mp2_local_f.assign(ncoord, 0.0);
    out.f12_inc_f.assign(ncoord, 0.0);
    out.mp2_f12_f.assign(ncoord, 0.0);
    out.cc_inc_f.assign(ncoord, 0.0);
    out.triples_f.assign(ncoord, 0.0);
  }

  const SmoothTriplesModel t_parent = parent_triples_model(t_model);
  const bool want_tplus = is_tplus_model(t_model);
  const std::size_t resolved_n_frz =
      req.frozen_core_policy.has_value()
          ? f12::f12_frozen_core_orbitals_for_system(slot.obs_system, *req.frozen_core_policy)
          : (use_uhf ? req.uhf_options.n_frozen_core
                     : req.rhf_options.spatial_cc_options.ccsd_options.n_frozen_core);
  out.n_frozen_core = resolved_n_frz;

  // Enforce explicit host-RAM budget before dense spatial/UHF DF intermediates when the underlying
  // solver does not expose its own budget knob (checked against size_t overflow).
  auto preflight_hybrid_host_budget = [&](std::size_t spin_factor, const char* route_label) {
    if (req.host_memory_budget_bytes == 0) return;
    auto checked_mul = [](std::size_t a, std::size_t b) -> std::size_t {
      if (a == 0 || b == 0) return 0;
      if (a > std::numeric_limits<std::size_t>::max() / b) {
        return std::numeric_limits<std::size_t>::max();
      }
      return a * b;
    };
    const std::size_t nbf_est = molecule::ao_count(slot.obs_system);
    const std::size_t naux_est = molecule::ao_count(slot.df_aux_system);
    const std::size_t req_bytes = checked_mul(
        checked_mul(checked_mul(spin_factor, sizeof(double)), checked_mul(nbf_est, nbf_est)),
        naux_est);
    if (req_bytes > req.host_memory_budget_bytes) {
      throw generativeqc::Error(GENERATIVEQC_STATUS_OUT_OF_MEMORY,
                                std::string("SmoothDlpnoFocal ") + route_label +
                                    " host memory budget exceeded: required ~" +
                                    std::to_string(req_bytes) + " bytes > budget " +
                                    std::to_string(req.host_memory_budget_bytes) + " bytes");
    }
  };

  if (use_uhf) {
    const bool f12_available = slot_enable_f12 && slot.cabs_system.has_value();
    const bool do_f12 = f12_available && contribute_f12_energy;
    // Inspect only slots that are actually evaluated by this focal request so unused CC/triples
    // slots never alter primary MP2 dispatch (#3621 §2c).
    const bool eval_ccsd = req.include_ccsd;
    const bool eval_triples = req.include_ccsd && (t_parent != SmoothTriplesModel::None);
    const bool any_slot_jk =
        slot.df_jk_aux_system.has_value() || req.primary_slot.df_jk_aux_system.has_value() ||
        (req.high_cardinal_slot.has_value() &&
         req.high_cardinal_slot->df_jk_aux_system.has_value()) ||
        (eval_ccsd && req.ccsd_slot.has_value() && req.ccsd_slot->df_jk_aux_system.has_value()) ||
        (eval_ccsd && req.high_ccsd_slot.has_value() &&
         req.high_ccsd_slot->df_jk_aux_system.has_value()) ||
        (eval_triples && req.triples_slot.has_value() &&
         req.triples_slot->df_jk_aux_system.has_value()) ||
        (eval_triples && req.high_triples_slot.has_value() &&
         req.high_triples_slot->df_jk_aux_system.has_value());
    const bool requires_native_uhf_only =
        want_tplus || is_tplus_model(req.triples_model) || any_slot_jk ||
        (do_f12 && resolved_n_frz != 0) ||
        (req.frozen_core_policy.has_value() && req.use_shell_character_frozen_core);
    // Preserve previously supported screened-TNO/triple LocalT0 and localized iterative LocalT1
    // focal requests on the existing SmoothUhfDlpno route when no native-only feature is required.
    const bool needs_legacy_uhf_triples =
        run_ccsd && (t_parent != SmoothTriplesModel::None) &&
        (req.uhf_options.enable_tno_filter || req.uhf_options.enable_triple_screening ||
         (t_parent == SmoothTriplesModel::LocalT1 && req.uhf_options.localize_occupied));
    const bool needs_legacy_hard_mp2_pno = (req.uhf_options.mp2_mode == SmoothMp2Mode::HardMp2Pno);
    const bool use_native_uhf_local_f12 =
        requires_native_uhf_only ||
        (req.use_pair_local_f12 && !needs_legacy_uhf_triples && !needs_legacy_hard_mp2_pno);

    if (use_native_uhf_local_f12) {
      if (req.uhf_options.mp2_mode == SmoothMp2Mode::HardMp2Pno) {
        throw std::invalid_argument(
            "SmoothDlpnoFocal native UHF pair-local F12 solver does not support "
            "SmoothMp2Mode::HardMp2Pno; use SmoothMp2Mode::FullParent or SmoothMp2Pno");
      }
      const bool slot_f12_active = slot_enable_f12 && slot.cabs_system.has_value() &&
                                   (contribute_f12_energy || run_ccsd || want_tplus);
      // When an F12 CC slot requests TPlusConventionalAmplitudes, keep the coupled F12b CC
      // increment and split only the conventional-amplitude (T+) triples evaluation (matching
      // canonical UHF and RHF focal behavior).
      const bool split_uhf_tplus_conv = slot_f12_active && run_ccsd && !triples_only_slot &&
                                        want_tplus && req.tplus_conventional_amplitudes;
      SmoothPairLocalF12UhfOptions uo{};
      if (slot.df_jk_aux_system.has_value()) uo.df_jk_aux_system = &(*slot.df_jk_aux_system);
      uo.slater_beta = slot.slater_beta;
      uo.metric_relative_threshold = req.metric_relative_threshold;
      uo.cabs_eigenvalue_threshold = req.cabs_eigenvalue_threshold;
      uo.n_frozen_core = resolved_n_frz;
      uo.frozen_core_policy = req.frozen_core_policy;
      uo.use_shell_character_frozen_core = req.use_shell_character_frozen_core;
      uo.frozen_core_min_shell_gap_eh = req.frozen_core_min_shell_gap_eh;
      uo.enable_f12 = slot_f12_active;
      uo.enable_f12_ccsd_coupling =
          slot_f12_active &&
          (split_uhf_tplus_conv || !(want_tplus && req.tplus_conventional_amplitudes));
      uo.include_ccsd = run_ccsd;
      uo.compute_forces = compute_forces;
      uo.localize_occupied = req.uhf_options.localize_occupied;
      uo.enable_pair_screening = req.uhf_options.enable_pair_screening;
      uo.pair_lo = req.uhf_options.pair_lo;
      uo.pair_hi = req.uhf_options.pair_hi;
      uo.enable_pao_domain = req.uhf_options.enable_pao_domain;
      uo.pao_lo = req.uhf_options.pao_lo;
      uo.pao_hi = req.uhf_options.pao_hi;
      uo.enable_local_fitting = req.uhf_options.enable_local_fitting;
      uo.fit_lo = req.uhf_options.fit_lo;
      uo.fit_hi = req.uhf_options.fit_hi;
      uo.fit_gamma = req.uhf_options.fit_gamma;
      uo.enable_local_cabs = req.enable_local_cabs;
      uo.cabs_lo = req.cabs_lo;
      uo.cabs_hi = req.cabs_hi;
      uo.enable_mp2_pno = (req.uhf_options.mp2_mode == SmoothMp2Mode::SmoothMp2Pno);
      uo.mp2_n_lo = req.uhf_options.mp2_n_lo;
      uo.mp2_n_hi = req.uhf_options.mp2_n_hi;
      uo.enable_pno_filter = (req.uhf_options.mode == SmoothPnoMode::SmoothQuintic);
      uo.pno_n_lo = req.uhf_options.n_lo;
      uo.pno_n_hi = req.uhf_options.n_hi;
      uo.kappa = req.uhf_options.kappa;
      uo.triples_model = (run_ccsd && !split_uhf_tplus_conv) ? t_parent : SmoothTriplesModel::None;
      uo.enable_tplus_scaling = run_ccsd && !split_uhf_tplus_conv && want_tplus && slot_f12_active;
      uo.enable_tno_filter = req.uhf_options.enable_tno_filter;
      uo.tno_lo = req.uhf_options.tno_lo;
      uo.tno_hi = req.uhf_options.tno_hi;
      uo.enable_triple_screening = req.uhf_options.enable_triple_screening;
      uo.triple_lo = req.uhf_options.triple_lo;
      uo.triple_hi = req.uhf_options.triple_hi;
      uo.t1_tolerance = req.uhf_options.t1_tolerance;
      uo.t1_max_iterations = req.uhf_options.t1_max_iterations;
      uo.amplitude_tolerance = req.uhf_options.ccsd_tolerance;
      uo.energy_tolerance = req.uhf_options.ccsd_tolerance;
      uo.max_iterations = req.uhf_options.ccsd_max_iterations;
      uo.skip_hf_forces = !contribute_f12_energy;
      uo.skip_separate_mp2_ord_forces = slot_f12_active;
      uo.skip_low_order_forces = !contribute_f12_energy;
      uo.skip_delta_ccsd_forces = triples_only_slot;
      uo.host_memory_budget_bytes = req.host_memory_budget_bytes;
      uo.device_memory_budget_bytes = req.device_memory_budget_bytes;
      uo.linalg_plan = req.linalg_plan;

      if (seed_policy == SlotSeedPolicy::UseProjected && warm_density != nullptr) {
        uo.initial_density_alpha = *warm_density;
        if (warm_density_beta != nullptr) uo.initial_density_beta = *warm_density_beta;
      } else if (seed_policy == SlotSeedPolicy::InheritCaller) {
        uo.initial_density_alpha = req.uhf_options.initial_density_alpha;
        uo.initial_density_beta = req.uhf_options.initial_density_beta;
      }
      if (!uo.initial_density_alpha.empty() && uo.initial_density_beta.empty()) {
        const int n_elec = effective_electron_count(slot.obs_system);
        const int n_unpaired = static_cast<int>(slot.obs_system.multiplicity) - 1;
        if (n_elec == n_unpaired) {
          // Zero-beta UHF system (e.g. triplet H2): supply a matching zero beta density so
          // MolecularUhfF12ForceSession retains the caller's alpha seed.
          uo.initial_density_beta.assign(uo.initial_density_alpha.size(), 0.0);
        } else {
          throw std::invalid_argument(
              "SmoothDlpnoFocal native UHF solver requires both initial_density_alpha and "
              "initial_density_beta when beta occupation is nonzero");
        }
      } else if (uo.initial_density_alpha.empty() && !uo.initial_density_beta.empty()) {
        throw std::invalid_argument(
            "SmoothDlpnoFocal native UHF solver requires initial_density_alpha when "
            "initial_density_beta is supplied");
      }

      core::System empty_cabs = slot.obs_system;
      empty_cabs.shells.clear();
      empty_cabs.ecp_terms.clear();
      const core::System& cabs_ref = slot_f12_active ? *slot.cabs_system : empty_cabs;
      auto run_uhf_pair_local = [&](const SmoothPairLocalF12UhfOptions& opt_in) {
#if GENERATIVEQC_HAS_CUDA
        return use_cuda ? compute_smooth_pair_local_f12_uhf_cuda_device(
                              slot.obs_system, cabs_ref, slot.df_aux_system, device_id, opt_in)
                        : compute_smooth_pair_local_f12_uhf_cpu(slot.obs_system, cabs_ref,
                                                                slot.df_aux_system, opt_in);
#else
        return compute_smooth_pair_local_f12_uhf_cpu(slot.obs_system, cabs_ref, slot.df_aux_system,
                                                     opt_in);
#endif
      };
      const auto ur = run_uhf_pair_local(uo);

      out.used_f12 = ur.f12_active;
      out.used_pair_local_f12 = ur.f12_active;
      out.hf_energy = ur.hf_energy;
      out.hf_cabs_e = ur.hf_energy + ur.cabs_singles_energy;
      out.mp2_local_e = ur.mp2_ordinary_energy;
      out.f12_inc_e = ur.mp2_f12_correction_energy;
      out.mp2_f12_e = ur.local_mp2_f12_energy;
      out.cc_inc_e = ur.delta_local_ccsd_f12b_energy;
      out.triples_e = ur.triples_energy;
      out.effective_triples_model = ur.effective_triples_model;
      out.tplus_scale = ur.tplus_scale_factor;
      out.tplus_orbital_scales = ur.tplus_orbital_scales_alpha;
      out.tplus_mp2_occ = ur.tplus_mp2_occ_alpha;
      out.tplus_f12_occ = ur.tplus_f12_occ_alpha;
      out.tplus_triples_occ = ur.tplus_triples_occ_alpha;
      out.tplus_orbital_scales_beta = ur.tplus_orbital_scales_beta;
      out.tplus_mp2_occ_beta = ur.tplus_mp2_occ_beta;
      out.tplus_f12_occ_beta = ur.tplus_f12_occ_beta;
      out.tplus_triples_occ_beta = ur.tplus_triples_occ_beta;
      out.tplus_c_mp2 = ur.tplus_cotangent_mp2;
      out.tplus_c_f12 = ur.tplus_cotangent_f12;
      out.tplus_c_t = ur.tplus_cotangent_triples;
      out.homo_energy = ur.homo_energy;
      out.lumo_energy = ur.lumo_energy;
      out.homo_alpha = ur.homo_energy_alpha;
      out.homo_beta = ur.homo_energy_beta;
      out.has_spin_resolved_homo = ur.has_spin_resolved_homo;
      out.s_squared = ur.spin_squared;
      out.spin_contamination = ur.spin_contamination;
      out.n_occ = ur.n_occ_alpha_full;
      out.n_occ_beta = ur.n_occ_beta_full;
      out.n_frozen_core = ur.n_frozen_core;
      out.frozen_occupied_indices = ur.frozen_occupied_indices_alpha;
      out.frozen_occupied_indices_beta = ur.frozen_occupied_indices_beta;
      out.has_boundary_shell_gap = ur.has_boundary_shell_gap;
      out.boundary_shell_gap_eh = ur.boundary_shell_gap_eh;
      out.n_obs_ao = ur.n_obs_ao;
      out.cabs_rank = ur.n_cabs;
      out.mo_coefficients_obs = ur.mo_coefficients_obs_alpha;
      out.mo_coefficients_obs_beta = ur.mo_coefficients_obs_beta;
      out.pao_domain_active = ur.pao_domain_active;
      out.mp2_pno_active = ur.mp2_pno_active;
      out.cc_pno_active = ur.cc_pno_active;
      out.mean_pao_rank = ur.mean_pao_rank;
      out.mean_mp2_pno_rank = ur.mean_mp2_pno_rank;
      out.mean_pno_rank = ur.mean_pno_rank;
      out.mean_local_fit_rank = ur.mean_local_fit_rank;
      out.mean_local_cabs_rank = ur.mean_local_cabs_rank;
      out.solver_identity = ur.method_identity;
      out.low_order_model_identity = ur.low_order_model_identity;
      out.backend_name = ur.backend_name;
      out.execution_backends = ur.execution_backends;
      out.cc_backend_name = ur.cc_backend_name;
      out.cc_execution_backends = ur.cc_execution_backends;
      out.has_cc_backend = true;
      out.work = ur.contraction_work;
      out.corr_work = ur.correlation_work;
      out.timing = ur.timing;
      out.cuda_forward_batches = ur.cuda_forward_batches;
      out.cuda_forward_kernels = ur.cuda_forward_kernels;
      out.cuda_reverse_batches = ur.cuda_reverse_batches;
      out.cuda_reverse_kernels = ur.cuda_reverse_kernels;
      out.cuda_h2d_bytes = ur.cuda_h2d_bytes;
      out.cuda_d2h_bytes = ur.cuda_d2h_bytes;
      out.cuda_sync_count = ur.cuda_sync_count;
      out.cuda_peak_device_bytes = ur.cuda_peak_device_bytes;
      if (compute_forces) {
        for (std::size_t c = 0; c < ncoord; ++c) {
          out.hf_cabs_f[c] = ur.hf_forces[c] + ur.cabs_singles_forces[c];
          out.mp2_local_f[c] = ur.mp2_ordinary_forces[c];
          out.f12_inc_f[c] = ur.mp2_f12_correction_forces[c];
          out.mp2_f12_f[c] = ur.local_mp2_f12_forces[c];
          out.cc_inc_f[c] = ur.delta_local_ccsd_f12b_forces[c];
          out.triples_f[c] = ur.triples_forces[c];
        }
      }
      if (split_uhf_tplus_conv) {
        out.cc_pass_timing = ur.timing;
        SmoothPairLocalF12UhfOptions uo_t = uo;
        uo_t.enable_f12_ccsd_coupling = false;
        uo_t.triples_model = t_parent;
        uo_t.enable_tplus_scaling = true;
        uo_t.skip_hf_forces = true;
        uo_t.skip_separate_mp2_ord_forces = true;
        uo_t.skip_low_order_forces = true;
        uo_t.skip_delta_ccsd_forces = true;
        const auto ur_t = run_uhf_pair_local(uo_t);
        out.triples_e = ur_t.triples_energy;
        out.effective_triples_model = ur_t.effective_triples_model;
        out.has_split_triples_meta = true;
        out.triples_solver_identity = ur_t.method_identity;
        out.triples_backend_name = ur_t.cc_backend_name;
        out.triples_execution_backends = ur_t.cc_execution_backends;
        out.triples_timing = ur_t.timing;
        add_local_f12_timing(out.timing, ur_t.timing);
        out.tplus_scale = ur_t.tplus_scale_factor;
        out.tplus_orbital_scales = ur_t.tplus_orbital_scales_alpha;
        out.tplus_mp2_occ = ur_t.tplus_mp2_occ_alpha;
        out.tplus_f12_occ = ur_t.tplus_f12_occ_alpha;
        out.tplus_triples_occ = ur_t.tplus_triples_occ_alpha;
        out.tplus_orbital_scales_beta = ur_t.tplus_orbital_scales_beta;
        out.tplus_mp2_occ_beta = ur_t.tplus_mp2_occ_beta;
        out.tplus_f12_occ_beta = ur_t.tplus_f12_occ_beta;
        out.tplus_triples_occ_beta = ur_t.tplus_triples_occ_beta;
        out.tplus_c_mp2 = ur_t.tplus_cotangent_mp2;
        out.tplus_c_f12 = ur_t.tplus_cotangent_f12;
        out.tplus_c_t = ur_t.tplus_cotangent_triples;
        out.work += ur_t.contraction_work;
        out.corr_work += ur_t.correlation_work;
        out.cuda_forward_batches += ur_t.cuda_forward_batches;
        out.cuda_forward_kernels += ur_t.cuda_forward_kernels;
        out.cuda_reverse_batches += ur_t.cuda_reverse_batches;
        out.cuda_reverse_kernels += ur_t.cuda_reverse_kernels;
        out.cuda_h2d_bytes += ur_t.cuda_h2d_bytes;
        out.cuda_d2h_bytes += ur_t.cuda_d2h_bytes;
        out.cuda_sync_count += ur_t.cuda_sync_count;
        out.cuda_peak_device_bytes =
            std::max(out.cuda_peak_device_bytes, ur_t.cuda_peak_device_bytes);
        if (compute_forces) {
          for (std::size_t c = 0; c < ncoord; ++c) out.triples_f[c] = ur_t.triples_forces[c];
        }
      }
      return out;
    }

    out.used_f12 = do_f12;

    SmoothUhfDlpnoOptions uopts = req.uhf_options;
    uopts.n_frozen_core = resolved_n_frz;
    if (seed_policy == SlotSeedPolicy::UseProjected && warm_density != nullptr) {
      uopts.initial_density_alpha = *warm_density;
      if (warm_density_beta != nullptr) uopts.initial_density_beta = *warm_density_beta;
    } else if (seed_policy == SlotSeedPolicy::ForceCold &&
               !same_obs_basis(req.primary_slot.obs_system, slot.obs_system)) {
      uopts.initial_density_alpha.clear();
      uopts.initial_density_beta.clear();
    }
    uopts.include_ccsd = run_ccsd;
    uopts.triples_model = run_ccsd ? t_parent : SmoothTriplesModel::None;
    uopts.compute_forces = compute_forces;
    uopts.metric_relative_threshold = req.metric_relative_threshold;
    uopts.linalg_plan = req.linalg_plan;

    preflight_hybrid_host_budget(4U, "UHF");
    const auto ur = compute_smooth_uhf_dlpno_cpu(slot.obs_system, slot.df_aux_system, uopts);
    double cabs_e = 0.0;
    std::vector<double> cabs_f(ncoord, 0.0);
    if (do_f12) {
      f12::MolecularDfMp2F12Options f12_opts{};
      f12_opts.slater_beta = slot.slater_beta;
      f12_opts.metric_relative_threshold = req.metric_relative_threshold;
      f12_opts.cabs_eigenvalue_threshold = req.cabs_eigenvalue_threshold;
      f12_opts.compute_forces = compute_forces;
      f12_opts.unrestricted = true;
      f12_opts.n_frozen_core = 0;
      f12_opts.host_memory_budget_bytes = req.host_memory_budget_bytes;
      f12_opts.device_memory_budget_bytes = req.device_memory_budget_bytes;
      f12_opts.linalg_plan = req.linalg_plan;
      const auto fr =
#if GENERATIVEQC_HAS_CUDA
          use_cuda
              ? f12::compute_molecular_df_mp2_f12_cuda_device(
                    slot.obs_system, *slot.cabs_system, slot.df_aux_system, device_id, f12_opts)
              :
#endif
              f12::compute_molecular_df_mp2_f12_cpu(slot.obs_system, *slot.cabs_system,
                                                    slot.df_aux_system, f12_opts);
      const f12::F12ExecutionBackends cpu_eb{};
      out.execution_backends =
          merge_smooth_exec_backends(cpu_eb, fr.execution_backends, compute_forces);
      out.backend_name = backend_name_from_enum(out.execution_backends.overall_backend);
      const double hf_diff = std::abs(fr.hf_energy - ur.hf_energy);
      if (!std::isfinite(hf_diff) || hf_diff > 1.0e-8) {
        throw std::runtime_error(
            "SmoothDlpnoFocal UHF F12/Smooth same-root HF energy mismatch: |dE_HF| = " +
            std::to_string(hf_diff));
      }
      // Verify alpha & beta occupied subspace agreement: ||O^T O - I||_max where O = C_f12^T S
      // C_uhf.
      const std::size_t nbf = fr.n_obs_ao;
      std::vector<double> s_ao(nbf * nbf, 0.0);
      integrals::cross_overlap(slot.obs_system, slot.obs_system, s_ao);
      const std::size_t n_mo_ur = ur.n_occ_alpha + ur.n_vir_alpha;
      auto subspace_err = [&](const std::vector<double>& c_f12, const std::vector<double>& c_ur,
                              std::size_t n_o) -> double {
        if (n_o == 0) return 0.0;
        const std::size_t n_mo_f12 = c_f12.size() / nbf;
        std::vector<double> ca(nbf * n_o, 0.0), cb(nbf * n_o, 0.0), scb(nbf * n_o, 0.0),
            ov(n_o * n_o, 0.0), oto(n_o * n_o, 0.0);
        for (std::size_t mu = 0; mu < nbf; ++mu) {
          for (std::size_t i = 0; i < n_o; ++i) {
            ca[mu * n_o + i] = c_f12[mu * n_mo_f12 + i];
            cb[mu * n_o + i] = c_ur[mu * n_mo_ur + i];
          }
        }
        tensor::cpu_gemm('N', 'N', nbf, n_o, nbf, s_ao.data(), cb.data(), scb.data(), 1.0, 0.0,
                         req.linalg_plan);
        tensor::cpu_gemm('T', 'N', n_o, n_o, nbf, ca.data(), scb.data(), ov.data(), 1.0, 0.0,
                         req.linalg_plan);
        tensor::cpu_gemm('T', 'N', n_o, n_o, n_o, ov.data(), ov.data(), oto.data(), 1.0, 0.0,
                         req.linalg_plan);
        double merr = 0.0;
        for (std::size_t i = 0; i < n_o; ++i) {
          for (std::size_t j = 0; j < n_o; ++j) {
            merr = std::max(merr, std::abs(oto[i * n_o + j] - ((i == j) ? 1.0 : 0.0)));
          }
        }
        return merr;
      };
      const double err_a =
          subspace_err(fr.mo_coefficients_obs, ur.canonical_mo_alpha, ur.n_occ_alpha);
      const double err_b =
          subspace_err(fr.mo_coefficients_obs_beta, ur.canonical_mo_beta, ur.n_occ_beta);
      const double sub_err = std::max(err_a, err_b);
      if (!std::isfinite(sub_err) || sub_err > 1.0e-5) {
        throw std::runtime_error(
            "SmoothDlpnoFocal UHF F12/Smooth occupied subspace mismatch: max_err = " +
            std::to_string(sub_err));
      }
      out.cabs_rank = fr.n_cabs;
      out.same_root_hf_diff = hf_diff;
      out.same_root_subspace_error = sub_err;
      cabs_e = fr.cabs_singles_energy;
      out.f12_inc_e = fr.f12_correction_energy;
      out.work += fr.contraction_work;
      if (compute_forces) {
        cabs_f = fr.cabs_singles_forces;
        out.f12_inc_f = fr.f12_correction_forces;
      }
    }
    out.hf_energy = ur.hf_energy;
    out.n_occ = ur.n_occ_alpha;
    out.n_occ_beta = ur.n_occ_beta;
    const std::size_t n_mo_ur = ur.n_occ_alpha + ur.n_vir_alpha;
    out.n_obs_ao = (n_mo_ur > 0) ? (ur.canonical_mo_alpha.size() / n_mo_ur) : 0;
    out.mo_coefficients_obs = ur.canonical_mo_alpha;
    out.mo_coefficients_obs_beta = ur.canonical_mo_beta;
    out.hf_cabs_e = ur.hf_energy + cabs_e;
    out.mp2_local_e = ur.mp2_corr_energy;
    out.mp2_f12_e = ur.mp2_corr_energy + out.f12_inc_e;
    out.cc_inc_e = ur.local_cc_increment_energy;
    out.triples_e = ur.triples_energy;
    if (run_ccsd && t_parent != SmoothTriplesModel::None) {
      out.effective_triples_model = f12::F12EffectiveTriplesModel::ConventionalT;
    }
    out.solver_identity =
        do_f12 ? "hybrid_molecular_f12_smooth_uhf" : "smooth_local_uhf_conventional";
    out.low_order_model_identity = (req.uhf_options.mp2_mode == SmoothMp2Mode::SmoothMp2Pno)
                                       ? "smooth_uhf_mp2_pno"
                                       : "smooth_uhf_full_parent_mp2";
    out.pao_domain_active = req.uhf_options.enable_pao_domain;
    out.mp2_pno_active = (req.uhf_options.mp2_mode == SmoothMp2Mode::SmoothMp2Pno);
    out.cc_pno_active = run_ccsd && (req.uhf_options.mode == SmoothPnoMode::SmoothQuintic);
    out.work += ur.contraction_work;
    if (compute_forces) {
      for (std::size_t c = 0; c < ncoord; ++c) {
        out.hf_cabs_f[c] = ur.hf_forces[c] + cabs_f[c];
        out.mp2_local_f[c] = ur.mp2_forces[c];
        out.mp2_f12_f[c] = ur.mp2_forces[c] + out.f12_inc_f[c];
        out.cc_inc_f[c] = ur.cc_increment_forces[c];
        out.triples_f[c] = ur.triples_forces[c];
      }
    }
    return out;
  }

  // Closed-shell RHF Pair-Local MP2-F12/3C(FIX) + Local CCSD-F12b route (#3605 §6.6-§6.7, #3621):
  // computes true pair-local 3C(FIX), matched E_local_CCSD-F12b(B_CC) -
  // E_matched_local_MP2-F12(B_CC), and single-pass local triples / (T+) on the identical
  // determinant, supporting distinct JK/correlation auxiliary fits, PAO domains, MP2-PNO, and
  // unified frozen-core policy.
  if (!use_uhf && req.use_pair_local_f12) {
    const bool f12_available = slot_enable_f12 && slot.cabs_system.has_value();
    if (want_tplus && !f12_available) {
      throw std::invalid_argument(
          "SmoothDlpnoFocal pair-local (T+) requires F12 enabled and cabs_system on triples slot");
    }
    const bool split_fitted_triples = run_ccsd && t_parent != SmoothTriplesModel::None &&
                                      req.rhf_options.enable_triple_local_fitting;
    if (split_fitted_triples && (want_tplus || slot.df_jk_aux_system.has_value())) {
      throw std::invalid_argument(
          "SmoothDlpnoFocal enable_triple_local_fitting on pair-local slots is only supported for "
          "conventional triples with a shared DF auxiliary basis");
    }
    core::System empty_cabs = slot.obs_system;
    empty_cabs.shells.clear();
    const core::System& cabs_ref = f12_available ? *slot.cabs_system : empty_cabs;
    const auto& sp = req.rhf_options.spatial_cc_options;
    const auto& cc = sp.ccsd_options;
    if (sp.hard_spatial_domain || sp.mp2_mode == SmoothMp2Mode::HardMp2Pno ||
        cc.mode == SmoothPnoMode::HardPnoMp2Recovery || cc.mode == SmoothPnoMode::StepWeight) {
      throw std::invalid_argument(
          "SmoothDlpnoFocal pair-local F12 does not support hard-cutoff control modes");
    }
    SmoothPairLocalF12Options lopts{};
    if (slot.df_jk_aux_system.has_value()) {
      lopts.df_jk_aux_system = &(*slot.df_jk_aux_system);
    }
    lopts.slater_beta = slot.slater_beta;
    lopts.metric_relative_threshold = req.metric_relative_threshold;
    lopts.cabs_eigenvalue_threshold = req.cabs_eigenvalue_threshold;
    lopts.host_memory_budget_bytes = req.host_memory_budget_bytes;
    lopts.device_memory_budget_bytes = req.device_memory_budget_bytes;
    lopts.n_frozen_core = cc.n_frozen_core;
    lopts.frozen_core_policy = req.frozen_core_policy;
    lopts.use_shell_character_frozen_core = req.use_shell_character_frozen_core;
    lopts.frozen_core_min_shell_gap_eh = req.frozen_core_min_shell_gap_eh;
    lopts.enable_f12 = f12_available;
    lopts.enable_f12_ccsd_coupling =
        f12_available && !(triples_only_slot && want_tplus && req.tplus_conventional_amplitudes);
    lopts.include_ccsd = run_ccsd;
    lopts.compute_forces = compute_forces;
    lopts.skip_hf_forces = !contribute_f12_energy;
    lopts.skip_separate_mp2_ord_forces = f12_available;
    lopts.skip_low_order_forces = run_ccsd && !contribute_f12_energy;
    lopts.skip_delta_ccsd_forces = triples_only_slot;
    lopts.localize_occupied = cc.localize_occupied;
    lopts.enable_pair_screening = sp.enable_pair_screening;
    lopts.pair_lo = sp.pair_lo;
    lopts.pair_hi = sp.pair_hi;
    lopts.enable_pao_domain = sp.enable_pao_domain;
    lopts.pao_lo = sp.pao_lo;
    lopts.pao_hi = sp.pao_hi;
    lopts.use_pao_spectral_quintic = sp.use_pao_spectral_quintic;
    lopts.pao_spec_lo = sp.pao_spec_lo;
    lopts.pao_spec_hi = sp.pao_spec_hi;
    lopts.enable_local_fitting = sp.enable_local_fitting;
    lopts.fit_lo = sp.fit_lo;
    lopts.fit_hi = sp.fit_hi;
    lopts.fit_gamma = sp.fit_gamma;
    lopts.enable_local_cabs = req.enable_local_cabs;
    lopts.cabs_lo = req.cabs_lo;
    lopts.cabs_hi = req.cabs_hi;
    lopts.enable_mp2_pno = (sp.mp2_mode == SmoothMp2Mode::SmoothMp2Pno);
    const auto [res_mp2_lo, res_mp2_hi] =
        resolve_smooth_mp2_window(sp.mp2_preset, sp.mp2_n_lo, sp.mp2_n_hi);
    lopts.mp2_n_lo = res_mp2_lo;
    lopts.mp2_n_hi = res_mp2_hi;
    lopts.enable_pno_filter = run_ccsd && (cc.mode == SmoothPnoMode::SmoothQuintic);
    const auto [res_n_lo, res_n_hi] = resolve_smooth_pno_window(cc.preset, cc.n_lo, cc.n_hi);
    lopts.pno_n_lo = res_n_lo;
    lopts.pno_n_hi = res_n_hi;
    lopts.kappa = cc.kappa;
    lopts.enable_tno_filter = req.rhf_options.enable_tno_filter;
    lopts.tno_lo = req.rhf_options.tno_lo;
    lopts.tno_hi = req.rhf_options.tno_hi;
    lopts.enable_triple_screening = req.rhf_options.enable_triple_screening;
    lopts.triple_lo = req.rhf_options.triple_lo;
    lopts.triple_hi = req.rhf_options.triple_hi;
    lopts.enable_triple_local_fitting =
        split_fitted_triples ? false : req.rhf_options.enable_triple_local_fitting;
    lopts.t1_tolerance = req.rhf_options.t1_tolerance;
    lopts.t1_max_iterations = req.rhf_options.t1_max_iterations;
    lopts.linalg_plan = req.linalg_plan;
    if (seed_policy == SlotSeedPolicy::UseProjected && warm_density != nullptr &&
        !warm_density->empty()) {
      lopts.initial_density = *warm_density;
    } else if (seed_policy == SlotSeedPolicy::InheritCaller && !cc.initial_density.empty()) {
      lopts.initial_density = cc.initial_density;
    }

    const bool split_tplus_conv_amp = run_ccsd && !triples_only_slot && want_tplus &&
                                      req.tplus_conventional_amplitudes && f12_available;
    if (!split_tplus_conv_amp && !split_fitted_triples) {
      lopts.triples_model = run_ccsd ? t_parent : SmoothTriplesModel::None;
      lopts.enable_tplus_scaling = run_ccsd && want_tplus;
    } else {
      lopts.triples_model = SmoothTriplesModel::None;
      lopts.enable_tplus_scaling = false;
    }

    const auto lr =
#if GENERATIVEQC_HAS_CUDA
        use_cuda
            ? compute_smooth_pair_local_f12_cuda_device(slot.obs_system, cabs_ref,
                                                        slot.df_aux_system, device_id, lopts)
            :
#endif
            compute_smooth_pair_local_f12_cpu(slot.obs_system, cabs_ref, slot.df_aux_system, lopts);
    out.used_f12 = lr.f12_active;
    out.used_pair_local_f12 = true;
    out.solver_identity = lr.method_identity;
    out.low_order_model_identity = lr.low_order_model_identity;
    out.pao_domain_active = lr.pao_domain_active;
    out.mp2_pno_active = lr.mp2_pno_active;
    out.cc_pno_active = lr.cc_pno_active;
    out.mean_pao_rank = lr.mean_pao_rank;
    out.mean_mp2_pno_rank = lr.mean_mp2_pno_rank;
    out.mean_pno_rank = lr.mean_pno_rank;
    out.mean_local_fit_rank = lr.mean_local_fit_rank;
    out.mean_local_cabs_rank = lr.mean_local_cabs_rank;
    out.backend_name = lr.backend_name;
    out.execution_backends = lr.execution_backends;
    out.cc_backend_name = lr.cc_backend_name;
    out.cc_execution_backends = lr.cc_execution_backends;
    out.has_cc_backend = true;
    out.cuda_forward_batches += lr.cuda_forward_batches;
    out.cuda_forward_kernels += lr.cuda_forward_kernels;
    out.cuda_reverse_batches += lr.cuda_reverse_batches;
    out.cuda_reverse_kernels += lr.cuda_reverse_kernels;
    out.cuda_h2d_bytes += lr.cuda_h2d_bytes;
    out.cuda_d2h_bytes += lr.cuda_d2h_bytes;
    out.cuda_sync_count += lr.cuda_sync_count;
    out.cuda_peak_device_bytes = std::max(out.cuda_peak_device_bytes, lr.cuda_peak_device_bytes);
    out.hf_energy = lr.hf_energy;
    out.n_occ = lr.n_occ_full;
    out.n_occ_beta = 0;
    out.n_frozen_core = lr.n_frozen_core;
    out.frozen_occupied_indices = lr.frozen_occupied_indices;
    out.has_boundary_shell_gap = lr.has_boundary_shell_gap;
    out.boundary_shell_gap_eh = lr.boundary_shell_gap_eh;
    out.n_obs_ao = lr.n_obs_ao;
    out.cabs_rank = lr.n_cabs;
    out.n_aux = lr.n_aux;
    out.n_aux_jk = lr.n_aux_jk;
    out.mo_coefficients_obs = lr.mo_coefficients_obs;
    out.hf_cabs_e = lr.hf_energy + lr.cabs_singles_energy;
    out.mp2_local_e = lr.mp2_ordinary_energy;
    out.f12_inc_e = lr.mp2_f12_correction_energy;
    out.mp2_f12_e = lr.local_mp2_f12_energy;
    out.cc_inc_e = lr.delta_local_ccsd_f12b_energy;
    out.triples_e = lr.triples_energy;
    out.effective_triples_model = lr.effective_triples_model;
    out.tplus_scale = lr.tplus_scale_factor;
    out.tplus_orbital_scales = lr.tplus_orbital_scales;
    out.tplus_mp2_occ = lr.mp2_occ_energies;
    out.tplus_f12_occ = lr.f12_occ_energies;
    out.tplus_triples_occ = lr.triples_occ_energies;
    out.tplus_c_mp2 = lr.tplus_cotangent_mp2;
    out.tplus_c_f12 = lr.tplus_cotangent_f12;
    out.tplus_c_t = lr.tplus_cotangent_triples;
    out.work += lr.contraction_work;
    out.corr_work += lr.correlation_work;
    add_local_f12_timing(out.timing, lr.timing);
    if (compute_forces) {
      for (std::size_t c = 0; c < ncoord; ++c) {
        out.hf_cabs_f[c] = lr.hf_forces[c] + lr.cabs_singles_forces[c];
        out.mp2_local_f[c] = lr.mp2_ordinary_forces[c];
        out.f12_inc_f[c] = lr.mp2_f12_correction_forces[c];
        out.mp2_f12_f[c] = lr.local_mp2_f12_forces[c];
        out.cc_inc_f[c] = lr.delta_local_ccsd_f12b_forces[c];
        out.triples_f[c] = lr.triples_forces[c];
      }
    }

    if (split_tplus_conv_amp) {
      // Solve conventional-amplitude (T+) on the same slot without contaminating F12b-coupled ΔCC.
      SmoothPairLocalF12Options tp_opts = lopts;
      tp_opts.enable_f12_ccsd_coupling = false;
      tp_opts.triples_model = t_parent;
      tp_opts.enable_tplus_scaling = true;
      tp_opts.skip_low_order_forces = true;
      tp_opts.skip_delta_ccsd_forces = true;
      const auto tpr =
#if GENERATIVEQC_HAS_CUDA
          use_cuda ? compute_smooth_pair_local_f12_cuda_device(
                         slot.obs_system, cabs_ref, slot.df_aux_system, device_id, tp_opts)
                   :
#endif
                   compute_smooth_pair_local_f12_cpu(slot.obs_system, cabs_ref, slot.df_aux_system,
                                                     tp_opts);
      out.execution_backends = merge_smooth_exec_backends(out.execution_backends,
                                                          tpr.execution_backends, compute_forces);
      out.backend_name = backend_name_from_enum(out.execution_backends.overall_backend);
      out.cuda_forward_batches += tpr.cuda_forward_batches;
      out.cuda_forward_kernels += tpr.cuda_forward_kernels;
      out.cuda_reverse_batches += tpr.cuda_reverse_batches;
      out.cuda_reverse_kernels += tpr.cuda_reverse_kernels;
      out.cuda_h2d_bytes += tpr.cuda_h2d_bytes;
      out.cuda_d2h_bytes += tpr.cuda_d2h_bytes;
      out.cuda_sync_count += tpr.cuda_sync_count;
      out.cuda_peak_device_bytes = std::max(out.cuda_peak_device_bytes, tpr.cuda_peak_device_bytes);
      out.triples_e = tpr.triples_energy;
      out.effective_triples_model = tpr.effective_triples_model;
      out.tplus_scale = tpr.tplus_scale_factor;
      out.tplus_orbital_scales = tpr.tplus_orbital_scales;
      out.tplus_mp2_occ = tpr.mp2_occ_energies;
      out.tplus_f12_occ = tpr.f12_occ_energies;
      out.tplus_triples_occ = tpr.triples_occ_energies;
      out.tplus_c_mp2 = tpr.tplus_cotangent_mp2;
      out.tplus_c_f12 = tpr.tplus_cotangent_f12;
      out.tplus_c_t = tpr.tplus_cotangent_triples;
      out.work += tpr.contraction_work;
      add_local_f12_timing(out.timing, tpr.timing);
      if (compute_forces) {
        out.triples_f = tpr.triples_forces;
      }
    }
    if (split_fitted_triples) {
      // Preserve pair-local MP2/MP2-F12 and ΔCC terms while evaluating triple-local-fitted
      // conventional triples via the spatial triples solver on the identical determinant.
      preflight_hybrid_host_budget(2U, "fitted-triples");
      SmoothLocalTriplesOptions topts = req.rhf_options;
      topts.model = t_parent;
      topts.spatial_cc_options.include_ccsd = true;
      topts.spatial_cc_options.ccsd_options.n_frozen_core = resolved_n_frz;
      topts.spatial_cc_options.ccsd_options.compute_forces = compute_forces;
      topts.spatial_cc_options.ccsd_options.metric_relative_threshold =
          req.metric_relative_threshold;
      topts.spatial_cc_options.ccsd_options.linalg_plan = req.linalg_plan;
      if (!lopts.initial_density.empty()) {
        topts.spatial_cc_options.ccsd_options.initial_density = lopts.initial_density;
      }
      const auto tr = compute_smooth_local_triples_cpu(slot.obs_system, slot.df_aux_system, topts);
      const f12::F12ExecutionBackends cpu_eb{};
      out.execution_backends =
          merge_smooth_exec_backends(out.execution_backends, cpu_eb, compute_forces);
      out.backend_name = backend_name_from_enum(out.execution_backends.overall_backend);
      const double hf_diff = std::abs(tr.hf_energy - lr.hf_energy);
      if (!std::isfinite(hf_diff) || hf_diff > 1.0e-8) {
        throw std::runtime_error(
            "SmoothDlpnoFocal fitted-triples/pair-local same-root HF energy mismatch: |dE_HF| = " +
            std::to_string(hf_diff));
      }
      out.triples_e = tr.triples_energy;
      out.effective_triples_model = f12::F12EffectiveTriplesModel::ConventionalT;
      out.work += tr.contraction_work;
      if (compute_forces) {
        out.triples_f = tr.triples_forces;
      }
    }
    return out;
  }

  // Closed-shell RHF slot (hybrid molecular-F12 + conventional local-CC): optional matched CABS
  // singles + F12/3C(FIX) on the identical determinant.
  const bool f12_available = slot_enable_f12 && slot.cabs_system.has_value();
  if (want_tplus && !f12_available) {
    throw std::invalid_argument(
        "SmoothDlpnoFocal local (T+) requires F12 enabled and cabs_system on the triples slot");
  }
  const bool do_f12 = f12_available && (contribute_f12_energy || want_tplus);
  if (slot.df_jk_aux_system.has_value()) {
    throw std::invalid_argument(
        "SmoothDlpnoFocal closed-shell hybrid Smooth slots require a shared DF auxiliary basis; "
        "use use_pair_local_f12 = true for separate df_jk_aux_system");
  }
  out.used_f12 = do_f12;

  const std::size_t n_frz = resolved_n_frz;
  double cabs_e = 0.0;
  std::vector<double> cabs_f(ncoord, 0.0);

  auto check_prefix_shell_char = [&](const std::vector<double>& c_mo,
                                     const std::vector<double>& eps_mo, std::size_t n_occ_full,
                                     std::size_t n_mo_full) {
    if (!req.frozen_core_policy.has_value() || !req.use_shell_character_frozen_core) return;
    const std::size_t nbf = c_mo.size() / n_mo_full;
    std::vector<double> s_ao(nbf * nbf, 0.0);
    integrals::cross_overlap(slot.obs_system, slot.obs_system, s_ao);
    const auto occ_sp = f12::resolve_molecular_occupied_space_cpu(
        slot.obs_system, s_ao, c_mo, eps_mo, n_occ_full, 0, {}, req.frozen_core_policy, true,
        req.frozen_core_min_shell_gap_eh, req.linalg_plan, "SmoothDlpnoFocal(hybrid)", false,
        "rhf");
    bool is_prefix = (occ_sp.frozen_indices.size() == n_frz);
    for (std::size_t k = 0; is_prefix && k < n_frz; ++k) {
      if (occ_sp.frozen_indices[k] != k) is_prefix = false;
    }
    if (!is_prefix) {
      throw std::invalid_argument(
          "SmoothDlpnoFocal hybrid spatial solver requires shell-character frozen orbitals to be "
          "lowest-energy prefix; enable use_pair_local_f12 = true for non-prefix shell selection");
    }
  };

  auto run_matched_f12 =
      [&](double ref_hf_e, const std::vector<double>& ref_c_mo, std::size_t n_mo_full,
          std::size_t n_act, const std::vector<double>& ref_density,
          const std::vector<double>& u_loc,
          std::function<std::vector<double>(const std::vector<double>&)> weight_cb) {
        f12::MolecularDfMp2F12Options f12_opts{};
        f12_opts.slater_beta = slot.slater_beta;
        f12_opts.metric_relative_threshold = req.metric_relative_threshold;
        f12_opts.cabs_eigenvalue_threshold = req.cabs_eigenvalue_threshold;
        f12_opts.compute_forces = compute_forces;
        f12_opts.n_frozen_core = n_frz;
        f12_opts.frozen_core_policy = req.frozen_core_policy;
        f12_opts.use_shell_character_frozen_core = req.use_shell_character_frozen_core;
        f12_opts.frozen_core_min_shell_gap_eh = req.frozen_core_min_shell_gap_eh;
        f12_opts.scf_energy_tolerance = 1.0e-13;
        f12_opts.scf_density_tolerance = 1.0e-11;
        f12_opts.initial_density = ref_density;
        const std::size_t nbf = ref_c_mo.size() / n_mo_full;
        f12_opts.reference_active_occ_mo =
            extract_active_occ_mo(ref_c_mo, nbf, n_mo_full, n_frz, n_act);
        if (!u_loc.empty()) {
          f12_opts.active_occupied_rotation = u_loc;
        }
        if (weight_cb) {
          f12_opts.f12_orbital_weight_callback = std::move(weight_cb);
        }
        f12_opts.host_memory_budget_bytes = req.host_memory_budget_bytes;
        f12_opts.device_memory_budget_bytes = req.device_memory_budget_bytes;
        f12_opts.linalg_plan = req.linalg_plan;
        // Keep occupied-reference-matched or callback-weighted hybrid F12 evaluations on CPU until
        // `compute_molecular_df_mp2_f12_cuda_device` supports those matching options (#3621 §5).
        const bool f12_cuda_eligible = use_cuda && f12_opts.active_occupied_rotation.empty() &&
                                       f12_opts.reference_active_occ_mo.empty() &&
                                       !static_cast<bool>(f12_opts.f12_orbital_weight_callback);
        const auto fr =
#if GENERATIVEQC_HAS_CUDA
            f12_cuda_eligible
                ? f12::compute_molecular_df_mp2_f12_cuda_device(
                      slot.obs_system, *slot.cabs_system, slot.df_aux_system, device_id, f12_opts)
                :
#endif
                f12::compute_molecular_df_mp2_f12_cpu(slot.obs_system, *slot.cabs_system,
                                                      slot.df_aux_system, f12_opts);
        const f12::F12ExecutionBackends cpu_eb{};
        out.execution_backends =
            merge_smooth_exec_backends(cpu_eb, fr.execution_backends, compute_forces);
        out.backend_name = backend_name_from_enum(out.execution_backends.overall_backend);
        const double hf_diff = std::abs(fr.hf_energy - ref_hf_e);
        if (!std::isfinite(hf_diff) || hf_diff > 1.0e-8) {
          throw std::runtime_error(
              "SmoothDlpnoFocal F12/Smooth same-root HF energy mismatch: |dE_HF| = " +
              std::to_string(hf_diff));
        }
        out.cabs_rank = fr.n_cabs;
        out.same_root_hf_diff = hf_diff;
        out.same_root_subspace_error = fr.same_root_subspace_error;
        cabs_e = fr.cabs_singles_energy;
        out.f12_inc_e = fr.f12_correction_energy;
        out.work += fr.contraction_work;
        if (compute_forces) {
          cabs_f = fr.cabs_singles_forces;
          out.f12_inc_f = fr.f12_correction_forces;
        }
        return fr;
      };

  preflight_hybrid_host_budget(2U, "hybrid");

  if (!run_ccsd) {
    SmoothSpatialDlpnoOptions sp_opts = req.rhf_options.spatial_cc_options;
    sp_opts.include_ccsd = false;
    sp_opts.ccsd_options.n_frozen_core = n_frz;
    sp_opts.ccsd_options.compute_forces = compute_forces;
    sp_opts.ccsd_options.metric_relative_threshold = req.metric_relative_threshold;
    sp_opts.ccsd_options.linalg_plan = req.linalg_plan;
    if (seed_policy == SlotSeedPolicy::UseProjected && warm_density != nullptr &&
        !warm_density->empty()) {
      sp_opts.ccsd_options.initial_density = *warm_density;
    } else if (seed_policy == SlotSeedPolicy::ForceCold) {
      sp_opts.ccsd_options.initial_density.clear();
    }
    const auto sr = compute_smooth_spatial_dlpno_cpu(slot.obs_system, slot.df_aux_system, sp_opts);
    check_prefix_shell_char(sr.canonical_mo_coeffs, sr.canonical_mo_energies, sr.n_occ,
                            sr.n_occ + sr.n_vir);
    if (do_f12) {
      (void)run_matched_f12(sr.hf_energy, sr.canonical_mo_coeffs, sr.n_occ + sr.n_vir,
                            sr.n_active_occ, sr.scf_density, {}, {});
    }
    out.hf_energy = sr.hf_energy;
    out.n_occ = sr.n_occ;
    out.n_occ_beta = 0;
    const std::size_t n_mo_sr = sr.n_occ + sr.n_vir;
    out.n_obs_ao = (n_mo_sr > 0) ? (sr.canonical_mo_coeffs.size() / n_mo_sr) : 0;
    out.mo_coefficients_obs = sr.canonical_mo_coeffs;
    out.hf_cabs_e = sr.hf_energy + cabs_e;
    out.mp2_local_e = sr.mp2_corr_energy;
    out.mp2_f12_e = sr.mp2_corr_energy + out.f12_inc_e;
    out.solver_identity =
        do_f12 ? "hybrid_molecular_f12_smooth_local_mp2" : "smooth_local_conventional_mp2";
    out.low_order_model_identity = (sp_opts.mp2_mode == SmoothMp2Mode::SmoothMp2Pno)
                                       ? "smooth_spatial_mp2_pno"
                                       : "smooth_spatial_full_parent_mp2";
    out.pao_domain_active = sp_opts.enable_pao_domain;
    out.mp2_pno_active = (sp_opts.mp2_mode == SmoothMp2Mode::SmoothMp2Pno);
    out.cc_pno_active = false;
    out.work += sr.contraction_work;
    if (compute_forces) {
      for (std::size_t c = 0; c < ncoord; ++c) {
        out.hf_cabs_f[c] = sr.hf_forces[c] + cabs_f[c];
        out.mp2_local_f[c] = sr.mp2_forces[c];
        out.mp2_f12_f[c] = sr.mp2_forces[c] + out.f12_inc_f[c];
      }
    }
    return out;
  }

  SmoothLocalTriplesOptions topts = req.rhf_options;
  topts.model = t_parent;
  topts.spatial_cc_options.include_ccsd = true;
  topts.spatial_cc_options.ccsd_options.n_frozen_core = n_frz;
  topts.spatial_cc_options.ccsd_options.compute_forces = compute_forces;
  topts.spatial_cc_options.ccsd_options.metric_relative_threshold = req.metric_relative_threshold;
  topts.spatial_cc_options.ccsd_options.linalg_plan = req.linalg_plan;
  if (seed_policy == SlotSeedPolicy::UseProjected && warm_density != nullptr &&
      !warm_density->empty()) {
    topts.spatial_cc_options.ccsd_options.initial_density = *warm_density;
  } else if (seed_policy == SlotSeedPolicy::ForceCold) {
    topts.spatial_cc_options.ccsd_options.initial_density.clear();
  }

  if (!want_tplus) {
    const auto tr = compute_smooth_local_triples_cpu(slot.obs_system, slot.df_aux_system, topts);
    check_prefix_shell_char(tr.canonical_mo_coeffs, tr.canonical_mo_energies, tr.n_occ,
                            tr.n_occ + tr.n_vir);
    if (do_f12) {
      (void)run_matched_f12(tr.hf_energy, tr.canonical_mo_coeffs, tr.n_occ + tr.n_vir,
                            tr.n_active_occ, tr.scf_density, {}, {});
    }
    out.hf_energy = tr.hf_energy;
    out.n_occ = tr.n_occ;
    out.n_occ_beta = 0;
    const std::size_t n_mo_tr = tr.n_occ + tr.n_vir;
    out.n_obs_ao = (n_mo_tr > 0) ? (tr.canonical_mo_coeffs.size() / n_mo_tr) : 0;
    out.mo_coefficients_obs = tr.canonical_mo_coeffs;
    out.hf_cabs_e = tr.hf_energy + cabs_e;
    out.mp2_local_e = tr.mp2_corr_energy;
    out.mp2_f12_e = tr.mp2_corr_energy + out.f12_inc_e;
    out.cc_inc_e = tr.local_cc_increment_energy;
    out.triples_e = tr.triples_energy;
    if (t_parent != SmoothTriplesModel::None) {
      out.effective_triples_model = f12::F12EffectiveTriplesModel::ConventionalT;
    }
    out.solver_identity =
        do_f12 ? "hybrid_molecular_f12_smooth_local_cc" : "smooth_local_conventional_cc";
    out.low_order_model_identity =
        (req.rhf_options.spatial_cc_options.mp2_mode == SmoothMp2Mode::SmoothMp2Pno)
            ? "smooth_spatial_mp2_pno"
            : "smooth_spatial_full_parent_mp2";
    out.pao_domain_active = req.rhf_options.spatial_cc_options.enable_pao_domain;
    out.mp2_pno_active =
        (req.rhf_options.spatial_cc_options.mp2_mode == SmoothMp2Mode::SmoothMp2Pno);
    out.cc_pno_active =
        (req.rhf_options.spatial_cc_options.ccsd_options.mode == SmoothPnoMode::SmoothQuintic);
    out.work += tr.contraction_work;
    if (compute_forces) {
      for (std::size_t c = 0; c < ncoord; ++c) {
        out.hf_cabs_f[c] = tr.hf_forces[c] + cabs_f[c];
        out.mp2_local_f[c] = tr.mp2_forces[c];
        out.mp2_f12_f[c] = tr.mp2_forces[c] + out.f12_inc_f[c];
        out.cc_inc_f[c] = tr.cc_increment_forces[c];
        out.triples_f[c] = tr.triples_forces[c];
      }
    }
    return out;
  }

  // Exact per-occupied-orbital Kállay (T+) in the shared localized active occupied frame:
  //   E_(T+) = sum_i q_i T_i,  q_i = (M_i + F_i) / M_i
  // Note: hybrid mode uses conventional local CC amplitudes, so effective_triples_model is
  // TPlusConventionalAmplitudes.
  double tplus_e = 0.0;
  std::vector<double> f12_weighted_forces(ncoord, 0.0);
  detail::SmoothFocalTPlusHookFn tplus_hook =
      [&](const detail::SmoothFocalTPlusHookInput& tpin,
          bool need_forces) -> detail::SmoothFocalTPlusHookOutput {
    detail::SmoothFocalTPlusHookOutput h_out{};
    const std::size_t n_act = tpin.n_act;
    const auto& mp2_occ = *tpin.orbital_mp2_energies;
    const auto& tri_occ = *tpin.orbital_triples_energies;
    std::vector<double> mp2_cot_full(n_act, 0.0);
    std::vector<double> f12_cot_full(n_act, 0.0);
    std::vector<double> tri_cot_full(n_act, 0.0);
    std::vector<double> orb_scales(n_act, 1.0);

    auto weight_cb = [&](const std::vector<double>& f12_occ) -> std::vector<double> {
      if (f12_occ.size() != n_act) {
        throw std::runtime_error("SmoothDlpnoFocal orbital F12 energy count mismatch for (T+)");
      }
      out.tplus_mp2_occ = mp2_occ;
      out.tplus_f12_occ = f12_occ;
      out.tplus_triples_occ = tri_occ;
      std::vector<std::size_t> active_idx;
      std::vector<double> p_mp2, p_f12, p_tri;
      active_idx.reserve(n_act);
      p_mp2.reserve(n_act);
      p_f12.reserve(n_act);
      p_tri.reserve(n_act);
      for (std::size_t i = 0; i < n_act; ++i) {
        if (tri_occ[i] == 0.0 && mp2_occ[i] == 0.0) {
          orb_scales[i] = 1.0;
          continue;
        }
        if (!std::isfinite(mp2_occ[i]) || std::abs(mp2_occ[i]) <= 1.0e-15) {
          throw std::invalid_argument(
              "SmoothDlpnoFocal per-orbital (T+) encountered zero MP2 denominator on active "
              "orbital");
        }
        active_idx.push_back(i);
        p_mp2.push_back(mp2_occ[i]);
        p_f12.push_back(f12_occ[i]);
        p_tri.push_back(tri_occ[i]);
      }
      if (!active_idx.empty()) {
        const auto tp = f12::evaluate_tplus_cpu(p_mp2, p_f12, p_tri, {},
                                                /*compute_cotangents=*/need_forces);
        tplus_e = tp.energy;
        out.work += tp.contraction_work;
        for (std::size_t k = 0; k < active_idx.size(); ++k) {
          const std::size_t i = active_idx[k];
          orb_scales[i] = (p_mp2[k] + p_f12[k]) / p_mp2[k];
          if (need_forces) {
            mp2_cot_full[i] = tp.mp2_cotangent[k];
            f12_cot_full[i] = tp.f12_cotangent[k];
            tri_cot_full[i] = tp.triples_cotangent[k];
          }
        }
      } else {
        tplus_e = 0.0;
      }
      return need_forces ? f12_cot_full : std::vector<double>{};
    };

    const auto fr = run_matched_f12(tpin.hf_energy, *tpin.canonical_mo_coeffs, tpin.n_mo_full,
                                    n_act, *tpin.scf_density, *tpin.u_loc, weight_cb);
    double sum_tri = 0.0;
    for (double v : tri_occ) sum_tri += v;
    out.tplus_scale = (std::abs(sum_tri) > 1.0e-15) ? (tplus_e / sum_tri) : 1.0;
    out.tplus_orbital_scales = std::move(orb_scales);
    if (need_forces) {
      f12_weighted_forces = fr.weighted_f12_forces;
      double c_mp2_sum = 0.0, c_f12_sum = 0.0, c_t_sum = 0.0;
      for (std::size_t i = 0; i < n_act; ++i) {
        c_mp2_sum += mp2_cot_full[i];
        c_f12_sum += f12_cot_full[i];
        c_t_sum += tri_cot_full[i];
      }
      out.tplus_c_mp2 = c_mp2_sum;
      out.tplus_c_f12 = c_f12_sum;
      out.tplus_c_t = (n_act > 0) ? (c_t_sum / static_cast<double>(n_act)) : 1.0;
      h_out.active = true;
      h_out.mp2_orbital_weights = std::move(mp2_cot_full);
      h_out.triples_orbital_weights = std::move(tri_cot_full);
      h_out.bar_u_loc = fr.bar_active_occupied_rotation;
    }
    return h_out;
  };

  const auto tr = detail::compute_smooth_local_triples_with_tplus_hook(
      slot.obs_system, slot.df_aux_system, topts, &tplus_hook);
  check_prefix_shell_char(tr.canonical_mo_coeffs, tr.canonical_mo_energies, tr.n_occ,
                          tr.n_occ + tr.n_vir);
  out.hf_energy = tr.hf_energy;
  out.n_occ = tr.n_occ;
  out.n_occ_beta = 0;
  const std::size_t n_mo_tr = tr.n_occ + tr.n_vir;
  out.n_obs_ao = (n_mo_tr > 0) ? (tr.canonical_mo_coeffs.size() / n_mo_tr) : 0;
  out.mo_coefficients_obs = tr.canonical_mo_coeffs;
  out.hf_cabs_e = tr.hf_energy + cabs_e;
  out.mp2_local_e = tr.mp2_corr_energy;
  out.mp2_f12_e = tr.mp2_corr_energy + out.f12_inc_e;
  out.cc_inc_e = tr.local_cc_increment_energy;
  out.triples_e = tplus_e;
  out.effective_triples_model = f12::F12EffectiveTriplesModel::TPlusConventionalAmplitudes;
  out.solver_identity = "hybrid_molecular_f12_smooth_local_cc";
  out.work += tr.contraction_work;
  if (compute_forces) {
    for (std::size_t c = 0; c < ncoord; ++c) {
      out.hf_cabs_f[c] = tr.hf_forces[c] + cabs_f[c];
      out.mp2_local_f[c] = tr.mp2_forces[c];
      out.mp2_f12_f[c] = tr.mp2_forces[c] + out.f12_inc_f[c];
      out.cc_inc_f[c] = tr.cc_increment_forces[c];
      out.triples_f[c] = tr.triples_forces[c] + f12_weighted_forces[c];
    }
  }
  return out;
}

}  // namespace

namespace {

SmoothDlpnoFocalResult execute_smooth_dlpno_focal_impl(const SmoothDlpnoFocalRequest& request,
                                                       bool use_cuda, int device_id) {
  (void)use_cuda;
  (void)device_id;
  const core::System& ref_sys = request.primary_slot.obs_system;
  validate_slot(ref_sys, request.primary_slot, "primary_slot");
  if (request.high_cardinal_slot.has_value()) {
    validate_slot(ref_sys, *request.high_cardinal_slot, "high_cardinal_slot");
  }
  if (request.ccsd_slot.has_value()) {
    validate_slot(ref_sys, *request.ccsd_slot, "ccsd_slot");
  }
  if (request.high_ccsd_slot.has_value()) {
    validate_slot(ref_sys, *request.high_ccsd_slot, "high_ccsd_slot");
  }
  if (request.high_triples_slot.has_value() && !request.triples_slot.has_value()) {
    throw std::invalid_argument(
        "SmoothDlpnoFocal high_triples_slot requires triples_slot to be specified");
  }
  if (request.triples_slot.has_value()) {
    validate_slot(ref_sys, *request.triples_slot, "triples_slot");
    if (request.triples_model == SmoothFocalTriplesModel::None) {
      throw std::invalid_argument(
          "SmoothDlpnoFocal triples_slot requires triples_model != SmoothFocalTriplesModel::None");
    }
  }
  if (request.high_triples_slot.has_value()) {
    validate_slot(ref_sys, *request.high_triples_slot, "high_triples_slot");
  }
  if (request.delta_cv_slot.has_value()) {
    validate_same_geometry(ref_sys, request.delta_cv_slot->obs_system, "delta_cv_slot.obs");
    validate_same_geometry(ref_sys, request.delta_cv_slot->df_aux_system, "delta_cv_slot.aux");
    if (request.delta_cv_slot->df_jk_aux_system.has_value()) {
      validate_same_geometry(ref_sys, *request.delta_cv_slot->df_jk_aux_system,
                             "delta_cv_slot.df_jk_aux");
    }
  }
  if (request.delta_sr_slot.has_value()) {
    validate_same_geometry(ref_sys, request.delta_sr_slot->obs_system, "delta_sr_slot.obs");
    validate_same_geometry(ref_sys, request.delta_sr_slot->df_aux_system, "delta_sr_slot.aux");
    if (request.delta_sr_slot->df_jk_aux_system.has_value()) {
      validate_same_geometry(ref_sys, *request.delta_sr_slot->df_jk_aux_system,
                             "delta_sr_slot.df_jk_aux");
    }
  }

  const bool use_uhf = request.force_uhf || (ref_sys.multiplicity != 1);
  const bool do_forces = request.compute_forces;
  const std::size_t ncoord = ref_sys.atoms.size() * 3;
  const std::size_t main_n_frozen_core =
      request.frozen_core_policy.has_value()
          ? f12::f12_frozen_core_orbitals_for_system(ref_sys, *request.frozen_core_policy)
          : (use_uhf ? request.uhf_options.n_frozen_core
                     : request.rhf_options.spatial_cc_options.ccsd_options.n_frozen_core);
  auto resolve_additive_opts = [&](const f12::F12AdditiveSlot& slot,
                                   const char* slot_label) -> f12::F12CorrectionOptions {
    const auto& in_opts = slot.options;
    if (!in_opts.frozen_valence_indices.empty() || !in_opts.frozen_valence_indices_beta.empty()) {
      throw std::invalid_argument(std::string("SmoothDlpnoFocal ") + slot_label +
                                  ".options.frozen_valence_indices cannot override primary "
                                  "frozen-core space");
    }
    f12::F12CorrectionOptions resolved = in_opts;
    if (request.frozen_core_policy.has_value()) {
      if (in_opts.frozen_core_policy.has_value()) {
        if (*in_opts.frozen_core_policy != *request.frozen_core_policy) {
          throw std::invalid_argument(std::string("SmoothDlpnoFocal ") + slot_label +
                                      ".options.frozen_core_policy conflicts with "
                                      "request.frozen_core_policy");
        }
        if (in_opts.use_shell_character_frozen_core && !request.use_shell_character_frozen_core) {
          throw std::invalid_argument(std::string("SmoothDlpnoFocal ") + slot_label +
                                      " shell-character frozen core conflicts with primary");
        }
      } else if (in_opts.n_frozen_valence != 0) {
        throw std::invalid_argument(std::string("SmoothDlpnoFocal ") + slot_label +
                                    ".options.n_frozen_valence (" +
                                    std::to_string(in_opts.n_frozen_valence) +
                                    ") cannot override request.frozen_core_policy with a numeric "
                                    "count; leave n_frozen_valence=0 to inherit or specify the "
                                    "matching named policy");
      }
      // Inherit or harmonize primary named policy, shell-character setting, and gap guard (#3602).
      resolved.frozen_core_policy = request.frozen_core_policy;
      resolved.use_shell_character_frozen_core = request.use_shell_character_frozen_core;
      resolved.frozen_core_min_shell_gap_eh = request.frozen_core_min_shell_gap_eh;
    } else if (in_opts.frozen_core_policy.has_value()) {
      throw std::invalid_argument(std::string("SmoothDlpnoFocal ") + slot_label +
                                  ".options.frozen_core_policy cannot override numeric "
                                  "frozen-core count");
    } else {
      if (in_opts.use_shell_character_frozen_core) {
        throw std::invalid_argument(std::string("SmoothDlpnoFocal ") + slot_label +
                                    " shell-character frozen core requires named "
                                    "request.frozen_core_policy");
      }
      // COUNT(0) inherits primary numeric frozen-core count; explicit nonzero count must match.
      if (in_opts.n_frozen_valence == 0) {
        resolved.n_frozen_valence = main_n_frozen_core;
      } else if (in_opts.n_frozen_valence != main_n_frozen_core) {
        throw std::invalid_argument(
            std::string("SmoothDlpnoFocal ") + slot_label + ".options.n_frozen_valence (" +
            std::to_string(in_opts.n_frozen_valence) + ") must match primary frozen-core count (" +
            std::to_string(main_n_frozen_core) + ") to prevent core-valence double counting");
      }
    }
    return resolved;
  };
  std::optional<f12::F12CorrectionOptions> resolved_cv_opts;
  if (request.delta_cv_slot.has_value()) {
    resolved_cv_opts = resolve_additive_opts(*request.delta_cv_slot, "delta_cv_slot");
    const std::size_t n_cv_frozen =
        resolved_cv_opts->cv_frozen_core_policy.has_value()
            ? f12::f12_frozen_core_orbitals_for_system(request.delta_cv_slot->obs_system,
                                                       *resolved_cv_opts->cv_frozen_core_policy)
            : resolved_cv_opts->n_frozen_cv;
    const std::size_t n_val_frozen =
        resolved_cv_opts->frozen_core_policy.has_value()
            ? f12::f12_frozen_core_orbitals_for_system(request.delta_cv_slot->obs_system,
                                                       *resolved_cv_opts->frozen_core_policy)
            : resolved_cv_opts->n_frozen_valence;
    if (n_cv_frozen > n_val_frozen) {
      throw std::invalid_argument(
          "SmoothDlpnoFocal delta_cv_slot CV frozen-core count (" + std::to_string(n_cv_frozen) +
          ") must be <= resolved valence frozen-core count (" + std::to_string(n_val_frozen) + ")");
    }
  }
  std::optional<f12::F12CorrectionOptions> resolved_sr_opts;
  if (request.delta_sr_slot.has_value()) {
    resolved_sr_opts = resolve_additive_opts(*request.delta_sr_slot, "delta_sr_slot");
  }

  SmoothDlpnoFocalResult res{};
  res.provenance.is_open_shell_uhf = use_uhf;
  res.provenance.n_frozen_core = main_n_frozen_core;
  res.provenance.triples_model = request.triples_model;
  res.provenance.triples_parent_model = parent_triples_model(request.triples_model);
  bool any_f12_slot_used_pair_local = false;
  bool any_f12_slot_used_legacy = false;
  auto record_slot_prov = [&](const SlotEval& ev) {
    res.provenance.correlation_work += ev.corr_work;
    add_local_f12_timing(res.provenance.timing, ev.timing);
    res.provenance.cuda_forward_batches += ev.cuda_forward_batches;
    res.provenance.cuda_forward_kernels += ev.cuda_forward_kernels;
    res.provenance.cuda_reverse_batches += ev.cuda_reverse_batches;
    res.provenance.cuda_reverse_kernels += ev.cuda_reverse_kernels;
    res.provenance.cuda_h2d_bytes += ev.cuda_h2d_bytes;
    res.provenance.cuda_d2h_bytes += ev.cuda_d2h_bytes;
    res.provenance.cuda_sync_count += ev.cuda_sync_count;
    res.provenance.cuda_peak_device_bytes =
        std::max(res.provenance.cuda_peak_device_bytes, ev.cuda_peak_device_bytes);
    if (!ev.solver_identity.empty()) {
      res.provenance.slot_solver_identities.push_back(ev.solver_identity);
    } else if (ev.used_f12) {
      res.provenance.slot_solver_identities.push_back("hybrid_molecular_f12_smooth_local");
    } else {
      res.provenance.slot_solver_identities.push_back("smooth_local_conventional");
    }
    res.provenance.slot_backends.push_back(ev.backend_name);
    if (ev.used_f12) {
      res.provenance.f12_active = true;
      if (ev.used_pair_local_f12) {
        any_f12_slot_used_pair_local = true;
      } else {
        any_f12_slot_used_legacy = true;
      }
      res.provenance.cabs_ranks.push_back(ev.cabs_rank);
      res.provenance.same_root_max_hf_diff =
          std::max(res.provenance.same_root_max_hf_diff, ev.same_root_hf_diff);
      res.provenance.same_root_max_subspace_error =
          std::max(res.provenance.same_root_max_subspace_error, ev.same_root_subspace_error);
    }
  };
  for (const auto& a : ref_sys.atoms) {
    if (a.ecp_core > 0) res.provenance.has_ecp = true;
  }
  if (do_forces) {
    res.hf_cabs_forces.assign(ncoord, 0.0);
    res.local_mp2_f12_forces.assign(ncoord, 0.0);
    res.local_cc_increment_forces.assign(ncoord, 0.0);
    res.local_triples_forces.assign(ncoord, 0.0);
    res.delta_cv_forces.assign(ncoord, 0.0);
    res.delta_sr_forces.assign(ncoord, 0.0);
  }

  auto slot_posthf_sec = [](const SmoothPairLocalF12TimingBreakdown& tm) {
    return tm.domain_and_fit_sec + tm.mp2_f12_sec + tm.ccsd_f12_sec + tm.triples_sec +
           tm.reverse_mp2_f12_sec + tm.reverse_ccsd_lambda_sec;
  };
  auto slot_wall_sec = [&](const SmoothPairLocalF12TimingBreakdown& tm) {
    return tm.df_rhf_session_sec + tm.cabs_singles_sec + tm.reverse_cphf_sec + slot_posthf_sec(tm);
  };
  auto push_comp =
      [&](std::string name, double weight, double energy, const std::vector<double>& forces,
          double& bucket_e, std::vector<double>& bucket_f, int cardinal, std::size_t n_obs_ao,
          std::size_t n_cabs, std::size_t n_aux, std::size_t n_aux_jk, std::string method_id,
          std::string backend, const f12::F12ExecutionBackends& exec_backends,
          double comp_wall_sec = 0.0, double comp_posthf_sec = 0.0) {
        bucket_e += weight * energy;
        if (do_forces) {
          for (std::size_t c = 0; c < ncoord; ++c) bucket_f[c] += weight * forces[c];
        }
        res.components.push_back(SmoothDlpnoFocalComponent{
            std::move(name), weight, energy, do_forces ? forces : std::vector<double>{}, cardinal,
            n_obs_ao, n_cabs, n_aux, n_aux_jk, std::move(method_id), std::move(backend),
            exec_backends, comp_wall_sec, comp_posthf_sec});
      };

  const bool cc_on_primary = !request.ccsd_slot.has_value();
  const bool independent_triples = request.triples_slot.has_value();
  const bool primary_has_cabs = request.primary_slot.cabs_system.has_value();
  const bool primary_eff_f12 = request.enable_f12 && primary_has_cabs;
  const bool cc_eff_f12 = request.ccsd_enable_f12 && primary_has_cabs;
  const bool need_separate_primary_cc =
      cc_on_primary && request.include_ccsd && (primary_eff_f12 != cc_eff_f12);
  const bool run_cc_in_primary = request.include_ccsd && cc_on_primary && !need_separate_primary_cc;
  const SmoothFocalTriplesModel cc_slot_triples =
      independent_triples ? SmoothFocalTriplesModel::None : request.triples_model;

  // Validate CBS extrapolation parameters up front before launching slot calculations.
  double w_hf_lo = 1.0, w_hf_hi = 0.0, w_mp2_lo = 1.0, w_mp2_hi = 0.0;
  if (request.high_cardinal_slot.has_value()) {
    const bool hf_exp = (request.hf_cbs_law == f12::F12HfExtrapolationLaw::Exponential);
    std::tie(w_hf_lo, w_hf_hi) = compute_smooth_two_point_cbs_weights(
        request.primary_slot.cardinal, request.high_cardinal_slot->cardinal, hf_exp,
        hf_exp ? request.hf_cbs_alpha : request.hf_cbs_exponent, request.hf_cbs_weights,
        "SmoothDlpnoFocal HF+CABS");
    std::tie(w_mp2_lo, w_mp2_hi) = compute_smooth_two_point_cbs_weights(
        request.primary_slot.cardinal, request.high_cardinal_slot->cardinal, false,
        request.corr_cbs_exponent, request.corr_cbs_weights, "SmoothDlpnoFocal MP2-F12");
  }
  double w_cc_lo = 1.0, w_cc_hi = 0.0;
  if (request.include_ccsd && request.high_ccsd_slot.has_value()) {
    const int n_lo_cc = cc_on_primary ? request.primary_slot.cardinal : request.ccsd_slot->cardinal;
    std::tie(w_cc_lo, w_cc_hi) = compute_smooth_two_point_cbs_weights(
        n_lo_cc, request.high_ccsd_slot->cardinal, false, request.ccsd_cbs_exponent,
        request.ccsd_cbs_weights, "SmoothDlpnoFocal CCSD");
  }
  double w_tri_lo = 1.0, w_tri_hi = 0.0;
  if (request.triples_model != SmoothFocalTriplesModel::None) {
    if (independent_triples && request.high_triples_slot.has_value()) {
      std::tie(w_tri_lo, w_tri_hi) = compute_smooth_two_point_cbs_weights(
          request.triples_slot->cardinal, request.high_triples_slot->cardinal, false,
          request.triples_cbs_exponent, request.triples_cbs_weights, "SmoothDlpnoFocal triples");
    } else if (!independent_triples && request.include_ccsd && request.high_ccsd_slot.has_value()) {
      const int n_lo_cc =
          cc_on_primary ? request.primary_slot.cardinal : request.ccsd_slot->cardinal;
      std::tie(w_tri_lo, w_tri_hi) = compute_smooth_two_point_cbs_weights(
          n_lo_cc, request.high_ccsd_slot->cardinal, false, request.triples_cbs_exponent,
          request.triples_cbs_weights, "SmoothDlpnoFocal triples");
    }
  }

  // Measure post-SCF cross-basis occupied subspace overlap sigma_min(C_src^T S_cross C_dst).
  auto occupied_subspace_overlap_min_sv =
      [&](const core::System& src_obs, const std::vector<double>& c_src, std::size_t n_occ,
          const core::System& dst_obs, const std::vector<double>& c_dst) -> double {
    if (n_occ == 0) return 1.0;
    const std::size_t n_src_ao = molecule::ao_count(src_obs);
    const std::size_t n_dst_ao = molecule::ao_count(dst_obs);
    if (n_src_ao == 0 || n_dst_ao == 0 || c_src.size() % n_src_ao != 0 ||
        c_dst.size() % n_dst_ao != 0) {
      return 0.0;
    }
    const std::size_t n_mo_src = c_src.size() / n_src_ao;
    const std::size_t n_mo_dst = c_dst.size() / n_dst_ao;
    if (n_mo_src < n_occ || n_mo_dst < n_occ) return 0.0;
    std::vector<double> co_src(n_src_ao * n_occ, 0.0), co_dst(n_dst_ao * n_occ, 0.0);
    for (std::size_t mu = 0; mu < n_src_ao; ++mu)
      for (std::size_t i = 0; i < n_occ; ++i) co_src[mu * n_occ + i] = c_src[mu * n_mo_src + i];
    for (std::size_t mu = 0; mu < n_dst_ao; ++mu)
      for (std::size_t i = 0; i < n_occ; ++i) co_dst[mu * n_occ + i] = c_dst[mu * n_mo_dst + i];
    std::vector<double> s_cross(n_src_ao * n_dst_ao, 0.0);
    integrals::cross_overlap(src_obs, dst_obs, s_cross);
    std::vector<double> sc(n_src_ao * n_occ, 0.0), ov(n_occ * n_occ, 0.0), oto(n_occ * n_occ, 0.0);
    tensor::cpu_gemm('N', 'N', n_src_ao, n_occ, n_dst_ao, s_cross.data(), co_dst.data(), sc.data(),
                     1.0, 0.0, request.linalg_plan);
    tensor::cpu_gemm('T', 'N', n_occ, n_occ, n_src_ao, co_src.data(), sc.data(), ov.data(), 1.0,
                     0.0, request.linalg_plan);
    tensor::cpu_gemm('T', 'N', n_occ, n_occ, n_occ, ov.data(), ov.data(), oto.data(), 1.0, 0.0,
                     request.linalg_plan);
    for (std::size_t i = 0; i < n_occ; ++i)
      for (std::size_t j = i + 1; j < n_occ; ++j) {
        const double sym = 0.5 * (oto[i * n_occ + j] + oto[j * n_occ + i]);
        oto[i * n_occ + j] = oto[j * n_occ + i] = sym;
      }
    const auto eig = tensor::cpu_symmetric_eigen(std::move(oto), n_occ, request.linalg_plan);
    double min_ev = eig.values.empty() ? 0.0 : eig.values.front();
    for (double v : eig.values) min_ev = std::min(min_ev, v);
    return std::sqrt(std::max(0.0, min_ev));
  };

  const SlotEval* prim_ptr = nullptr;
  auto push_continuity_state = [&](const std::string& slot_name, const SlotEval& ev,
                                   const core::System* slot_obs = nullptr) {
    res.slot_continuity_states.push_back(f12::F12FocalSlotContinuityState{
        slot_name, ev.n_occ, ev.n_occ_beta, ev.cabs_rank, ev.n_obs_ao, ev.mo_coefficients_obs,
        ev.mo_coefficients_obs_beta});
    SmoothDlpnoFocalResult::SlotWarmStartProvenance wrec{};
    wrec.slot_name = slot_name;
    wrec.cardinal = ev.cardinal;
    wrec.is_unrestricted = use_uhf;
    wrec.initial_guess_mode = ev.initial_guess_mode;
    wrec.warm_started = ev.warm_started;
    wrec.projection_min_singular_value_alpha = ev.warm_started ? ev.proj_sv_a : 0.0;
    wrec.projection_min_singular_value_beta = (ev.warm_started && use_uhf) ? ev.proj_sv_b : 0.0;
    wrec.fallback_reason = ev.warm_fallback_reason;
    if (prim_ptr == nullptr || slot_obs == nullptr) {
      wrec.post_scf_occupied_overlap_alpha = 1.0;
      wrec.post_scf_occupied_overlap_beta = use_uhf ? 1.0 : 0.0;
    } else {
      wrec.post_scf_occupied_overlap_alpha = occupied_subspace_overlap_min_sv(
          request.primary_slot.obs_system, prim_ptr->mo_coefficients_obs, prim_ptr->n_occ,
          *slot_obs, ev.mo_coefficients_obs);
      if (use_uhf) {
        wrec.post_scf_occupied_overlap_beta = occupied_subspace_overlap_min_sv(
            request.primary_slot.obs_system, prim_ptr->mo_coefficients_obs_beta,
            prim_ptr->n_occ_beta, *slot_obs, ev.mo_coefficients_obs_beta);
      }
    }
    res.slot_warm_start_records.push_back(wrec);

    f12::F12FocalSlotStabilityRecord srec{};
    srec.slot_name = slot_name;
    srec.cardinal = ev.cardinal;
    srec.is_unrestricted = use_uhf;
    srec.warm_started = ev.warm_started;
    srec.projection_min_singular_value = ev.warm_started ? ev.proj_sv_a : 0.0;
    srec.projection_min_singular_value_beta = (ev.warm_started && use_uhf) ? ev.proj_sv_b : 0.0;
    srec.has_df_hf_energy = true;
    srec.df_hf_energy = ev.hf_energy;
    srec.has_hf_cabs_energy = true;
    srec.hf_cabs_energy = ev.hf_cabs_e;
    srec.frozen_selection_method =
        request.frozen_core_policy.has_value()
            ? (request.use_shell_character_frozen_core
                   ? f12::F12FrozenCoreSelectionMethod::ShellCharacterPolicy
                   : f12::F12FrozenCoreSelectionMethod::EnergyOrderedPolicy)
            : f12::F12FrozenCoreSelectionMethod::NumericCount;
    const bool allow_prefix_fallback =
        srec.frozen_selection_method != f12::F12FrozenCoreSelectionMethod::ShellCharacterPolicy;
    srec.frozen_occupied_indices = ev.frozen_occupied_indices;
    if (allow_prefix_fallback && srec.frozen_occupied_indices.empty() && ev.n_frozen_core > 0 &&
        ev.n_occ > 0) {
      const std::size_t n_frz_a = std::min(ev.n_frozen_core, ev.n_occ);
      srec.frozen_occupied_indices.resize(n_frz_a);
      for (std::size_t fi = 0; fi < n_frz_a; ++fi) srec.frozen_occupied_indices[fi] = fi;
    }
    srec.frozen_occupied_indices_beta = ev.frozen_occupied_indices_beta;
    if (allow_prefix_fallback && use_uhf && srec.frozen_occupied_indices_beta.empty() &&
        ev.n_frozen_core > 0 && ev.n_occ_beta > 0) {
      const std::size_t n_frz_b = std::min(ev.n_frozen_core, ev.n_occ_beta);
      srec.frozen_occupied_indices_beta.resize(n_frz_b);
      for (std::size_t fi = 0; fi < n_frz_b; ++fi) srec.frozen_occupied_indices_beta[fi] = fi;
    }
    srec.has_boundary_shell_gap = ev.has_boundary_shell_gap;
    srec.boundary_shell_gap_eh = ev.boundary_shell_gap_eh;
    res.slot_stability_reports.push_back(std::move(srec));
  };

  // 1. Primary (and optional high-cardinal CBS) HF[+CABS] + local MP2[-F12] evaluation!
  auto prim = eval_slot(request.primary_slot, request,
                        /*run_ccsd=*/run_cc_in_primary,
                        run_cc_in_primary ? cc_slot_triples : SmoothFocalTriplesModel::None,
                        use_uhf, do_forces, /*contribute_f12_energy=*/true,
                        /*slot_enable_f12=*/request.enable_f12, false,
                        SlotSeedPolicy::InheritCaller, nullptr, use_cuda, device_id);
  const bool prim_has_caller_seed =
      use_uhf ? (!request.uhf_options.initial_density_alpha.empty() ||
                 !request.uhf_options.initial_density_beta.empty())
              : !request.rhf_options.spatial_cc_options.ccsd_options.initial_density.empty();
  prim.initial_guess_mode = prim_has_caller_seed ? "caller_seed" : "cold_start";
  prim_ptr = &prim;
  record_slot_prov(prim);
  res.primary_hf_energy = prim.hf_energy;
  res.primary_homo_energy = prim.homo_energy;
  res.primary_lumo_energy = prim.lumo_energy;
  res.primary_homo_alpha = prim.homo_alpha;
  res.primary_homo_beta = prim.homo_beta;
  res.primary_has_spin_resolved_homo = prim.has_spin_resolved_homo;
  res.primary_s_squared = prim.s_squared;
  res.primary_spin_contamination = prim.spin_contamination;
  res.provenance.n_frozen_core = prim.n_frozen_core;
  res.provenance.low_order_model_identity = prim.low_order_model_identity;
  res.provenance.pao_domain_active = prim.pao_domain_active;
  res.provenance.mp2_pno_active = prim.mp2_pno_active;
  res.provenance.cc_pno_active = prim.cc_pno_active;
  res.provenance.mean_pao_rank = prim.mean_pao_rank;
  res.provenance.mean_mp2_pno_rank = prim.mean_mp2_pno_rank;
  res.provenance.mean_pno_rank = prim.mean_pno_rank;
  res.provenance.mean_local_fit_rank = prim.mean_local_fit_rank;
  res.provenance.mean_local_cabs_rank = prim.mean_local_cabs_rank;
  push_continuity_state("primary", prim, nullptr);
  res.provenance.contraction_work += prim.work;

  // Cache cross-basis SCF warm-start density projections (RHF and spin-resolved UHF alpha/beta)
  // per unique target OBS basis (#3621 §2c).
  struct WarmDensityEntry {
    bool succeeded{false};
    std::vector<double> density_a;
    std::vector<double> density_b;
    double sigma_a{0.0};
    double sigma_b{0.0};
    std::string failure_reason;
  };
  std::vector<std::pair<const core::System*, WarmDensityEntry>> warm_density_cache;
  auto try_warm_density_entry = [&](const core::System& dst_obs) -> WarmDensityEntry {
    WarmDensityEntry empty{};
    if (!request.cross_basis_warm_start) {
      empty.failure_reason = "cross_basis_warm_start_disabled";
      return empty;
    }
    if (prim.n_occ == 0 || prim.mo_coefficients_obs.empty()) {
      empty.failure_reason = "missing_primary_occupied_mos";
      return empty;
    }
    for (const auto& [cached_sys, cached_e] : warm_density_cache) {
      if (same_obs_basis(*cached_sys, dst_obs)) return cached_e;
    }
    const auto t_warm0 = std::chrono::steady_clock::now();
    WarmDensityEntry entry{};
    try {
      auto pa = f12::project_occupied_subspace_density_cpu(request.primary_slot.obs_system,
                                                           prim.mo_coefficients_obs, prim.n_occ,
                                                           dst_obs, request.linalg_plan);
      entry.density_a = std::move(pa.density);
      entry.sigma_a = pa.min_singular_value;
      if (use_uhf) {
        if (prim.n_occ_beta == 0) {
          const std::size_t n_dst_ao = molecule::ao_count(dst_obs);
          entry.density_b.assign(n_dst_ao * n_dst_ao, 0.0);
          entry.sigma_b = 1.0;
        } else {
          auto pb = f12::project_occupied_subspace_density_cpu(
              request.primary_slot.obs_system, prim.mo_coefficients_obs_beta, prim.n_occ_beta,
              dst_obs, request.linalg_plan);
          entry.density_b = std::move(pb.density);
          entry.sigma_b = pb.min_singular_value;
        }
      }
      entry.succeeded = true;
    } catch (const std::exception& ex) {
      entry.succeeded = false;
      entry.density_a.clear();
      entry.density_b.clear();
      entry.failure_reason = std::string("projection_failed: ") + ex.what();
    }
    res.provenance.timing.df_rhf_session_sec +=
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t_warm0).count();
    warm_density_cache.emplace_back(&dst_obs, entry);
    return entry;
  };
  auto try_warm_density = [&](const core::System& dst_obs) -> std::vector<double> {
    const auto e = try_warm_density_entry(dst_obs);
    return e.succeeded ? e.density_a : std::vector<double>{};
  };
  auto eval_slot_warm = [&](const SmoothDlpnoFocalSlot& slot, bool run_ccsd,
                            SmoothFocalTriplesModel t_model, bool contribute_f12_energy,
                            bool slot_enable_f12, bool triples_only_slot = false) -> SlotEval {
    const bool has_caller_seed =
        use_uhf ? (!request.uhf_options.initial_density_alpha.empty() ||
                   !request.uhf_options.initial_density_beta.empty())
                : !request.rhf_options.spatial_cc_options.ccsd_options.initial_density.empty();
    if (has_caller_seed && same_obs_basis(request.primary_slot.obs_system, slot.obs_system)) {
      auto ev = eval_slot(slot, request, run_ccsd, t_model, use_uhf, do_forces,
                          contribute_f12_energy, slot_enable_f12, triples_only_slot,
                          SlotSeedPolicy::InheritCaller, nullptr, use_cuda, device_id);
      ev.initial_guess_mode = "caller_seed";
      return ev;
    }
    const auto warm = try_warm_density_entry(slot.obs_system);
    if (!warm.succeeded) {
      auto ev = eval_slot(slot, request, run_ccsd, t_model, use_uhf, do_forces,
                          contribute_f12_energy, slot_enable_f12, triples_only_slot,
                          SlotSeedPolicy::ForceCold, nullptr, use_cuda, device_id);
      ev.initial_guess_mode = request.cross_basis_warm_start ? "cold_start_fallback" : "cold_start";
      ev.warm_fallback_reason = warm.failure_reason;
      return ev;
    }
    try {
      auto ev =
          eval_slot(slot, request, run_ccsd, t_model, use_uhf, do_forces, contribute_f12_energy,
                    slot_enable_f12, triples_only_slot, SlotSeedPolicy::UseProjected,
                    &warm.density_a, use_cuda, device_id, use_uhf ? &warm.density_b : nullptr);
      ev.initial_guess_mode = "projected_warm_start";
      ev.warm_started = true;
      ev.proj_sv_a = warm.sigma_a;
      ev.proj_sv_b = warm.sigma_b;
      return ev;
    } catch (const generativeqc::Error&) {
      throw;
    } catch (const std::runtime_error& ex) {
      auto ev = eval_slot(slot, request, run_ccsd, t_model, use_uhf, do_forces,
                          contribute_f12_energy, slot_enable_f12, triples_only_slot,
                          SlotSeedPolicy::ForceCold, nullptr, use_cuda, device_id);
      ev.initial_guess_mode = "cold_start_fallback";
      ev.warm_fallback_reason = std::string("warm_scf_failed: ") + ex.what();
      return ev;
    }
  };

  if (request.high_cardinal_slot.has_value()) {
    res.provenance.cbs_hf_mp2_active = true;
    const auto hi = eval_slot_warm(*request.high_cardinal_slot, /*run_ccsd=*/false,
                                   SmoothFocalTriplesModel::None, /*contribute_f12_energy=*/true,
                                   /*slot_enable_f12=*/request.enable_f12);
    record_slot_prov(hi);
    res.high_cardinal_hf_energy = hi.hf_energy;
    push_continuity_state("high_cardinal", hi, &request.high_cardinal_slot->obs_system);
    res.provenance.contraction_work += hi.work;

    push_comp("hf_cabs_low", w_hf_lo, prim.hf_cabs_e, prim.hf_cabs_f, res.hf_cabs_energy,
              res.hf_cabs_forces, prim.cardinal, prim.n_obs_ao, prim.cabs_rank, prim.n_aux,
              prim.n_aux_jk, prim.solver_identity, prim.backend_name, prim.execution_backends,
              prim.timing.df_rhf_session_sec + prim.timing.cabs_singles_sec +
                  prim.timing.reverse_cphf_sec,
              0.0);
    push_comp(
        "hf_cabs_high", w_hf_hi, hi.hf_cabs_e, hi.hf_cabs_f, res.hf_cabs_energy, res.hf_cabs_forces,
        hi.cardinal, hi.n_obs_ao, hi.cabs_rank, hi.n_aux, hi.n_aux_jk, hi.solver_identity,
        hi.backend_name, hi.execution_backends,
        hi.timing.df_rhf_session_sec + hi.timing.cabs_singles_sec + hi.timing.reverse_cphf_sec,
        0.0);
    push_comp("local_mp2_f12_low", w_mp2_lo, prim.mp2_f12_e, prim.mp2_f12_f,
              res.local_mp2_f12_energy, res.local_mp2_f12_forces, prim.cardinal, prim.n_obs_ao,
              prim.cabs_rank, prim.n_aux, prim.n_aux_jk, prim.solver_identity, prim.backend_name,
              prim.execution_backends, slot_wall_sec(prim.timing), slot_posthf_sec(prim.timing));
    push_comp("local_mp2_f12_high", w_mp2_hi, hi.mp2_f12_e, hi.mp2_f12_f, res.local_mp2_f12_energy,
              res.local_mp2_f12_forces, hi.cardinal, hi.n_obs_ao, hi.cabs_rank, hi.n_aux,
              hi.n_aux_jk, hi.solver_identity, hi.backend_name, hi.execution_backends,
              slot_wall_sec(hi.timing), slot_posthf_sec(hi.timing));
  } else {
    push_comp("hf_cabs", 1.0, prim.hf_cabs_e, prim.hf_cabs_f, res.hf_cabs_energy,
              res.hf_cabs_forces, prim.cardinal, prim.n_obs_ao, prim.cabs_rank, prim.n_aux,
              prim.n_aux_jk, prim.solver_identity, prim.backend_name, prim.execution_backends,
              prim.timing.df_rhf_session_sec + prim.timing.cabs_singles_sec +
                  prim.timing.reverse_cphf_sec,
              0.0);
    push_comp("local_mp2_f12", 1.0, prim.mp2_f12_e, prim.mp2_f12_f, res.local_mp2_f12_energy,
              res.local_mp2_f12_forces, prim.cardinal, prim.n_obs_ao, prim.cabs_rank, prim.n_aux,
              prim.n_aux_jk, prim.solver_identity, prim.backend_name, prim.execution_backends,
              slot_wall_sec(prim.timing), slot_posthf_sec(prim.timing));
  }

  auto record_triples_prov = [&](const SlotEval& tev, const char* slot_name, double weight,
                                 const SlotEval* low_scale_src = nullptr) {
    res.provenance.effective_triples_model = tev.effective_triples_model;
    const bool is_tplus =
        tev.effective_triples_model == f12::F12EffectiveTriplesModel::TPlusF12CoupledAmplitudes ||
        tev.effective_triples_model == f12::F12EffectiveTriplesModel::TPlusConventionalAmplitudes;
    if (is_tplus) {
      const SlotEval& low_src = (low_scale_src != nullptr) ? *low_scale_src : tev;
      res.provenance.tplus_scale_factor = low_src.tplus_scale;
      res.provenance.tplus_orbital_scales = low_src.tplus_orbital_scales;
      res.provenance.tplus_decomposition_slot = slot_name;
      res.provenance.tplus_decomposition_weight = weight;
      res.provenance.tplus_mp2_occ = tev.tplus_mp2_occ;
      res.provenance.tplus_f12_occ = tev.tplus_f12_occ;
      res.provenance.tplus_triples_occ = tev.tplus_triples_occ;
      res.provenance.tplus_orbital_scales_beta = low_src.tplus_orbital_scales_beta;
      res.provenance.tplus_mp2_occ_beta = tev.tplus_mp2_occ_beta;
      res.provenance.tplus_f12_occ_beta = tev.tplus_f12_occ_beta;
      res.provenance.tplus_triples_occ_beta = tev.tplus_triples_occ_beta;
      res.provenance.tplus_cotangent_mp2 = tev.tplus_c_mp2;
      res.provenance.tplus_cotangent_f12 = tev.tplus_c_f12;
      res.provenance.tplus_cotangent_triples = tev.tplus_c_t;
    }
  };

  // 2. Local CCSD increment (single-cardinal or two-point CBS) and optional same-slot triples!
  bool cc_used_f12 = false;
  if (request.include_ccsd) {
    const SlotEval cc_lo =
        run_cc_in_primary
            ? prim
            : eval_slot_warm(cc_on_primary ? request.primary_slot : *request.ccsd_slot,
                             /*run_ccsd=*/true, cc_slot_triples,
                             /*contribute_f12_energy=*/false,
                             /*slot_enable_f12=*/request.ccsd_enable_f12);
    cc_used_f12 = cc_lo.used_f12;
    if (!run_cc_in_primary) {
      record_slot_prov(cc_lo);
      push_continuity_state(
          "ccsd", cc_lo,
          cc_on_primary ? &request.primary_slot.obs_system : &request.ccsd_slot->obs_system);
      res.provenance.contraction_work += cc_lo.work;
    }
    res.provenance.cc_pno_active = cc_lo.cc_pno_active;
    res.provenance.mean_pno_rank = cc_lo.mean_pno_rank;

    if (request.high_ccsd_slot.has_value()) {
      res.provenance.cbs_ccsd_active = true;
      const auto cc_hi = eval_slot_warm(*request.high_ccsd_slot, /*run_ccsd=*/true, cc_slot_triples,
                                        /*contribute_f12_energy=*/false,
                                        /*slot_enable_f12=*/request.ccsd_enable_f12);
      record_slot_prov(cc_hi);
      push_continuity_state("high_ccsd", cc_hi, &request.high_ccsd_slot->obs_system);
      res.provenance.contraction_work += cc_hi.work;
      push_comp(
          "local_cc_increment_low", w_cc_lo, cc_lo.cc_inc_e, cc_lo.cc_inc_f,
          res.local_cc_increment_energy, res.local_cc_increment_forces, cc_lo.cardinal,
          cc_lo.n_obs_ao, cc_lo.cabs_rank, cc_lo.n_aux, cc_lo.n_aux_jk, cc_lo.solver_identity,
          cc_lo.has_cc_backend ? cc_lo.cc_backend_name : cc_lo.backend_name,
          cc_lo.has_cc_backend ? cc_lo.cc_execution_backends : cc_lo.execution_backends,
          slot_wall_sec(cc_lo.has_split_triples_meta ? cc_lo.cc_pass_timing : cc_lo.timing),
          slot_posthf_sec(cc_lo.has_split_triples_meta ? cc_lo.cc_pass_timing : cc_lo.timing));
      push_comp(
          "local_cc_increment_high", w_cc_hi, cc_hi.cc_inc_e, cc_hi.cc_inc_f,
          res.local_cc_increment_energy, res.local_cc_increment_forces, cc_hi.cardinal,
          cc_hi.n_obs_ao, cc_hi.cabs_rank, cc_hi.n_aux, cc_hi.n_aux_jk, cc_hi.solver_identity,
          cc_hi.has_cc_backend ? cc_hi.cc_backend_name : cc_hi.backend_name,
          cc_hi.has_cc_backend ? cc_hi.cc_execution_backends : cc_hi.execution_backends,
          slot_wall_sec(cc_hi.has_split_triples_meta ? cc_hi.cc_pass_timing : cc_hi.timing),
          slot_posthf_sec(cc_hi.has_split_triples_meta ? cc_hi.cc_pass_timing : cc_hi.timing));
      if (!independent_triples && request.triples_model != SmoothFocalTriplesModel::None) {
        res.provenance.cbs_triples_active = true;
        if (w_tri_hi == 0.0 && w_tri_lo != 0.0) {
          record_triples_prov(cc_lo, "ccsd_low", w_tri_lo, &cc_lo);
        } else {
          record_triples_prov(cc_hi, "ccsd_high", w_tri_hi, &cc_lo);
        }
        res.provenance.tplus_high_scale_factor = cc_hi.tplus_scale;
        res.provenance.tplus_high_orbital_scales = cc_hi.tplus_orbital_scales;
        push_comp(
            "local_triples_low", w_tri_lo, cc_lo.triples_e, cc_lo.triples_f,
            res.local_triples_energy, res.local_triples_forces, cc_lo.cardinal, cc_lo.n_obs_ao,
            cc_lo.cabs_rank, cc_lo.n_aux, cc_lo.n_aux_jk,
            cc_lo.has_split_triples_meta ? cc_lo.triples_solver_identity : cc_lo.solver_identity,
            cc_lo.has_split_triples_meta ? cc_lo.triples_backend_name : cc_lo.backend_name,
            cc_lo.has_split_triples_meta ? cc_lo.triples_execution_backends
                                         : cc_lo.execution_backends,
            cc_lo.has_split_triples_meta ? slot_wall_sec(cc_lo.triples_timing) : 0.0,
            cc_lo.has_split_triples_meta ? slot_posthf_sec(cc_lo.triples_timing) : 0.0);
        push_comp(
            "local_triples_high", w_tri_hi, cc_hi.triples_e, cc_hi.triples_f,
            res.local_triples_energy, res.local_triples_forces, cc_hi.cardinal, cc_hi.n_obs_ao,
            cc_hi.cabs_rank, cc_hi.n_aux, cc_hi.n_aux_jk,
            cc_hi.has_split_triples_meta ? cc_hi.triples_solver_identity : cc_hi.solver_identity,
            cc_hi.has_split_triples_meta ? cc_hi.triples_backend_name : cc_hi.backend_name,
            cc_hi.has_split_triples_meta ? cc_hi.triples_execution_backends
                                         : cc_hi.execution_backends,
            cc_hi.has_split_triples_meta ? slot_wall_sec(cc_hi.triples_timing) : 0.0,
            cc_hi.has_split_triples_meta ? slot_posthf_sec(cc_hi.triples_timing) : 0.0);
      }
    } else {
      push_comp(
          "local_cc_increment", 1.0, cc_lo.cc_inc_e, cc_lo.cc_inc_f, res.local_cc_increment_energy,
          res.local_cc_increment_forces, cc_lo.cardinal, cc_lo.n_obs_ao, cc_lo.cabs_rank,
          cc_lo.n_aux, cc_lo.n_aux_jk, cc_lo.solver_identity,
          cc_lo.has_cc_backend ? cc_lo.cc_backend_name : cc_lo.backend_name,
          cc_lo.has_cc_backend ? cc_lo.cc_execution_backends : cc_lo.execution_backends,
          slot_wall_sec(cc_lo.has_split_triples_meta ? cc_lo.cc_pass_timing : cc_lo.timing),
          slot_posthf_sec(cc_lo.has_split_triples_meta ? cc_lo.cc_pass_timing : cc_lo.timing));
      if (!independent_triples && request.triples_model != SmoothFocalTriplesModel::None) {
        record_triples_prov(cc_lo, "ccsd", 1.0);
        push_comp(
            "local_triples", 1.0, cc_lo.triples_e, cc_lo.triples_f, res.local_triples_energy,
            res.local_triples_forces, cc_lo.cardinal, cc_lo.n_obs_ao, cc_lo.cabs_rank, cc_lo.n_aux,
            cc_lo.n_aux_jk,
            cc_lo.has_split_triples_meta ? cc_lo.triples_solver_identity : cc_lo.solver_identity,
            cc_lo.has_split_triples_meta ? cc_lo.triples_backend_name : cc_lo.backend_name,
            cc_lo.has_split_triples_meta ? cc_lo.triples_execution_backends
                                         : cc_lo.execution_backends,
            cc_lo.has_split_triples_meta ? slot_wall_sec(cc_lo.triples_timing) : 0.0,
            cc_lo.has_split_triples_meta ? slot_posthf_sec(cc_lo.triples_timing) : 0.0);
      }
    }
  }

  // 2b. Optional independent triples_slot / high_triples_slot evaluation (#3621 §3a).
  if (independent_triples && request.triples_model != SmoothFocalTriplesModel::None) {
    const auto tri_lo = eval_slot_warm(*request.triples_slot, /*run_ccsd=*/true,
                                       request.triples_model, /*contribute_f12_energy=*/false,
                                       /*slot_enable_f12=*/request.triples_enable_f12,
                                       /*triples_only_slot=*/true);
    record_slot_prov(tri_lo);
    push_continuity_state("triples", tri_lo, &request.triples_slot->obs_system);
    res.provenance.contraction_work += tri_lo.work;
    if (request.high_triples_slot.has_value()) {
      res.provenance.cbs_triples_active = true;
      const auto tri_hi = eval_slot_warm(*request.high_triples_slot, /*run_ccsd=*/true,
                                         request.triples_model, /*contribute_f12_energy=*/false,
                                         /*slot_enable_f12=*/request.triples_enable_f12,
                                         /*triples_only_slot=*/true);
      record_slot_prov(tri_hi);
      push_continuity_state("high_triples", tri_hi, &request.high_triples_slot->obs_system);
      res.provenance.contraction_work += tri_hi.work;
      if (w_tri_hi == 0.0 && w_tri_lo != 0.0) {
        record_triples_prov(tri_lo, "triples_low", w_tri_lo, &tri_lo);
      } else {
        record_triples_prov(tri_hi, "triples_high", w_tri_hi, &tri_lo);
      }
      res.provenance.tplus_high_scale_factor = tri_hi.tplus_scale;
      res.provenance.tplus_high_orbital_scales = tri_hi.tplus_orbital_scales;
      push_comp("local_triples_low", w_tri_lo, tri_lo.triples_e, tri_lo.triples_f,
                res.local_triples_energy, res.local_triples_forces, tri_lo.cardinal,
                tri_lo.n_obs_ao, tri_lo.cabs_rank, tri_lo.n_aux, tri_lo.n_aux_jk,
                tri_lo.solver_identity, tri_lo.backend_name, tri_lo.execution_backends);
      push_comp("local_triples_high", w_tri_hi, tri_hi.triples_e, tri_hi.triples_f,
                res.local_triples_energy, res.local_triples_forces, tri_hi.cardinal,
                tri_hi.n_obs_ao, tri_hi.cabs_rank, tri_hi.n_aux, tri_hi.n_aux_jk,
                tri_hi.solver_identity, tri_hi.backend_name, tri_hi.execution_backends);
    } else {
      record_triples_prov(tri_lo, "triples", 1.0);
      push_comp("local_triples", 1.0, tri_lo.triples_e, tri_lo.triples_f, res.local_triples_energy,
                res.local_triples_forces, tri_lo.cardinal, tri_lo.n_obs_ao, tri_lo.cabs_rank,
                tri_lo.n_aux, tri_lo.n_aux_jk, tri_lo.solver_identity, tri_lo.backend_name,
                tri_lo.execution_backends);
    }
  }

  // 3. Optional additive ΔCV correction (RHF native #3205 OR UHF same-determinant DF-UMP2 ΔCV!).
  if (request.delta_cv_slot.has_value()) {
    const auto& cv_slot = *request.delta_cv_slot;
    const std::size_t cv_n_obs = molecule::ao_count(cv_slot.obs_system);
    const std::size_t cv_n_aux = molecule::ao_count(cv_slot.df_aux_system);
    const std::size_t cv_n_aux_jk =
        cv_slot.df_jk_aux_system.has_value()
            ? molecule::ao_count(*cv_slot.df_jk_aux_system)
            : (cv_slot.options.df_jk_aux_system != nullptr
                   ? molecule::ao_count(*cv_slot.options.df_jk_aux_system)
                   : cv_n_aux);
    if (!use_uhf && request.use_local_delta_cv) {
      // Matched two-sided local ΔCV: E_local_MP2(n_frozen_cv) - E_local_MP2(n_frozen_valence)
      // in the identical CV basis, determinant, DF/JK fit, and local domain model (#3605 §6.7).
      const auto& sp = request.rhf_options.spatial_cc_options;
      const auto& cc = sp.ccsd_options;
      SmoothPairLocalF12Options lcv{};
      if (cv_slot.df_jk_aux_system.has_value()) {
        lcv.df_jk_aux_system = &(*cv_slot.df_jk_aux_system);
      } else if (cv_slot.options.df_jk_aux_system != nullptr) {
        lcv.df_jk_aux_system = cv_slot.options.df_jk_aux_system;
      }
      lcv.enable_f12 = false;
      lcv.include_ccsd = false;
      lcv.compute_forces = do_forces;
      lcv.skip_hf_forces = true;
      lcv.metric_relative_threshold = request.metric_relative_threshold;
      lcv.cabs_eigenvalue_threshold = request.cabs_eigenvalue_threshold;
      lcv.localize_occupied = cc.localize_occupied;
      lcv.enable_pair_screening = sp.enable_pair_screening;
      lcv.pair_lo = sp.pair_lo;
      lcv.pair_hi = sp.pair_hi;
      lcv.enable_pao_domain = sp.enable_pao_domain;
      lcv.pao_lo = sp.pao_lo;
      lcv.pao_hi = sp.pao_hi;
      lcv.use_pao_spectral_quintic = sp.use_pao_spectral_quintic;
      lcv.pao_spec_lo = sp.pao_spec_lo;
      lcv.pao_spec_hi = sp.pao_spec_hi;
      lcv.enable_local_fitting = sp.enable_local_fitting;
      lcv.fit_lo = sp.fit_lo;
      lcv.fit_hi = sp.fit_hi;
      lcv.fit_gamma = sp.fit_gamma;
      lcv.enable_mp2_pno = (sp.mp2_mode == SmoothMp2Mode::SmoothMp2Pno);
      const auto [res_mp2_lo, res_mp2_hi] =
          resolve_smooth_mp2_window(sp.mp2_preset, sp.mp2_n_lo, sp.mp2_n_hi);
      lcv.mp2_n_lo = res_mp2_lo;
      lcv.mp2_n_hi = res_mp2_hi;
      lcv.use_shell_character_frozen_core = resolved_cv_opts->use_shell_character_frozen_core;
      lcv.frozen_core_min_shell_gap_eh = resolved_cv_opts->frozen_core_min_shell_gap_eh;
      lcv.host_memory_budget_bytes = request.host_memory_budget_bytes;
      lcv.device_memory_budget_bytes = request.device_memory_budget_bytes;
      lcv.linalg_plan = request.linalg_plan;
      lcv.initial_density = resolved_cv_opts->initial_density;
      bool injected_warm = false;
      if (lcv.initial_density.empty()) {
        lcv.initial_density = try_warm_density(cv_slot.obs_system);
        injected_warm = !lcv.initial_density.empty();
      }
      core::System empty_cabs = cv_slot.obs_system;
      empty_cabs.shells.clear();
      auto run_local_cv = [&](SmoothPairLocalF12Options opts) -> SmoothPairLocalF12Result {
        auto dispatch_lcv = [&](const SmoothPairLocalF12Options& o) -> SmoothPairLocalF12Result {
#if GENERATIVEQC_HAS_CUDA
          if (use_cuda) {
            return compute_smooth_pair_local_f12_cuda_device(cv_slot.obs_system, empty_cabs,
                                                             cv_slot.df_aux_system, device_id, o);
          }
#endif
          return compute_smooth_pair_local_f12_cpu(cv_slot.obs_system, empty_cabs,
                                                   cv_slot.df_aux_system, o);
        };
        try {
          return dispatch_lcv(opts);
        } catch (const generativeqc::Error&) {
          throw;
        } catch (const std::runtime_error&) {
          if (!injected_warm) throw;
          opts.initial_density.clear();
          return dispatch_lcv(opts);
        }
      };
      lcv.n_frozen_core = resolved_cv_opts->n_frozen_cv;
      lcv.frozen_core_policy = resolved_cv_opts->cv_frozen_core_policy;
      const auto r_cv = run_local_cv(lcv);
      lcv.n_frozen_core = resolved_cv_opts->n_frozen_valence;
      lcv.frozen_core_policy = resolved_cv_opts->frozen_core_policy;
      const auto r_val = run_local_cv(lcv);
      const double hf_diff = std::abs(r_cv.hf_energy - r_val.hf_energy);
      if (!std::isfinite(hf_diff) || hf_diff > 1.0e-8) {
        throw std::runtime_error(
            "SmoothDlpnoFocal local delta_cv CV/valence determinant mismatch: |dE_HF| = " +
            std::to_string(hf_diff));
      }
      const double e_dcv = r_cv.mp2_ordinary_energy - r_val.mp2_ordinary_energy;
      std::vector<double> f_dcv;
      if (do_forces) {
        f_dcv.assign(ncoord, 0.0);
        for (std::size_t c = 0; c < ncoord; ++c) {
          f_dcv[c] = r_cv.mp2_ordinary_forces[c] - r_val.mp2_ordinary_forces[c];
        }
      }
      res.provenance.contraction_work += r_cv.contraction_work + r_val.contraction_work;
      res.provenance.correlation_work += r_cv.correlation_work + r_val.correlation_work;
      res.provenance.cuda_forward_batches += r_cv.cuda_forward_batches + r_val.cuda_forward_batches;
      res.provenance.cuda_forward_kernels += r_cv.cuda_forward_kernels + r_val.cuda_forward_kernels;
      res.provenance.cuda_reverse_batches += r_cv.cuda_reverse_batches + r_val.cuda_reverse_batches;
      res.provenance.cuda_reverse_kernels += r_cv.cuda_reverse_kernels + r_val.cuda_reverse_kernels;
      res.provenance.cuda_h2d_bytes += r_cv.cuda_h2d_bytes + r_val.cuda_h2d_bytes;
      res.provenance.cuda_d2h_bytes += r_cv.cuda_d2h_bytes + r_val.cuda_d2h_bytes;
      res.provenance.cuda_sync_count += r_cv.cuda_sync_count + r_val.cuda_sync_count;
      res.provenance.cuda_peak_device_bytes =
          std::max({res.provenance.cuda_peak_device_bytes, r_cv.cuda_peak_device_bytes,
                    r_val.cuda_peak_device_bytes});
      add_local_f12_timing(res.provenance.timing, r_cv.timing);
      add_local_f12_timing(res.provenance.timing, r_val.timing);
      SmoothPairLocalF12TimingBreakdown cv_tm{};
      add_local_f12_timing(cv_tm, r_cv.timing);
      add_local_f12_timing(cv_tm, r_val.timing);
      const auto cv_eb =
          merge_smooth_exec_backends(r_cv.execution_backends, r_val.execution_backends, do_forces);
      res.provenance.used_local_delta_cv = true;
      push_comp("delta_cv_local", 1.0, e_dcv, f_dcv, res.delta_cv_energy, res.delta_cv_forces, 0,
                cv_n_obs, 0, cv_n_aux, cv_n_aux_jk, "pair_local_delta_cv_mp2",
                backend_name_from_enum(cv_eb.overall_backend), cv_eb, slot_wall_sec(cv_tm),
                slot_posthf_sec(cv_tm));
    } else if (!use_uhf) {
      f12::F12CorrectionOptions cv_opts = *resolved_cv_opts;
      if (cv_slot.df_jk_aux_system.has_value()) {
        cv_opts.df_jk_aux_system = &(*cv_slot.df_jk_aux_system);
      }
      cv_opts.compute_forces = do_forces;
      cv_opts.metric_relative_threshold = request.metric_relative_threshold;
      cv_opts.host_memory_budget_bytes = request.host_memory_budget_bytes;
      cv_opts.device_memory_budget_bytes = request.device_memory_budget_bytes;
      cv_opts.linalg_plan = request.linalg_plan;
      bool injected_warm = false;
      if (cv_opts.initial_density.empty()) {
        cv_opts.initial_density = try_warm_density(cv_slot.obs_system);
        injected_warm = !cv_opts.initial_density.empty();
      }
      auto dispatch_cv = [&](const f12::F12CorrectionOptions& o) -> f12::DeltaCvResult {
#if GENERATIVEQC_HAS_CUDA
        if (use_cuda) {
          return f12::compute_delta_cv_df_mp2_cuda_device(cv_slot.obs_system, cv_slot.df_aux_system,
                                                          device_id, o);
        }
#endif
        return f12::compute_delta_cv_df_mp2_cpu(cv_slot.obs_system, cv_slot.df_aux_system, o);
      };
      f12::DeltaCvResult cv{};
      try {
        cv = dispatch_cv(cv_opts);
      } catch (const generativeqc::Error&) {
        throw;
      } catch (const std::runtime_error&) {
        if (!injected_warm) throw;
        cv_opts.initial_density.clear();
        cv = dispatch_cv(cv_opts);
      }
      push_comp(
          "delta_cv", 1.0, cv.delta_cv_energy, cv.delta_cv_forces, res.delta_cv_energy,
          res.delta_cv_forces, 0, cv_n_obs, 0, cv_n_aux, cv_n_aux_jk, "canonical_delta_cv_mp2",
          backend_name_from_enum(cv.execution_backends.overall_backend), cv.execution_backends);
    } else {
      const core::System* cv_jk_aux = cv_slot.df_jk_aux_system.has_value()
                                          ? &(*cv_slot.df_jk_aux_system)
                                          : cv_slot.options.df_jk_aux_system;
      const bool use_uhf_pair_local_cv = request.use_local_delta_cv || (cv_jk_aux != nullptr) ||
                                         (resolved_cv_opts->use_shell_character_frozen_core);
      if (use_uhf_pair_local_cv) {
        SmoothPairLocalF12UhfOptions lcv{};
        lcv.df_jk_aux_system = cv_jk_aux;
        lcv.enable_f12 = false;
        lcv.include_ccsd = false;
        lcv.compute_forces = do_forces;
        lcv.skip_hf_forces = true;
        lcv.metric_relative_threshold = request.metric_relative_threshold;
        lcv.cabs_eigenvalue_threshold = request.cabs_eigenvalue_threshold;
        lcv.localize_occupied = request.use_local_delta_cv && request.uhf_options.localize_occupied;
        lcv.enable_pair_screening =
            request.use_local_delta_cv && request.uhf_options.enable_pair_screening;
        lcv.pair_lo = request.uhf_options.pair_lo;
        lcv.pair_hi = request.uhf_options.pair_hi;
        lcv.enable_pao_domain = request.use_local_delta_cv && request.uhf_options.enable_pao_domain;
        lcv.pao_lo = request.uhf_options.pao_lo;
        lcv.pao_hi = request.uhf_options.pao_hi;
        lcv.enable_local_fitting =
            request.use_local_delta_cv && request.uhf_options.enable_local_fitting;
        lcv.fit_lo = request.uhf_options.fit_lo;
        lcv.fit_hi = request.uhf_options.fit_hi;
        lcv.fit_gamma = request.uhf_options.fit_gamma;
        lcv.enable_mp2_pno = request.use_local_delta_cv &&
                             (request.uhf_options.mp2_mode == SmoothMp2Mode::SmoothMp2Pno);
        lcv.mp2_n_lo = request.uhf_options.mp2_n_lo;
        lcv.mp2_n_hi = request.uhf_options.mp2_n_hi;
        lcv.use_shell_character_frozen_core = resolved_cv_opts->use_shell_character_frozen_core;
        lcv.frozen_core_min_shell_gap_eh = resolved_cv_opts->frozen_core_min_shell_gap_eh;
        lcv.host_memory_budget_bytes = request.host_memory_budget_bytes;
        lcv.device_memory_budget_bytes = request.device_memory_budget_bytes;
        lcv.linalg_plan = request.linalg_plan;
        const bool caller_cv_seed = !resolved_cv_opts->initial_density_alpha.empty() ||
                                    !resolved_cv_opts->initial_density_beta.empty();
        bool driver_warm_cv = false;
        if (caller_cv_seed) {
          lcv.initial_density_alpha = resolved_cv_opts->initial_density_alpha;
          lcv.initial_density_beta = resolved_cv_opts->initial_density_beta;
        } else {
          const auto warm_cv = try_warm_density_entry(cv_slot.obs_system);
          if (warm_cv.succeeded) {
            lcv.initial_density_alpha = warm_cv.density_a;
            lcv.initial_density_beta = warm_cv.density_b;
            driver_warm_cv = true;
          }
        }
        core::System empty_cabs = cv_slot.obs_system;
        empty_cabs.shells.clear();
        empty_cabs.ecp_terms.clear();
        auto run_uhf_cv = [&](SmoothPairLocalF12UhfOptions opts) {
          try {
            return compute_smooth_pair_local_f12_uhf_cpu(cv_slot.obs_system, empty_cabs,
                                                         cv_slot.df_aux_system, opts);
          } catch (const generativeqc::Error&) {
            throw;
          } catch (const std::runtime_error&) {
            if (!driver_warm_cv) throw;
            opts.initial_density_alpha.clear();
            opts.initial_density_beta.clear();
            return compute_smooth_pair_local_f12_uhf_cpu(cv_slot.obs_system, empty_cabs,
                                                         cv_slot.df_aux_system, opts);
          }
        };
        lcv.n_frozen_core = resolved_cv_opts->n_frozen_cv;
        lcv.frozen_core_policy = resolved_cv_opts->cv_frozen_core_policy;
        lcv.frozen_occupied_indices = resolved_cv_opts->frozen_cv_indices;
        lcv.frozen_occupied_indices_beta = resolved_cv_opts->frozen_cv_indices_beta.empty()
                                               ? resolved_cv_opts->frozen_cv_indices
                                               : resolved_cv_opts->frozen_cv_indices_beta;
        const auto r_cv = run_uhf_cv(lcv);
        lcv.n_frozen_core = resolved_cv_opts->n_frozen_valence;
        lcv.frozen_core_policy = resolved_cv_opts->frozen_core_policy;
        lcv.frozen_occupied_indices = resolved_cv_opts->frozen_valence_indices;
        lcv.frozen_occupied_indices_beta = resolved_cv_opts->frozen_valence_indices_beta.empty()
                                               ? resolved_cv_opts->frozen_valence_indices
                                               : resolved_cv_opts->frozen_valence_indices_beta;
        const auto r_val = run_uhf_cv(lcv);
        auto check_cv_subset = [](const std::vector<std::size_t>& cv_idx,
                                  const std::vector<std::size_t>& val_idx, const char* spin_lbl) {
          for (std::size_t idx : cv_idx) {
            if (std::find(val_idx.begin(), val_idx.end(), idx) == val_idx.end()) {
              throw std::invalid_argument(std::string("SmoothDlpnoFocal UHF delta_cv (") +
                                          spin_lbl + "): CV frozen orbital index " +
                                          std::to_string(idx) +
                                          " is not a subset of the valence frozen-core space");
            }
          }
        };
        check_cv_subset(r_cv.frozen_occupied_indices_alpha, r_val.frozen_occupied_indices_alpha,
                        "alpha");
        check_cv_subset(r_cv.frozen_occupied_indices_beta, r_val.frozen_occupied_indices_beta,
                        "beta");
        const double e_dcv = r_cv.mp2_ordinary_energy - r_val.mp2_ordinary_energy;
        std::vector<double> f_dcv;
        if (do_forces) {
          f_dcv.assign(ncoord, 0.0);
          for (std::size_t c = 0; c < ncoord; ++c)
            f_dcv[c] = r_cv.mp2_ordinary_forces[c] - r_val.mp2_ordinary_forces[c];
        }
        res.provenance.used_local_delta_cv = request.use_local_delta_cv;
        res.provenance.contraction_work += r_cv.contraction_work + r_val.contraction_work;
        push_comp("delta_cv_uhf", 1.0, e_dcv, f_dcv, res.delta_cv_energy, res.delta_cv_forces, 0,
                  cv_n_obs, 0, cv_n_aux, cv_n_aux_jk,
                  request.use_local_delta_cv ? "smooth_uhf_local_delta_cv_mp2"
                                             : "smooth_uhf_delta_cv_mp2",
                  "cpu", f12::F12ExecutionBackends{});
      } else {
        SmoothUhfDlpnoOptions u_cv{};
        u_cv.mode = SmoothPnoMode::FullCanonical;
        u_cv.localize_occupied = false;
        u_cv.include_ccsd = false;
        u_cv.compute_forces = do_forces;
        u_cv.metric_relative_threshold = request.metric_relative_threshold;
        u_cv.linalg_plan = request.linalg_plan;
        u_cv.n_frozen_core = resolved_cv_opts->cv_frozen_core_policy.has_value()
                                 ? f12::f12_frozen_core_orbitals_for_system(
                                       cv_slot.obs_system, *resolved_cv_opts->cv_frozen_core_policy)
                                 : resolved_cv_opts->n_frozen_cv;
        const auto r_cv =
            compute_smooth_uhf_dlpno_cpu(cv_slot.obs_system, cv_slot.df_aux_system, u_cv);
        u_cv.n_frozen_core = resolved_cv_opts->frozen_core_policy.has_value()
                                 ? f12::f12_frozen_core_orbitals_for_system(
                                       cv_slot.obs_system, *resolved_cv_opts->frozen_core_policy)
                                 : resolved_cv_opts->n_frozen_valence;
        const auto r_val =
            compute_smooth_uhf_dlpno_cpu(cv_slot.obs_system, cv_slot.df_aux_system, u_cv);
        const double e_dcv = r_cv.mp2_corr_energy - r_val.mp2_corr_energy;
        std::vector<double> f_dcv;
        if (do_forces) {
          f_dcv.assign(ncoord, 0.0);
          for (std::size_t c = 0; c < ncoord; ++c)
            f_dcv[c] = r_cv.mp2_forces[c] - r_val.mp2_forces[c];
        }
        res.provenance.contraction_work += r_cv.contraction_work + r_val.contraction_work;
        push_comp("delta_cv_uhf", 1.0, e_dcv, f_dcv, res.delta_cv_energy, res.delta_cv_forces, 0,
                  cv_n_obs, 0, cv_n_aux, cv_n_aux_jk, "smooth_uhf_delta_cv_mp2", "cpu",
                  f12::F12ExecutionBackends{});
      }
    }
  }

  // 4. Optional additive ΔSR (spin-free X2C-1e / DLU-X2C-1e scalar-relativistic) correction
  //    for both closed-shell RHF and open-shell UHF slots!
  if (request.delta_sr_slot.has_value()) {
    const auto& sr_slot = *request.delta_sr_slot;
    const std::size_t sr_n_obs = molecule::ao_count(sr_slot.obs_system);
    const std::size_t sr_n_aux = molecule::ao_count(sr_slot.df_aux_system);
    const std::size_t sr_n_aux_jk =
        sr_slot.df_jk_aux_system.has_value()
            ? molecule::ao_count(*sr_slot.df_jk_aux_system)
            : (sr_slot.options.df_jk_aux_system != nullptr
                   ? molecule::ao_count(*sr_slot.options.df_jk_aux_system)
                   : sr_n_aux);
    f12::F12CorrectionOptions sr_opts = *resolved_sr_opts;
    if (sr_slot.df_jk_aux_system.has_value()) {
      sr_opts.df_jk_aux_system = &(*sr_slot.df_jk_aux_system);
    }
    sr_opts.unrestricted =
        use_uhf || sr_opts.unrestricted || (sr_slot.obs_system.multiplicity != 1);
    sr_opts.compute_forces = do_forces;
    sr_opts.metric_relative_threshold = request.metric_relative_threshold;
    sr_opts.host_memory_budget_bytes = request.host_memory_budget_bytes;
    sr_opts.device_memory_budget_bytes = request.device_memory_budget_bytes;
    sr_opts.scf_energy_tolerance = 1.0e-13;
    sr_opts.scf_commutator_tolerance = 1.0e-11;
    sr_opts.linalg_plan = request.linalg_plan;
    bool injected_warm = false;
    if (!sr_opts.unrestricted && sr_opts.initial_density.empty()) {
      sr_opts.initial_density = try_warm_density(sr_slot.obs_system);
      injected_warm = !sr_opts.initial_density.empty();
    } else if (sr_opts.unrestricted && sr_opts.initial_density_alpha.empty() &&
               sr_opts.initial_density_beta.empty()) {
      const auto warm_sr = try_warm_density_entry(sr_slot.obs_system);
      if (warm_sr.succeeded) {
        sr_opts.initial_density_alpha = warm_sr.density_a;
        sr_opts.initial_density_beta = warm_sr.density_b;
        injected_warm = true;
      }
    }
    auto dispatch_sr = [&](const f12::F12CorrectionOptions& o) -> f12::DeltaSrResult {
#if GENERATIVEQC_HAS_CUDA
      if (use_cuda) {
        return f12::compute_delta_sr_df_mp2_cuda_device(sr_slot.obs_system, sr_slot.df_aux_system,
                                                        device_id, o);
      }
#endif
      return f12::compute_delta_sr_df_mp2_cpu(sr_slot.obs_system, sr_slot.df_aux_system, o);
    };
    f12::DeltaSrResult sr{};
    try {
      sr = dispatch_sr(sr_opts);
    } catch (const generativeqc::Error&) {
      throw;
    } catch (const std::runtime_error&) {
      if (!injected_warm) throw;
      sr_opts.initial_density.clear();
      sr_opts.initial_density_alpha.clear();
      sr_opts.initial_density_beta.clear();
      sr = dispatch_sr(sr_opts);
    }
    push_comp(sr.is_unrestricted ? "delta_sr_uhf" : "delta_sr", 1.0, sr.delta_sr_total_energy,
              sr.delta_sr_total_forces, res.delta_sr_energy, res.delta_sr_forces, 0, sr_n_obs, 0,
              sr_n_aux, sr_n_aux_jk, sr.is_unrestricted ? "x2c_delta_sr_uhf" : "x2c_delta_sr_rhf",
              backend_name_from_enum(sr.execution_backends.overall_backend), sr.execution_backends);
  }

  res.provenance.is_pair_local_f12 =
      res.provenance.f12_active && any_f12_slot_used_pair_local && !any_f12_slot_used_legacy;
  res.provenance.is_hybrid_f12_conventional_cc =
      res.provenance.f12_active && request.include_ccsd && !res.provenance.is_pair_local_f12;
  if (res.provenance.is_pair_local_f12) {
    if (request.include_ccsd) {
      res.provenance.f12_method_identity =
          use_uhf ? (cc_used_f12 ? "uhf_pair_local_uccsd_f12b_3c_fix"
                                 : "uhf_pair_local_mp2_f12_conventional_local_cc")
                  : (cc_used_f12 ? "pair_local_ccsd_f12b_3c_fix"
                                 : "pair_local_mp2_f12_conventional_local_cc");
    } else {
      res.provenance.f12_method_identity =
          use_uhf ? "uhf_pair_local_mp2_f12_3c_fix" : "pair_local_mp2_f12_3c_fix";
    }
  } else if (res.provenance.is_hybrid_f12_conventional_cc) {
    res.provenance.f12_method_identity = "hybrid_molecular_mp2_f12_conventional_local_cc";
  } else if (res.provenance.f12_active) {
    res.provenance.f12_method_identity = "molecular_mp2_f12_local_mp2";
  } else {
    res.provenance.f12_method_identity =
        request.include_ccsd ? "conventional_local_ccsd" : "conventional_local_mp2";
  }

  // 5. Linear focal combination via build-time AOT `f12_focal_combine` kernel!
  const std::size_t ncomp = res.components.size();
  std::vector<double> weights(ncomp, 0.0), energies(ncomp, 0.0);
  std::vector<double> comp_forces(ncomp * (do_forces ? ncoord : 1), 0.0);
  for (std::size_t k = 0; k < ncomp; ++k) {
    weights[k] = res.components[k].weight;
    energies[k] = res.components[k].energy;
    if (do_forces) {
      std::copy(res.components[k].forces.begin(), res.components[k].forces.end(),
                comp_forces.begin() + static_cast<std::ptrdiff_t>(k * ncoord));
    }
  }
  const auto combined =
#if GENERATIVEQC_HAS_CUDA
      use_cuda ? f12::combine_focal_components_cuda_device(weights, energies, comp_forces,
                                                           do_forces ? ncoord : 1, device_id)
               :
#endif
               f12::combine_focal_components_cpu(weights, energies, comp_forces,
                                                 do_forces ? ncoord : 1, request.linalg_plan);
  res.total_energy = combined.total_energy;
  res.provenance.contraction_work += combined.contraction_work;
  if (do_forces) {
    res.total_forces = combined.total_force;
  }
  return res;
}

}  // namespace

SmoothDlpnoFocalResult execute_smooth_dlpno_focal_cpu(const SmoothDlpnoFocalRequest& request) {
  return execute_smooth_dlpno_focal_impl(request, false, 0);
}

#if GENERATIVEQC_HAS_CUDA
SmoothDlpnoFocalResult execute_smooth_dlpno_focal_cuda_device(
    const SmoothDlpnoFocalRequest& request, int device_id) {
  return execute_smooth_dlpno_focal_impl(request, true, device_id);
}
#endif

SmoothDlpnoFocalResult execute_smooth_dlpno_focal_energy_cpu(
    const SmoothDlpnoFocalRequest& request) {
  SmoothDlpnoFocalRequest energy_req = request;
  energy_req.compute_forces = false;
  return execute_smooth_dlpno_focal_cpu(energy_req);
}

}  // namespace generativeqc::local_cc
