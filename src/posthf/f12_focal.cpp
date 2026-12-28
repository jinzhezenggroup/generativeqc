#include "posthf/f12_focal.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "integrals/s_integrals.hpp"
#include "molecule/basis.hpp"
#include "posthf/f12_runtime.hpp"
#include "posthf/smooth_dlpno_focal.hpp"
#include "runtime/f12_profile.hpp"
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
  if (!slot.cabs_system.atoms.empty()) {
    shift_system_coord(slot.cabs_system, coord, delta);
  }
  shift_system_coord(slot.df_aux_system, coord, delta);
  if (slot.df_jk_aux_system.has_value()) {
    shift_system_coord(*slot.df_jk_aux_system, coord, delta);
  }
}

void shift_additive_slot_coord(F12AdditiveSlot& slot, std::size_t coord, double delta) {
  if (!slot.df_jk_aux_system.has_value() && slot.options.df_jk_aux_system != nullptr) {
    slot.df_jk_aux_system = *slot.options.df_jk_aux_system;
  }
  shift_system_coord(slot.obs_system, coord, delta);
  shift_system_coord(slot.df_aux_system, coord, delta);
  if (slot.df_jk_aux_system.has_value()) {
    shift_system_coord(*slot.df_jk_aux_system, coord, delta);
  }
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
  if (req.triples_slot.has_value()) {
    shift_slot_coord(*req.triples_slot, coord, delta);
  }
  if (req.high_triples_slot.has_value()) {
    shift_slot_coord(*req.high_triples_slot, coord, delta);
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
                                const char* label, bool allow_empty_cabs = false) {
  validate_same_ordered_geometry(ref, slot.obs_system, label);
  validate_same_electronic_state(ref, slot.obs_system, label);
  if (!(allow_empty_cabs && slot.cabs_system.atoms.empty() && slot.cabs_system.shells.empty())) {
    validate_same_ordered_geometry(ref, slot.cabs_system, label);
  }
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
  const bool ccsd_allow_empty_cabs = !request.ccsd_enable_f12;
  if (request.ccsd_slot.has_value()) {
    validate_f12_slot_geometry(ref, *request.ccsd_slot, "ccsd_slot", ccsd_allow_empty_cabs);
  }
  if (request.high_ccsd_slot.has_value()) {
    validate_f12_slot_geometry(ref, *request.high_ccsd_slot, "high_ccsd_slot",
                               ccsd_allow_empty_cabs);
  }
  const bool triples_allow_empty_cabs = !request.triples_enable_f12;
  if (request.triples_slot.has_value()) {
    validate_f12_slot_geometry(ref, *request.triples_slot, "triples_slot",
                               triples_allow_empty_cabs);
  }
  if (request.high_triples_slot.has_value()) {
    validate_f12_slot_geometry(ref, *request.high_triples_slot, "high_triples_slot",
                               triples_allow_empty_cabs);
  }
  if (request.delta_cv_slot.has_value()) {
    validate_same_ordered_geometry(ref, request.delta_cv_slot->obs_system, "delta_cv_slot.obs");
    validate_same_electronic_state(ref, request.delta_cv_slot->obs_system, "delta_cv_slot.obs");
    validate_same_ordered_geometry(ref, request.delta_cv_slot->df_aux_system,
                                   "delta_cv_slot.df_aux");
    if (request.delta_cv_slot->df_jk_aux_system.has_value()) {
      validate_same_ordered_geometry(ref, *request.delta_cv_slot->df_jk_aux_system,
                                     "delta_cv_slot.df_jk_aux");
    }
  }
  if (request.delta_sr_slot.has_value()) {
    validate_same_ordered_geometry(ref, request.delta_sr_slot->obs_system, "delta_sr_slot.obs");
    validate_same_electronic_state(ref, request.delta_sr_slot->obs_system, "delta_sr_slot.obs");
    validate_same_ordered_geometry(ref, request.delta_sr_slot->df_aux_system,
                                   "delta_sr_slot.df_aux");
    if (request.delta_sr_slot->df_jk_aux_system.has_value()) {
      validate_same_ordered_geometry(ref, *request.delta_sr_slot->df_jk_aux_system,
                                     "delta_sr_slot.df_jk_aux");
    }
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
  opts.frozen_core_policy = req.frozen_core_policy;
  opts.use_shell_character_frozen_core = req.use_shell_character_frozen_core;
  opts.frozen_core_min_shell_gap_eh = req.frozen_core_min_shell_gap_eh;
  opts.enforce_internal_stability = req.enforce_internal_stability;
  opts.check_external_stability = check_external_stability;
  opts.stability_options = req.stability_options;
  opts.host_memory_budget_bytes = req.host_memory_budget_bytes;
  opts.device_memory_budget_bytes = req.device_memory_budget_bytes;
  opts.linalg_plan = req.linalg_plan;
  return opts;
}

F12FrozenCoreSelectionMethod classify_frozen_selection_method(
    bool has_explicit_indices, const std::optional<F12FrozenCorePolicy>& policy,
    bool use_shell_char) noexcept {
  if (has_explicit_indices) return F12FrozenCoreSelectionMethod::ExplicitIndices;
  if (policy.has_value()) {
    return use_shell_char ? F12FrozenCoreSelectionMethod::ShellCharacterPolicy
                          : F12FrozenCoreSelectionMethod::EnergyOrderedPolicy;
  }
  return F12FrozenCoreSelectionMethod::NumericCount;
}

// Unified frozen-core validation & inheritance contract for both delta_cv_slot and delta_sr_slot
// (#3602 §2):
// - Rejects explicit frozen_valence_indices overrides.
// - Rejects conflicting named policies (e.g. primary VALENCE_SPD vs additive ALL_ACTIVE).
// - Under a matching restated named policy, inherits shell-character selection and shell-gap
//   threshold (while rejecting shell-character on an additive slot if primary disabled it).
// - Under COUNT(0) (zero-initialized default), inherits primary's frozen-core policy or numeric
//   count so an additive slot never silently executes all-electron against a frozen primary.
// - Rejects explicit nonzero COUNT mismatches (and COUNT(>0) against COUNT(0) primary).
F12CorrectionOptions resolve_and_validate_additive_frozen_core(const F12FocalRequest& request,
                                                               const F12AdditiveSlot& slot,
                                                               const char* slot_label) {
  const auto& in_opts = slot.options;
  if (!in_opts.frozen_valence_indices.empty() || !in_opts.frozen_valence_indices_beta.empty()) {
    throw std::invalid_argument(std::string("F12FocalRequest incompatible core spaces: ") +
                                slot_label +
                                ".options.frozen_valence_indices cannot override the primary "
                                "focal valence space");
  }

  F12CorrectionOptions resolved = in_opts;

  if (request.frozen_core_policy.has_value()) {
    if (in_opts.frozen_core_policy.has_value()) {
      if (*in_opts.frozen_core_policy != *request.frozen_core_policy) {
        throw std::invalid_argument(std::string("F12FocalRequest incompatible core spaces: ") +
                                    slot_label +
                                    ".options.frozen_core_policy conflicts with "
                                    "request.frozen_core_policy");
      }
      if (!request.use_shell_character_frozen_core && in_opts.use_shell_character_frozen_core) {
        throw std::invalid_argument(std::string("F12FocalRequest incompatible core spaces: ") +
                                    slot_label +
                                    ".options.use_shell_character_frozen_core conflicts with "
                                    "request.use_shell_character_frozen_core");
      }
      // Propagate shell-character selection and shell-gap threshold whenever a matching named
      // policy is restated (#3602 §2 Cases 4 and 6).
      resolved.use_shell_character_frozen_core = request.use_shell_character_frozen_core;
      resolved.frozen_core_min_shell_gap_eh = request.frozen_core_min_shell_gap_eh;
    } else {
      if (in_opts.n_frozen_valence != 0) {
        throw std::invalid_argument(std::string("F12FocalRequest incompatible core spaces: ") +
                                    slot_label + ".options.n_frozen_valence (" +
                                    std::to_string(in_opts.n_frozen_valence) +
                                    ") cannot override request.frozen_core_policy with a numeric "
                                    "count; leave n_frozen_valence=0 to inherit or specify the "
                                    "matching named policy");
      }
      // Documented COUNT(0) inheritance: inherit primary's named policy,
      // shell-character setting, and boundary gap guard (#3602 §2 Case 5).
      resolved.frozen_core_policy = request.frozen_core_policy;
      resolved.use_shell_character_frozen_core = request.use_shell_character_frozen_core;
      resolved.frozen_core_min_shell_gap_eh = request.frozen_core_min_shell_gap_eh;
    }
  } else if (in_opts.frozen_core_policy.has_value()) {
    throw std::invalid_argument(std::string("F12FocalRequest incompatible core spaces: ") +
                                slot_label +
                                ".options.frozen_core_policy cannot override numeric "
                                "request.n_frozen_core (" +
                                std::to_string(request.n_frozen_core) + ")");
  } else {
    // Both primary and additive slot use numeric COUNT:
    // COUNT(0) on an additive slot inherits primary's n_frozen_core (#3602 §2 Case 2), whereas
    // any nonzero count must match primary exactly (rejecting primary=0 + slot>0 and mismatches).
    if (in_opts.n_frozen_valence == 0) {
      resolved.n_frozen_valence = request.n_frozen_core;
    } else if (in_opts.n_frozen_valence != request.n_frozen_core) {
      throw std::invalid_argument(
          std::string("F12FocalRequest incompatible core spaces: ") + slot_label +
          ".options.n_frozen_valence (" + std::to_string(in_opts.n_frozen_valence) +
          ") must equal request.n_frozen_core (" + std::to_string(request.n_frozen_core) +
          ") to avoid double-counting or omitting core correlation");
    }
    resolved.frozen_core_min_shell_gap_eh = request.frozen_core_min_shell_gap_eh;
  }
  return resolved;
}

std::optional<double> finite_opt(const std::optional<double>& value) {
  if (value.has_value() && std::isfinite(*value)) {
    return value;
  }
  return std::nullopt;
}

struct WarmProjectionAttempt {
  std::vector<double> density;
  double min_singular_value{1.0};
  bool succeeded{false};
};

WarmProjectionAttempt try_project_warm_density_detail(const core::System& obs_src,
                                                      const std::vector<double>& c_mo_src,
                                                      std::size_t n_occ,
                                                      const core::System& obs_dst,
                                                      const tensor::CpuLinalgPlan& plan) {
  if (n_occ == 0) {
    const std::size_t n_dst_ao = molecule::ao_count(obs_dst);
    return WarmProjectionAttempt{std::vector<double>(n_dst_ao * n_dst_ao, 0.0), 1.0, true};
  }
  try {
    auto proj = project_occupied_subspace_density_cpu(obs_src, c_mo_src, n_occ, obs_dst, plan);
    return WarmProjectionAttempt{std::move(proj.density), proj.min_singular_value, true};
  } catch (const std::exception&) {
    return WarmProjectionAttempt{};
  }
}

std::pair<double, double> compute_two_point_cbs_weights(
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
  const double w_hi = 1.0 / denom;
  const double w_lo = 1.0 - w_hi;
  if (!std::isfinite(w_lo) || !std::isfinite(w_hi)) {
    throw std::invalid_argument(std::string(label) +
                                ": CBS extrapolation produced non-finite "
                                "weights");
  }
  return {w_lo, w_hi};
}

CrossBasisProjectionResult project_occupied_subspace_impl(const core::System& obs_src,
                                                          const std::vector<double>& c_mo_src,
                                                          std::size_t n_occ,
                                                          const core::System& obs_dst,
                                                          const tensor::CpuLinalgPlan& plan) {
  if (n_occ == 0) {
    throw std::invalid_argument("cross-basis occupied projection requires n_occ > 0");
  }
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

struct ProjectedUhfReference {
  core::System obs_system;
  scf::DfUhfStabilitySolveResult scf;
  F12FocalUhfReferenceResult diagnostics;
  double minimum_overlap;
  double projection_alpha;
  double projection_beta;
};

ProjectedUhfReference project_primary_uhf_reference(const F12FocalUhfReference& reference,
                                                    const F12BasisSlot& slot,
                                                    MolecularDfMp2F12Options& options,
                                                    int cuda_device_id) {
  const auto& positions = reference.positions_bohr;
  if (positions.size() != 3 * slot.obs_system.atoms.size() ||
      !std::all_of(positions.begin(), positions.end(), [](double x) { return std::isfinite(x); }) ||
      !std::isfinite(reference.df_hf_energy) || !std::isfinite(reference.homo_alpha) ||
      !std::isfinite(reference.homo_beta) || !std::isfinite(reference.energy_tolerance) ||
      reference.energy_tolerance <= 0.0 || !std::isfinite(reference.minimum_occupied_overlap) ||
      reference.minimum_occupied_overlap <= 0.0 || reference.minimum_occupied_overlap > 1.0) {
    throw std::invalid_argument("F12 focal UHF reference has invalid geometry or controls");
  }
  auto set_reference_geometry = [&positions](core::System system) {
    for (std::size_t i = 0; i < system.atoms.size(); ++i) {
      std::copy_n(positions.data() + 3 * i, 3, system.atoms[i].position.begin());
    }
    return system;
  };
  auto obs = set_reference_geometry(slot.obs_system);
  const auto jk =
      set_reference_geometry(slot.df_jk_aux_system ? *slot.df_jk_aux_system : slot.df_aux_system);
  auto solved = detail::solve_f12_df_uhf(obs, jk, options, cuda_device_id);
  F12FocalUhfReferenceResult diagnostics{};
  diagnostics.df_hf_energy = solved.total_energy;
  diagnostics.homo_alpha = solved.n_occ_a ? solved.eps_alpha[solved.n_occ_a - 1] : 0.0;
  diagnostics.homo_beta = solved.n_occ_b ? solved.eps_beta[solved.n_occ_b - 1] : 0.0;
  diagnostics.s_squared = solved.s_squared;
  const auto matches = [&reference](double actual, double expected) {
    return std::isfinite(actual) && std::abs(actual - expected) <= reference.energy_tolerance;
  };
  if (!matches(diagnostics.df_hf_energy, reference.df_hf_energy) ||
      !matches(diagnostics.homo_alpha, reference.homo_alpha) ||
      !matches(diagnostics.homo_beta, reference.homo_beta) ||
      !std::isfinite(diagnostics.s_squared)) {
    throw std::runtime_error("F12 focal reference geometry converged to a different DF-UHF root");
  }
  auto alpha = project_occupied_subspace_impl(obs, solved.c_alpha, solved.n_occ_a, slot.obs_system,
                                              options.linalg_plan);
  CrossBasisProjectionResult beta;
  if (solved.n_occ_b > 0) {
    beta = project_occupied_subspace_impl(obs, solved.c_beta, solved.n_occ_b, slot.obs_system,
                                          options.linalg_plan);
  } else {
    beta.density.assign(alpha.density.size(), 0.0);
    beta.min_singular_value = 1.0;
  }
  options.initial_density_alpha = std::move(alpha.density);
  options.initial_density_beta = std::move(beta.density);
  return {std::move(obs),
          std::move(solved),
          diagnostics,
          reference.minimum_occupied_overlap,
          alpha.min_singular_value,
          beta.min_singular_value};
}

}  // namespace

CrossBasisProjectionResult project_occupied_subspace_density_cpu(
    const core::System& obs_src, const std::vector<double>& c_mo_src, std::size_t n_occ,
    const core::System& obs_dst, const tensor::CpuLinalgPlan& plan) {
  validate_same_ordered_geometry(obs_src, obs_dst, "cross_basis_projection");
  return project_occupied_subspace_impl(obs_src, c_mo_src, n_occ, obs_dst, plan);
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

  auto record_check = [&](std::string name, bool executed, bool passed, std::string missing,
                          std::string detail) {
    rep.check_statuses.push_back(F12FocalSanityCheckStatus{std::move(name), executed, passed,
                                                           std::move(missing), std::move(detail)});
  };
  auto join_missing = [](std::initializer_list<std::pair<const char*, bool>> items) {
    std::string out;
    for (const auto& [label, present] : items) {
      if (!present) {
        if (!out.empty()) out += ", ";
        out += label;
      }
    }
    return out;
  };

  // Gate A: SCF & MP2-F12 cross-basis monotonicity.
  if (hf_d.has_value() && hf_t.has_value() && hf_q.has_value()) {
    const double dhf_dt = *hf_t - *hf_d;
    const double dhf_tq = *hf_q - *hf_t;
    const double abs_dt = std::abs(dhf_dt);
    bool check_passed = true;
    std::string detail = "within_threshold";
    if (abs_dt > kGateAHfMinDtEh) {
      const double ratio = dhf_tq / abs_dt;
      if (dhf_tq > kGateAHfNonmonotonicRatio * abs_dt) {
        const std::string flag = "gate_a_hf_nonmonotonic(ratio=" + std::to_string(ratio) + ")";
        rep.gate_a_hard_flags.push_back(flag);
        rep.quarantine_reasons.push_back(flag);
        check_passed = false;
        detail = flag;
      } else if (std::abs(ratio) > kGateAHfStepRatioMax) {
        const std::string w =
            "gate_a_hf_slow_convergence(|ratio|=" + std::to_string(std::abs(ratio)) + ")";
        rep.gate_a_warnings.push_back(w);
        rep.warnings.push_back(w);
        detail = w;
      }
    }
    record_check("gate_a_hf_monotonicity_dtq", true, check_passed, "", std::move(detail));
  } else {
    record_check(
        "gate_a_hf_monotonicity_dtq", false, true,
        join_missing(
            {{"hf_d", hf_d.has_value()}, {"hf_t", hf_t.has_value()}, {"hf_q", hf_q.has_value()}}),
        "skipped");
  }
  if (mp2_t.has_value() && mp2_q.has_value() && input.n_valence_electrons >= 2) {
    const double dmp2_per_e = (*mp2_q - *mp2_t) * kKcalPerHartree / n_ve;
    bool check_passed = true;
    std::string detail = "within_threshold";
    if (dmp2_per_e > kGateAMp2NonmonotonicKcalPerE) {
      const std::string flag =
          "gate_a_mp2_nonmonotonic(" + std::to_string(dmp2_per_e) + " kcal/mol/e)";
      rep.gate_a_hard_flags.push_back(flag);
      rep.quarantine_reasons.push_back(flag);
      check_passed = false;
      detail = flag;
    }
    record_check("gate_a_mp2_f12_monotonicity_tq", true, check_passed, "", std::move(detail));
  } else {
    record_check("gate_a_mp2_f12_monotonicity_tq", false, true,
                 join_missing({{"mp2_f12_t", mp2_t.has_value()},
                               {"mp2_f12_q", mp2_q.has_value()},
                               {"n_valence_electrons>=2", input.n_valence_electrons >= 2}}),
                 "skipped");
  }

  // Gate B: (T) & Delta-CC cross-basis consistency + ordinary vs F12 HF reference cross-check.
  if (ot_d.has_value() && ot_t.has_value() && input.n_valence_electrons >= 3) {
    const double d_ordt_per_e = (*ot_t - *ot_d) * kKcalPerHartree / n_ve;
    bool check_passed = true;
    std::string detail = "within_threshold";
    if (d_ordt_per_e > kGateBOrdTDiffUpperKcalPerE || d_ordt_per_e < kGateBOrdTDiffLowerKcalPerE) {
      const std::string flag =
          "gate_b_ordT_step_out_of_range(" + std::to_string(d_ordt_per_e) + " kcal/mol/e)";
      rep.gate_b_hard_flags.push_back(flag);
      rep.quarantine_reasons.push_back(flag);
      check_passed = false;
      detail = flag;
    }
    record_check("gate_b_ordT_step_dt", true, check_passed, "", std::move(detail));
  } else {
    record_check("gate_b_ordT_step_dt", false, true,
                 join_missing({{"ord_t_d", ot_d.has_value()},
                               {"ord_t_t", ot_t.has_value()},
                               {"n_valence_electrons>=3", input.n_valence_electrons >= 3}}),
                 "skipped");
  }
  if (ot_t.has_value() && mp2_t.has_value() && input.n_valence_electrons >= 3 &&
      std::abs(*mp2_t) > kGateBOrdTMp2MinDenomEh) {
    const double ratio = *ot_t / *mp2_t;
    bool check_passed = true;
    std::string detail = "within_threshold";
    if (ratio < 0.0 || ratio > kGateBOrdTMp2RatioMax) {
      const std::string flag = "gate_b_ordT_mp2_ratio_out_of_range(" + std::to_string(ratio) + ")";
      rep.gate_b_hard_flags.push_back(flag);
      rep.quarantine_reasons.push_back(flag);
      check_passed = false;
      detail = flag;
    }
    record_check("gate_b_ordT_mp2_ratio_t", true, check_passed, "", std::move(detail));
  } else {
    record_check("gate_b_ordT_mp2_ratio_t", false, true,
                 join_missing({{"ord_t_t", ot_t.has_value()},
                               {"mp2_f12_t", mp2_t.has_value()},
                               {"n_valence_electrons>=3", input.n_valence_electrons >= 3},
                               {"|mp2_f12_t|>1e-3",
                                mp2_t.has_value() && std::abs(*mp2_t) > kGateBOrdTMp2MinDenomEh}}),
                 "skipped");
  }
  if (cc_d.has_value() && cc_t.has_value() && input.n_valence_electrons >= 2) {
    const double dcc_per_e = std::abs(*cc_t - *cc_d) * kKcalPerHartree / n_ve;
    bool check_passed = true;
    std::string detail = "within_threshold";
    if (dcc_per_e > kGateBCcIncDiffKcalPerE) {
      const std::string flag = "gate_b_cc_inc_jump(" + std::to_string(dcc_per_e) + " kcal/mol/e)";
      rep.gate_b_hard_flags.push_back(flag);
      rep.quarantine_reasons.push_back(flag);
      check_passed = false;
      detail = flag;
    }
    record_check("gate_b_cc_inc_step_dt", true, check_passed, "", std::move(detail));
  } else {
    record_check("gate_b_cc_inc_step_dt", false, true,
                 join_missing({{"cc_inc_d", cc_d.has_value()},
                               {"cc_inc_t", cc_t.has_value()},
                               {"n_valence_electrons>=2", input.n_valence_electrons >= 2}}),
                 "skipped");
  }
  if (hfo_d.has_value() && hf_d.has_value()) {
    const double diff_d = (*hfo_d - *hf_d) * kKcalPerHartree / n_ve;
    std::string detail = "within_threshold";
    if (diff_d < -kGateBOrdHfDiffWarnKcalPerE) {
      const std::string w =
          "gate_b_hf_ord_D_below_f12_D(" + std::to_string(diff_d) + " kcal/mol/e)";
      rep.gate_b_warnings.push_back(w);
      rep.warnings.push_back(w);
      detail = w;
    }
    record_check("gate_b_hf_ord_vs_f12_d", true, true, "", std::move(detail));
  } else {
    record_check("gate_b_hf_ord_vs_f12_d", false, true,
                 join_missing({{"hf_ord_d", hfo_d.has_value()}, {"hf_d", hf_d.has_value()}}),
                 "skipped");
  }
  if (hfo_t.has_value() && hf_t.has_value()) {
    const double diff_t = (*hfo_t - *hf_t) * kKcalPerHartree / n_ve;
    std::string detail = "within_threshold";
    if (diff_t < -kGateBOrdHfDiffWarnKcalPerE) {
      const std::string w =
          "gate_b_hf_ord_T_below_f12_T(" + std::to_string(diff_t) + " kcal/mol/e)";
      rep.gate_b_warnings.push_back(w);
      rep.warnings.push_back(w);
      detail = w;
    }
    record_check("gate_b_hf_ord_vs_f12_t", true, true, "", std::move(detail));
  } else {
    record_check("gate_b_hf_ord_vs_f12_t", false, true,
                 join_missing({{"hf_ord_t", hfo_t.has_value()}, {"hf_t", hf_t.has_value()}}),
                 "skipped");
  }

  // Gate C: CABS singles positivity & soft unbound-anion diagnostic.
  auto check_cabs = [&](const char* card, const char* hfc_name, const char* hf_name,
                        const std::optional<double>& e_hfc, const std::optional<double>& e_hf) {
    const std::string check_name = std::string("gate_c_cabs_sign_") + card;
    if (e_hfc.has_value() && e_hf.has_value()) {
      const double cabs_per_e = (*e_hfc - *e_hf) * kKcalPerHartree / n_ve;
      bool check_passed = true;
      std::string detail = "within_threshold";
      if (cabs_per_e > kGateCCabsPositiveKcalPerE) {
        const std::string flag = std::string("gate_c_positive_cabs_") + card + "(" +
                                 std::to_string(cabs_per_e) + " kcal/mol/e)";
        rep.gate_c_hard_flags.push_back(flag);
        rep.quarantine_reasons.push_back(flag);
        check_passed = false;
        detail = flag;
      }
      record_check(check_name, true, check_passed, "", std::move(detail));
    } else {
      record_check(check_name, false, true,
                   join_missing({{hfc_name, e_hfc.has_value()}, {hf_name, e_hf.has_value()}}),
                   "skipped");
    }
  };
  check_cabs("D", "hf_cabs_d", "hf_d", hfc_d, hf_d);
  check_cabs("T", "hf_cabs_t", "hf_t", hfc_t, hf_t);
  check_cabs("Q", "hf_cabs_q", "hf_q", hfc_q, hf_q);

  const auto homo = finite_opt(input.homo_energy);
  if (input.charge < 0 && homo.has_value()) {
    std::string detail = "bound_anion";
    if (*homo > 0.0) {
      rep.hf_unbound_anion = true;
      const std::string w = "hf_unbound_anion(HOMO=" + std::to_string(*homo) + " Eh)";
      rep.gate_c_warnings.push_back(w);
      rep.warnings.push_back(w);
      detail = w;
    }
    record_check("gate_c_anion_homo_bound", true, true, "", std::move(detail));
  } else {
    record_check("gate_c_anion_homo_bound", false, true,
                 join_missing({{"charge<0", input.charge < 0}, {"homo_energy", homo.has_value()}}),
                 "skipped");
  }

  // Gate D: Multireference (with optional caller-selectable D1 quarantine cutoff), spin
  // contamination, and read-only RHF->UHF external stability flags.
  const auto d1 = finite_opt(input.d1_diagnostic);
  const auto mt2 = finite_opt(input.max_abs_t2);
  const auto sc = finite_opt(input.spin_contamination);
  const auto d1_cut = finite_opt(input.d1_quarantine_threshold);
  if (d1.has_value()) {
    bool check_passed = true;
    std::string detail = "within_threshold";
    if (*d1 > kGateDD1Warn) {
      const std::string w = "gate_d_multireference_d1(" + std::to_string(*d1) + ")";
      rep.gate_d_warnings.push_back(w);
      rep.warnings.push_back(w);
      detail = w;
    }
    if (d1_cut.has_value() && *d1_cut > 0.0 && *d1 > *d1_cut) {
      const std::string flag =
          "gate_d_d1_quarantine(" + std::to_string(*d1) + " > " + std::to_string(*d1_cut) + ")";
      rep.gate_d_hard_flags.push_back(flag);
      rep.quarantine_reasons.push_back(flag);
      check_passed = false;
      detail = flag;
    }
    record_check("gate_d_multireference_d1", true, check_passed, "", std::move(detail));
  } else {
    record_check("gate_d_multireference_d1", false, true, "d1_diagnostic", "skipped");
  }
  if (mt2.has_value()) {
    std::string detail = "within_threshold";
    if (*mt2 > kGateDMaxT2Warn) {
      const std::string w = "gate_d_multireference_t2(" + std::to_string(*mt2) + ")";
      rep.gate_d_warnings.push_back(w);
      rep.warnings.push_back(w);
      detail = w;
    }
    record_check("gate_d_multireference_t2", true, true, "", std::move(detail));
  } else {
    record_check("gate_d_multireference_t2", false, true, "max_abs_t2", "skipped");
  }
  if (sc.has_value()) {
    std::string detail = "within_threshold";
    if (*sc > kGateDSpinContamWarn) {
      const std::string w = "gate_d_spin_contamination(" + std::to_string(*sc) + ")";
      rep.gate_d_warnings.push_back(w);
      rep.warnings.push_back(w);
      detail = w;
    }
    record_check("gate_d_spin_contamination", true, true, "", std::move(detail));
  } else {
    record_check("gate_d_spin_contamination", false, true, "spin_contamination", "skipped");
  }
  if (input.external_stability_status.has_value()) {
    std::string detail;
    switch (*input.external_stability_status) {
      case scf::OrbitalStabilityStatus::CertifiedStable:
        detail = "external_stable";
        break;
      case scf::OrbitalStabilityStatus::Unstable: {
        std::string w = "gate_d_rhf_to_uhf_external_unstable";
        if (input.external_lowest_eigenvalue.has_value() &&
            std::isfinite(*input.external_lowest_eigenvalue)) {
          w += "(lambda=" + std::to_string(*input.external_lowest_eigenvalue) + ")";
        }
        rep.gate_d_warnings.push_back(w);
        rep.warnings.push_back(w);
        detail = std::move(w);
        break;
      }
      case scf::OrbitalStabilityStatus::InconclusiveSubspaceLimit: {
        std::string w = "gate_d_rhf_to_uhf_external_inconclusive_subspace_limit";
        if (input.external_lowest_eigenvalue.has_value() &&
            std::isfinite(*input.external_lowest_eigenvalue)) {
          w += "(lambda=" + std::to_string(*input.external_lowest_eigenvalue) + ")";
        }
        rep.gate_d_warnings.push_back(w);
        rep.warnings.push_back(w);
        detail = std::move(w);
        break;
      }
    }
    record_check("gate_d_external_stability", true, true, "", std::move(detail));
  } else if (input.external_stable.has_value()) {
    std::string detail = "external_stable";
    if (!(*input.external_stable)) {
      std::string w = "gate_d_rhf_to_uhf_external_unstable";
      if (input.external_lowest_eigenvalue.has_value() &&
          std::isfinite(*input.external_lowest_eigenvalue)) {
        w += "(lambda=" + std::to_string(*input.external_lowest_eigenvalue) + ")";
      }
      rep.gate_d_warnings.push_back(w);
      rep.warnings.push_back(w);
      detail = std::move(w);
    }
    record_check("gate_d_external_stability", true, true, "", std::move(detail));
  } else if (input.is_unrestricted) {
    record_check("gate_d_external_stability", false, true, "", "not_applicable_uhf");
  } else {
    record_check("gate_d_external_stability", false, true, "external_stability_status", "skipped");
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

F12FocalResult execute_f12_focal_impl(const F12FocalRequest& request, bool use_cuda,
                                      int device_id) {
  (void)use_cuda;
  (void)device_id;
  validate_focal_request_geometry(request);
  const bool use_uhf = request.unrestricted || (request.primary_slot.obs_system.multiplicity != 1);
  if (request.uhf_reference) {
    if (!use_uhf || request.compute_forces || request.smooth_dlpno.enabled ||
        !request.cross_basis_warm_start || !request.enforce_internal_stability) {
      throw std::invalid_argument(
          "F12 focal UHF reference requires canonical energy-only UHF, stability and warm starts");
    }
    if (request.host_memory_budget_bytes != 0 || request.device_memory_budget_bytes != 0) {
      throw std::invalid_argument("F12 focal UHF reference requires zero host and device budgets");
    }
  }

  // Canonical focal requires an explicit ccsd_slot whenever high_ccsd_slot is supplied; Smooth
  // focal permits omitting ccsd_slot and uses primary_slot as the low CC CBS endpoint.
  if (!request.smooth_dlpno.enabled && request.high_ccsd_slot.has_value() &&
      !request.ccsd_slot.has_value()) {
    throw std::invalid_argument(
        "F12FocalRequest high_ccsd_slot requires ccsd_slot to be specified");
  }
  if (request.high_triples_slot.has_value() && !request.triples_slot.has_value()) {
    throw std::invalid_argument(
        "F12FocalRequest high_triples_slot requires triples_slot to be specified");
  }
  if (request.triples_slot.has_value() && request.triples_model == F12TriplesModel::None) {
    throw std::invalid_argument(
        "F12FocalRequest triples_slot requires triples_model != F12TriplesModel::None");
  }
  if (request.compute_forces && request.triples_model == F12TriplesModel::KohnTf12EnergyOnly) {
    throw std::invalid_argument(
        "Köhn (T)-F12 is energy-only; use evaluate_focal_richardson_fd_forces_cpu (#3202/#3206)");
  }
  if (request.triples_slot.has_value() &&
      request.triples_model == F12TriplesModel::KohnTf12EnergyOnly && !request.triples_enable_f12) {
    throw std::invalid_argument(
        "F12FocalRequest independent triples_slot with KohnTf12EnergyOnly requires "
        "triples_enable_f12 = true");
  }
  if (request.triples_slot.has_value() &&
      request.triples_model == F12TriplesModel::TPlusConventionalAmplitudes &&
      !request.triples_enable_f12) {
    throw std::invalid_argument(
        "F12FocalRequest independent triples_slot with TPlusConventionalAmplitudes requires "
        "triples_enable_f12 = true");
  }
  if (!request.triples_slot.has_value() &&
      (request.ccsd_slot.has_value() ||
       (request.smooth_dlpno.enabled && request.high_ccsd_slot.has_value())) &&
      request.triples_model == F12TriplesModel::TPlusConventionalAmplitudes &&
      !request.ccsd_enable_f12) {
    throw std::invalid_argument(
        "F12FocalRequest same-slot TPlusConventionalAmplitudes requires ccsd_enable_f12 = true");
  }

  // Optional Smooth DLPNO provider dispatch through the unified native local_cc focal engine.
  if (request.smooth_dlpno.enabled) {
    if (request.triples_model == F12TriplesModel::KohnTf12EnergyOnly) {
      throw std::invalid_argument(
          "F12FocalRequest smooth_dlpno provider does not support KohnTf12EnergyOnly; "
          "use None, ConventionalT, TPlus, or TPlusConventionalAmplitudes");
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
    sreq.hf_cbs_law = request.hf_cbs_law;
    sreq.hf_cbs_alpha = request.hf_cbs_alpha;
    sreq.hf_cbs_exponent = request.hf_cbs_exponent;
    sreq.hf_cbs_weights = request.hf_cbs_weights;
    sreq.corr_cbs_exponent = request.corr_cbs_exponent;
    sreq.corr_cbs_weights = request.corr_cbs_weights;
    if (request.ccsd_slot.has_value()) {
      sreq.ccsd_slot = to_smooth_slot(*request.ccsd_slot);
    }
    if (request.high_ccsd_slot.has_value()) {
      sreq.high_ccsd_slot = to_smooth_slot(*request.high_ccsd_slot);
    }
    sreq.ccsd_enable_f12 = request.ccsd_enable_f12;
    sreq.ccsd_cbs_exponent = request.ccsd_cbs_exponent;
    sreq.ccsd_cbs_weights = request.ccsd_cbs_weights;
    if (request.triples_slot.has_value()) {
      sreq.triples_slot = to_smooth_slot(*request.triples_slot);
    }
    if (request.high_triples_slot.has_value()) {
      sreq.high_triples_slot = to_smooth_slot(*request.high_triples_slot);
    }
    sreq.triples_enable_f12 = request.triples_enable_f12;
    sreq.triples_cbs_exponent = request.triples_cbs_exponent;
    sreq.triples_cbs_weights = request.triples_cbs_weights;
    sreq.enable_f12 = !request.primary_slot.cabs_system.shells.empty();
    sreq.use_pair_local_f12 = sd.use_pair_local_f12;
    sreq.enable_local_cabs = !sd.full_canonical && sd.enable_local_cabs;
    sreq.cabs_lo = sd.cabs_lo;
    sreq.cabs_hi = sd.cabs_hi;
    sreq.use_local_delta_cv = sd.use_local_delta_cv;
    sreq.include_ccsd = request.ccsd_slot.has_value() || request.high_ccsd_slot.has_value();

    const bool has_triples_target = request.triples_slot.has_value() ||
                                    request.ccsd_slot.has_value() ||
                                    request.high_ccsd_slot.has_value();
    const bool triples_slot_f12 =
        request.triples_slot.has_value() ? request.triples_enable_f12 : request.ccsd_enable_f12;
    const bool use_tplus =
        has_triples_target &&
        ((request.triples_model == F12TriplesModel::TPlus && triples_slot_f12) ||
         (request.triples_model == F12TriplesModel::TPlusConventionalAmplitudes &&
          triples_slot_f12));
    sreq.tplus_conventional_amplitudes =
        (request.triples_model == F12TriplesModel::TPlusConventionalAmplitudes);
    if (!has_triples_target || request.triples_model == F12TriplesModel::None) {
      sreq.triples_model = local_cc::SmoothFocalTriplesModel::None;
    } else if (request.triples_model == F12TriplesModel::ConventionalT ||
               (request.triples_model == F12TriplesModel::TPlus && !triples_slot_f12)) {
      sreq.triples_model = sd.use_local_t1 ? local_cc::SmoothFocalTriplesModel::LocalT1
                                           : local_cc::SmoothFocalTriplesModel::LocalT0;
    } else if (use_tplus) {
      sreq.triples_model = sd.use_local_t1 ? local_cc::SmoothFocalTriplesModel::LocalT1Plus
                                           : local_cc::SmoothFocalTriplesModel::LocalT0Plus;
    } else {
      sreq.triples_model = local_cc::SmoothFocalTriplesModel::None;
    }

    // Reconcile top-level and Smooth DLPNO frozen-core counts/policy (#3588, #3602, #3621 §3a).
    if (request.frozen_core_policy.has_value() && sd.n_frozen_core != 0) {
      throw std::invalid_argument(
          "F12FocalRequest cannot combine request.frozen_core_policy with numeric "
          "smooth_dlpno.n_frozen_core (" +
          std::to_string(sd.n_frozen_core) + ")");
    }
    if (!request.frozen_core_policy.has_value() && request.n_frozen_core != 0 &&
        sd.n_frozen_core != 0 && request.n_frozen_core != sd.n_frozen_core) {
      throw std::invalid_argument(
          "F12FocalRequest conflicting frozen-core counts: request.n_frozen_core (" +
          std::to_string(request.n_frozen_core) + ") != smooth_dlpno.n_frozen_core (" +
          std::to_string(sd.n_frozen_core) + ")");
    }
    const std::size_t effective_frozen_core =
        request.frozen_core_policy.has_value()
            ? f12_frozen_core_orbitals_for_system(request.primary_slot.obs_system,
                                                  *request.frozen_core_policy)
            : (sd.n_frozen_core != 0 ? sd.n_frozen_core : request.n_frozen_core);
    sreq.frozen_core_policy = request.frozen_core_policy;
    sreq.use_shell_character_frozen_core = request.use_shell_character_frozen_core;
    sreq.frozen_core_min_shell_gap_eh = request.frozen_core_min_shell_gap_eh;

    if (request.d1_quarantine_threshold.has_value() &&
        (!std::isfinite(*request.d1_quarantine_threshold) ||
         *request.d1_quarantine_threshold > 0.0)) {
      throw std::invalid_argument(
          "F12FocalRequest Smooth DLPNO mode does not expose a D1 diagnostic; cannot enforce "
          "d1_quarantine_threshold");
    }

    // Unified #3602 frozen-core validation & COUNT(0) inheritance for ΔCV and ΔSR.
    F12FocalRequest fc_view = request;
    if (!fc_view.frozen_core_policy.has_value()) {
      fc_view.n_frozen_core = effective_frozen_core;
    }
    if (request.delta_cv_slot.has_value()) {
      F12AdditiveSlot cv_resolved = *request.delta_cv_slot;
      cv_resolved.options = resolve_and_validate_additive_frozen_core(
          fc_view, *request.delta_cv_slot, "delta_cv_slot");
      sreq.delta_cv_slot = std::move(cv_resolved);
    }
    if (request.delta_sr_slot.has_value()) {
      F12AdditiveSlot sr_resolved = *request.delta_sr_slot;
      sr_resolved.options = resolve_and_validate_additive_frozen_core(
          fc_view, *request.delta_sr_slot, "delta_sr_slot");
      sreq.delta_sr_slot = std::move(sr_resolved);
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

    const bool effective_uhf =
        request.unrestricted || (request.primary_slot.obs_system.multiplicity != 1u);
    if (effective_uhf && !sd.full_canonical && sd.enable_triple_local_fitting &&
        request.triples_model != F12TriplesModel::None) {
      throw std::invalid_argument(
          "F12FocalRequest smooth_dlpno enable_triple_local_fitting is not supported on UHF "
          "triples requests");
    }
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
    sreq.compute_forces = request.compute_forces;
    sreq.cross_basis_warm_start = request.cross_basis_warm_start;
    sreq.metric_relative_threshold = request.metric_relative_threshold;
    sreq.cabs_eigenvalue_threshold = request.cabs_eigenvalue_threshold;
    sreq.host_memory_budget_bytes = request.host_memory_budget_bytes;
    sreq.device_memory_budget_bytes = request.device_memory_budget_bytes;
    sreq.linalg_plan = request.linalg_plan;

    const auto sres =
#if GENERATIVEQC_HAS_CUDA
        use_cuda ? local_cc::execute_smooth_dlpno_focal_cuda_device(sreq, device_id) :
#endif
                 local_cc::execute_smooth_dlpno_focal_cpu(sreq);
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
    out.is_pair_local_f12 = sres.provenance.is_pair_local_f12;
    out.used_local_delta_cv = sres.provenance.used_local_delta_cv;
    out.smooth_f12_method_identity = sres.provenance.f12_method_identity;
    out.smooth_low_order_model_identity = sres.provenance.low_order_model_identity;
    out.smooth_pao_domain_active = sres.provenance.pao_domain_active;
    out.smooth_mp2_pno_active = sres.provenance.mp2_pno_active;
    out.smooth_cc_pno_active = sres.provenance.cc_pno_active;
    out.smooth_mean_pao_rank = sres.provenance.mean_pao_rank;
    out.smooth_mean_mp2_pno_rank = sres.provenance.mean_mp2_pno_rank;
    out.smooth_mean_pno_rank = sres.provenance.mean_pno_rank;
    out.smooth_mean_local_fit_rank = sres.provenance.mean_local_fit_rank;
    out.smooth_mean_local_cabs_rank = sres.provenance.mean_local_cabs_rank;
    out.smooth_df_rhf_session_sec = sres.provenance.timing.df_rhf_session_sec;
    out.smooth_cabs_singles_sec = sres.provenance.timing.cabs_singles_sec;
    out.smooth_domain_and_fit_sec = sres.provenance.timing.domain_and_fit_sec;
    out.smooth_mp2_f12_sec = sres.provenance.timing.mp2_f12_sec;
    out.smooth_ccsd_f12_sec = sres.provenance.timing.ccsd_f12_sec;
    out.smooth_triples_sec = sres.provenance.timing.triples_sec;
    out.smooth_reverse_mp2_f12_sec = sres.provenance.timing.reverse_mp2_f12_sec;
    out.smooth_reverse_ccsd_lambda_sec = sres.provenance.timing.reverse_ccsd_lambda_sec;
    out.smooth_reverse_cphf_sec = sres.provenance.timing.reverse_cphf_sec;
    out.smooth_correlation_work = sres.provenance.correlation_work;
    out.smooth_cuda_forward_batches = sres.provenance.cuda_forward_batches;
    out.smooth_cuda_forward_kernels = sres.provenance.cuda_forward_kernels;
    out.smooth_cuda_reverse_batches = sres.provenance.cuda_reverse_batches;
    out.smooth_cuda_reverse_kernels = sres.provenance.cuda_reverse_kernels;
    out.smooth_cuda_h2d_bytes = sres.provenance.cuda_h2d_bytes;
    out.smooth_cuda_d2h_bytes = sres.provenance.cuda_d2h_bytes;
    out.smooth_cuda_sync_count = sres.provenance.cuda_sync_count;
    out.smooth_cuda_peak_device_bytes = sres.provenance.cuda_peak_device_bytes;
    out.effective_triples_model = sres.provenance.effective_triples_model;
    out.tplus_decomposition_slot = sres.provenance.tplus_decomposition_slot;
    out.tplus_decomposition_weight = sres.provenance.tplus_decomposition_weight;
    out.tplus_mp2_occ_alpha = sres.provenance.tplus_mp2_occ;
    out.tplus_f12_occ_alpha = sres.provenance.tplus_f12_occ;
    out.tplus_triples_occ_alpha = sres.provenance.tplus_triples_occ;
    out.tplus_scale_factors_alpha = sres.provenance.tplus_orbital_scales;
    out.tplus_mp2_occ_beta = sres.provenance.tplus_mp2_occ_beta;
    out.tplus_f12_occ_beta = sres.provenance.tplus_f12_occ_beta;
    out.tplus_triples_occ_beta = sres.provenance.tplus_triples_occ_beta;
    out.tplus_scale_factors_beta = sres.provenance.tplus_orbital_scales_beta;
    out.contraction_work = sres.provenance.contraction_work;
    out.slot_continuity_states = sres.slot_continuity_states;
    out.diagnostics.slot_stability_reports = sres.slot_stability_reports;
    if (sres.provenance.is_open_shell_uhf) {
      out.diagnostics.homo_energy = sres.primary_homo_energy;
      out.diagnostics.lumo_energy = sres.primary_lumo_energy;
      out.diagnostics.homo_alpha = sres.primary_homo_alpha;
      out.diagnostics.homo_beta = sres.primary_homo_beta;
      out.diagnostics.has_spin_resolved_homo = sres.primary_has_spin_resolved_homo;
      out.diagnostics.s_squared = sres.primary_s_squared;
      out.diagnostics.spin_contamination = sres.primary_spin_contamination;
    }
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
    gate_in.is_unrestricted = out.is_unrestricted;
    const std::size_t raw_elec = out.is_unrestricted ? (out.primary_n_occ + out.primary_n_occ_beta)
                                                     : (2 * out.primary_n_occ);
    const std::size_t frz_elec = 2 * sres.provenance.n_frozen_core;
    gate_in.n_valence_electrons = raw_elec > frz_elec ? (raw_elec - frz_elec) : 0;
    gate_in.charge = request.primary_slot.obs_system.charge;
    gate_in.d1_quarantine_threshold = request.d1_quarantine_threshold;
    if (!use_uhf && (request.enforce_internal_stability || request.check_external_stability)) {
      scf::DfRhfStabilitySolveOptions scf_opts{};
      scf_opts.metric_relative_threshold = request.metric_relative_threshold;
      scf_opts.check_internal_stability = request.enforce_internal_stability;
      scf_opts.follow_instability = request.enforce_internal_stability;
      scf_opts.check_external_stability = request.check_external_stability;
      scf_opts.stability = request.stability_options;
      scf_opts.stability.linalg_plan = request.linalg_plan;
      scf_opts.linalg_plan = request.linalg_plan;
      const core::System& jk_aux_stab = request.primary_slot.df_jk_aux_system.has_value()
                                            ? *request.primary_slot.df_jk_aux_system
                                            : request.primary_slot.df_aux_system;
      const auto solved = scf::run_df_rhf_with_stability_cpu(request.primary_slot.obs_system,
                                                             jk_aux_stab, scf_opts);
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
        gate_in.external_stability_status = solved.external_stability.status;
        if (solved.external_stability.status == scf::OrbitalStabilityStatus::CertifiedStable) {
          gate_in.external_stable = true;
        } else if (solved.external_stability.status == scf::OrbitalStabilityStatus::Unstable) {
          gate_in.external_stable = false;
        }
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
    auto make_smooth_backends = [&](const std::string& backend_str) {
      const core::Backend b = (backend_str == "cuda")          ? core::kCudaBackend
                              : (backend_str == "hybrid_cuda") ? core::kHybridCudaBackend
                                                               : core::kCpuReferenceBackend;
      F12ExecutionBackends eb{};
      eb.overall_backend = b;
      eb.energy_backend = b;
      eb.response_backend = b;
      eb.force_backend = request.compute_forces ? b : core::kCpuReferenceBackend;
      return eb;
    };
    double prim_hf_cabs = 0.0, prim_mp2_f12 = 0.0, hi_hf_cabs = 0.0, hi_mp2_f12 = 0.0;
    bool has_prim_hf = false, has_prim_mp2 = false, has_hi_hf = false, has_hi_mp2 = false;
    double cc_lo_inc = 0.0, cc_hi_inc = 0.0;
    bool has_cc_lo = false, has_cc_hi = false;
    double tri_lo_e = 0.0, tri_hi_e = 0.0;
    bool has_tri_lo = false, has_tri_hi = false;
    bool first_comp = true;
    for (const auto& c : sres.components) {
      F12FocalComponentRecord rec{};
      rec.name = c.name;
      rec.weight = c.weight;
      rec.energy = c.energy;
      rec.forces = c.forces;
      rec.cardinal = c.cardinal;
      rec.n_obs_ao = c.n_obs_ao;
      rec.n_cabs = c.n_cabs;
      rec.n_aux = c.n_aux;
      rec.n_aux_jk = c.n_aux_jk;
      rec.method_identity = c.method_identity;
      rec.execution_backends = c.execution_backends;
      if (rec.execution_backends.overall_backend == core::kCpuReferenceBackend &&
          c.backend_name != "cpu") {
        rec.execution_backends = make_smooth_backends(c.backend_name);
      }
      rec.wall_sec = c.wall_sec;
      rec.posthf_sec = c.posthf_sec;
      if (first_comp) {
        out.execution_backends = rec.execution_backends;
        first_comp = false;
      } else {
        out.execution_backends.energy_backend = merge_f12_backends(
            out.execution_backends.energy_backend, rec.execution_backends.energy_backend);
        out.execution_backends.response_backend = merge_f12_backends(
            out.execution_backends.response_backend, rec.execution_backends.response_backend);
        if (request.compute_forces) {
          out.execution_backends.force_backend = merge_f12_backends(
              out.execution_backends.force_backend, rec.execution_backends.force_backend);
        }
        out.execution_backends.overall_backend = merge_f12_backends(
            out.execution_backends.overall_backend, rec.execution_backends.overall_backend);
      }
      out.components.push_back(std::move(rec));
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
      } else if (c.name == "local_triples" || c.name == "local_triples_low") {
        tri_lo_e = c.energy;
        has_tri_lo = true;
      } else if (c.name == "local_triples_high") {
        tri_hi_e = c.energy;
        has_tri_hi = true;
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
    // Pass ordinary (non-F12) triples endpoints to Gate B (excluding F12-dressed triples).
    const bool smooth_triples_are_ordinary =
        !triples_slot_f12 && out.effective_triples_model == F12EffectiveTriplesModel::ConventionalT;
    if (smooth_triples_are_ordinary && has_tri_lo) {
      const int tri_lo_cardinal =
          request.triples_slot.has_value()
              ? request.triples_slot->cardinal
              : (request.ccsd_slot.has_value() ? request.ccsd_slot->cardinal
                                               : request.primary_slot.cardinal);
      if (tri_lo_cardinal == 2) gate_in.ord_t_d = tri_lo_e;
      if (tri_lo_cardinal == 3) gate_in.ord_t_t = tri_lo_e;
    }
    if (smooth_triples_are_ordinary && has_tri_hi) {
      const int tri_hi_cardinal =
          request.high_triples_slot.has_value()
              ? request.high_triples_slot->cardinal
              : (request.high_ccsd_slot.has_value() ? request.high_ccsd_slot->cardinal : 0);
      if (tri_hi_cardinal == 2) gate_in.ord_t_d = tri_hi_e;
      if (tri_hi_cardinal == 3) gate_in.ord_t_t = tri_hi_e;
    }
    out.sanity_report = evaluate_f12_focal_sanity_gates(gate_in);
    return out;
  }

  // Unified frozen-core validation & inheritance guard for both ΔCV and ΔSR (#3588, #3602 §2).
  std::optional<F12CorrectionOptions> resolved_cv_opts;
  if (request.delta_cv_slot.has_value()) {
    resolved_cv_opts =
        resolve_and_validate_additive_frozen_core(request, *request.delta_cv_slot, "delta_cv_slot");
  }
  std::optional<F12CorrectionOptions> resolved_sr_opts;
  if (request.delta_sr_slot.has_value()) {
    resolved_sr_opts =
        resolve_and_validate_additive_frozen_core(request, *request.delta_sr_slot, "delta_sr_slot");
  }

  const std::size_t n_coords = request.primary_slot.obs_system.atoms.size() * 3;
  F12FocalResult out;
  out.is_unrestricted = use_uhf;

  const bool fuse_slot_forces = request.compute_forces && !request.compute_component_forces;

  auto push_component = [&](std::string name, double weight, double energy,
                            std::vector<double> forces, int cardinal, std::size_t n_obs_ao,
                            std::size_t n_cabs, std::size_t n_aux, std::size_t n_aux_jk,
                            const F12ExecutionBackends& backends) {
    if (request.compute_forces && !fuse_slot_forces && forces.size() != n_coords) {
      throw std::runtime_error("focal component force vector length mismatch for " + name);
    }
    if (!request.compute_forces || fuse_slot_forces) {
      forces.assign(n_coords, 0.0);
    }
    F12FocalComponentRecord rec{};
    rec.name = std::move(name);
    rec.weight = weight;
    rec.energy = energy;
    rec.forces = std::move(forces);
    rec.cardinal = cardinal;
    rec.n_obs_ao = n_obs_ao;
    rec.n_cabs = n_cabs;
    rec.n_aux = n_aux;
    rec.n_aux_jk = n_aux_jk;
    rec.method_identity = "canonical_" + rec.name;
    rec.execution_backends = backends;
    out.components.push_back(std::move(rec));
  };

  auto run_mp2_slot = [&](const F12BasisSlot& slot,
                          const MolecularDfMp2F12Options& opts) -> MolecularDfMp2F12Result {
#if GENERATIVEQC_HAS_CUDA
    if (use_cuda) {
      return compute_molecular_df_mp2_f12_cuda_device(slot.obs_system, slot.cabs_system,
                                                      slot.df_aux_system, device_id, opts);
    }
#endif
    return compute_molecular_df_mp2_f12_cpu(slot.obs_system, slot.cabs_system, slot.df_aux_system,
                                            opts);
  };

  // Validate all two-point CBS weights up front before launching expensive slot calculations.
  double w_hf_hi = 0.0, w_hf_low = 1.0, w_corr_hi = 0.0, w_corr_low = 1.0;
  if (request.high_cardinal_slot.has_value()) {
    const auto& hi = *request.high_cardinal_slot;
    const bool hf_exp = (request.hf_cbs_law == F12HfExtrapolationLaw::Exponential);
    const double hf_param = hf_exp ? request.hf_cbs_alpha : request.hf_cbs_exponent;
    std::tie(w_hf_low, w_hf_hi) =
        compute_two_point_cbs_weights(request.primary_slot.cardinal, hi.cardinal, hf_exp, hf_param,
                                      request.hf_cbs_weights, "HF+CABS CBS");
    std::tie(w_corr_low, w_corr_hi) = compute_two_point_cbs_weights(
        request.primary_slot.cardinal, hi.cardinal, false, request.corr_cbs_exponent,
        request.corr_cbs_weights, "MP2-F12 CBS");
  }
  double w_cc_low = 1.0, w_cc_hi = 0.0;
  if (request.high_ccsd_slot.has_value()) {
    std::tie(w_cc_low, w_cc_hi) = compute_two_point_cbs_weights(
        request.ccsd_slot->cardinal, request.high_ccsd_slot->cardinal, false,
        request.ccsd_cbs_exponent, request.ccsd_cbs_weights, "ΔCCSD-F12b CBS");
  }
  double w_trip_low = 1.0, w_trip_hi = 0.0;
  if (request.high_triples_slot.has_value()) {
    std::tie(w_trip_low, w_trip_hi) = compute_two_point_cbs_weights(
        request.triples_slot->cardinal, request.high_triples_slot->cardinal, false,
        request.triples_cbs_exponent, request.triples_cbs_weights, "Triples CBS");
  } else if (request.high_ccsd_slot.has_value() && !request.triples_slot.has_value() &&
             request.triples_model != F12TriplesModel::None) {
    std::tie(w_trip_low, w_trip_hi) = compute_two_point_cbs_weights(
        request.ccsd_slot->cardinal, request.high_ccsd_slot->cardinal, false,
        request.triples_cbs_exponent, request.triples_cbs_weights, "Same-slot triples CBS");
  }

  const F12FrozenCoreSelectionMethod primary_frozen_method = classify_frozen_selection_method(
      false, request.frozen_core_policy, request.use_shell_character_frozen_core);

  auto systems_structurally_equal = [](const core::System& a, const core::System& b) -> bool {
    if (a.charge != b.charge || a.multiplicity != b.multiplicity ||
        a.electron_count != b.electron_count || a.basis_representation != b.basis_representation ||
        a.atoms.size() != b.atoms.size() || a.shells.size() != b.shells.size() ||
        a.ecp_terms != b.ecp_terms) {
      return false;
    }
    for (std::size_t i = 0; i < a.atoms.size(); ++i) {
      if (a.atoms[i].atomic_number != b.atoms[i].atomic_number ||
          a.atoms[i].ecp_core != b.atoms[i].ecp_core ||
          a.atoms[i].position != b.atoms[i].position) {
        return false;
      }
    }
    for (std::size_t i = 0; i < a.shells.size(); ++i) {
      if (a.shells[i].atom_index != b.shells[i].atom_index ||
          a.shells[i].angular_momentum != b.shells[i].angular_momentum ||
          a.shells[i].primitives.size() != b.shells[i].primitives.size()) {
        return false;
      }
      for (std::size_t k = 0; k < a.shells[i].primitives.size(); ++k) {
        if (a.shells[i].primitives[k].exponent != b.shells[i].primitives[k].exponent ||
            a.shells[i].primitives[k].coefficient != b.shells[i].primitives[k].coefficient) {
          return false;
        }
      }
    }
    return true;
  };
  auto slots_structurally_equal = [&](const F12BasisSlot& a, const F12BasisSlot& b) -> bool {
    if (a.cardinal != b.cardinal || a.slater_beta != b.slater_beta ||
        a.df_jk_aux_system.has_value() != b.df_jk_aux_system.has_value()) {
      return false;
    }
    if (!systems_structurally_equal(a.obs_system, b.obs_system) ||
        !systems_structurally_equal(a.cabs_system, b.cabs_system) ||
        !systems_structurally_equal(a.df_aux_system, b.df_aux_system)) {
      return false;
    }
    if (a.df_jk_aux_system.has_value() &&
        !systems_structurally_equal(*a.df_jk_aux_system, *b.df_jk_aux_system)) {
      return false;
    }
    return true;
  };

  std::vector<double> fused_total_forces(n_coords, 0.0);
  auto add_fused_forces = [&](const std::vector<double>& f, const char* label) {
    if (!fuse_slot_forces) return;
    if (f.size() != n_coords) {
      throw std::runtime_error(std::string("focal fused force vector length mismatch for ") +
                               label);
    }
    for (std::size_t c = 0; c < n_coords; ++c) fused_total_forces[c] += f[c];
  };
  const auto focal_t0 = std::chrono::steady_clock::now();
  F12Profiler::instance().begin_request();

  // 1. Primary (or lower-cardinal) HF+CABS & MP2-F12 slot.
  // When high_ccsd_slot is physically identical to primary_slot and ccsd_enable_f12 is active
  // (the standard [3,4]+[2,3] two-cardinal focal protocol), execute the shared cc-pVTZ-F12 slot
  // once via DF-CCSD-F12b with full HF+CABS+MP2-F12 forces/energies and reuse both outputs.
  const bool fuse_primary_with_high_ccsd =
      request.ccsd_slot.has_value() && request.high_ccsd_slot.has_value() &&
      request.ccsd_enable_f12 &&
      slots_structurally_equal(request.primary_slot, *request.high_ccsd_slot);
  std::optional<MolecularDfCcsdF12Result> fused_cc_hi;
  std::optional<ProjectedUhfReference> projected_reference;
  MolecularDfMp2F12Result low_res{};
  {
    F12ProfileSlotScope slot_scope(fuse_primary_with_high_ccsd ? "primary+high_ccsd" : "primary");
    auto low_opts = make_mp2_options(request.primary_slot, request, request.compute_forces, use_uhf,
                                     !use_uhf && request.check_external_stability);
    if (request.uhf_reference) {
      F12ProfileScope reference_scope("uhf_reference_projection");
      projected_reference = project_primary_uhf_reference(
          *request.uhf_reference, request.primary_slot, low_opts, use_cuda ? device_id : -1);
    }
    if (fuse_primary_with_high_ccsd) {
      const F12TriplesModel cc_tmode =
          request.triples_slot.has_value() ? F12TriplesModel::None : request.triples_model;
      MolecularDfCcsdF12Options cc_opts{};
      cc_opts.mp2_f12 = std::move(low_opts);
      cc_opts.enable_f12 = true;
      cc_opts.triples_model = cc_tmode;
      cc_opts.skip_f12_ccsd_amplitudes = false;
      cc_opts.skip_mp2_cabs_force_pullback = false;
      cc_opts.skip_delta_ccsd_force_pullback = false;
      if (fuse_slot_forces) {
        cc_opts.fused_force_weights = MolecularDfCcsdF12Options::FusedForceWeights{
            w_hf_low,   w_hf_low, w_corr_low,
            w_corr_low, w_cc_hi,  (cc_tmode != F12TriplesModel::None ? w_trip_hi : 0.0)};
      }
      const auto& slot = *request.high_ccsd_slot;
#if GENERATIVEQC_HAS_CUDA
      if (use_cuda) {
        fused_cc_hi = compute_molecular_df_ccsd_f12b_cuda_device(
            slot.obs_system, slot.cabs_system, slot.df_aux_system, cc_opts, device_id);
      } else
#endif
      {
        fused_cc_hi = compute_molecular_df_ccsd_f12b_cpu(slot.obs_system, slot.cabs_system,
                                                         slot.df_aux_system, cc_opts);
      }
      const auto& cr = *fused_cc_hi;
      add_fused_forces(cr.total_forces, "primary+high_ccsd");
      low_res.hf_energy = cr.hf_energy;
      low_res.cabs_singles_energy = cr.cabs_singles_energy;
      low_res.mp2_ordinary_energy = cr.mp2_ordinary_energy;
      low_res.f12_correction_energy = cr.mp2_f12_correction_energy;
      low_res.hf_forces = cr.hf_forces;
      low_res.cabs_singles_forces = cr.cabs_singles_forces;
      low_res.mp2_ordinary_forces = cr.mp2_ordinary_forces;
      low_res.f12_correction_forces = cr.mp2_f12_correction_forces;
      low_res.is_unrestricted = cr.is_unrestricted;
      low_res.n_occ = cr.n_occ;
      low_res.n_occ_alpha = cr.n_occ_alpha;
      low_res.n_occ_beta = cr.n_occ_beta;
      low_res.n_frozen_core = cr.n_frozen_core;
      low_res.n_cabs = cr.n_cabs;
      low_res.n_aux = cr.n_aux;
      low_res.n_aux_jk = molecule::ao_count(request.primary_slot.df_jk_aux_system.has_value()
                                                ? *request.primary_slot.df_jk_aux_system
                                                : request.primary_slot.df_aux_system);
      low_res.n_obs_ao = cr.n_obs_ao;
      low_res.contraction_work = cr.contraction_work;
      low_res.mo_coefficients_obs = cr.mo_coefficients_obs;
      low_res.mo_coefficients_obs_beta = cr.mo_coefficients_obs_beta;
      low_res.homo_energy = cr.homo_energy;
      low_res.lumo_energy = cr.lumo_energy;
      low_res.homo_energy_alpha = cr.homo_energy_alpha;
      low_res.homo_energy_beta = cr.homo_energy_beta;
      low_res.has_spin_resolved_homo = cr.has_spin_resolved_homo;
      low_res.s_squared = cr.s_squared;
      low_res.spin_contamination = cr.spin_contamination;
      low_res.stability_restarts = cr.stability_restarts;
      low_res.internal_stability = cr.internal_stability;
      low_res.external_stability = cr.external_stability;
      low_res.frozen_occupied_indices = cr.frozen_occupied_indices;
      low_res.frozen_occupied_indices_beta = cr.frozen_occupied_indices_beta;
      low_res.has_boundary_shell_gap = cr.has_boundary_shell_gap;
      low_res.boundary_shell_gap_eh = cr.boundary_shell_gap_eh;
      low_res.execution_backends = cr.execution_backends;
    } else {
      low_opts.combine_correlation_forces = request.compute_forces && !fuse_slot_forces;
      if (fuse_slot_forces) {
        low_opts.fused_force_weights =
            MolecularDfMp2F12Options::FusedForceWeights{w_hf_low, w_hf_low, w_corr_low, w_corr_low};
      }
      low_res = run_mp2_slot(request.primary_slot, low_opts);
      add_fused_forces(low_res.total_forces, "primary");
    }
  }
  if (projected_reference) {
    const auto& reference = *projected_reference;
    if (reference.scf.n_occ_a != low_res.n_occ_alpha ||
        reference.scf.n_occ_b != low_res.n_occ_beta ||
        reference.scf.n_mo * low_res.n_obs_ao != low_res.mo_coefficients_obs.size()) {
      throw std::runtime_error("F12 focal displaced DF-UHF occupation or OBS rank changed");
    }
    const auto overlap = [&](const auto& ref_mo, const auto& target_mo, std::size_t occupied) {
      if (occupied == 0) return 1.0;
      return check_same_root_continuity_cpu(reference.obs_system, ref_mo, occupied, 0,
                                            request.primary_slot.obs_system, target_mo, 0,
                                            reference.minimum_overlap, true, request.linalg_plan)
          .min_occupied_singular_value;
    };
    out.uhf_reference = reference.diagnostics;
    out.uhf_reference->occupied_overlap_alpha =
        overlap(reference.scf.c_alpha, low_res.mo_coefficients_obs, low_res.n_occ_alpha);
    out.uhf_reference->occupied_overlap_beta =
        overlap(reference.scf.c_beta, low_res.mo_coefficients_obs_beta, low_res.n_occ_beta);
  }
  out.contraction_work += low_res.contraction_work;
  out.primary_n_occ = low_res.n_occ;
  out.primary_n_occ_beta = low_res.is_unrestricted ? low_res.n_occ_beta : 0;
  out.primary_n_cabs = low_res.n_cabs;
  out.primary_n_obs_ao = low_res.n_obs_ao;
  out.primary_mo_coefficients_obs = low_res.mo_coefficients_obs;
  out.primary_mo_coefficients_obs_beta = low_res.mo_coefficients_obs_beta;
  out.diagnostics.homo_energy = low_res.homo_energy;
  out.diagnostics.lumo_energy = low_res.lumo_energy;
  out.diagnostics.homo_alpha = low_res.homo_energy_alpha;
  out.diagnostics.homo_beta = low_res.homo_energy_beta;
  out.diagnostics.has_spin_resolved_homo = low_res.has_spin_resolved_homo;
  out.diagnostics.s_squared = low_res.s_squared;
  out.diagnostics.spin_contamination = low_res.spin_contamination;
  out.diagnostics.primary_stability_restarts = low_res.stability_restarts;
  out.diagnostics.primary_internal_stability = low_res.internal_stability;
  out.diagnostics.primary_external_stability = low_res.external_stability;
  {
    F12FocalSlotStabilityRecord rec{};
    rec.slot_name = "primary";
    rec.cardinal = request.primary_slot.cardinal;
    rec.is_unrestricted = low_res.is_unrestricted;
    rec.warm_started = projected_reference.has_value();
    rec.projection_min_singular_value =
        projected_reference ? projected_reference->projection_alpha : 0.0;
    rec.projection_min_singular_value_beta =
        projected_reference ? projected_reference->projection_beta : 0.0;
    rec.stability_checked = low_res.internal_stability.has_value();
    rec.stability_restarts = low_res.stability_restarts;
    rec.internal_stability = low_res.internal_stability;
    rec.has_df_hf_energy = true;
    rec.df_hf_energy = low_res.hf_energy;
    rec.has_hf_cabs_energy = true;
    rec.hf_cabs_energy = low_res.hf_energy + low_res.cabs_singles_energy;
    rec.frozen_selection_method = primary_frozen_method;
    rec.frozen_occupied_indices = low_res.frozen_occupied_indices;
    rec.frozen_occupied_indices_beta = low_res.frozen_occupied_indices_beta;
    rec.has_boundary_shell_gap = low_res.has_boundary_shell_gap;
    rec.boundary_shell_gap_eh = low_res.boundary_shell_gap_eh;
    out.diagnostics.slot_stability_reports.push_back(std::move(rec));
  }
  out.slot_continuity_states.push_back(F12FocalSlotContinuityState{
      "primary", low_res.n_occ, low_res.is_unrestricted ? low_res.n_occ_beta : 0, low_res.n_cabs,
      low_res.n_obs_ao, low_res.mo_coefficients_obs, low_res.mo_coefficients_obs_beta});

  const std::size_t active_occ_a =
      low_res.n_occ > low_res.n_frozen_core ? (low_res.n_occ - low_res.n_frozen_core) : 0;
  const std::size_t frozen_b_cnt =
      low_res.is_unrestricted ? low_res.frozen_occupied_indices_beta.size() : low_res.n_frozen_core;
  const std::size_t active_occ_b =
      low_res.is_unrestricted
          ? (low_res.n_occ_beta > frozen_b_cnt ? (low_res.n_occ_beta - frozen_b_cnt) : 0)
          : active_occ_a;

  F12FocalSanityGateInput gate_in{};
  gate_in.is_unrestricted = out.is_unrestricted;
  gate_in.n_valence_electrons = active_occ_a + active_occ_b;
  gate_in.charge = request.primary_slot.obs_system.charge;
  gate_in.homo_energy = low_res.homo_energy;
  gate_in.s_squared = low_res.s_squared;
  gate_in.spin_contamination = low_res.spin_contamination;
  gate_in.d1_quarantine_threshold = request.d1_quarantine_threshold;
  if (low_res.external_stability.has_value()) {
    gate_in.external_stability_status = low_res.external_stability->status;
    if (low_res.external_stability->status == scf::OrbitalStabilityStatus::CertifiedStable) {
      gate_in.external_stable = true;
    } else if (low_res.external_stability->status == scf::OrbitalStabilityStatus::Unstable) {
      gate_in.external_stable = false;
    }
    gate_in.external_lowest_eigenvalue = low_res.external_stability->lowest_eigenvalue;
  }

  auto populate_warm_start = [&](MolecularDfMp2F12Options& opts, const core::System& dst_obs,
                                 double& sigma_a, double& sigma_b, bool& warm_used) {
    sigma_a = 0.0;
    sigma_b = 0.0;
    warm_used = false;
    if (!request.cross_basis_warm_start) return;
    if (!use_uhf) {
      auto p = try_project_warm_density_detail(request.primary_slot.obs_system,
                                               low_res.mo_coefficients_obs, low_res.n_occ, dst_obs,
                                               request.linalg_plan);
      if (p.succeeded) {
        opts.initial_density = std::move(p.density);
        sigma_a = p.min_singular_value;
        warm_used = true;
      }
    } else {
      auto pa = try_project_warm_density_detail(request.primary_slot.obs_system,
                                                low_res.mo_coefficients_obs, low_res.n_occ_alpha,
                                                dst_obs, request.linalg_plan);
      auto pb = try_project_warm_density_detail(request.primary_slot.obs_system,
                                                low_res.mo_coefficients_obs_beta,
                                                low_res.n_occ_beta, dst_obs, request.linalg_plan);
      if (pa.succeeded && pb.succeeded) {
        opts.initial_density_alpha = std::move(pa.density);
        opts.initial_density_beta = std::move(pb.density);
        sigma_a = pa.min_singular_value;
        sigma_b = pb.min_singular_value;
        warm_used = true;
      }
    }
  };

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

  // A shared primary+CCSD slot still supplies the separate correlation forces.
  auto correlation_forces = [&](const MolecularDfMp2F12Result& r, const char* label) {
    if (r.mp2_f12_corr_forces.empty()) {
      return sum_forces(r.mp2_ordinary_forces, r.f12_correction_forces, label);
    }
    if (!r.mp2_ordinary_forces.empty() || !r.f12_correction_forces.empty() ||
        r.mp2_f12_corr_forces.size() != n_coords) {
      throw std::runtime_error(std::string("ambiguous focal correlation forces for ") + label);
    }
    return r.mp2_f12_corr_forces;
  };

  const double low_hf_cabs_e = low_res.hf_energy + low_res.cabs_singles_energy;
  const double low_mp2_f12_e = low_res.mp2_ordinary_energy + low_res.f12_correction_energy;
  record_cardinal_low_order(request.primary_slot.cardinal, low_res.hf_energy, low_hf_cabs_e,
                            low_mp2_f12_e);
  const auto low_hf_cabs_f =
      sum_forces(low_res.hf_forces, low_res.cabs_singles_forces, "primary hf+cabs");
  const auto low_mp2_f12_f = correlation_forces(low_res, "primary mp2+f12");

  if (!request.high_cardinal_slot.has_value()) {
    push_component("hf_cabs", 1.0, low_hf_cabs_e, low_hf_cabs_f, request.primary_slot.cardinal,
                   low_res.n_obs_ao, low_res.n_cabs, low_res.n_aux, low_res.n_aux_jk,
                   low_res.execution_backends);
    push_component("mp2_f12_corr", 1.0, low_mp2_f12_e, low_mp2_f12_f, request.primary_slot.cardinal,
                   low_res.n_obs_ao, low_res.n_cabs, low_res.n_aux, low_res.n_aux_jk,
                   low_res.execution_backends);
    out.hf_cabs_energy = low_hf_cabs_e;
    out.mp2_f12_corr_energy = low_mp2_f12_e;
  } else {
    const auto& hi = *request.high_cardinal_slot;
    F12ProfileSlotScope slot_scope("high_cardinal");
    auto hi_opts = make_mp2_options(hi, request, request.compute_forces, use_uhf, false);
    hi_opts.combine_correlation_forces = request.compute_forces && !fuse_slot_forces;
    if (fuse_slot_forces) {
      hi_opts.fused_force_weights =
          MolecularDfMp2F12Options::FusedForceWeights{w_hf_hi, w_hf_hi, w_corr_hi, w_corr_hi};
    }
    double sigma_a = 0.0, sigma_b = 0.0;
    bool warm_used = false;
    populate_warm_start(hi_opts, hi.obs_system, sigma_a, sigma_b, warm_used);
    MolecularDfMp2F12Result hi_res;
    try {
      hi_res = run_mp2_slot(hi, hi_opts);
    } catch (const std::runtime_error&) {
      if (!warm_used) {
        throw;
      }
      hi_opts.initial_density.clear();
      hi_opts.initial_density_alpha.clear();
      hi_opts.initial_density_beta.clear();
      warm_used = false;
      sigma_a = 0.0;
      sigma_b = 0.0;
      hi_res = run_mp2_slot(hi, hi_opts);
    }
    add_fused_forces(hi_res.total_forces, "high_cardinal");
    out.contraction_work += hi_res.contraction_work;
    // Report spin contamination from the highest-cardinal F12 determinant (#3588 Section 4.1).
    out.diagnostics.s_squared = hi_res.s_squared;
    out.diagnostics.spin_contamination = hi_res.spin_contamination;
    gate_in.s_squared = hi_res.s_squared;
    gate_in.spin_contamination = hi_res.spin_contamination;
    {
      F12FocalSlotStabilityRecord rec{};
      rec.slot_name = "high_cardinal";
      rec.cardinal = hi.cardinal;
      rec.is_unrestricted = hi_res.is_unrestricted;
      rec.warm_started = warm_used;
      rec.projection_min_singular_value = warm_used ? sigma_a : 0.0;
      rec.projection_min_singular_value_beta =
          (warm_used && hi_res.is_unrestricted) ? sigma_b : 0.0;
      rec.stability_checked = hi_res.internal_stability.has_value();
      rec.stability_restarts = hi_res.stability_restarts;
      rec.internal_stability = hi_res.internal_stability;
      rec.has_df_hf_energy = true;
      rec.df_hf_energy = hi_res.hf_energy;
      rec.has_hf_cabs_energy = true;
      rec.hf_cabs_energy = hi_res.hf_energy + hi_res.cabs_singles_energy;
      rec.frozen_selection_method = primary_frozen_method;
      rec.frozen_occupied_indices = hi_res.frozen_occupied_indices;
      rec.frozen_occupied_indices_beta = hi_res.frozen_occupied_indices_beta;
      rec.has_boundary_shell_gap = hi_res.has_boundary_shell_gap;
      rec.boundary_shell_gap_eh = hi_res.boundary_shell_gap_eh;
      out.diagnostics.slot_stability_reports.push_back(std::move(rec));
    }
    out.slot_continuity_states.push_back(F12FocalSlotContinuityState{
        "high_cardinal", hi_res.n_occ, hi_res.is_unrestricted ? hi_res.n_occ_beta : 0,
        hi_res.n_cabs, hi_res.n_obs_ao, hi_res.mo_coefficients_obs,
        hi_res.mo_coefficients_obs_beta});

    const double hi_hf_cabs_e = hi_res.hf_energy + hi_res.cabs_singles_energy;
    const double hi_mp2_f12_e = hi_res.mp2_ordinary_energy + hi_res.f12_correction_energy;
    const char* diag = std::getenv("GQC_F12_DIAG_FOCK_SKEW");
    if (diag != nullptr && diag[0] == '1') {
      std::fprintf(stderr, "[F12_SCF_DIAG high_cardinal] n_obs=%zu mp2=%.17g f12=%.17g\n",
                   hi_res.n_obs_ao, hi_res.mp2_ordinary_energy, hi_res.f12_correction_energy);
    }
    record_cardinal_low_order(hi.cardinal, hi_res.hf_energy, hi_hf_cabs_e, hi_mp2_f12_e);
    const auto hi_hf_cabs_f =
        sum_forces(hi_res.hf_forces, hi_res.cabs_singles_forces, "high_cardinal hf+cabs");
    const auto hi_mp2_f12_f = correlation_forces(hi_res, "high_cardinal mp2+f12");

    push_component("hf_cabs_low", w_hf_low, low_hf_cabs_e, low_hf_cabs_f,
                   request.primary_slot.cardinal, low_res.n_obs_ao, low_res.n_cabs, low_res.n_aux,
                   low_res.n_aux_jk, low_res.execution_backends);
    push_component("hf_cabs_high", w_hf_hi, hi_hf_cabs_e, hi_hf_cabs_f, hi.cardinal,
                   hi_res.n_obs_ao, hi_res.n_cabs, hi_res.n_aux, hi_res.n_aux_jk,
                   hi_res.execution_backends);
    push_component("mp2_f12_corr_low", w_corr_low, low_mp2_f12_e, low_mp2_f12_f,
                   request.primary_slot.cardinal, low_res.n_obs_ao, low_res.n_cabs, low_res.n_aux,
                   low_res.n_aux_jk, low_res.execution_backends);
    push_component("mp2_f12_corr_high", w_corr_hi, hi_mp2_f12_e, hi_mp2_f12_f, hi.cardinal,
                   hi_res.n_obs_ao, hi_res.n_cabs, hi_res.n_aux, hi_res.n_aux_jk,
                   hi_res.execution_backends);
    out.hf_cabs_energy = w_hf_low * low_hf_cabs_e + w_hf_hi * hi_hf_cabs_e;
    out.mp2_f12_corr_energy = w_corr_low * low_mp2_f12_e + w_corr_hi * hi_mp2_f12_e;
  }

  auto update_max_opt = [](std::optional<double>& dst, double v) {
    if (!std::isfinite(v)) return;
    dst = dst.has_value() ? std::max(*dst, v) : v;
  };
  auto run_cc_slot = [&](const std::string& slot_name, const F12BasisSlot& slot, bool enable_f12,
                         F12TriplesModel triples_mode, bool skip_f12_ccsd_amplitudes = false,
                         bool skip_delta_ccsd_forces = false, double fused_w_cc = 0.0,
                         double fused_w_trip = 0.0) -> MolecularDfCcsdF12Result {
    F12ProfileSlotScope slot_scope(slot_name.c_str());
    MolecularDfCcsdF12Options cc_opts{};
    cc_opts.mp2_f12 = make_mp2_options(slot, request, request.compute_forces, use_uhf, false);
    cc_opts.enable_f12 = enable_f12;
    cc_opts.triples_model = triples_mode;
    cc_opts.skip_f12_ccsd_amplitudes = skip_f12_ccsd_amplitudes;
    cc_opts.skip_mp2_cabs_force_pullback = true;
    cc_opts.skip_delta_ccsd_force_pullback = skip_delta_ccsd_forces;
    if (fuse_slot_forces) {
      cc_opts.fused_force_weights = MolecularDfCcsdF12Options::FusedForceWeights{
          0.0, 0.0, 0.0, 0.0, fused_w_cc, fused_w_trip};
    }
    core::System empty_cabs_sys;
    const core::System* cabs_ptr = &slot.cabs_system;
    if (!enable_f12) {
      empty_cabs_sys = slot.obs_system;
      empty_cabs_sys.shells.clear();
      empty_cabs_sys.ecp_terms.clear();
      cabs_ptr = &empty_cabs_sys;
    }
    double sigma_a = 0.0, sigma_b = 0.0;
    bool warm_used = false;
    populate_warm_start(cc_opts.mp2_f12, slot.obs_system, sigma_a, sigma_b, warm_used);
    auto eval_cc_once = [&]() {
#if GENERATIVEQC_HAS_CUDA
      if (use_cuda) {
        return compute_molecular_df_ccsd_f12b_cuda_device(slot.obs_system, *cabs_ptr,
                                                          slot.df_aux_system, cc_opts, device_id);
      }
#endif
      return compute_molecular_df_ccsd_f12b_cpu(slot.obs_system, *cabs_ptr, slot.df_aux_system,
                                                cc_opts);
    };
    MolecularDfCcsdF12Result cc_res;
    try {
      cc_res = eval_cc_once();
    } catch (const std::runtime_error&) {
      if (!warm_used) {
        throw;
      }
      cc_opts.mp2_f12.initial_density.clear();
      cc_opts.mp2_f12.initial_density_alpha.clear();
      cc_opts.mp2_f12.initial_density_beta.clear();
      warm_used = false;
      sigma_a = 0.0;
      sigma_b = 0.0;
      cc_res = eval_cc_once();
    }
    out.contraction_work += cc_res.contraction_work;
    update_max_opt(out.diagnostics.t1_diagnostic, cc_res.t1_diagnostic);
    update_max_opt(out.diagnostics.d1_diagnostic, cc_res.d1_diagnostic);
    update_max_opt(out.diagnostics.max_abs_t1, cc_res.max_abs_t1);
    update_max_opt(out.diagnostics.max_abs_t2, cc_res.max_abs_t2);
    update_max_opt(gate_in.t1_diagnostic, cc_res.t1_diagnostic);
    update_max_opt(gate_in.d1_diagnostic, cc_res.d1_diagnostic);
    update_max_opt(gate_in.max_abs_t1, cc_res.max_abs_t1);
    update_max_opt(gate_in.max_abs_t2, cc_res.max_abs_t2);
    {
      F12FocalSlotStabilityRecord rec{};
      rec.slot_name = slot_name;
      rec.cardinal = slot.cardinal;
      rec.is_unrestricted = cc_res.is_unrestricted;
      rec.warm_started = warm_used;
      rec.projection_min_singular_value = warm_used ? sigma_a : 0.0;
      rec.projection_min_singular_value_beta =
          (warm_used && cc_res.is_unrestricted) ? sigma_b : 0.0;
      rec.stability_checked = cc_res.internal_stability.has_value();
      rec.stability_restarts = cc_res.stability_restarts;
      rec.internal_stability = cc_res.internal_stability;
      rec.has_df_hf_energy = true;
      rec.df_hf_energy = cc_res.hf_energy;
      rec.has_hf_cabs_energy = enable_f12;
      rec.hf_cabs_energy = enable_f12 ? (cc_res.hf_energy + cc_res.cabs_singles_energy) : 0.0;
      rec.frozen_selection_method = primary_frozen_method;
      rec.frozen_occupied_indices = cc_res.frozen_occupied_indices;
      rec.frozen_occupied_indices_beta = cc_res.frozen_occupied_indices_beta;
      rec.has_boundary_shell_gap = cc_res.has_boundary_shell_gap;
      rec.boundary_shell_gap_eh = cc_res.boundary_shell_gap_eh;
      out.diagnostics.slot_stability_reports.push_back(std::move(rec));
    }
    out.slot_continuity_states.push_back(F12FocalSlotContinuityState{
        slot_name, cc_res.n_occ, cc_res.is_unrestricted ? cc_res.n_occ_beta : 0, cc_res.n_cabs,
        cc_res.n_obs_ao, cc_res.mo_coefficients_obs, cc_res.mo_coefficients_obs_beta});
    return cc_res;
  };

  auto record_triples_metadata = [&](const MolecularDfCcsdF12Result& tr, const char* slot_name,
                                     double slot_weight) {
    out.effective_triples_model = tr.effective_triples_model;
    if (!tr.kohn_tf12_truncation.empty()) {
      out.kohn_tf12_truncation = tr.kohn_tf12_truncation;
    }
    if (tr.effective_triples_model == F12EffectiveTriplesModel::TPlusF12CoupledAmplitudes ||
        tr.effective_triples_model == F12EffectiveTriplesModel::TPlusConventionalAmplitudes) {
      out.tplus_decomposition_slot = slot_name;
      out.tplus_decomposition_weight = slot_weight;
      out.tplus_mp2_occ_alpha = tr.tplus_mp2_occ_alpha;
      out.tplus_f12_occ_alpha = tr.tplus_f12_occ_alpha;
      out.tplus_triples_occ_alpha = tr.tplus_triples_occ_alpha;
      out.tplus_scale_factors_alpha = tr.tplus_scale_factors_alpha;
      out.tplus_mp2_occ_beta = tr.tplus_mp2_occ_beta;
      out.tplus_f12_occ_beta = tr.tplus_f12_occ_beta;
      out.tplus_triples_occ_beta = tr.tplus_triples_occ_beta;
      out.tplus_scale_factors_beta = tr.tplus_scale_factors_beta;
    }
  };

  auto record_cc_gate_metrics = [&](int cardinal, bool enable_f12, F12TriplesModel tmode,
                                    const MolecularDfCcsdF12Result& r, bool record_cc,
                                    bool record_triples) {
    if (cardinal == 2) {
      if (record_cc) {
        gate_in.cc_inc_d = r.delta_ccsd_f12b_energy;
        if (!gate_in.hf_d.has_value() && enable_f12) {
          gate_in.hf_d = r.hf_energy;
          gate_in.hf_cabs_d = r.hf_energy + r.cabs_singles_energy;
        }
      }
      if (record_triples && !enable_f12 && tmode == F12TriplesModel::ConventionalT) {
        gate_in.ord_t_d = r.triples_energy;
        gate_in.hf_ord_d = r.hf_energy;
      }
    } else if (cardinal == 3) {
      if (record_cc) {
        gate_in.cc_inc_t = r.delta_ccsd_f12b_energy;
        if (!gate_in.hf_t.has_value() && enable_f12) {
          gate_in.hf_t = r.hf_energy;
          gate_in.hf_cabs_t = r.hf_energy + r.cabs_singles_energy;
        }
      }
      if (record_triples && !enable_f12 && tmode == F12TriplesModel::ConventionalT) {
        gate_in.ord_t_t = r.triples_energy;
        gate_in.hf_ord_t = r.hf_energy;
      }
    }
  };

  auto slot_aux_jk_count = [](const F12BasisSlot& slot) -> std::size_t {
    return slot.df_jk_aux_system.has_value() ? molecule::ao_count(*slot.df_jk_aux_system)
                                             : molecule::ao_count(slot.df_aux_system);
  };

  // 2a. Optional high-level ΔCCSD-F12b slot(s) (+ same-slot triples when triples_slot is unset).
  if (request.ccsd_slot.has_value()) {
    const F12TriplesModel cc_tmode =
        request.triples_slot.has_value() ? F12TriplesModel::None : request.triples_model;
    const double fw_cc_lo = request.high_ccsd_slot.has_value() ? w_cc_low : 1.0;
    const double fw_tr_lo = (cc_tmode == F12TriplesModel::None)
                                ? 0.0
                                : (request.high_ccsd_slot.has_value() ? w_trip_low : 1.0);
    const auto cc_lo = run_cc_slot("ccsd", *request.ccsd_slot, request.ccsd_enable_f12, cc_tmode,
                                   false, false, fw_cc_lo, fw_tr_lo);
    add_fused_forces(cc_lo.total_forces, "ccsd");
    const std::size_t cc_lo_aux = molecule::ao_count(request.ccsd_slot->df_aux_system);
    const std::size_t cc_lo_aux_jk = slot_aux_jk_count(*request.ccsd_slot);
    record_cc_gate_metrics(request.ccsd_slot->cardinal, request.ccsd_enable_f12, cc_tmode, cc_lo,
                           true, cc_tmode != F12TriplesModel::None);
    if (!request.high_ccsd_slot.has_value()) {
      out.delta_ccsd_f12b_energy = cc_lo.delta_ccsd_f12b_energy;
      push_component("delta_ccsd_f12b", 1.0, cc_lo.delta_ccsd_f12b_energy,
                     cc_lo.delta_ccsd_f12b_forces, request.ccsd_slot->cardinal, cc_lo.n_obs_ao,
                     cc_lo.n_cabs, cc_lo_aux, cc_lo_aux_jk, cc_lo.execution_backends);
      if (cc_tmode != F12TriplesModel::None) {
        record_triples_metadata(cc_lo, "triples", 1.0);
        out.triples_energy = cc_lo.triples_energy;
        push_component("triples", 1.0, cc_lo.triples_energy, cc_lo.triples_forces,
                       request.ccsd_slot->cardinal, cc_lo.n_obs_ao, cc_lo.n_cabs, cc_lo_aux,
                       cc_lo_aux_jk, cc_lo.execution_backends);
      }
    } else {
      MolecularDfCcsdF12Result cc_hi;
      if (fused_cc_hi.has_value()) {
        cc_hi = std::move(*fused_cc_hi);
        fused_cc_hi.reset();
        update_max_opt(out.diagnostics.t1_diagnostic, cc_hi.t1_diagnostic);
        update_max_opt(out.diagnostics.d1_diagnostic, cc_hi.d1_diagnostic);
        update_max_opt(out.diagnostics.max_abs_t1, cc_hi.max_abs_t1);
        update_max_opt(out.diagnostics.max_abs_t2, cc_hi.max_abs_t2);
        update_max_opt(gate_in.t1_diagnostic, cc_hi.t1_diagnostic);
        update_max_opt(gate_in.d1_diagnostic, cc_hi.d1_diagnostic);
        update_max_opt(gate_in.max_abs_t1, cc_hi.max_abs_t1);
        update_max_opt(gate_in.max_abs_t2, cc_hi.max_abs_t2);
        F12FocalSlotStabilityRecord rec{};
        rec.slot_name = "high_ccsd";
        rec.cardinal = request.high_ccsd_slot->cardinal;
        rec.is_unrestricted = cc_hi.is_unrestricted;
        rec.warm_started = projected_reference.has_value();
        if (projected_reference) {
          rec.projection_min_singular_value = projected_reference->projection_alpha;
          rec.projection_min_singular_value_beta = projected_reference->projection_beta;
        }
        rec.stability_checked = cc_hi.internal_stability.has_value();
        rec.stability_restarts = cc_hi.stability_restarts;
        rec.internal_stability = cc_hi.internal_stability;
        rec.has_df_hf_energy = true;
        rec.df_hf_energy = cc_hi.hf_energy;
        rec.has_hf_cabs_energy = request.ccsd_enable_f12;
        rec.hf_cabs_energy =
            request.ccsd_enable_f12 ? (cc_hi.hf_energy + cc_hi.cabs_singles_energy) : 0.0;
        rec.frozen_selection_method = primary_frozen_method;
        rec.frozen_occupied_indices = cc_hi.frozen_occupied_indices;
        rec.frozen_occupied_indices_beta = cc_hi.frozen_occupied_indices_beta;
        rec.has_boundary_shell_gap = cc_hi.has_boundary_shell_gap;
        rec.boundary_shell_gap_eh = cc_hi.boundary_shell_gap_eh;
        out.diagnostics.slot_stability_reports.push_back(std::move(rec));
        out.slot_continuity_states.push_back(F12FocalSlotContinuityState{
            "high_ccsd", cc_hi.n_occ, cc_hi.is_unrestricted ? cc_hi.n_occ_beta : 0, cc_hi.n_cabs,
            cc_hi.n_obs_ao, cc_hi.mo_coefficients_obs, cc_hi.mo_coefficients_obs_beta});
      } else {
        const double fw_tr_hi = (cc_tmode == F12TriplesModel::None) ? 0.0 : w_trip_hi;
        cc_hi = run_cc_slot("high_ccsd", *request.high_ccsd_slot, request.ccsd_enable_f12, cc_tmode,
                            false, false, w_cc_hi, fw_tr_hi);
        add_fused_forces(cc_hi.total_forces, "high_ccsd");
      }
      const std::size_t cc_hi_aux = molecule::ao_count(request.high_ccsd_slot->df_aux_system);
      const std::size_t cc_hi_aux_jk = slot_aux_jk_count(*request.high_ccsd_slot);
      record_cc_gate_metrics(request.high_ccsd_slot->cardinal, request.ccsd_enable_f12, cc_tmode,
                             cc_hi, true, cc_tmode != F12TriplesModel::None);
      out.delta_ccsd_f12b_energy =
          w_cc_low * cc_lo.delta_ccsd_f12b_energy + w_cc_hi * cc_hi.delta_ccsd_f12b_energy;
      push_component("delta_ccsd_f12b_low", w_cc_low, cc_lo.delta_ccsd_f12b_energy,
                     cc_lo.delta_ccsd_f12b_forces, request.ccsd_slot->cardinal, cc_lo.n_obs_ao,
                     cc_lo.n_cabs, cc_lo_aux, cc_lo_aux_jk, cc_lo.execution_backends);
      push_component("delta_ccsd_f12b_high", w_cc_hi, cc_hi.delta_ccsd_f12b_energy,
                     cc_hi.delta_ccsd_f12b_forces, request.high_ccsd_slot->cardinal, cc_hi.n_obs_ao,
                     cc_hi.n_cabs, cc_hi_aux, cc_hi_aux_jk, cc_hi.execution_backends);
      if (cc_tmode != F12TriplesModel::None) {
        if (w_trip_hi == 0.0 && w_trip_low != 0.0) {
          record_triples_metadata(cc_lo, "triples_low", w_trip_low);
        } else {
          record_triples_metadata(cc_hi, "triples_high", w_trip_hi);
        }
        out.triples_energy = w_trip_low * cc_lo.triples_energy + w_trip_hi * cc_hi.triples_energy;
        push_component("triples_low", w_trip_low, cc_lo.triples_energy, cc_lo.triples_forces,
                       request.ccsd_slot->cardinal, cc_lo.n_obs_ao, cc_lo.n_cabs, cc_lo_aux,
                       cc_lo_aux_jk, cc_lo.execution_backends);
        push_component("triples_high", w_trip_hi, cc_hi.triples_energy, cc_hi.triples_forces,
                       request.high_ccsd_slot->cardinal, cc_hi.n_obs_ao, cc_hi.n_cabs, cc_hi_aux,
                       cc_hi_aux_jk, cc_hi.execution_backends);
      }
    }
  }

  // 2b. Optional independent perturbative triples slot(s) (#3588 2.1a, #3602 §3a).
  if (request.triples_slot.has_value()) {
    const bool skip_f12_cc =
        (request.triples_model == F12TriplesModel::TPlusConventionalAmplitudes);
    const double fw_t_lo = request.high_triples_slot.has_value() ? w_trip_low : 1.0;
    const auto t_lo = run_cc_slot("triples", *request.triples_slot, request.triples_enable_f12,
                                  request.triples_model, skip_f12_cc, true, 0.0, fw_t_lo);
    add_fused_forces(t_lo.total_forces, "triples");
    const std::size_t t_lo_aux = molecule::ao_count(request.triples_slot->df_aux_system);
    const std::size_t t_lo_aux_jk = slot_aux_jk_count(*request.triples_slot);
    record_cc_gate_metrics(request.triples_slot->cardinal, request.triples_enable_f12,
                           request.triples_model, t_lo, false, true);
    if (!request.high_triples_slot.has_value()) {
      record_triples_metadata(t_lo, "triples", 1.0);
      out.triples_energy = t_lo.triples_energy;
      push_component("triples", 1.0, t_lo.triples_energy, t_lo.triples_forces,
                     request.triples_slot->cardinal, t_lo.n_obs_ao, t_lo.n_cabs, t_lo_aux,
                     t_lo_aux_jk, t_lo.execution_backends);
    } else {
      const auto t_hi =
          run_cc_slot("high_triples", *request.high_triples_slot, request.triples_enable_f12,
                      request.triples_model, skip_f12_cc, true, 0.0, w_trip_hi);
      add_fused_forces(t_hi.total_forces, "high_triples");
      const std::size_t t_hi_aux = molecule::ao_count(request.high_triples_slot->df_aux_system);
      const std::size_t t_hi_aux_jk = slot_aux_jk_count(*request.high_triples_slot);
      record_cc_gate_metrics(request.high_triples_slot->cardinal, request.triples_enable_f12,
                             request.triples_model, t_hi, false, true);
      if (w_trip_hi == 0.0 && w_trip_low != 0.0) {
        record_triples_metadata(t_lo, "triples_low", w_trip_low);
      } else {
        record_triples_metadata(t_hi, "triples_high", w_trip_hi);
      }
      out.triples_energy = w_trip_low * t_lo.triples_energy + w_trip_hi * t_hi.triples_energy;
      push_component("triples_low", w_trip_low, t_lo.triples_energy, t_lo.triples_forces,
                     request.triples_slot->cardinal, t_lo.n_obs_ao, t_lo.n_cabs, t_lo_aux,
                     t_lo_aux_jk, t_lo.execution_backends);
      push_component("triples_high", w_trip_hi, t_hi.triples_energy, t_hi.triples_forces,
                     request.high_triples_slot->cardinal, t_hi.n_obs_ao, t_hi.n_cabs, t_hi_aux,
                     t_hi_aux_jk, t_hi.execution_backends);
    }
  }

  // 3. Optional additive ΔCV correction slot (#3205, #3530, #3588, #3602 §2/§6).
  if (request.delta_cv_slot.has_value()) {
    F12ProfileSlotScope slot_scope("delta_cv");
    F12ProfileScope prof_cv("delta_cv_total");
    const auto& cv_slot = *request.delta_cv_slot;
    F12CorrectionOptions cv_opts = *resolved_cv_opts;
    cv_opts.compute_forces = request.compute_forces;
    cv_opts.unrestricted =
        use_uhf || cv_opts.unrestricted || (cv_slot.obs_system.multiplicity != 1);
    if (cv_slot.df_jk_aux_system.has_value()) {
      cv_opts.df_jk_aux_system = &(*cv_slot.df_jk_aux_system);
    }
    cv_opts.enforce_internal_stability = request.enforce_internal_stability;
    cv_opts.stability_options = request.stability_options;
    cv_opts.host_memory_budget_bytes = request.host_memory_budget_bytes;
    cv_opts.device_memory_budget_bytes = request.device_memory_budget_bytes;
    cv_opts.linalg_plan = request.linalg_plan;
    bool cv_warm = false;
    double cv_sigma_a = 0.0, cv_sigma_b = 0.0;
    if (request.cross_basis_warm_start) {
      if (!cv_opts.unrestricted && cv_opts.initial_density.empty()) {
        auto p = try_project_warm_density_detail(request.primary_slot.obs_system,
                                                 low_res.mo_coefficients_obs, low_res.n_occ,
                                                 cv_slot.obs_system, request.linalg_plan);
        if (p.succeeded) {
          cv_opts.initial_density = std::move(p.density);
          cv_sigma_a = p.min_singular_value;
          cv_warm = true;
        }
      } else if (cv_opts.unrestricted && cv_opts.initial_density_alpha.empty()) {
        auto pa = try_project_warm_density_detail(request.primary_slot.obs_system,
                                                  low_res.mo_coefficients_obs, low_res.n_occ_alpha,
                                                  cv_slot.obs_system, request.linalg_plan);
        auto pb = try_project_warm_density_detail(
            request.primary_slot.obs_system, low_res.mo_coefficients_obs_beta, low_res.n_occ_beta,
            cv_slot.obs_system, request.linalg_plan);
        if (pa.succeeded && pb.succeeded) {
          cv_opts.initial_density_alpha = std::move(pa.density);
          cv_opts.initial_density_beta = std::move(pb.density);
          cv_sigma_a = pa.min_singular_value;
          cv_sigma_b = pb.min_singular_value;
          cv_warm = true;
        }
      }
    }
    auto run_delta_cv = [&](const F12CorrectionOptions& opts) -> DeltaCvResult {
#if GENERATIVEQC_HAS_CUDA
      if (use_cuda) {
        return compute_delta_cv_df_mp2_cuda_device(cv_slot.obs_system, cv_slot.df_aux_system,
                                                   device_id, opts);
      }
#endif
      return compute_delta_cv_df_mp2_cpu(cv_slot.obs_system, cv_slot.df_aux_system, opts);
    };
    DeltaCvResult cv_res;
    try {
      cv_res = run_delta_cv(cv_opts);
    } catch (const std::runtime_error&) {
      if (!cv_warm) {
        throw;
      }
      cv_opts.initial_density.clear();
      cv_opts.initial_density_alpha.clear();
      cv_opts.initial_density_beta.clear();
      cv_warm = false;
      cv_sigma_a = 0.0;
      cv_sigma_b = 0.0;
      cv_res = run_delta_cv(cv_opts);
    }
    const std::size_t cv_aux = molecule::ao_count(cv_slot.df_aux_system);
    const std::size_t cv_aux_jk = cv_slot.df_jk_aux_system.has_value()
                                      ? molecule::ao_count(*cv_slot.df_jk_aux_system)
                                      : cv_aux;
    out.delta_cv_energy = cv_res.delta_cv_energy;
    {
      F12FocalSlotStabilityRecord rec{};
      rec.slot_name = "delta_cv";
      rec.cardinal = 0;
      rec.is_unrestricted = cv_res.is_unrestricted;
      rec.warm_started = cv_warm;
      rec.projection_min_singular_value = cv_warm ? cv_sigma_a : 0.0;
      rec.projection_min_singular_value_beta =
          (cv_warm && cv_res.is_unrestricted) ? cv_sigma_b : 0.0;
      rec.stability_checked = cv_res.internal_stability.has_value();
      rec.stability_restarts = cv_res.stability_restarts;
      rec.internal_stability = cv_res.internal_stability;
      rec.has_df_hf_energy = true;
      rec.df_hf_energy = cv_res.hf_energy;
      rec.has_hf_cabs_energy = false;
      rec.frozen_selection_method = classify_frozen_selection_method(
          !cv_opts.frozen_valence_indices.empty(), cv_opts.frozen_core_policy,
          cv_opts.use_shell_character_frozen_core);
      rec.frozen_occupied_indices = cv_res.frozen_valence_indices;
      rec.frozen_occupied_indices_beta = cv_res.frozen_valence_indices_beta;
      rec.has_boundary_shell_gap = cv_res.has_boundary_shell_gap;
      rec.boundary_shell_gap_eh = cv_res.boundary_shell_gap_eh;
      out.diagnostics.slot_stability_reports.push_back(std::move(rec));
    }
    out.slot_continuity_states.push_back(F12FocalSlotContinuityState{
        "delta_cv", cv_res.n_occ, cv_res.is_unrestricted ? cv_res.n_occ_beta : 0, 0,
        cv_res.n_obs_ao, cv_res.mo_coefficients_obs, cv_res.mo_coefficients_obs_beta});
    add_fused_forces(cv_res.delta_cv_forces, "delta_cv");
    push_component("delta_cv", 1.0, cv_res.delta_cv_energy, cv_res.delta_cv_forces, 0,
                   cv_res.n_obs_ao, 0, cv_aux, cv_aux_jk, cv_res.execution_backends);
  }

  // 4. Optional additive ΔSR (Full X2C-1e / DLU-X2C-1e + mixed ECP) slot (#3205, #3530, #3602).
  if (request.delta_sr_slot.has_value()) {
    F12ProfileSlotScope slot_scope("delta_sr");
    F12ProfileScope prof_sr("delta_sr_total");
    const auto& sr_slot = *request.delta_sr_slot;
    F12CorrectionOptions sr_opts = *resolved_sr_opts;
    sr_opts.compute_forces = request.compute_forces;
    sr_opts.unrestricted =
        use_uhf || sr_opts.unrestricted || (sr_slot.obs_system.multiplicity != 1);
    if (sr_slot.df_jk_aux_system.has_value()) {
      sr_opts.df_jk_aux_system = &(*sr_slot.df_jk_aux_system);
    }
    sr_opts.enforce_internal_stability = request.enforce_internal_stability;
    sr_opts.stability_options = request.stability_options;
    sr_opts.host_memory_budget_bytes = request.host_memory_budget_bytes;
    sr_opts.device_memory_budget_bytes = request.device_memory_budget_bytes;
    sr_opts.linalg_plan = request.linalg_plan;
    bool sr_warm = false;
    double sr_sigma_a = 0.0, sr_sigma_b = 0.0;
    if (request.cross_basis_warm_start) {
      if (!sr_opts.unrestricted && sr_opts.initial_density.empty()) {
        auto p = try_project_warm_density_detail(request.primary_slot.obs_system,
                                                 low_res.mo_coefficients_obs, low_res.n_occ,
                                                 sr_slot.obs_system, request.linalg_plan);
        if (p.succeeded) {
          sr_opts.initial_density = std::move(p.density);
          sr_sigma_a = p.min_singular_value;
          sr_warm = true;
        }
      } else if (sr_opts.unrestricted && sr_opts.initial_density_alpha.empty()) {
        auto pa = try_project_warm_density_detail(request.primary_slot.obs_system,
                                                  low_res.mo_coefficients_obs, low_res.n_occ_alpha,
                                                  sr_slot.obs_system, request.linalg_plan);
        auto pb = try_project_warm_density_detail(
            request.primary_slot.obs_system, low_res.mo_coefficients_obs_beta, low_res.n_occ_beta,
            sr_slot.obs_system, request.linalg_plan);
        if (pa.succeeded && pb.succeeded) {
          sr_opts.initial_density_alpha = std::move(pa.density);
          sr_opts.initial_density_beta = std::move(pb.density);
          sr_sigma_a = pa.min_singular_value;
          sr_sigma_b = pb.min_singular_value;
          sr_warm = true;
        }
      }
    }
    auto run_delta_sr = [&](const F12CorrectionOptions& opts) -> DeltaSrResult {
#if GENERATIVEQC_HAS_CUDA
      if (use_cuda) {
        return compute_delta_sr_df_mp2_cuda_device(sr_slot.obs_system, sr_slot.df_aux_system,
                                                   device_id, opts);
      }
#endif
      return compute_delta_sr_df_mp2_cpu(sr_slot.obs_system, sr_slot.df_aux_system, opts);
    };
    DeltaSrResult sr_res;
    try {
      sr_res = run_delta_sr(sr_opts);
    } catch (const std::runtime_error&) {
      if (!sr_warm) {
        throw;
      }
      sr_opts.initial_density.clear();
      sr_opts.initial_density_alpha.clear();
      sr_opts.initial_density_beta.clear();
      sr_warm = false;
      sr_sigma_a = 0.0;
      sr_sigma_b = 0.0;
      sr_res = run_delta_sr(sr_opts);
    }
    const std::size_t sr_aux = molecule::ao_count(sr_slot.df_aux_system);
    const std::size_t sr_aux_jk = sr_slot.df_jk_aux_system.has_value()
                                      ? molecule::ao_count(*sr_slot.df_jk_aux_system)
                                      : sr_aux;
    out.delta_sr_energy = sr_res.delta_sr_total_energy;
    const F12FrozenCoreSelectionMethod sr_frozen_method = classify_frozen_selection_method(
        !sr_opts.frozen_valence_indices.empty(), sr_opts.frozen_core_policy,
        sr_opts.use_shell_character_frozen_core);
    {
      F12FocalSlotStabilityRecord rec_nr{};
      rec_nr.slot_name = "delta_sr_nr";
      rec_nr.cardinal = 0;
      rec_nr.is_unrestricted = sr_res.is_unrestricted;
      rec_nr.warm_started = sr_warm;
      rec_nr.projection_min_singular_value = sr_warm ? sr_sigma_a : 0.0;
      rec_nr.projection_min_singular_value_beta =
          (sr_warm && sr_res.is_unrestricted) ? sr_sigma_b : 0.0;
      rec_nr.stability_checked = sr_res.internal_stability_nonrel.has_value();
      rec_nr.stability_restarts = sr_res.stability_restarts_nonrel;
      rec_nr.internal_stability = sr_res.internal_stability_nonrel;
      rec_nr.has_df_hf_energy = true;
      rec_nr.df_hf_energy = sr_res.hf_nonrel_energy;
      rec_nr.has_hf_cabs_energy = false;
      rec_nr.frozen_selection_method = sr_frozen_method;
      rec_nr.frozen_occupied_indices = sr_res.frozen_indices_nonrel;
      rec_nr.frozen_occupied_indices_beta = sr_res.frozen_indices_nonrel_beta;
      rec_nr.has_boundary_shell_gap = sr_res.has_boundary_shell_gap_nonrel;
      rec_nr.boundary_shell_gap_eh = sr_res.boundary_shell_gap_eh_nonrel;
      out.diagnostics.slot_stability_reports.push_back(std::move(rec_nr));

      F12FocalSlotStabilityRecord rec_x2c{};
      rec_x2c.slot_name = "delta_sr_x2c";
      rec_x2c.cardinal = 0;
      rec_x2c.is_unrestricted = sr_res.is_unrestricted;
      rec_x2c.warm_started = sr_res.x2c_used_warm_start;
      double x2c_sigma_a = 0.0;
      double x2c_sigma_b = 0.0;
      if (sr_res.x2c_used_warm_start) {
        if (sr_res.n_occ > 0 && !sr_res.mo_coefficients_obs_nonrel.empty() &&
            !sr_res.mo_coefficients_obs_x2c.empty()) {
          x2c_sigma_a = check_same_root_continuity_cpu(
                            sr_slot.obs_system, sr_res.mo_coefficients_obs_nonrel, sr_res.n_occ, 0,
                            sr_slot.obs_system, sr_res.mo_coefficients_obs_x2c, 0, 0.99, false,
                            request.linalg_plan)
                            .min_occupied_singular_value;
        }
        if (sr_res.is_unrestricted && sr_res.n_occ_beta > 0 &&
            !sr_res.mo_coefficients_obs_nonrel_beta.empty() &&
            !sr_res.mo_coefficients_obs_x2c_beta.empty()) {
          x2c_sigma_b = check_same_root_continuity_cpu(sr_slot.obs_system,
                                                       sr_res.mo_coefficients_obs_nonrel_beta,
                                                       sr_res.n_occ_beta, 0, sr_slot.obs_system,
                                                       sr_res.mo_coefficients_obs_x2c_beta, 0, 0.99,
                                                       false, request.linalg_plan)
                            .min_occupied_singular_value;
        }
      }
      rec_x2c.projection_min_singular_value = x2c_sigma_a;
      rec_x2c.projection_min_singular_value_beta = x2c_sigma_b;
      rec_x2c.stability_checked = sr_res.internal_stability_x2c.has_value();
      rec_x2c.stability_restarts = sr_res.stability_restarts_x2c;
      rec_x2c.internal_stability = sr_res.internal_stability_x2c;
      rec_x2c.has_df_hf_energy = true;
      rec_x2c.df_hf_energy = sr_res.hf_x2c_energy;
      rec_x2c.has_hf_cabs_energy = false;
      rec_x2c.frozen_selection_method = sr_frozen_method;
      rec_x2c.frozen_occupied_indices = sr_res.frozen_indices_x2c;
      rec_x2c.frozen_occupied_indices_beta = sr_res.frozen_indices_x2c_beta;
      rec_x2c.has_boundary_shell_gap = sr_res.has_boundary_shell_gap_x2c;
      rec_x2c.boundary_shell_gap_eh = sr_res.boundary_shell_gap_eh_x2c;
      out.diagnostics.slot_stability_reports.push_back(std::move(rec_x2c));
    }
    out.slot_continuity_states.push_back(F12FocalSlotContinuityState{
        "delta_sr_nr", sr_res.n_occ, sr_res.is_unrestricted ? sr_res.n_occ_beta : 0, 0,
        sr_res.n_obs_ao, sr_res.mo_coefficients_obs_nonrel,
        sr_res.mo_coefficients_obs_nonrel_beta});
    out.slot_continuity_states.push_back(F12FocalSlotContinuityState{
        "delta_sr_x2c", sr_res.n_occ, sr_res.is_unrestricted ? sr_res.n_occ_beta : 0, 0,
        sr_res.n_obs_ao, sr_res.mo_coefficients_obs_x2c, sr_res.mo_coefficients_obs_x2c_beta});
    add_fused_forces(sr_res.delta_sr_total_forces, "delta_sr");
    push_component("delta_sr", 1.0, sr_res.delta_sr_total_energy, sr_res.delta_sr_total_forces, 0,
                   sr_res.n_obs_ao, 0, sr_aux, sr_aux_jk, sr_res.execution_backends);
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
    if (k == 0) {
      out.execution_backends = out.components[k].execution_backends;
    } else {
      out.execution_backends.energy_backend =
          merge_f12_backends(out.execution_backends.energy_backend,
                             out.components[k].execution_backends.energy_backend);
      out.execution_backends.response_backend =
          merge_f12_backends(out.execution_backends.response_backend,
                             out.components[k].execution_backends.response_backend);
      if (request.compute_forces) {
        out.execution_backends.force_backend =
            merge_f12_backends(out.execution_backends.force_backend,
                               out.components[k].execution_backends.force_backend);
      }
      out.execution_backends.overall_backend =
          merge_f12_backends(out.execution_backends.overall_backend,
                             out.components[k].execution_backends.overall_backend);
    }
  }
  if (request.compute_forces) {
    out.execution_backends.overall_backend = merge_f12_backends(
        out.execution_backends.overall_backend, out.execution_backends.force_backend);
  }
#if GENERATIVEQC_HAS_CUDA
  const auto combined =
      use_cuda
          ? combine_focal_components_cuda_device(weights, comp_e, comp_f, n_coords, device_id)
          : combine_focal_components_cpu(weights, comp_e, comp_f, n_coords, request.linalg_plan);
#else
  const auto combined =
      combine_focal_components_cpu(weights, comp_e, comp_f, n_coords, request.linalg_plan);
#endif
  out.total_energy = combined.total_energy;
  out.contraction_work += combined.contraction_work;
  if (request.compute_forces) {
    if (fuse_slot_forces) {
      for (std::size_t c = 0; c < fused_total_forces.size(); ++c) {
        if (!std::isfinite(fused_total_forces[c])) {
          throw std::runtime_error(
              "F12 focal fused total_forces contains non-finite value at coord " +
              std::to_string(c));
        }
      }
      out.total_forces = std::move(fused_total_forces);
      for (auto& comp : out.components) {
        comp.forces.clear();
      }
    } else {
      out.total_forces = combined.total_force;
    }
  }
  out.sanity_report = evaluate_f12_focal_sanity_gates(gate_in);
  if (F12Profiler::enabled()) {
    const double wall_sec =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - focal_t0).count();
    F12Profiler::instance().finish_request(
        request.compute_forces ? "execute_f12_focal(E+F)" : "execute_f12_focal(E-only)", wall_sec);
  }
  return out;
}

F12FocalResult execute_f12_focal_cpu(const F12FocalRequest& request) {
  return execute_f12_focal_impl(request, false, 0);
}

#if GENERATIVEQC_HAS_CUDA
F12FocalResult execute_f12_focal_cuda_device(const F12FocalRequest& request, int device_id) {
  return execute_f12_focal_impl(request, true, device_id);
}
#endif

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
      if (slot_name == "triples" && req.triples_slot.has_value()) {
        return req.triples_slot->obs_system;
      }
      if (slot_name == "high_triples" && req.high_triples_slot.has_value()) {
        return req.high_triples_slot->obs_system;
      }
      if (slot_name == "delta_cv" && req.delta_cv_slot.has_value()) {
        return req.delta_cv_slot->obs_system;
      }
      if ((slot_name == "delta_sr_nr" || slot_name == "delta_sr_x2c") &&
          req.delta_sr_slot.has_value()) {
        return req.delta_sr_slot->obs_system;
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
