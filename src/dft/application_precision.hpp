#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <stdexcept>

#include "dft/cuda_stationary_binding.hpp"
#include "dft/semilocal_family.hpp"
#include "generativeqc/generativeqc.h"

namespace generativeqc::dft {

/** Force arithmetic and SCF arithmetic have separate admission contracts.
 * Budget-converged densities may feed the existing FP64 force consumer.
 * Mixed gradients need their own complete-model qualification, including an
 * authenticated stationarity allowance for the combined DF XC route. */
inline bool admit_stationary_force_controls(double energy, double density, double screening,
                                            bool budget_stationarity) noexcept {
  const std::array<double, 3> controls{energy, density, screening};
  const std::array<double, 3> ceilings = budget_stationarity
                                             ? std::array<double, 3>{1e-6, 1e-4, 1e-10}
                                             : std::array<double, 3>{1e-10, 1e-8, 1e-12};
  for (std::size_t index = 0; index < controls.size(); ++index)
    if (!std::isfinite(controls[index]) || controls[index] <= 0.0 ||
        controls[index] > ceilings[index])
      return false;
  return true;
}

inline constexpr unsigned nonlocal_proposal_iteration_limit = 16;
/** Preserve the incumbent twelve-Fock warmup's eleven initializer steps.
 * Extra mixed budget belongs to the target's frozen-potential proposal, not
 * to a more accurate solution of the deliberately incomplete seed operator. */
inline constexpr unsigned nonlocal_seed_iteration_limit = 11;

/** Only the independently qualified FP64 Standard Direct owner changes proposals. */
inline constexpr bool admit_nonlocal_rms_handoff(bool outer, bool nonlocal_model,
                                                 bool standard_convergence, bool fitted_coulomb,
                                                 bool fitted_exchange) noexcept {
  return outer && nonlocal_model && standard_convergence && !fitted_coulomb && !fitted_exchange;
}

/** Qualified strict Standard WB97M-V owners anchor VV10 on a native cold guess.
 * Transported densities already skip the semilocal/RSH-only provisional solve.
 * For native guesses that solve ends in a DIIS reset when VV10 enters and costs
 * more Focks than it saves; fitted and Direct owners both measured faster.
 * Mixed, budget, strict and other unqualified owners keep the seed stage. */
inline constexpr bool skip_nonlocal_cold_seed_stage(bool nonlocal_model,
                                                    bool standard_convergence) noexcept {
  return nonlocal_model && standard_convergence;
}

/** Select progress of a provisional operator, never target stationarity.
 * Qualified Standard full-Direct VV10 owners use their spin RMS during the
 * provisional semilocal seed stage (when explicitly enabled) so temporary
 * non-VV10 initializers are not oversolved for isolated AO outliers. Frozen
 * VV10 inner loops feed directly into the full-target AO-maximum exit gate, so
 * they evaluate AO maximum consistently to avoid premature 1-step target
 * refreshes that clear DIIS history and repeat full VV10 pair sweeps. Both
 * policies still require fresh physical energy/MO and canonical E/F proofs.
 */
inline double nonlocal_proposal_residual(bool normalized, double residual,
                                         double maximum_residual) noexcept {
  return normalized ? residual : maximum_residual;
}

inline double nonlocal_stage_proposal_residual(bool rms_handoff, bool seed_stage, double residual,
                                               double maximum_residual) noexcept {
  return nonlocal_proposal_residual(rms_handoff && seed_stage, residual, maximum_residual);
}

/** Bound one initializer, one mixed target, and one frozen-potential proposal.
 * Two iterations remain reserved for fresh strict targets. The provisional
 * inner residual selects a precision handoff, never physical convergence. */
inline unsigned nonlocal_mixed_proposal_limit(unsigned target_limit) noexcept {
  const auto proposal_limit = nonlocal_seed_iteration_limit + nonlocal_proposal_iteration_limit + 2;
  return std::min(proposal_limit, target_limit > 2 ? target_limit - 2 : 1U);
}

/** Stop proposing sub-tolerance density changes before a fresh energy check.
 * This selects a proposal, not convergence or an observable-error certificate.
 * Budget-Fock confirmation uses a residual one order below its 1e-4 physical
 * publication limit; strict callers retain 1e-9. Both the normalized and AO
 * maximum residual must pass, so the normalized diagnostic alone cannot select
 * confirmation. The caller
 * supplies an already-validated density tolerance, which is never weakened. */
inline double nonlocal_confirmation_tolerance(bool budget_stationarity,
                                              double density_tolerance) noexcept {
  return std::min(budget_stationarity ? 1e-5 : 1e-9, density_tolerance);
}

/** Frozen operators propose densities, never accepted physical states.
 * Use a bounded fraction of the last full-target AO residual to avoid
 * oversolving a potential that will change at the next target refresh.
 * The strict floor still follows tighter caller tolerances; publication
 * requires fresh full-target checks, not this provisional stopping gate.
 * Budget-selected proposals retain their separate confirmation policy. */
inline double nonlocal_inner_tolerance(bool budget_stationarity, double maximum_residual,
                                       double density_tolerance) noexcept {
  if (budget_stationarity) return nonlocal_confirmation_tolerance(true, density_tolerance);
  const double target_gate = std::min(1e-9, density_tolerance);
  return std::clamp(maximum_residual * 1e-2, std::min(1e-12, target_gate * 0.1), 1e-5);
}

static_assert(offsetof(generativeqc_ks_precision_options, base) == 0);
static_assert(offsetof(generativeqc_ks_nonlocal_grid_options, base) == 0);

/** Recognize the size-tagged request without reading past a base descriptor.
 * Full allowance validation remains with KS preparation. This early query
 * admits the unchanged strict seed provider, not any mixed target operator. */
inline bool application_precision_requested(const generativeqc_ks_options* options) noexcept {
  if (!options || options->abi_version != GENERATIVEQC_ABI_VERSION ||
      options->struct_size < sizeof(generativeqc_ks_precision_options))
    return false;
  const auto energy = reinterpret_cast<const generativeqc_ks_precision_options*>(options)->energy;
  return std::isfinite(energy) && energy > 0.0;
}

/** Budget admission for a provisional XC warmup, not a force-error estimator.
 * The published state still requires the incumbent FP64 physical convergence
 * and analytic gradient. These conservative qualification allowances keep
 * stricter requests off the approximate trajectory. No grid, basis, screening
 * threshold, convergence tolerance or final force arithmetic changes here. */
inline bool admit_application_xc_warmup(const std::array<double, 3>& allowances, std::size_t aos,
                                        unsigned maximum_angular, bool local_restricted_pbe,
                                        bool all_electron, bool exact_full_range) noexcept {
  for (const auto allowance : allowances)
    if (!std::isfinite(allowance) || allowance < 0.0) return false;
  return local_restricted_pbe && all_electron && exact_full_range && aos >= 24 && aos <= 256 &&
         maximum_angular <= 2 && allowances[0] >= 1e-6 &&
         (allowances[1] == 0.0 || allowances[1] >= 1e-5) &&
         (allowances[2] == 0.0 || allowances[2] >= 3e-6);
}

/** Shared public native-gradient shape domain, for strict and mixed execution.
 * The method owner separately authenticates the complete scientific model. */
inline bool admit_native_stationary_gradient_shape(std::size_t aos, std::size_t atoms,
                                                   std::size_t maximum_angular,
                                                   bool restricted) noexcept {
  return restricted && aos >= 24 && aos <= 384 && atoms >= 2 && atoms <= 48 && maximum_angular <= 2;
}

/** Budget-Fock candidate domain, independent of mixed-gradient capacity.
 * The prepared owner authenticates the requested model and the shared Direct
 * operator capabilities and validates actual dimensions and resources. AO and
 * atom counts have no qualification-window ceiling. A strict physical Fock closes the solve;
 * allowances select provisional arithmetic, not a per-molecule error bound. */
inline bool admit_application_fock(const std::array<double, 3>& allowances, std::size_t aos,
                                   std::size_t atoms, unsigned maximum_angular, bool restricted,
                                   bool all_electron, bool mixed_fock_available) noexcept {
  for (const auto allowance : allowances)
    if (!std::isfinite(allowance) || allowance < 0.0) return false;
  return restricted && all_electron && mixed_fock_available && aos >= 24 && atoms >= 2 &&
         maximum_angular <= 2 && allowances[0] >= 1e-5 && allowances[1] >= 1e-4 &&
         (allowances[2] == 0.0 || allowances[2] >= 3e-5);
}

/** Keep automatic source screening within the independently exercised size
 * domain. Explicit experiments may request other sizes without bypassing the
 * owner's model, precision, resource or final-state guards. */
inline bool default_mixed_source_proposal(std::size_t aos, std::size_t atoms) noexcept {
  return aos >= 64 && aos <= 768 && atoms >= 2 && atoms <= 96;
}

/** Coarser immutable integral rows may propose a Fast density, but never
 * certify it. The caller admits only relaxed, full-range hybrid mixed stages
 * with a fresh FP64 closing pair. The primary provider's screening is unchanged;
 * its strict tail and derivatives cannot borrow this proposal-only lease.
 * Unscreened inputs and unsupported owners retain their prepared predicate.
 * The 1e-7 proposal floor reduces source work without adding strict Focks in
 * the qualified endpoints; stronger floors can erase savings through refinement.
 */
inline double mixed_source_proposal_screening(bool requested, bool eligible,
                                              double prepared) noexcept {
  return requested && eligible && prepared > 0.0 && prepared < 1e-7 ? 1e-7 : prepared;
}

/** Separate proposal allowance for local pure-J DF. This authorizes shared
 * XC matrix products, never a mixed DF integral/metric provider. Preparation
 * authenticates the complete model; the CUDA owner also validates its shape. */
inline bool admit_application_df_xc_budget(const std::array<double, 3>& allowances,
                                           bool local_restricted_model) noexcept {
  for (const auto allowance : allowances)
    if (!std::isfinite(allowance) || allowance < 0.0) return false;
  return local_restricted_model && allowances[0] >= 1e-5 && allowances[1] >= 1e-4 &&
         (allowances[2] == 0.0 || allowances[2] >= 3e-5);
}

/** Share fixed FP64 linear-operator anchors independently of the public profile.
 * Strict and budget-qualified owners share the same optional reuse policy.
 * Neither route admits new mixed arithmetic.
 * Complete targets still rebuild physical operators, and ledger/chunk owners
 * retain their bounded incumbent storage plan. */
inline bool admit_fixed_anchor_delta(bool strict_fp64, bool budget_fock, bool budget_stationarity,
                                     std::uint32_t functional, bool exact_direct, unsigned spins,
                                     bool vv10, bool resource_ledger,
                                     unsigned chunk_width) noexcept {
  return (strict_fp64 || (budget_fock && budget_stationarity)) &&
         functional == semilocal_family_code(SemilocalFamily::Wb97mv) && exact_direct &&
         spins == 1 && vv10 && !resource_ledger && chunk_width == 1;
}

/** Select automatic reuse by actual solver targets, never a frontend profile.
 * The measured relaxed endpoint uses energy/density/screening targets of
 * 1e-6/1e-4/1e-10. Tighter targets retain explicit opt-in: arithmetic eligibility
 * does not establish profitability. Neither budget presence nor dtype replaces
 * these targets. Scientific/resource admission remains independent, including
 * for forced reuse; malformed controls reject even an ineligible owner. */
inline bool select_fixed_anchor_delta(bool eligible, const std::array<double, 3>& targets,
                                      std::size_t aos, const char* selection) {
  if (selection && std::strcmp(selection, "0") != 0 && std::strcmp(selection, "1") != 0)
    throw std::invalid_argument("GENERATIVEQC_KS_FIXED_ANCHOR_DELTA accepts 0 or 1");
  if (!eligible) return false;
  if (selection) return std::strcmp(selection, "1") == 0;
  constexpr std::array<double, 3> relaxed_floor{1e-6, 1e-4, 1e-10};
  for (std::size_t index = 0; index < targets.size(); ++index)
    if (!std::isfinite(targets[index]) || targets[index] < relaxed_floor[index]) return false;
  return aos >= 192;
}

/** Independently qualified stationary RKS candidate at a strict final
 * density. These allowances select arithmetic, not a rigorous error bound for
 * an arbitrary molecule. Explicit observable targets still require an audit.
 * Zero force allowance cannot admit a mixed force, unlike an energy warmup. */
inline bool admit_application_gradient(const std::array<double, 3>& allowances, std::size_t aos,
                                       std::size_t atoms, std::size_t maximum_angular,
                                       bool qualified_restricted) noexcept {
  for (const auto allowance : allowances)
    if (!std::isfinite(allowance) || allowance < 0.0) return false;
  return admit_native_stationary_gradient_shape(aos, atoms, maximum_angular,
                                                qualified_restricted) &&
         allowances[0] >= 1e-6 && allowances[1] >= 1e-5 &&
         (allowances[2] == 0.0 || allowances[2] >= 3e-6);
}

/** Qualification identity for an already authenticated static binding.
 * These are complete full-range electronic models, not ingredient matches.
 * The new semilocal candidates retain their measured 24--96 AO domain until
 * larger complete endpoints are independently qualified. PBE0 keeps its
 * existing broader domain. The same native scheduling must be available to
 * ordinary FP64; a model identity alone never authorizes narrowed arithmetic. */
inline std::uint64_t stationary_gradient_model_qualification(const CudaStationaryBinding& binding,
                                                             std::size_t aos) noexcept {
  const auto& model = binding.model;
  if (model.spin_blocks != 1 || model.partition_iterations != 3 ||
      model.semilocal_correlation_scale != 1.0)
    return 0;
  if (model.functional == static_cast<std::uint32_t>(SemilocalFamily::Pbe) &&
      model.semilocal_exchange_scale == 0.75 && model.full_range_exchange == 0.25)
    return 1;
  // Canonical restricted GQC-Rxn-3c (omega=3/10, c_x_sr=1/10, c_x_lr=1).
  // ID 7 is reserved for rhf-df-shell-budget-fp32-v1; use ID 8 here.
  if (model.functional == static_cast<std::uint32_t>(SemilocalFamily::GqcRxn3c) &&
      model.semilocal_exchange_scale == 1.0 && model.full_range_exchange == 0.0 &&
      model.short_range_exchange == (1.0 / 10.0) && model.long_range_exchange == 1.0 &&
      model.range_omega == (3.0 / 10.0) && aos >= 24 && aos <= 1200)
    return 8;
  if (aos > 96 || model.semilocal_exchange_scale != 1.0) return 0;
  if (model.functional == static_cast<std::uint32_t>(SemilocalFamily::Pbe) &&
      model.full_range_exchange == 0.0)
    return 2;
  if (model.functional == static_cast<std::uint32_t>(SemilocalFamily::B3lyp) &&
      model.full_range_exchange == 0.2)
    return 3;
  if (model.functional == static_cast<std::uint32_t>(SemilocalFamily::R2scan) &&
      model.full_range_exchange == 0.0)
    return 4;
  // Split-MGGA codes encode the pinned Libxc exchange registration. Require
  // the complete M06-2X work domain and exchange weight, not R2SCAN storage.
  if (model.functional == (0x20000U | 450U) && model.domain_version == 4 &&
      model.full_range_exchange == 0.54)
    return 6;
  return 0;
}

/** Share derivative-precision admission across execution, capacity and tile selection.
 * Strict SCF arithmetic and a nonzero budget do not imply mixed derivatives:
 * stationarity controls, a typed entry point and complete-model qualification
 * must all admit them. A zero result retains the existing FP64 force owner. */
inline std::uint64_t application_gradient_qualification(
    const CudaStationaryBinding& binding, const std::array<double, 3>& allowances, std::size_t aos,
    std::size_t atoms, std::size_t maximum_angular,
    const std::array<double, 3>& controls) noexcept {
  if (!binding.geometry_fp32) return 0;
  const auto id = stationary_gradient_model_qualification(binding, aos);
  if (id == 8) {
    // Canonical restricted GQC-Rxn-3c uses budget-Fock stationarity controls
    // and supports medium/large reaction systems (up to 96 atoms / 1200 AOs).
    for (const auto allowance : allowances)
      if (!std::isfinite(allowance) || allowance < 0.0) return 0;
    const bool shape_ok = binding.model.spin_blocks == 1 && aos >= 24 && aos <= 1200 &&
                          atoms >= 2 && atoms <= 96 && maximum_angular <= 2;
    const bool budget_ok = allowances[0] >= 1e-5 && allowances[1] >= 1e-4 &&
                           (allowances[2] == 0.0 || allowances[2] >= 3e-5);
    return shape_ok && budget_ok &&
                   admit_stationary_force_controls(controls[0], controls[1], controls[2], true)
               ? id
               : 0;
  }
  if (!admit_stationary_force_controls(controls[0], controls[1], controls[2], false) ||
      !admit_application_gradient(allowances, aos, atoms, maximum_angular,
                                  binding.model.spin_blocks == 1))
    return 0;
  return id;
}

}  // namespace generativeqc::dft
