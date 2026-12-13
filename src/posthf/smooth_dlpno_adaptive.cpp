#include "posthf/smooth_dlpno_adaptive.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <utility>

namespace generativeqc::local_cc {
namespace {

constexpr double kZeroRoundoffFloor = -1.0e-11;

double clamped_nonnegative(double value, const char* label) {
  if (!std::isfinite(value))
    throw std::invalid_argument(std::string("non-finite eigenvalue/weight in ") + label);
  if (value < kZeroRoundoffFloor)
    throw std::invalid_argument(std::string("unexpected strongly negative eigenvalue in ") + label);
  return value > 0.0 ? value : 0.0;
}

LocalCcThresholdProfile next_profile(LocalCcThresholdProfile current,
                                     bool allow_canonical_fallback) {
  switch (current) {
    case LocalCcThresholdProfile::Loose:
      return LocalCcThresholdProfile::Normal;
    case LocalCcThresholdProfile::Normal:
      return LocalCcThresholdProfile::Tight;
    case LocalCcThresholdProfile::Tight:
      return LocalCcThresholdProfile::VeryTight;
    case LocalCcThresholdProfile::VeryTight:
      return allow_canonical_fallback ? LocalCcThresholdProfile::Canonical
                                      : LocalCcThresholdProfile::VeryTight;
    case LocalCcThresholdProfile::Canonical:
      return LocalCcThresholdProfile::Canonical;
  }
  return LocalCcThresholdProfile::Canonical;
}

bool satisfies_targets(const DiscardedSpaceErrorReport& report,
                       const AdaptiveLocalCcOptions& options) {
  if (report.composite_energy_error_proxy_eh > options.target_energy_error_eh) return false;
  if (options.target_force_error_eh_per_bohr > 0.0) {
    if (!report.enlarged_space.forces_evaluated) return false;
    if (report.enlarged_space.max_abs_force_delta_eh_per_bohr >
        options.target_force_error_eh_per_bohr)
      return false;
  }
  return true;
}

}  // namespace

const char* local_cc_profile_name(LocalCcThresholdProfile profile) noexcept {
  switch (profile) {
    case LocalCcThresholdProfile::Loose:
      return "loose";
    case LocalCcThresholdProfile::Normal:
      return "normal";
    case LocalCcThresholdProfile::Tight:
      return "tight";
    case LocalCcThresholdProfile::VeryTight:
      return "very_tight";
    case LocalCcThresholdProfile::Canonical:
      return "canonical";
  }
  return "unknown";
}

const char* local_cc_error_channel_name(LocalCcErrorChannel channel) noexcept {
  switch (channel) {
    case LocalCcErrorChannel::Converged:
      return "converged";
    case LocalCcErrorChannel::PairScreening:
      return "pair_screening";
    case LocalCcErrorChannel::PaoDomain:
      return "pao_domain";
    case LocalCcErrorChannel::PnoTruncation:
      return "pno_truncation";
    case LocalCcErrorChannel::TnoTriples:
      return "tno_triples";
  }
  return "unknown";
}

const char* adaptive_stop_reason_name(AdaptiveLocalCcStopReason reason) noexcept {
  switch (reason) {
    case AdaptiveLocalCcStopReason::TargetMet:
      return "target_met";
    case AdaptiveLocalCcStopReason::CanonicalReached:
      return "canonical_reached";
    case AdaptiveLocalCcStopReason::MaxStepsReached:
      return "max_steps_reached";
    case AdaptiveLocalCcStopReason::BudgetExhausted:
      return "budget_exhausted";
  }
  return "unknown";
}

void apply_local_cc_profile(SparseDlpnoOptions& options, LocalCcThresholdProfile profile) {
  // Always apply explicit window edges so preset/custom overrides cannot drift.
  options.preset = SmoothPnoPreset::Custom;
  if (profile == LocalCcThresholdProfile::Canonical) {
    options.mode = SmoothPnoMode::FullCanonical;
    options.enable_pao_domain = false;
    options.enable_local_fitting = false;
    options.enable_pair_screening = false;
    options.enable_pair_energy_screening = false;
    options.enable_tno_filter = false;
    options.enable_triple_screening = false;
    options.enable_mp2_pno = false;
    options.hard_spatial_domain = false;
    options.hard_mp2_pno = false;
    return;
  }

  if (options.mode == SmoothPnoMode::FullCanonical) options.mode = SmoothPnoMode::SmoothQuintic;
  options.enable_pao_domain = true;
  options.enable_local_fitting = true;
  options.enable_pair_screening = true;
  options.enable_pair_energy_screening = true;
  options.enable_tno_filter = true;
  options.enable_triple_screening = true;

  switch (profile) {
    case LocalCcThresholdProfile::Loose:
      // Coarse screening profile for fast exploratory pass and adaptive refinement entry.
      options.pao_lo = 1.0e-3;
      options.pao_hi = 3.0e-2;
      options.fit_lo = 1.0e-3;
      options.fit_hi = 3.0e-2;
      options.pair_lo = 1.0e-5;
      options.pair_hi = 5.0e-3;
      options.pair_energy_lo = 1.0e-4;
      options.pair_energy_hi = 5.0e-4;
      options.pno_lo = 3.0e-7;
      options.pno_hi = 1.0e-6;
      options.tno_lo = 5.0e-7;
      options.tno_hi = 3.0e-5;
      options.triple_lo = 1.0e-6;
      options.triple_hi = 5.0e-4;
      break;
    case LocalCcThresholdProfile::Normal:
      // Calibrated production smooth-normal profile aligned with SmoothPnoPreset::SmoothNormal.
      options.pao_lo = 1.0e-4;
      options.pao_hi = 1.0e-2;
      options.fit_lo = 1.0e-4;
      options.fit_hi = 1.0e-2;
      options.pair_lo = 1.0e-6;
      options.pair_hi = 1.0e-3;
      options.pair_energy_lo = 3.0e-5;
      options.pair_energy_hi = 1.0e-4;
      options.pno_lo = 1.0e-7;
      options.pno_hi = 3.33e-7;
      options.tno_lo = 1.0e-7;
      options.tno_hi = 1.0e-5;
      options.triple_lo = 1.0e-7;
      options.triple_hi = 1.0e-4;
      break;
    case LocalCcThresholdProfile::Tight:
      // Tight chemical-accuracy profile aligned with SmoothPnoPreset::SmoothTight.
      options.pao_lo = 1.0e-5;
      options.pao_hi = 1.0e-3;
      options.fit_lo = 1.0e-5;
      options.fit_hi = 1.0e-3;
      options.pair_lo = 1.0e-7;
      options.pair_hi = 1.0e-4;
      options.pair_energy_lo = 3.0e-6;
      options.pair_energy_hi = 1.0e-5;
      options.pno_lo = 5.0e-8;
      options.pno_hi = 1.0e-7;
      options.tno_lo = 1.0e-8;
      options.tno_hi = 1.0e-6;
      options.triple_lo = 1.0e-8;
      options.triple_hi = 1.0e-5;
      break;
    case LocalCcThresholdProfile::VeryTight:
      // Near-canonical local profile bridging Tight and FullCanonical.
      options.pao_lo = 1.0e-6;
      options.pao_hi = 1.0e-4;
      options.fit_lo = 1.0e-6;
      options.fit_hi = 1.0e-4;
      options.pair_lo = 1.0e-8;
      options.pair_hi = 1.0e-5;
      options.pair_energy_lo = 3.0e-7;
      options.pair_energy_hi = 1.0e-6;
      options.pno_lo = 5.0e-9;
      options.pno_hi = 1.0e-8;
      options.tno_lo = 1.0e-9;
      options.tno_hi = 1.0e-7;
      options.triple_lo = 1.0e-9;
      options.triple_hi = 1.0e-6;
      break;
    case LocalCcThresholdProfile::Canonical:
      break;
  }
}

DiscardedSpaceErrorReport estimate_discarded_space_error(
    const SparseDlpnoResult& current, LocalCcThresholdProfile current_profile,
    const SparseDlpnoResult* enlarged_test_result, LocalCcThresholdProfile enlarged_profile,
    double degeneracy_relative_tol) {
  if (!std::isfinite(degeneracy_relative_tol) || degeneracy_relative_tol < 0.0)
    throw std::invalid_argument("degeneracy_relative_tol must be finite and nonnegative");

  DiscardedSpaceErrorReport report{};
  report.profile = current_profile;
  report.pairs.reserve(current.pair_diagnostics.size());

  // --- Estimators 1 & 2: per-pair occupation spectrum & perturbative LMP2 delta ---
  for (const auto& pair : current.pair_diagnostics) {
    PairDiscardedErrorRecord rec{};
    rec.i = pair.i;
    rec.j = pair.j;
    rec.is_weak_mp2_only = pair.is_weak_mp2_only;
    rec.d_pao = pair.d_pao;
    rec.r_pno = pair.r_pno;
    rec.mp2_pair_energy_pao_eh = pair.mp2_pair_energy_pao;
    rec.mp2_pno_energy_delta_eh = pair.mp2_pair_energy_pao - pair.mp2_pair_energy_pno;

    // Account for PAO Gram tail eigenvalues suppressed by spectral attenuation.
    if (pair.pao_gram_eigenvalues.size() >= pair.pao_spec_weights.size()) {
      const std::size_t dropped_pao =
          pair.pao_gram_eigenvalues.size() - pair.pao_spec_weights.size();
      for (std::size_t k = 0; k < dropped_pao; ++k) {
        report.occupation.total_discarded_pao_weight +=
            clamped_nonnegative(pair.pao_gram_eigenvalues[k], "pao_gram_eigenvalues");
      }
      for (std::size_t k = 0; k < pair.pao_spec_weights.size(); ++k) {
        const double lam =
            clamped_nonnegative(pair.pao_gram_eigenvalues[dropped_pao + k], "pao_gram_eigenvalues");
        const double w = std::clamp(pair.pao_spec_weights[k], 0.0, 1.0);
        report.occupation.total_discarded_pao_weight += (1.0 - w) * lam;
      }
    }

    // Account for discarded vs retained PNO occupation weights across the full raw spectrum.
    // `raw_pno_occ` is ordered descending or ascending depending on eigensolver; match kept
    // tail/head conservatively by comparing total raw sum against weighted kept sum.
    double total_raw_weight = 0.0;
    std::vector<double> sorted_raw;
    sorted_raw.reserve(pair.raw_pno_occ.size());
    for (double occ : pair.raw_pno_occ) {
      const double clamped = clamped_nonnegative(occ, "raw_pno_occ");
      total_raw_weight += clamped;
      sorted_raw.push_back(clamped);
    }
    std::sort(sorted_raw.begin(), sorted_raw.end());

    double retained_weight = 0.0;
    const std::size_t n_kept = std::min(pair.pno_occ.size(), pair.w_pno.size());
    for (std::size_t k = 0; k < n_kept; ++k) {
      const double occ = clamped_nonnegative(pair.pno_occ[k], "pno_occ");
      const double w = std::clamp(pair.w_pno[k], 0.0, 1.0);
      retained_weight += w * occ;
    }
    // Guard against tiny floating-point overshoot so discarded weight stays nonnegative.
    const double discarded_weight =
        total_raw_weight > retained_weight ? (total_raw_weight - retained_weight) : 0.0;
    rec.retained_pno_occupation_weight = retained_weight;
    rec.discarded_pno_occupation_weight = discarded_weight;
    rec.discarded_pno_occupation_fraction =
        total_raw_weight > 0.0 ? discarded_weight / total_raw_weight : 0.0;

    // Detect near-degenerate eigenvalues straddling the kept/dropped PNO boundary.
    if (sorted_raw.size() >= 2 && n_kept > 0 && n_kept < sorted_raw.size()) {
      const std::size_t boundary = sorted_raw.size() - n_kept;
      const double below = sorted_raw[boundary - 1];
      const double above = sorted_raw[boundary];
      const double scale = std::max({above, below, 1.0e-15});
      rec.boundary_eigenvalue_gap = (above - below) / scale;
      if (rec.boundary_eigenvalue_gap <= degeneracy_relative_tol) {
        rec.boundary_near_degenerate = true;
        ++report.occupation.near_degenerate_boundary_pairs;
      }
    }

    report.occupation.total_discarded_pno_weight += rec.discarded_pno_occupation_weight;
    report.occupation.total_retained_pno_weight += rec.retained_pno_occupation_weight;
    report.occupation.max_pair_discarded_weight =
        std::max(report.occupation.max_pair_discarded_weight, rec.discarded_pno_occupation_weight);

    if (pair.is_weak_mp2_only) {
      report.perturbative.weak_pair_mp2_energy_abs_sum_eh += std::abs(pair.mp2_pair_energy_pao);
    } else {
      report.perturbative.pno_mp2_delta_signed_eh += rec.mp2_pno_energy_delta_eh;
      report.perturbative.pno_mp2_delta_abs_sum_eh += std::abs(rec.mp2_pno_energy_delta_eh);
      report.perturbative.max_pair_mp2_delta_eh = std::max(
          report.perturbative.max_pair_mp2_delta_eh, std::abs(rec.mp2_pno_energy_delta_eh));
    }

    report.pairs.push_back(std::move(rec));
  }

  // Account for discarded TNO Gram weight across active triples.
  for (const auto& tri : current.triple_diagnostics) {
    if (tri.tno_gram_eigenvalues.size() >= tri.tno_w_kept.size()) {
      const std::size_t dropped = tri.tno_gram_eigenvalues.size() - tri.tno_w_kept.size();
      for (std::size_t k = 0; k < dropped; ++k) {
        report.occupation.total_discarded_tno_weight +=
            clamped_nonnegative(tri.tno_gram_eigenvalues[k], "tno_gram_eigenvalues");
      }
      for (std::size_t k = 0; k < tri.tno_w_kept.size(); ++k) {
        const double lam =
            clamped_nonnegative(tri.tno_gram_eigenvalues[dropped + k], "tno_gram_eigenvalues");
        const double w = std::clamp(tri.tno_w_kept[k], 0.0, 1.0);
        report.occupation.total_discarded_tno_weight += (1.0 - w) * lam;
      }
    }
  }

  const double total_pno =
      report.occupation.total_discarded_pno_weight + report.occupation.total_retained_pno_weight;
  report.occupation.discarded_pno_fraction =
      total_pno > 0.0 ? report.occupation.total_discarded_pno_weight / total_pno : 0.0;

  if (current.stats.total_unique_pairs > 0) {
    report.perturbative.screened_pair_fraction =
        static_cast<double>(current.stats.screened_out_pairs + current.stats.weak_mp2_pairs) /
        static_cast<double>(current.stats.total_unique_pairs);
  }
  const double signed_abs = std::abs(report.perturbative.pno_mp2_delta_signed_eh);
  report.perturbative.cancellation_ratio =
      report.perturbative.pno_mp2_delta_abs_sum_eh > 0.0
          ? report.perturbative.pno_mp2_delta_abs_sum_eh / std::max(signed_abs, 1.0e-15)
          : 1.0;

  // --- Estimator 3: Enlarged-test-space coupled CC energy & force delta ---
  if (enlarged_test_result != nullptr) {
    auto& enl = report.enlarged_space;
    enl.evaluated = true;
    enl.test_profile = enlarged_profile;
    enl.delta_total_energy_eh = enlarged_test_result->total_energy - current.total_energy;
    enl.abs_delta_total_energy_eh = std::abs(enl.delta_total_energy_eh);
    enl.delta_mp2_energy_eh = enlarged_test_result->mp2_corr_energy - current.mp2_corr_energy;
    enl.delta_ccsd_energy_eh = enlarged_test_result->ccsd_corr_energy - current.ccsd_corr_energy;
    enl.delta_triples_energy_eh = enlarged_test_result->triples_energy - current.triples_energy;
    if (!current.total_forces.empty() &&
        current.total_forces.size() == enlarged_test_result->total_forces.size()) {
      enl.forces_evaluated = true;
      double max_diff = 0.0;
      double sum_sq = 0.0;
      for (std::size_t idx = 0; idx < current.total_forces.size(); ++idx) {
        const double diff =
            std::abs(enlarged_test_result->total_forces[idx] - current.total_forces[idx]);
        max_diff = std::max(max_diff, diff);
        sum_sq += diff * diff;
      }
      enl.max_abs_force_delta_eh_per_bohr = max_diff;
      enl.rms_force_delta_eh_per_bohr =
          std::sqrt(sum_sq / static_cast<double>(current.total_forces.size()));
    }
  }

  // Combine estimators conservatively (preventing hidden sign cancellation from masking error).
  const double perturbative_proxy = std::max(std::abs(report.perturbative.pno_mp2_delta_signed_eh),
                                             0.1 * report.perturbative.pno_mp2_delta_abs_sum_eh);
  const double weak_pair_proxy = 0.05 * report.perturbative.weak_pair_mp2_energy_abs_sum_eh;
  double proxy = std::max(perturbative_proxy, weak_pair_proxy);
  if (report.enlarged_space.evaluated) {
    proxy = std::max(proxy, report.enlarged_space.abs_delta_total_energy_eh);
  }
  report.composite_energy_error_proxy_eh = proxy;

  // Attribute dominant error channel for diagnostic clarity and adaptive targeting.
  if (current_profile == LocalCcThresholdProfile::Canonical || proxy <= 1.0e-11) {
    report.dominant_channel = LocalCcErrorChannel::Converged;
  } else if (report.enlarged_space.evaluated &&
             std::abs(report.enlarged_space.delta_triples_energy_eh) >
                 std::abs(report.enlarged_space.delta_ccsd_energy_eh) &&
             report.occupation.total_discarded_tno_weight > 0.0) {
    report.dominant_channel = LocalCcErrorChannel::TnoTriples;
  } else if (weak_pair_proxy >= perturbative_proxy && weak_pair_proxy > 0.0) {
    report.dominant_channel = LocalCcErrorChannel::PairScreening;
  } else if (report.occupation.total_discarded_pao_weight >
             10.0 * report.occupation.total_discarded_pno_weight) {
    report.dominant_channel = LocalCcErrorChannel::PaoDomain;
  } else {
    report.dominant_channel = LocalCcErrorChannel::PnoTruncation;
  }

  return report;
}

AdaptiveLocalCcResult compute_adaptive_sparse_dlpno(const core::System& obs_system,
                                                    const core::System& df_aux_system,
                                                    const AdaptiveLocalCcOptions& options) {
  if (!std::isfinite(options.target_energy_error_eh) || options.target_energy_error_eh <= 0.0)
    throw std::invalid_argument("target_energy_error_eh must be finite and positive");
  if (!std::isfinite(options.target_force_error_eh_per_bohr) ||
      options.target_force_error_eh_per_bohr < 0.0)
    throw std::invalid_argument("target_force_error_eh_per_bohr must be finite and nonnegative");
  if (options.target_force_error_eh_per_bohr > 0.0 && !options.base_options.compute_forces)
    throw std::invalid_argument(
        "target_force_error_eh_per_bohr > 0 requires base_options.compute_forces == true");
  if (options.max_refinement_steps == 0)
    throw std::invalid_argument("max_refinement_steps must be at least 1");
  if (options.base_options.hard_spatial_domain && options.base_options.compute_forces)
    throw std::invalid_argument("hard_spatial_domain cannot be combined with compute_forces");

  AdaptiveLocalCcResult out{};
  LocalCcThresholdProfile active_profile = options.initial_profile;

  auto run_profile = [&](LocalCcThresholdProfile profile, bool use_base_thresholds) {
    SparseDlpnoOptions step_opts = options.base_options;
    if (!use_base_thresholds) apply_local_cc_profile(step_opts, profile);
    step_opts.export_pair_diagnostics = true;
    return compute_sparse_dlpno_cpu(obs_system, df_aux_system, step_opts);
  };

  SparseDlpnoResult current = run_profile(active_profile, options.start_from_base_thresholds);
  double cumulative_sec = current.timing.total_sec;

  // Record initial evaluation (step 0) with Estimators 1 & 2; Estimator 3 is attached as soon as
  // a tighter step is evaluated or when Canonical is already active.
  {
    AdaptiveRefinementStep step0{};
    step0.step_index = 0;
    step0.profile = active_profile;
    step0.total_energy_eh = current.total_energy;
    step0.total_corr_energy_eh = current.total_corr_energy;
    step0.error_report = estimate_discarded_space_error(
        current, active_profile, nullptr, active_profile, options.degeneracy_relative_tol);
    step0.work_stats = current.stats;
    step0.wall_seconds = current.timing.total_sec;
    step0.cumulative_wall_seconds = cumulative_sec;
    step0.marginal_wall_seconds = current.timing.total_sec;
    step0.target_satisfied = (active_profile == LocalCcThresholdProfile::Canonical);
    out.steps.push_back(std::move(step0));
  }

  if (active_profile == LocalCcThresholdProfile::Canonical) {
    out.final_result = std::move(current);
    out.final_profile = active_profile;
    out.stop_reason = AdaptiveLocalCcStopReason::CanonicalReached;
    out.target_met = true;
    out.cumulative_wall_seconds = cumulative_sec;
    return out;
  }

  // Progressive refinement loop: each iteration evaluates the next tighter profile on the same
  // Hamiltonian, updates the preceding step's Estimator 3 (enlarged-space coupled delta), and
  // stops as soon as the enlarged-space energy & force deltas satisfy the user's target.
  for (std::size_t step_idx = 1; step_idx < options.max_refinement_steps; ++step_idx) {
    const LocalCcThresholdProfile candidate_profile =
        next_profile(active_profile, options.allow_canonical_fallback);
    if (candidate_profile == active_profile) {
      out.final_result = std::move(current);
      out.final_profile = active_profile;
      out.stop_reason = AdaptiveLocalCcStopReason::MaxStepsReached;
      out.target_met = out.steps.back().target_satisfied;
      out.cumulative_wall_seconds = cumulative_sec;
      return out;
    }

    SparseDlpnoResult refined{};
    try {
      refined = run_profile(candidate_profile, /*use_base_thresholds=*/false);
    } catch (const std::bad_alloc&) {
      // Explicit memory budget exhaustion: retain the last converged bounded-memory result.
      out.final_result = std::move(current);
      out.final_profile = active_profile;
      out.stop_reason = AdaptiveLocalCcStopReason::BudgetExhausted;
      out.target_met = false;
      out.cumulative_wall_seconds = cumulative_sec;
      return out;
    } catch (const std::runtime_error& err) {
      const std::string msg = err.what();
      if (msg.find("memory_budget") != std::string::npos ||
          msg.find("budget") != std::string::npos) {
        out.final_result = std::move(current);
        out.final_profile = active_profile;
        out.stop_reason = AdaptiveLocalCcStopReason::BudgetExhausted;
        out.target_met = false;
        out.cumulative_wall_seconds = cumulative_sec;
        return out;
      }
      throw;
    }

    cumulative_sec += refined.timing.total_sec;

    // Retroactively attach Estimator 3 (enlarged-space delta) to the previous step and evaluate
    // whether the previous-to-refined transition already satisfies the requested tolerance.
    auto& prev_step = out.steps.back();
    prev_step.error_report = estimate_discarded_space_error(
        current, active_profile, &refined, candidate_profile, options.degeneracy_relative_tol);
    prev_step.target_satisfied = satisfies_targets(prev_step.error_report, options);

    const double recovered_eh = std::abs(refined.total_energy - current.total_energy);
    AdaptiveRefinementStep next_step{};
    next_step.step_index = step_idx;
    next_step.profile = candidate_profile;
    next_step.total_energy_eh = refined.total_energy;
    next_step.total_corr_energy_eh = refined.total_corr_energy;
    next_step.error_report = estimate_discarded_space_error(
        refined, candidate_profile, nullptr, candidate_profile, options.degeneracy_relative_tol);
    // Carry the observed coupled convergence delta from the just-completed transition onto the
    // refined step so callers inspecting the final step see both local diagnostics and transition
    // convergence without mislabeling it as an unmeasured enlarged space.
    next_step.error_report.enlarged_space = prev_step.error_report.enlarged_space;
    next_step.work_stats = refined.stats;
    next_step.wall_seconds = refined.timing.total_sec;
    next_step.cumulative_wall_seconds = cumulative_sec;
    next_step.marginal_wall_seconds = refined.timing.total_sec;
    next_step.energy_recovered_eh = recovered_eh;
    next_step.marginal_seconds_per_mha =
        recovered_eh > 1.0e-12 ? refined.timing.total_sec / (recovered_eh * 1000.0) : 0.0;

    // The refined result is strictly tighter than `current`; if the transition delta AND the
    // refined step's own perturbative error proxy both lie within the target, stop and return
    // `refined` (giving the caller the strictly better result already paid for).
    const bool refined_ok =
        prev_step.target_satisfied &&
        next_step.error_report.composite_energy_error_proxy_eh <= options.target_energy_error_eh;
    next_step.target_satisfied =
        refined_ok || (candidate_profile == LocalCcThresholdProfile::Canonical);
    out.steps.push_back(std::move(next_step));

    current = std::move(refined);
    active_profile = candidate_profile;

    if (refined_ok) {
      out.final_result = std::move(current);
      out.final_profile = active_profile;
      out.stop_reason = AdaptiveLocalCcStopReason::TargetMet;
      out.target_met = true;
      out.cumulative_wall_seconds = cumulative_sec;
      return out;
    }
    if (active_profile == LocalCcThresholdProfile::Canonical) {
      out.final_result = std::move(current);
      out.final_profile = active_profile;
      out.stop_reason = AdaptiveLocalCcStopReason::CanonicalReached;
      out.target_met = true;
      out.cumulative_wall_seconds = cumulative_sec;
      return out;
    }
  }

  out.final_result = std::move(current);
  out.final_profile = active_profile;
  out.stop_reason = AdaptiveLocalCcStopReason::MaxStepsReached;
  out.target_met = out.steps.back().target_satisfied;
  out.cumulative_wall_seconds = cumulative_sec;
  return out;
}

}  // namespace generativeqc::local_cc
