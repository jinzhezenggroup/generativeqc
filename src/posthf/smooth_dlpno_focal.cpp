#include "posthf/smooth_dlpno_focal.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "posthf/f12_corrections.hpp"
#include "posthf/f12_molecular.hpp"
#include "posthf/f12_runtime.hpp"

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

void validate_slot(const core::System& ref, const SmoothDlpnoFocalSlot& slot, const char* label) {
  validate_same_geometry(ref, slot.obs_system, label);
  validate_same_geometry(ref, slot.df_aux_system, label);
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

std::pair<double, double> exp_cbs_weights(int n_lo, int n_hi, double alpha) {
  if (n_hi <= n_lo || !std::isfinite(alpha) || alpha <= 0.0) {
    throw std::invalid_argument("SmoothDlpnoFocal invalid exponential CBS cardinals or alpha");
  }
  const double e_lo = std::exp(-alpha * static_cast<double>(n_lo));
  const double e_hi = std::exp(-alpha * static_cast<double>(n_hi));
  const double denom = e_lo - e_hi;
  // E_CBS = (e_lo * E_hi - e_hi * E_lo) / (e_lo - e_hi)
  return {-e_hi / denom, e_lo / denom};
}

std::pair<double, double> power_cbs_weights(int n_lo, int n_hi, double p) {
  if (n_hi <= n_lo || !std::isfinite(p) || p <= 0.0) {
    throw std::invalid_argument("SmoothDlpnoFocal invalid power-law CBS cardinals or exponent");
  }
  const double a_lo = std::pow(static_cast<double>(n_lo), p);
  const double a_hi = std::pow(static_cast<double>(n_hi), p);
  const double denom = a_hi - a_lo;
  // E_CBS = (n_hi^p * E_hi - n_lo^p * E_lo) / (n_hi^p - n_lo^p)
  return {-a_lo / denom, a_hi / denom};
}

struct SlotEval {
  double hf_cabs_e{0.0};
  double mp2_local_e{0.0};
  double f12_inc_e{0.0};
  double mp2_f12_e{0.0};
  double cc_inc_e{0.0};
  double triples_e{0.0};
  double tplus_scale{1.0};
  double tplus_c_mp2{0.0};
  double tplus_c_f12{0.0};
  double tplus_c_t{0.0};
  std::vector<double> hf_cabs_f;
  std::vector<double> mp2_local_f;
  std::vector<double> f12_inc_f;
  std::vector<double> mp2_f12_f;
  std::vector<double> cc_inc_f;
  std::vector<double> triples_f;
  bool used_f12{false};
  std::size_t work{0};
};

SlotEval eval_slot(const SmoothDlpnoFocalSlot& slot, const SmoothDlpnoFocalRequest& req,
                   bool run_ccsd, SmoothFocalTriplesModel t_model, bool use_uhf,
                   bool compute_forces) {
  const std::size_t ncoord = slot.obs_system.atoms.size() * 3;
  SlotEval out{};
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

  if (use_uhf) {
    if (req.enable_f12 && slot.cabs_system.has_value()) {
      throw std::invalid_argument(
          "SmoothDlpnoFocal open-shell UHF F12/CABS is not enabled; omit cabs_system or set "
          "enable_f12=false on UHF slots");
    }
    if (want_tplus) {
      throw std::invalid_argument(
          "SmoothDlpnoFocal local (T+) requires an F12/CABS slot with matched MP2-F12/MP2 ratio");
    }
    SmoothUhfDlpnoOptions uopts = req.uhf_options;
    uopts.include_ccsd = run_ccsd;
    uopts.triples_model = run_ccsd ? t_parent : SmoothTriplesModel::None;
    uopts.compute_forces = compute_forces;
    uopts.metric_relative_threshold = req.metric_relative_threshold;
    uopts.linalg_plan = req.linalg_plan;

    const auto ur = compute_smooth_uhf_dlpno_cpu(slot.obs_system, slot.df_aux_system, uopts);
    out.hf_cabs_e = ur.hf_energy;
    out.mp2_local_e = ur.mp2_corr_energy;
    out.mp2_f12_e = ur.mp2_corr_energy;
    out.cc_inc_e = ur.local_cc_increment_energy;
    out.triples_e = ur.triples_energy;
    out.work += ur.contraction_work;
    if (compute_forces) {
      out.hf_cabs_f = ur.hf_forces;
      out.mp2_local_f = ur.mp2_forces;
      out.mp2_f12_f = ur.mp2_forces;
      out.cc_inc_f = ur.cc_increment_forces;
      out.triples_f = ur.triples_forces;
    }
    return out;
  }

  // Closed-shell RHF slot: optional matched CABS singles + F12/3C(FIX) on the identical
  // determinant!
  const bool do_f12 = req.enable_f12 && slot.cabs_system.has_value();
  if (want_tplus && !do_f12) {
    throw std::invalid_argument(
        "SmoothDlpnoFocal local (T+) requires enable_f12=true and cabs_system on the CC slot");
  }
  out.used_f12 = do_f12;

  double cabs_e = 0.0;
  std::vector<double> cabs_f(ncoord, 0.0);
  if (do_f12) {
    f12::MolecularDfMp2F12Options f12_opts{};
    f12_opts.slater_beta = slot.slater_beta;
    f12_opts.metric_relative_threshold = req.metric_relative_threshold;
    f12_opts.cabs_eigenvalue_threshold = req.cabs_eigenvalue_threshold;
    f12_opts.compute_forces = compute_forces;
    f12_opts.df_jk_aux_system =
        slot.df_jk_aux_system.has_value() ? &(*slot.df_jk_aux_system) : nullptr;
    f12_opts.linalg_plan = req.linalg_plan;
    const auto fr = f12::compute_molecular_df_mp2_f12_cpu(slot.obs_system, *slot.cabs_system,
                                                          slot.df_aux_system, f12_opts);
    cabs_e = fr.cabs_singles_energy;
    out.f12_inc_e = fr.f12_correction_energy;
    out.work += fr.contraction_work;
    if (compute_forces) {
      cabs_f = fr.cabs_singles_forces;
      out.f12_inc_f = fr.f12_correction_forces;
    }
  }

  if (!run_ccsd) {
    SmoothSpatialDlpnoOptions sp_opts = req.rhf_options.spatial_cc_options;
    sp_opts.include_ccsd = false;
    sp_opts.ccsd_options.compute_forces = compute_forces;
    sp_opts.ccsd_options.metric_relative_threshold = req.metric_relative_threshold;
    sp_opts.ccsd_options.linalg_plan = req.linalg_plan;
    const auto sr = compute_smooth_spatial_dlpno_cpu(slot.obs_system, slot.df_aux_system, sp_opts);
    out.hf_cabs_e = sr.hf_energy + cabs_e;
    out.mp2_local_e = sr.mp2_corr_energy;
    out.mp2_f12_e = sr.mp2_corr_energy + out.f12_inc_e;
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
  topts.spatial_cc_options.ccsd_options.compute_forces = compute_forces;
  topts.spatial_cc_options.ccsd_options.metric_relative_threshold = req.metric_relative_threshold;
  topts.spatial_cc_options.ccsd_options.linalg_plan = req.linalg_plan;

  const auto tr = compute_smooth_local_triples_cpu(slot.obs_system, slot.df_aux_system, topts);
  out.hf_cabs_e = tr.hf_energy + cabs_e;
  out.mp2_local_e = tr.mp2_corr_energy;
  out.mp2_f12_e = tr.mp2_corr_energy + out.f12_inc_e;
  out.cc_inc_e = tr.local_cc_increment_energy;
  out.triples_e = tr.triples_energy;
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

  // Exact Kállay (T+) scaling built on the matched local MP2, F12 increment, and local (T0)/(T1)
  // via build-time AOT f12::evaluate_tplus_cpu with exact chain-rule force cotangents!
  if (want_tplus) {
    const std::array<double, 1> mp2_arr = {out.mp2_local_e};
    const std::array<double, 1> f12_arr = {out.f12_inc_e};
    const std::array<double, 1> tri_arr = {tr.triples_energy};
    const auto tp = f12::evaluate_tplus_cpu(mp2_arr, f12_arr, tri_arr, {},
                                            /*compute_cotangents=*/compute_forces);
    out.triples_e = tp.energy;
    out.tplus_scale = (out.mp2_local_e + out.f12_inc_e) / out.mp2_local_e;
    out.work += tp.contraction_work;
    if (compute_forces) {
      out.tplus_c_mp2 = tp.mp2_cotangent[0];
      out.tplus_c_f12 = tp.f12_cotangent[0];
      out.tplus_c_t = tp.triples_cotangent[0];
      for (std::size_t c = 0; c < ncoord; ++c) {
        out.triples_f[c] = out.tplus_c_mp2 * out.mp2_local_f[c] +
                           out.tplus_c_f12 * out.f12_inc_f[c] +
                           out.tplus_c_t * tr.triples_forces[c];
      }
    }
  }
  return out;
}

}  // namespace

SmoothDlpnoFocalResult execute_smooth_dlpno_focal_cpu(const SmoothDlpnoFocalRequest& request) {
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
  if (request.delta_cv_slot.has_value()) {
    validate_same_geometry(ref_sys, request.delta_cv_slot->obs_system, "delta_cv_slot.obs");
    validate_same_geometry(ref_sys, request.delta_cv_slot->df_aux_system, "delta_cv_slot.aux");
  }
  if (request.delta_sr_slot.has_value()) {
    validate_same_geometry(ref_sys, request.delta_sr_slot->obs_system, "delta_sr_slot.obs");
    validate_same_geometry(ref_sys, request.delta_sr_slot->df_aux_system, "delta_sr_slot.aux");
  }

  const bool use_uhf = request.force_uhf || (ref_sys.multiplicity != 1);
  const bool do_forces = request.compute_forces;
  const std::size_t ncoord = ref_sys.atoms.size() * 3;

  SmoothDlpnoFocalResult res{};
  res.provenance.is_open_shell_uhf = use_uhf;
  res.provenance.triples_model = request.triples_model;
  res.provenance.triples_parent_model = parent_triples_model(request.triples_model);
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

  auto push_comp = [&](std::string name, double weight, double energy,
                       const std::vector<double>& forces, double& bucket_e,
                       std::vector<double>& bucket_f) {
    bucket_e += weight * energy;
    if (do_forces) {
      for (std::size_t c = 0; c < ncoord; ++c) bucket_f[c] += weight * forces[c];
    }
    res.components.push_back(SmoothDlpnoFocalComponent{std::move(name), weight, energy,
                                                       do_forces ? forces : std::vector<double>{}});
  };

  const bool cc_on_primary = !request.ccsd_slot.has_value();

  // 1. Primary (and optional high-cardinal CBS) HF[+CABS] + local MP2[-F12] evaluation!
  const auto prim = eval_slot(request.primary_slot, request,
                              /*run_ccsd=*/request.include_ccsd && cc_on_primary,
                              cc_on_primary ? request.triples_model : SmoothFocalTriplesModel::None,
                              use_uhf, do_forces);
  res.provenance.f12_active = prim.used_f12;
  res.provenance.contraction_work += prim.work;

  if (request.high_cardinal_slot.has_value()) {
    res.provenance.cbs_hf_mp2_active = true;
    const auto [w_hf_lo, w_hf_hi] = exp_cbs_weights(
        request.primary_slot.cardinal, request.high_cardinal_slot->cardinal, request.hf_cbs_alpha);
    const auto [w_mp2_lo, w_mp2_hi] =
        power_cbs_weights(request.primary_slot.cardinal, request.high_cardinal_slot->cardinal,
                          request.corr_cbs_exponent);
    const auto hi = eval_slot(*request.high_cardinal_slot, request, /*run_ccsd=*/false,
                              SmoothFocalTriplesModel::None, use_uhf, do_forces);
    res.provenance.f12_active = res.provenance.f12_active || hi.used_f12;
    res.provenance.contraction_work += hi.work;

    push_comp("hf_cabs_low", w_hf_lo, prim.hf_cabs_e, prim.hf_cabs_f, res.hf_cabs_energy,
              res.hf_cabs_forces);
    push_comp("hf_cabs_high", w_hf_hi, hi.hf_cabs_e, hi.hf_cabs_f, res.hf_cabs_energy,
              res.hf_cabs_forces);
    push_comp("local_mp2_f12_low", w_mp2_lo, prim.mp2_f12_e, prim.mp2_f12_f,
              res.local_mp2_f12_energy, res.local_mp2_f12_forces);
    push_comp("local_mp2_f12_high", w_mp2_hi, hi.mp2_f12_e, hi.mp2_f12_f, res.local_mp2_f12_energy,
              res.local_mp2_f12_forces);
  } else {
    push_comp("hf_cabs", 1.0, prim.hf_cabs_e, prim.hf_cabs_f, res.hf_cabs_energy,
              res.hf_cabs_forces);
    push_comp("local_mp2_f12", 1.0, prim.mp2_f12_e, prim.mp2_f12_f, res.local_mp2_f12_energy,
              res.local_mp2_f12_forces);
  }

  // 2. Local CCSD increment and local triples / (T+) (single-cardinal or two-point CBS)!
  if (request.include_ccsd) {
    const SlotEval cc_lo = cc_on_primary ? prim
                                         : eval_slot(*request.ccsd_slot, request, /*run_ccsd=*/true,
                                                     request.triples_model, use_uhf, do_forces);
    if (!cc_on_primary) {
      res.provenance.f12_active = res.provenance.f12_active || cc_lo.used_f12;
      res.provenance.contraction_work += cc_lo.work;
    }
    res.provenance.tplus_scale_factor = cc_lo.tplus_scale;
    res.provenance.tplus_cotangent_mp2 = cc_lo.tplus_c_mp2;
    res.provenance.tplus_cotangent_f12 = cc_lo.tplus_c_f12;
    res.provenance.tplus_cotangent_triples = cc_lo.tplus_c_t;

    if (request.high_ccsd_slot.has_value()) {
      res.provenance.cbs_ccsd_active = true;
      const int n_lo = cc_on_primary ? request.primary_slot.cardinal : request.ccsd_slot->cardinal;
      const auto [w_cc_lo, w_cc_hi] =
          power_cbs_weights(n_lo, request.high_ccsd_slot->cardinal, request.corr_cbs_exponent);
      const auto cc_hi = eval_slot(*request.high_ccsd_slot, request, /*run_ccsd=*/true,
                                   request.triples_model, use_uhf, do_forces);
      res.provenance.contraction_work += cc_hi.work;
      push_comp("local_cc_increment_low", w_cc_lo, cc_lo.cc_inc_e, cc_lo.cc_inc_f,
                res.local_cc_increment_energy, res.local_cc_increment_forces);
      push_comp("local_cc_increment_high", w_cc_hi, cc_hi.cc_inc_e, cc_hi.cc_inc_f,
                res.local_cc_increment_energy, res.local_cc_increment_forces);
      if (request.triples_model != SmoothFocalTriplesModel::None) {
        push_comp("local_triples_low", w_cc_lo, cc_lo.triples_e, cc_lo.triples_f,
                  res.local_triples_energy, res.local_triples_forces);
        push_comp("local_triples_high", w_cc_hi, cc_hi.triples_e, cc_hi.triples_f,
                  res.local_triples_energy, res.local_triples_forces);
      }
    } else {
      push_comp("local_cc_increment", 1.0, cc_lo.cc_inc_e, cc_lo.cc_inc_f,
                res.local_cc_increment_energy, res.local_cc_increment_forces);
      if (request.triples_model != SmoothFocalTriplesModel::None) {
        push_comp("local_triples", 1.0, cc_lo.triples_e, cc_lo.triples_f, res.local_triples_energy,
                  res.local_triples_forces);
      }
    }
  }

  // 3. Optional additive ΔCV correction (RHF native #3205 OR UHF same-determinant DF-UMP2 ΔCV!).
  if (request.delta_cv_slot.has_value()) {
    const auto& cv_slot = *request.delta_cv_slot;
    if (!use_uhf) {
      f12::F12CorrectionOptions cv_opts = cv_slot.options;
      cv_opts.compute_forces = do_forces;
      cv_opts.metric_relative_threshold = request.metric_relative_threshold;
      cv_opts.linalg_plan = request.linalg_plan;
      const auto cv =
          f12::compute_delta_cv_df_mp2_cpu(cv_slot.obs_system, cv_slot.df_aux_system, cv_opts);
      push_comp("delta_cv", 1.0, cv.delta_cv_energy, cv.delta_cv_forces, res.delta_cv_energy,
                res.delta_cv_forces);
    } else {
      // Exact same-determinant open-shell UHF ΔCV = E_UMP2(n_frozen_cv) - E_UMP2(n_frozen_val)!
      SmoothUhfDlpnoOptions u_cv{};
      u_cv.mode = SmoothPnoMode::FullCanonical;
      u_cv.localize_occupied = false;
      u_cv.include_ccsd = false;
      u_cv.compute_forces = do_forces;
      u_cv.metric_relative_threshold = request.metric_relative_threshold;
      u_cv.linalg_plan = request.linalg_plan;
      u_cv.n_frozen_core = cv_slot.options.n_frozen_cv;
      const auto r_cv =
          compute_smooth_uhf_dlpno_cpu(cv_slot.obs_system, cv_slot.df_aux_system, u_cv);
      u_cv.n_frozen_core = cv_slot.options.n_frozen_valence;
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
      push_comp("delta_cv_uhf", 1.0, e_dcv, f_dcv, res.delta_cv_energy, res.delta_cv_forces);
    }
  }

  // 4. Optional additive ΔSR (spin-free X2C-1e / DLU-X2C-1e scalar-relativistic) correction!
  if (request.delta_sr_slot.has_value()) {
    if (use_uhf) {
      throw std::invalid_argument(
          "SmoothDlpnoFocal additive X2C ΔSR is currently supported for closed-shell RHF slots "
          "(heavy-atom open-shell scalar relativity is provided by small-core MDF ECPs)");
    }
    const auto& sr_slot = *request.delta_sr_slot;
    f12::F12CorrectionOptions sr_opts = sr_slot.options;
    sr_opts.compute_forces = do_forces;
    sr_opts.metric_relative_threshold = request.metric_relative_threshold;
    sr_opts.linalg_plan = request.linalg_plan;
    const auto sr =
        f12::compute_delta_sr_df_mp2_cpu(sr_slot.obs_system, sr_slot.df_aux_system, sr_opts);
    push_comp("delta_sr", 1.0, sr.delta_sr_total_energy, sr.delta_sr_total_forces,
              res.delta_sr_energy, res.delta_sr_forces);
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
  const auto combined = f12::combine_focal_components_cpu(
      weights, energies, comp_forces, do_forces ? ncoord : 1, request.linalg_plan);
  res.total_energy = combined.total_energy;
  res.provenance.contraction_work += combined.contraction_work;
  if (do_forces) {
    res.total_forces = combined.total_force;
  }
  return res;
}

SmoothDlpnoFocalResult execute_smooth_dlpno_focal_energy_cpu(
    const SmoothDlpnoFocalRequest& request) {
  SmoothDlpnoFocalRequest energy_req = request;
  energy_req.compute_forces = false;
  return execute_smooth_dlpno_focal_cpu(energy_req);
}

}  // namespace generativeqc::local_cc
