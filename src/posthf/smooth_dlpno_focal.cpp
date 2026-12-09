#include "posthf/smooth_dlpno_focal.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "integrals/s_integrals.hpp"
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
  if (n_lo <= 0 || n_hi <= n_lo || !std::isfinite(alpha) || alpha <= 0.0) {
    throw std::invalid_argument("SmoothDlpnoFocal invalid exponential CBS cardinals or alpha");
  }
  // Cancellation- and underflow-free two-point exponential CBS weights:
  //   E_CBS = (E_hi - exp(-alpha * (n_hi - n_lo)) * E_lo) / (1 - exp(-alpha * (n_hi - n_lo))).
  const double x = alpha * static_cast<double>(n_hi - n_lo);
  const double denom = -std::expm1(-x);
  if (!std::isfinite(denom) || denom <= 0.0) {
    throw std::invalid_argument("SmoothDlpnoFocal exponential CBS weights are non-finite");
  }
  const double w_hi = 1.0 / denom;
  const double w_lo = 1.0 - w_hi;
  if (!std::isfinite(w_lo) || !std::isfinite(w_hi)) {
    throw std::invalid_argument("SmoothDlpnoFocal exponential CBS weights overflowed");
  }
  return {w_lo, w_hi};
}

std::pair<double, double> power_cbs_weights(int n_lo, int n_hi, double p) {
  if (n_lo <= 0 || n_hi <= n_lo || !std::isfinite(p) || p <= 0.0) {
    throw std::invalid_argument("SmoothDlpnoFocal invalid power-law CBS cardinals or exponent");
  }
  // Overflow- and cancellation-free two-point power-law CBS weights:
  //   E_CBS = (E_hi - (n_lo / n_hi)^p * E_lo) / (1 - (n_lo / n_hi)^p).
  const double log_ratio = p * std::log(static_cast<double>(n_lo) / static_cast<double>(n_hi));
  const double denom = -std::expm1(log_ratio);
  if (!std::isfinite(denom) || denom <= 0.0) {
    throw std::invalid_argument("SmoothDlpnoFocal power-law CBS weights are non-finite");
  }
  const double w_hi = 1.0 / denom;
  const double w_lo = 1.0 - w_hi;
  if (!std::isfinite(w_lo) || !std::isfinite(w_hi)) {
    throw std::invalid_argument("SmoothDlpnoFocal power-law CBS weights overflowed");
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
  double hf_energy{0.0};
  double hf_cabs_e{0.0};
  double mp2_local_e{0.0};
  double f12_inc_e{0.0};
  double mp2_f12_e{0.0};
  double cc_inc_e{0.0};
  double triples_e{0.0};
  double tplus_scale{1.0};
  std::vector<double> tplus_orbital_scales;
  double tplus_c_mp2{0.0};
  double tplus_c_f12{0.0};
  double tplus_c_t{0.0};
  std::size_t n_occ{0};
  std::size_t n_occ_beta{0};
  std::size_t n_obs_ao{0};
  std::size_t cabs_rank{0};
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
  std::string solver_identity;
  std::string backend_name{"cpu"};
  std::size_t work{0};
};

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
                   bool compute_forces, bool contribute_f12_energy,
                   SlotSeedPolicy seed_policy = SlotSeedPolicy::InheritCaller,
                   const std::vector<double>* warm_density = nullptr) {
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
    if (want_tplus) {
      throw std::invalid_argument(
          "SmoothDlpnoFocal open-shell local (T+) requires localized per-orbital UHF-F12 "
          "decomposition, which is not yet supported");
    }
    const bool f12_available = req.enable_f12 && slot.cabs_system.has_value();
    const bool do_f12 = f12_available && contribute_f12_energy;
    if (do_f12 && req.uhf_options.n_frozen_core != 0) {
      throw std::invalid_argument(
          "SmoothDlpnoFocal open-shell UHF F12/CABS requires n_frozen_core == 0");
    }
    if (slot.df_jk_aux_system.has_value()) {
      throw std::invalid_argument(
          "SmoothDlpnoFocal open-shell Smooth slots require a shared DF auxiliary basis; "
          "separate df_jk_aux_system is not supported");
    }
    out.used_f12 = do_f12;

    SmoothUhfDlpnoOptions uopts = req.uhf_options;
    if (seed_policy == SlotSeedPolicy::ForceCold &&
        !same_obs_basis(req.primary_slot.obs_system, slot.obs_system)) {
      uopts.initial_density_alpha.clear();
      uopts.initial_density_beta.clear();
    }
    uopts.include_ccsd = run_ccsd;
    uopts.triples_model = run_ccsd ? t_parent : SmoothTriplesModel::None;
    uopts.compute_forces = compute_forces;
    uopts.metric_relative_threshold = req.metric_relative_threshold;
    uopts.linalg_plan = req.linalg_plan;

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
      f12_opts.linalg_plan = req.linalg_plan;
      const auto fr = f12::compute_molecular_df_mp2_f12_cpu(slot.obs_system, *slot.cabs_system,
                                                            slot.df_aux_system, f12_opts);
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

  // Closed-shell RHF Pair-Local MP2-F12/3C(FIX) + Local CCSD-F12b route (#3605 §6.6-§6.7):
  // computes true pair-local 3C(FIX) and matched E_local_CCSD-F12b(B_CC) -
  // E_matched_local_MP2-F12(B_CC) on the identical determinant, supporting distinct JK/correlation
  // auxiliary fits.
  if (!use_uhf && req.use_pair_local_f12) {
    const bool f12_available = req.enable_f12 && slot.cabs_system.has_value();
    if (want_tplus && !f12_available) {
      throw std::invalid_argument(
          "SmoothDlpnoFocal pair-local (T+) requires enable_f12=true and cabs_system on CC slot");
    }
    const core::System& cabs_ref =
        slot.cabs_system.has_value() ? *slot.cabs_system : slot.obs_system;
    const auto& sp = req.rhf_options.spatial_cc_options;
    const auto& cc = sp.ccsd_options;
    SmoothPairLocalF12Options lopts{};
    if (slot.df_jk_aux_system.has_value()) {
      lopts.df_jk_aux_system = &(*slot.df_jk_aux_system);
    }
    lopts.slater_beta = slot.slater_beta;
    lopts.metric_relative_threshold = req.metric_relative_threshold;
    lopts.cabs_eigenvalue_threshold = req.cabs_eigenvalue_threshold;
    lopts.n_frozen_core = cc.n_frozen_core;
    lopts.enable_f12 = f12_available;
    lopts.include_ccsd = run_ccsd;
    lopts.compute_forces = compute_forces;
    lopts.localize_occupied = cc.localize_occupied;
    lopts.enable_pair_screening = sp.enable_pair_screening;
    lopts.pair_lo = sp.pair_lo;
    lopts.pair_hi = sp.pair_hi;
    lopts.enable_local_fitting = sp.enable_local_fitting;
    lopts.fit_lo = sp.fit_lo;
    lopts.fit_hi = sp.fit_hi;
    lopts.fit_gamma = sp.fit_gamma;
    lopts.enable_local_cabs = req.enable_local_cabs;
    lopts.cabs_lo = req.cabs_lo;
    lopts.cabs_hi = req.cabs_hi;
    lopts.enable_pno_filter = (cc.mode == SmoothPnoMode::SmoothQuintic);
    const auto [res_n_lo, res_n_hi] = resolve_smooth_pno_window(cc.preset, cc.n_lo, cc.n_hi);
    lopts.pno_n_lo = res_n_lo;
    lopts.pno_n_hi = res_n_hi;
    lopts.linalg_plan = req.linalg_plan;
    if (seed_policy == SlotSeedPolicy::UseProjected && warm_density != nullptr &&
        !warm_density->empty()) {
      lopts.initial_density = *warm_density;
    } else if (seed_policy == SlotSeedPolicy::InheritCaller && !cc.initial_density.empty()) {
      lopts.initial_density = cc.initial_density;
    }

    const auto lr =
        compute_smooth_pair_local_f12_cpu(slot.obs_system, cabs_ref, slot.df_aux_system, lopts);
    out.used_f12 = lr.f12_active;
    out.used_pair_local_f12 = true;
    out.solver_identity = lr.method_identity;
    out.backend_name = lr.backend_name;
    out.hf_energy = lr.hf_energy;
    out.n_occ = lr.n_occ_full;
    out.n_occ_beta = 0;
    out.n_obs_ao = lr.n_obs_ao;
    out.cabs_rank = lr.n_cabs;
    out.mo_coefficients_obs = lr.mo_coefficients_obs;
    out.hf_cabs_e = lr.hf_energy + lr.cabs_singles_energy;
    out.mp2_local_e = lr.mp2_ordinary_energy;
    out.f12_inc_e = lr.mp2_f12_correction_energy;
    out.mp2_f12_e = lr.local_mp2_f12_energy;
    out.cc_inc_e = lr.delta_local_ccsd_f12b_energy;
    out.work += lr.contraction_work;
    if (compute_forces) {
      for (std::size_t c = 0; c < ncoord; ++c) {
        out.hf_cabs_f[c] = lr.hf_forces[c] + lr.cabs_singles_forces[c];
        out.mp2_local_f[c] = lr.mp2_ordinary_forces[c];
        out.f12_inc_f[c] = lr.mp2_f12_correction_forces[c];
        out.mp2_f12_f[c] = lr.local_mp2_f12_forces[c];
        out.cc_inc_f[c] = lr.delta_local_ccsd_f12b_forces[c];
      }
    }

    // Optional local triples / per-occupied (T+) evaluated on the same determinant.
    if (run_ccsd && t_parent != SmoothTriplesModel::None) {
      if (slot.df_jk_aux_system.has_value()) {
        throw std::invalid_argument(
            "SmoothDlpnoFocal pair-local triples/(T+) currently requires shared JK/corr DF aux");
      }
      SmoothLocalTriplesOptions topts = req.rhf_options;
      topts.model = t_parent;
      topts.spatial_cc_options.include_ccsd = true;
      topts.spatial_cc_options.ccsd_options.compute_forces = compute_forces;
      topts.spatial_cc_options.ccsd_options.metric_relative_threshold =
          req.metric_relative_threshold;
      topts.spatial_cc_options.ccsd_options.linalg_plan = req.linalg_plan;
      if (!lopts.initial_density.empty()) {
        topts.spatial_cc_options.ccsd_options.initial_density = lopts.initial_density;
      }
      if (!want_tplus) {
        const auto tr =
            compute_smooth_local_triples_cpu(slot.obs_system, slot.df_aux_system, topts);
        out.triples_e = tr.triples_energy;
        out.work += tr.contraction_work;
        if (compute_forces) out.triples_f = tr.triples_forces;
      } else {
        // Reuse the tested per-occupied RHF (T+) recipe on the identical determinant.
        SmoothDlpnoFocalRequest hyb_req = req;
        hyb_req.use_pair_local_f12 = false;
        const auto hyb_ev = eval_slot(slot, hyb_req, true, t_model, false, compute_forces, true,
                                      seed_policy, warm_density);
        out.triples_e = hyb_ev.triples_e;
        out.triples_f = hyb_ev.triples_f;
        out.tplus_scale = hyb_ev.tplus_scale;
        out.tplus_orbital_scales = hyb_ev.tplus_orbital_scales;
        out.tplus_c_mp2 = hyb_ev.tplus_c_mp2;
        out.tplus_c_f12 = hyb_ev.tplus_c_f12;
        out.tplus_c_t = hyb_ev.tplus_c_t;
        out.work += hyb_ev.work;
      }
    }
    return out;
  }

  // Closed-shell RHF slot: optional matched CABS singles + F12/3C(FIX) on the identical
  // determinant (same DF auxiliary basis, warm-started from the same SCF density, and verified
  // for same-root HF energy and active occupied subspace agreement). Skip F12 evaluation on
  // dedicated conventional CC slots when neither HF/MP2-F12 nor (T+) uses F12 outputs.
  const bool f12_available = req.enable_f12 && slot.cabs_system.has_value();
  if (want_tplus && !f12_available) {
    throw std::invalid_argument(
        "SmoothDlpnoFocal local (T+) requires enable_f12=true and cabs_system on the CC slot");
  }
  const bool do_f12 = f12_available && (contribute_f12_energy || want_tplus);
  if (slot.df_jk_aux_system.has_value()) {
    throw std::invalid_argument(
        "SmoothDlpnoFocal closed-shell Smooth slots require a shared DF auxiliary basis; "
        "separate df_jk_aux_system is not supported because Smooth spatial RHF uses df_aux_system");
  }
  out.used_f12 = do_f12;

  const std::size_t n_frz = req.rhf_options.spatial_cc_options.ccsd_options.n_frozen_core;
  double cabs_e = 0.0;
  std::vector<double> cabs_f(ncoord, 0.0);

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
        f12_opts.linalg_plan = req.linalg_plan;
        const auto fr = f12::compute_molecular_df_mp2_f12_cpu(slot.obs_system, *slot.cabs_system,
                                                              slot.df_aux_system, f12_opts);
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

  if (!run_ccsd) {
    SmoothSpatialDlpnoOptions sp_opts = req.rhf_options.spatial_cc_options;
    sp_opts.include_ccsd = false;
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
  if (seed_policy == SlotSeedPolicy::UseProjected && warm_density != nullptr &&
      !warm_density->empty()) {
    topts.spatial_cc_options.ccsd_options.initial_density = *warm_density;
  } else if (seed_policy == SlotSeedPolicy::ForceCold) {
    topts.spatial_cc_options.ccsd_options.initial_density.clear();
  }

  if (!want_tplus) {
    const auto tr = compute_smooth_local_triples_cpu(slot.obs_system, slot.df_aux_system, topts);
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
  // using build-time AOT f12::evaluate_tplus_cpu with structural-zero packing and exact relaxed
  // force pullbacks through local triples, CCSD Lambda, local MP2, localized F12, CPL, and CPHF.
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
      use_uhf ? request.uhf_options.n_frozen_core
              : request.rhf_options.spatial_cc_options.ccsd_options.n_frozen_core;
  if (request.delta_cv_slot.has_value() &&
      request.delta_cv_slot->options.n_frozen_valence != main_n_frozen_core) {
    throw std::invalid_argument("SmoothDlpnoFocal delta_cv_slot.options.n_frozen_valence (" +
                                std::to_string(request.delta_cv_slot->options.n_frozen_valence) +
                                ") must match primary frozen-core count (" +
                                std::to_string(main_n_frozen_core) +
                                ") to prevent core-valence double counting");
  }

  SmoothDlpnoFocalResult res{};
  res.provenance.is_open_shell_uhf = use_uhf;
  res.provenance.n_frozen_core = main_n_frozen_core;
  res.provenance.triples_model = request.triples_model;
  res.provenance.triples_parent_model = parent_triples_model(request.triples_model);
  auto record_slot_prov = [&](const SlotEval& ev) {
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

  // Validate CBS extrapolation parameters up front before launching slot calculations.
  double w_hf_lo = 1.0, w_hf_hi = 0.0, w_mp2_lo = 1.0, w_mp2_hi = 0.0;
  if (request.high_cardinal_slot.has_value()) {
    std::tie(w_hf_lo, w_hf_hi) = exp_cbs_weights(
        request.primary_slot.cardinal, request.high_cardinal_slot->cardinal, request.hf_cbs_alpha);
    std::tie(w_mp2_lo, w_mp2_hi) =
        power_cbs_weights(request.primary_slot.cardinal, request.high_cardinal_slot->cardinal,
                          request.corr_cbs_exponent);
  }
  double w_cc_lo = 1.0, w_cc_hi = 0.0;
  if (request.include_ccsd && request.high_ccsd_slot.has_value()) {
    const int n_lo_cc = cc_on_primary ? request.primary_slot.cardinal : request.ccsd_slot->cardinal;
    std::tie(w_cc_lo, w_cc_hi) =
        power_cbs_weights(n_lo_cc, request.high_ccsd_slot->cardinal, request.corr_cbs_exponent);
  }

  auto push_continuity_state = [&](const std::string& slot_name, const SlotEval& ev) {
    res.slot_continuity_states.push_back(f12::F12FocalSlotContinuityState{
        slot_name, ev.n_occ, ev.n_occ_beta, ev.cabs_rank, ev.n_obs_ao, ev.mo_coefficients_obs,
        ev.mo_coefficients_obs_beta});
  };

  // 1. Primary (and optional high-cardinal CBS) HF[+CABS] + local MP2[-F12] evaluation!
  const auto prim = eval_slot(request.primary_slot, request,
                              /*run_ccsd=*/request.include_ccsd && cc_on_primary,
                              cc_on_primary ? request.triples_model : SmoothFocalTriplesModel::None,
                              use_uhf, do_forces, /*contribute_f12_energy=*/true);
  record_slot_prov(prim);
  res.primary_hf_energy = prim.hf_energy;
  push_continuity_state("primary", prim);
  res.provenance.contraction_work += prim.work;

  auto try_warm_density = [&](const core::System& dst_obs) -> std::vector<double> {
    if (use_uhf || !request.cross_basis_warm_start || prim.n_occ == 0 ||
        prim.mo_coefficients_obs.empty()) {
      return {};
    }
    try {
      return f12::project_occupied_subspace_density_cpu(request.primary_slot.obs_system,
                                                        prim.mo_coefficients_obs, prim.n_occ,
                                                        dst_obs, request.linalg_plan)
          .density;
    } catch (const std::exception&) {
      return {};
    }
  };
  auto eval_slot_warm = [&](const SmoothDlpnoFocalSlot& slot, bool run_ccsd,
                            SmoothFocalTriplesModel t_model,
                            bool contribute_f12_energy) -> SlotEval {
    const auto& caller_seed = request.rhf_options.spatial_cc_options.ccsd_options.initial_density;
    // Preserve an explicit caller seed when this secondary slot uses the same OBS basis;
    // otherwise never leak the primary-sized AO density into a different secondary basis.
    if (!use_uhf && !caller_seed.empty() &&
        same_obs_basis(request.primary_slot.obs_system, slot.obs_system)) {
      return eval_slot(slot, request, run_ccsd, t_model, use_uhf, do_forces, contribute_f12_energy,
                       SlotSeedPolicy::InheritCaller, nullptr);
    }
    const auto warm = try_warm_density(slot.obs_system);
    if (warm.empty()) {
      return eval_slot(slot, request, run_ccsd, t_model, use_uhf, do_forces, contribute_f12_energy,
                       SlotSeedPolicy::ForceCold, nullptr);
    }
    try {
      return eval_slot(slot, request, run_ccsd, t_model, use_uhf, do_forces, contribute_f12_energy,
                       SlotSeedPolicy::UseProjected, &warm);
    } catch (const std::runtime_error&) {
      return eval_slot(slot, request, run_ccsd, t_model, use_uhf, do_forces, contribute_f12_energy,
                       SlotSeedPolicy::ForceCold, nullptr);
    }
  };

  if (request.high_cardinal_slot.has_value()) {
    res.provenance.cbs_hf_mp2_active = true;
    const auto hi = eval_slot_warm(*request.high_cardinal_slot, /*run_ccsd=*/false,
                                   SmoothFocalTriplesModel::None, /*contribute_f12_energy=*/true);
    record_slot_prov(hi);
    res.high_cardinal_hf_energy = hi.hf_energy;
    push_continuity_state("high_cardinal", hi);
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
    const SlotEval cc_lo =
        cc_on_primary ? prim
                      : eval_slot_warm(*request.ccsd_slot, /*run_ccsd=*/true, request.triples_model,
                                       /*contribute_f12_energy=*/false);
    if (!cc_on_primary) {
      record_slot_prov(cc_lo);
      push_continuity_state("ccsd", cc_lo);
      res.provenance.contraction_work += cc_lo.work;
    }
    res.provenance.tplus_scale_factor = cc_lo.tplus_scale;
    res.provenance.tplus_orbital_scales = cc_lo.tplus_orbital_scales;
    res.provenance.tplus_cotangent_mp2 = cc_lo.tplus_c_mp2;
    res.provenance.tplus_cotangent_f12 = cc_lo.tplus_c_f12;
    res.provenance.tplus_cotangent_triples = cc_lo.tplus_c_t;

    if (request.high_ccsd_slot.has_value()) {
      res.provenance.cbs_ccsd_active = true;
      const auto cc_hi = eval_slot_warm(*request.high_ccsd_slot, /*run_ccsd=*/true,
                                        request.triples_model, /*contribute_f12_energy=*/false);
      record_slot_prov(cc_hi);
      push_continuity_state("high_ccsd", cc_hi);
      res.provenance.tplus_high_scale_factor = cc_hi.tplus_scale;
      res.provenance.tplus_high_orbital_scales = cc_hi.tplus_orbital_scales;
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
      lcv.metric_relative_threshold = request.metric_relative_threshold;
      lcv.cabs_eigenvalue_threshold = request.cabs_eigenvalue_threshold;
      lcv.localize_occupied = cc.localize_occupied;
      lcv.enable_pair_screening = sp.enable_pair_screening;
      lcv.pair_lo = sp.pair_lo;
      lcv.pair_hi = sp.pair_hi;
      lcv.enable_local_fitting = sp.enable_local_fitting;
      lcv.fit_lo = sp.fit_lo;
      lcv.fit_hi = sp.fit_hi;
      lcv.fit_gamma = sp.fit_gamma;
      lcv.linalg_plan = request.linalg_plan;
      lcv.initial_density = cv_slot.options.initial_density;
      if (lcv.initial_density.empty()) {
        lcv.initial_density = try_warm_density(cv_slot.obs_system);
      }
      lcv.n_frozen_core = cv_slot.options.n_frozen_cv;
      const auto r_cv = compute_smooth_pair_local_f12_cpu(cv_slot.obs_system, cv_slot.obs_system,
                                                          cv_slot.df_aux_system, lcv);
      lcv.n_frozen_core = cv_slot.options.n_frozen_valence;
      const auto r_val = compute_smooth_pair_local_f12_cpu(cv_slot.obs_system, cv_slot.obs_system,
                                                           cv_slot.df_aux_system, lcv);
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
      res.provenance.used_local_delta_cv = true;
      push_comp("delta_cv_local", 1.0, e_dcv, f_dcv, res.delta_cv_energy, res.delta_cv_forces);
    } else if (!use_uhf) {
      f12::F12CorrectionOptions cv_opts = cv_slot.options;
      if (cv_slot.df_jk_aux_system.has_value()) {
        cv_opts.df_jk_aux_system = &(*cv_slot.df_jk_aux_system);
      }
      cv_opts.compute_forces = do_forces;
      cv_opts.metric_relative_threshold = request.metric_relative_threshold;
      cv_opts.linalg_plan = request.linalg_plan;
      bool injected_warm = false;
      if (cv_opts.initial_density.empty()) {
        cv_opts.initial_density = try_warm_density(cv_slot.obs_system);
        injected_warm = !cv_opts.initial_density.empty();
      }
      f12::DeltaCvResult cv{};
      try {
        cv = f12::compute_delta_cv_df_mp2_cpu(cv_slot.obs_system, cv_slot.df_aux_system, cv_opts);
      } catch (const std::runtime_error&) {
        if (!injected_warm) throw;
        cv_opts.initial_density.clear();
        cv = f12::compute_delta_cv_df_mp2_cpu(cv_slot.obs_system, cv_slot.df_aux_system, cv_opts);
      }
      push_comp("delta_cv", 1.0, cv.delta_cv_energy, cv.delta_cv_forces, res.delta_cv_energy,
                res.delta_cv_forces);
    } else {
      if (cv_slot.df_jk_aux_system.has_value() || cv_slot.options.df_jk_aux_system != nullptr) {
        throw std::invalid_argument(
            "SmoothDlpnoFocal open-shell UHF delta_cv_slot does not support a separate "
            "df_jk_aux_system");
      }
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

  // 4. Optional additive ΔSR (spin-free X2C-1e / DLU-X2C-1e scalar-relativistic) correction
  //    for both closed-shell RHF and open-shell UHF slots!
  if (request.delta_sr_slot.has_value()) {
    const auto& sr_slot = *request.delta_sr_slot;
    f12::F12CorrectionOptions sr_opts = sr_slot.options;
    if (sr_slot.df_jk_aux_system.has_value()) {
      sr_opts.df_jk_aux_system = &(*sr_slot.df_jk_aux_system);
    }
    sr_opts.unrestricted =
        use_uhf || sr_opts.unrestricted || (sr_slot.obs_system.multiplicity != 1);
    sr_opts.compute_forces = do_forces;
    sr_opts.metric_relative_threshold = request.metric_relative_threshold;
    sr_opts.linalg_plan = request.linalg_plan;
    bool injected_warm = false;
    if (!sr_opts.unrestricted && sr_opts.initial_density.empty()) {
      sr_opts.initial_density = try_warm_density(sr_slot.obs_system);
      injected_warm = !sr_opts.initial_density.empty();
    }
    f12::DeltaSrResult sr{};
    try {
      sr = f12::compute_delta_sr_df_mp2_cpu(sr_slot.obs_system, sr_slot.df_aux_system, sr_opts);
    } catch (const std::runtime_error&) {
      if (!injected_warm) throw;
      sr_opts.initial_density.clear();
      sr = f12::compute_delta_sr_df_mp2_cpu(sr_slot.obs_system, sr_slot.df_aux_system, sr_opts);
    }
    push_comp(sr.is_unrestricted ? "delta_sr_uhf" : "delta_sr", 1.0, sr.delta_sr_total_energy,
              sr.delta_sr_total_forces, res.delta_sr_energy, res.delta_sr_forces);
  }

  res.provenance.is_pair_local_f12 =
      (!use_uhf && request.use_pair_local_f12 && res.provenance.f12_active);
  res.provenance.is_hybrid_f12_conventional_cc =
      res.provenance.f12_active && request.include_ccsd && !res.provenance.is_pair_local_f12;
  if (res.provenance.is_pair_local_f12) {
    res.provenance.f12_method_identity =
        request.include_ccsd ? "pair_local_ccsd_f12b_3c_fix" : "pair_local_mp2_f12_3c_fix";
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
