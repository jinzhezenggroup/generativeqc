#include "posthf/dlpno_ccsd_t.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>

namespace generativeqc::local_cc {
namespace {

void require_positive_finite(double value, const char* name) {
  if (!std::isfinite(value) || value <= 0.0) {
    throw std::invalid_argument(std::string("DlpnoCcsdT requires finite positive ") + name);
  }
}

void require_nonnegative_finite(double value, const char* name) {
  if (!std::isfinite(value) || value < 0.0) {
    throw std::invalid_argument(std::string("DlpnoCcsdT requires finite non-negative ") + name);
  }
}

void validate_threshold_spec(const DlpnoThresholdSpec& spec) {
  require_nonnegative_finite(spec.t_cut_pno, "t_cut_pno");
  require_nonnegative_finite(spec.t_cut_pairs, "t_cut_pairs");
  require_nonnegative_finite(spec.t_cut_tno, "t_cut_tno");
  require_nonnegative_finite(spec.t_cut_pao_atom, "t_cut_pao_atom");
  require_nonnegative_finite(spec.t_cut_pao_ortho, "t_cut_pao_ortho");
  require_nonnegative_finite(spec.t_cut_fit_atom, "t_cut_fit_atom");
  require_nonnegative_finite(spec.t_cut_pair_overlap, "t_cut_pair_overlap");
  require_nonnegative_finite(spec.t_cut_triple_overlap, "t_cut_triple_overlap");
}

void validate_system_contract(const core::System& obs_system, const core::System& df_aux_system,
                              const DlpnoCcsdTOptions& options) {
  if (options.compute_forces) {
    throw std::invalid_argument(
        "DLPNO-CCSD/(T0)/(T1) hard-cutoff endpoint is closed-shell energy-only "
        "(analytic forces require smooth C2 local-CC)");
  }
  if (obs_system.atoms.empty() || obs_system.shells.empty()) {
    throw std::invalid_argument("DLPNO-CCSD/(T0)/(T1) requires a non-empty orbital basis system");
  }
  if (df_aux_system.atoms.empty() || df_aux_system.shells.empty()) {
    throw std::invalid_argument("DLPNO-CCSD/(T0)/(T1) requires a non-empty DF auxiliary system");
  }
  if (obs_system.multiplicity != 1 || df_aux_system.multiplicity != 1) {
    throw std::invalid_argument(
        "DLPNO-CCSD/(T0)/(T1) supports closed-shell RHF (multiplicity == 1) only");
  }
  if (!obs_system.ecp_terms.empty() || !df_aux_system.ecp_terms.empty()) {
    throw std::invalid_argument(
        "DLPNO-CCSD/(T0)/(T1) does not support ECP systems on the closed-shell energy endpoint");
  }
  for (const auto& atom : obs_system.atoms) {
    if (atom.ecp_core != 0) {
      throw std::invalid_argument(
          "DLPNO-CCSD/(T0)/(T1) does not support atoms with nonzero ecp_core");
    }
  }
  for (const auto& atom : df_aux_system.atoms) {
    if (atom.ecp_core != 0) {
      throw std::invalid_argument(
          "DLPNO-CCSD/(T0)/(T1) does not support auxiliary atoms with nonzero ecp_core");
    }
  }
  if (obs_system.atoms.size() != df_aux_system.atoms.size() ||
      obs_system.charge != df_aux_system.charge) {
    throw std::invalid_argument(
        "DLPNO-CCSD/(T0)/(T1) requires aligned orbital and DF auxiliary systems");
  }
}

SmoothTriplesModel to_sparse_triples_model(DlpnoMethod method) noexcept {
  switch (method) {
    case DlpnoMethod::Ccsd:
      return SmoothTriplesModel::None;
    case DlpnoMethod::CcsdT0:
      return SmoothTriplesModel::LocalT0;
    case DlpnoMethod::CcsdT1:
      return SmoothTriplesModel::LocalT1;
  }
  return SmoothTriplesModel::None;
}

std::string build_literature_definition(DlpnoMethod method) {
  switch (method) {
    case DlpnoMethod::Ccsd:
      return "Riplinger & Neese, J. Chem. Phys. 138, 034106 (2013); "
             "Liakos et al., J. Phys. Chem. A 123, 2019 (hard-cutoff PNO + LMP2 pair recovery)";
    case DlpnoMethod::CcsdT0:
      return "Riplinger & Neese, J. Chem. Phys. 138, 034106 (2013); "
             "Riplinger, Sandhoefer, Hansen & Neese, J. Chem. Phys. 139, 134101 (2013) "
             "(semicanonical local TNO triples (T0))";
    case DlpnoMethod::CcsdT1:
      return "Riplinger & Neese, J. Chem. Phys. 138, 034106 (2013); "
             "Guo et al., J. Chem. Phys. 148, 011101 (2018) "
             "(improved iterative local TNO triples (T1) with full occupied Fock coupling)";
  }
  return {};
}

std::string build_triples_convention(DlpnoMethod method) {
  switch (method) {
    case DlpnoMethod::Ccsd:
      return "None";
    case DlpnoMethod::CcsdT0:
      return "Semicanonical diagonal-Fock (T0) over streaming bounded TNO blocks (no full T3)";
    case DlpnoMethod::CcsdT1:
      return "Iterative full-Fock (T1) over compressed active TNO blocks with off-diagonal f_mi";
  }
  return {};
}

}  // namespace

std::string dlpno_method_name(DlpnoMethod method) {
  switch (method) {
    case DlpnoMethod::Ccsd:
      return "DLPNO-CCSD";
    case DlpnoMethod::CcsdT0:
      return "DLPNO-CCSD(T0)";
    case DlpnoMethod::CcsdT1:
      return "DLPNO-CCSD(T1)";
  }
  throw std::invalid_argument("Unknown DlpnoMethod");
}

std::string dlpno_preset_name(DlpnoPreset preset) {
  switch (preset) {
    case DlpnoPreset::LoosePNO:
      return "LoosePNO";
    case DlpnoPreset::NormalPNO:
      return "NormalPNO";
    case DlpnoPreset::TightPNO:
      return "TightPNO";
    case DlpnoPreset::VeryTightPNO:
      return "VeryTightPNO";
    case DlpnoPreset::CanonicalReference:
      return "CanonicalReference";
  }
  throw std::invalid_argument("Unknown DlpnoPreset");
}

DlpnoThresholdSpec resolve_dlpno_thresholds(DlpnoPreset preset, bool localize_occupied) {
  DlpnoThresholdSpec spec{};
  spec.localize_occupied = localize_occupied;
  spec.filter_singles = true;
  spec.hard_pno_mp2_recovery = true;
  spec.hard_spatial_domain = true;

  switch (preset) {
    case DlpnoPreset::LoosePNO:
      spec.t_cut_pno = 1.0e-6;
      spec.t_cut_pairs = 1.0e-3;
      spec.t_cut_tno = 1.0e-8;
      spec.t_cut_pao_atom = 1.0e-2;
      spec.t_cut_pao_ortho = 1.0e-4;
      spec.t_cut_fit_atom = 1.0e-2;
      spec.t_cut_pair_overlap = 1.0e-3;
      spec.t_cut_triple_overlap = 1.0e-4;
      break;
    case DlpnoPreset::NormalPNO:
      spec.t_cut_pno = 3.33e-7;
      spec.t_cut_pairs = 1.0e-4;
      spec.t_cut_tno = 1.0e-9;
      spec.t_cut_pao_atom = 1.0e-3;
      spec.t_cut_pao_ortho = 1.0e-5;
      spec.t_cut_fit_atom = 1.0e-3;
      spec.t_cut_pair_overlap = 1.0e-4;
      spec.t_cut_triple_overlap = 1.0e-5;
      break;
    case DlpnoPreset::TightPNO:
      spec.t_cut_pno = 1.0e-7;
      spec.t_cut_pairs = 1.0e-5;
      spec.t_cut_tno = 1.0e-9;
      spec.t_cut_pao_atom = 1.0e-4;
      spec.t_cut_pao_ortho = 1.0e-6;
      spec.t_cut_fit_atom = 1.0e-4;
      spec.t_cut_pair_overlap = 1.0e-5;
      spec.t_cut_triple_overlap = 1.0e-6;
      break;
    case DlpnoPreset::VeryTightPNO:
      spec.t_cut_pno = 1.0e-8;
      spec.t_cut_pairs = 1.0e-6;
      spec.t_cut_tno = 1.0e-10;
      spec.t_cut_pao_atom = 1.0e-5;
      spec.t_cut_pao_ortho = 1.0e-7;
      spec.t_cut_fit_atom = 1.0e-5;
      spec.t_cut_pair_overlap = 1.0e-6;
      spec.t_cut_triple_overlap = 1.0e-7;
      break;
    case DlpnoPreset::CanonicalReference:
      spec.t_cut_pno = 0.0;
      spec.t_cut_pairs = 0.0;
      spec.t_cut_tno = 0.0;
      spec.t_cut_pao_atom = 0.0;
      spec.t_cut_pao_ortho = 0.0;
      spec.t_cut_fit_atom = 0.0;
      spec.t_cut_pair_overlap = 0.0;
      spec.t_cut_triple_overlap = 0.0;
      spec.filter_singles = false;
      spec.enable_pao_domain = false;
      spec.enable_local_fitting = false;
      spec.enable_pair_screening = false;
      spec.enable_pair_energy_screening = false;
      spec.enable_tno_filter = false;
      spec.enable_triple_screening = false;
      spec.hard_pno_mp2_recovery = false;
      spec.hard_spatial_domain = false;
      break;
    default:
      throw std::invalid_argument("Unknown DlpnoPreset");
  }
  return spec;
}

SparseDlpnoOptions build_sparse_dlpno_options(const DlpnoCcsdTOptions& options) {
  if (options.compute_forces) {
    throw std::invalid_argument(
        "DLPNO-CCSD/(T0)/(T1) hard-cutoff endpoint is closed-shell energy-only");
  }
  require_positive_finite(options.metric_relative_threshold, "metric_relative_threshold");
  require_positive_finite(options.scf_energy_tolerance, "scf_energy_tolerance");
  require_positive_finite(options.scf_density_tolerance, "scf_density_tolerance");
  require_positive_finite(options.localization_tolerance, "localization_tolerance");
  require_positive_finite(options.lmp2_tolerance, "lmp2_tolerance");
  require_positive_finite(options.ccsd_amplitude_tolerance, "ccsd_amplitude_tolerance");
  require_positive_finite(options.ccsd_energy_tolerance, "ccsd_energy_tolerance");
  require_positive_finite(options.t1_tolerance, "t1_tolerance");

  const DlpnoThresholdSpec spec =
      options.use_custom_thresholds
          ? options.custom_thresholds
          : resolve_dlpno_thresholds(options.preset, options.localize_occupied);
  validate_threshold_spec(spec);

  SparseDlpnoOptions sparse{};
  sparse.n_frozen_core = options.n_frozen_core;
  sparse.localize_occupied = spec.localize_occupied;
  sparse.include_ccsd = true;
  sparse.filter_singles = spec.filter_singles;
  sparse.triples_model = to_sparse_triples_model(options.method);
  sparse.compute_forces = false;
  sparse.use_cuda = options.use_cuda;
  sparse.host_memory_budget_bytes = options.host_memory_budget_bytes;
  sparse.device_memory_budget_bytes = options.device_memory_budget_bytes;
  sparse.gpu_bucket_alignment = options.gpu_bucket_alignment;
  sparse.export_pair_diagnostics = options.export_diagnostics;
  sparse.metric_relative_threshold = options.metric_relative_threshold;
  sparse.scf_energy_tolerance = options.scf_energy_tolerance;
  sparse.scf_density_tolerance = options.scf_density_tolerance;
  sparse.scf_max_iterations = options.scf_max_iterations;
  sparse.allow_scf_fp64_floor_fallback = options.allow_scf_fp64_floor_fallback;
  sparse.localization_tolerance = options.localization_tolerance;
  sparse.localization_max_sweeps = options.localization_max_sweeps;
  sparse.lmp2_tolerance = options.lmp2_tolerance;
  sparse.lmp2_max_iterations = options.lmp2_max_iterations;
  sparse.ccsd_amplitude_tolerance = options.ccsd_amplitude_tolerance;
  sparse.ccsd_energy_tolerance = options.ccsd_energy_tolerance;
  sparse.ccsd_max_iterations = options.ccsd_max_iterations;
  sparse.t1_tolerance = options.t1_tolerance;
  sparse.t1_max_iterations = options.t1_max_iterations;
  sparse.linalg_plan = options.linalg_plan;

  if (!spec.hard_pno_mp2_recovery) {
    sparse.mode = SmoothPnoMode::FullCanonical;
    sparse.preset = SmoothPnoPreset::Custom;
    sparse.hard_spatial_domain = false;
    sparse.enable_pao_domain = false;
    sparse.enable_local_fitting = false;
    sparse.enable_pair_screening = false;
    sparse.enable_pair_energy_screening = false;
    sparse.enable_tno_filter = false;
    sparse.enable_triple_screening = false;
    return sparse;
  }

  // Hard-cutoff DLPNO on the unified sparse engine:
  // In HardPnoMp2Recovery + hard_spatial_domain=true mode, step cutoffs evaluate exclusively
  // against the upper threshold (`*_hi`), while `*_lo` is set strictly below `*_hi` to satisfy
  // shared window validation invariants.
  sparse.mode = SmoothPnoMode::HardPnoMp2Recovery;
  sparse.preset = SmoothPnoPreset::Custom;
  sparse.hard_spatial_domain = spec.hard_spatial_domain;

  sparse.pno_hi = spec.t_cut_pno;
  sparse.pno_lo = 0.1 * spec.t_cut_pno;

  sparse.enable_pao_domain = spec.enable_pao_domain;
  if (spec.enable_pao_domain) {
    require_positive_finite(spec.t_cut_pao_atom, "t_cut_pao_atom");
    require_positive_finite(spec.t_cut_pao_ortho, "t_cut_pao_ortho");
    sparse.pao_hi = spec.t_cut_pao_atom;
    sparse.pao_lo = 0.1 * spec.t_cut_pao_atom;
    sparse.pao_spec_hi = spec.t_cut_pao_ortho;
    const double ortho_floor = std::min(1.0e-10, 0.1 * spec.t_cut_pao_ortho);
    sparse.pao_ortho_threshold = ortho_floor;
    sparse.pao_spec_lo = ortho_floor;
  }

  sparse.enable_local_fitting = spec.enable_local_fitting;
  if (spec.enable_local_fitting) {
    require_positive_finite(spec.t_cut_fit_atom, "t_cut_fit_atom");
    sparse.fit_hi = spec.t_cut_fit_atom;
    sparse.fit_lo = 0.1 * spec.t_cut_fit_atom;
  }

  sparse.enable_pair_screening = spec.enable_pair_screening;
  if (spec.enable_pair_screening) {
    require_positive_finite(spec.t_cut_pair_overlap, "t_cut_pair_overlap");
    sparse.pair_hi = spec.t_cut_pair_overlap;
    sparse.pair_lo = 0.1 * spec.t_cut_pair_overlap;
  }

  sparse.enable_pair_energy_screening = spec.enable_pair_energy_screening;
  if (spec.enable_pair_energy_screening) {
    require_positive_finite(spec.t_cut_pairs, "t_cut_pairs");
    sparse.pair_energy_hi = spec.t_cut_pairs;
    sparse.pair_energy_lo = 0.1 * spec.t_cut_pairs;
  }

  sparse.enable_tno_filter = spec.enable_tno_filter;
  if (spec.enable_tno_filter) {
    require_positive_finite(spec.t_cut_tno, "t_cut_tno");
    sparse.tno_hi = spec.t_cut_tno;
    sparse.tno_lo = 0.1 * spec.t_cut_tno;
  }

  sparse.enable_triple_screening = spec.enable_triple_screening;
  if (spec.enable_triple_screening) {
    require_positive_finite(spec.t_cut_triple_overlap, "t_cut_triple_overlap");
    sparse.triple_hi = spec.t_cut_triple_overlap;
    sparse.triple_lo = 0.1 * spec.t_cut_triple_overlap;
  }

  return sparse;
}

DlpnoCcsdTResult compute_dlpno_ccsd_t(const core::System& obs_system,
                                      const core::System& df_aux_system,
                                      const DlpnoCcsdTOptions& options) {
  validate_system_contract(obs_system, df_aux_system, options);

  const DlpnoThresholdSpec spec =
      options.use_custom_thresholds
          ? options.custom_thresholds
          : resolve_dlpno_thresholds(options.preset, options.localize_occupied);
  const SparseDlpnoOptions sparse_opts = build_sparse_dlpno_options(options);

  // Execute strictly on the unified sparse engine (no duplicate CC/triples implementation,
  // no silent fallback to canonical CC).
  SparseDlpnoResult raw = compute_sparse_dlpno_cpu(obs_system, df_aux_system, sparse_opts);

  DlpnoCcsdTResult out{};
  out.method = options.method;
  out.preset = options.preset;
  out.provenance.method_name = dlpno_method_name(options.method);
  out.provenance.preset_name =
      options.use_custom_thresholds ? "Custom" : dlpno_preset_name(options.preset);
  out.provenance.literature_definition = build_literature_definition(options.method);
  out.provenance.localization_scheme = spec.localize_occupied ? "Pipek-Mezey" : "Canonical";
  out.provenance.integral_convention = spec.enable_local_fitting
                                           ? "RI-DF (local pair/triple fitting domains)"
                                           : "RI-DF (global canonical)";
  out.provenance.triples_convention = build_triples_convention(options.method);
  out.provenance.thresholds = spec;

  out.hf_energy = raw.hf_energy;
  out.lmp2_corr_energy = raw.mp2_corr_energy;
  out.weak_pair_and_pno_recovery_energy = raw.mp2_pno_recovery_energy;
  out.ccsd_corr_energy = raw.ccsd_corr_energy;
  out.triples_energy = raw.triples_energy;
  out.total_corr_energy = raw.total_corr_energy;
  out.total_energy = raw.total_energy;

  out.scf_iterations = raw.scf_iterations;
  out.localization_sweeps = raw.localization_sweeps;
  out.lmp2_iterations = raw.lmp2_iterations;
  out.ccsd_iterations = raw.ccsd_iterations;
  out.ccsd_residual_norm = raw.ccsd_residual_norm;
  out.triples_iterations = raw.triples_iterations;

  out.timing = raw.timing;
  out.stats = std::move(raw.stats);
  out.pair_diagnostics = std::move(raw.pair_diagnostics);
  out.triple_diagnostics = std::move(raw.triple_diagnostics);
  return out;
}

}  // namespace generativeqc::local_cc
