#include "methods/periodic_dft_method.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "core/periodic_cell.hpp"
#include "dft/dispersion/periodic_dispersion.hpp"
#include "dft/grid.hpp"
#include "dft/periodic_response.hpp"
#include "dft/periodic_rks.hpp"
#include "generated_method_parameters.hpp"
#include "libxc_semilocal_cpu/generated_libxc_semilocal_registry.hpp"
#if GENERATIVEQC_HAS_CUDA
#include "dft/periodic_rks_cuda.hpp"
#include "generated_libxc_semilocal_cuda_registry.hpp"
#endif

namespace generativeqc::methods::detail {

// Classify native periodic DFT/band error strings into their semantic C API status
// so budget, admission, and convergence errors are not collapsed to INTERNAL_ERROR.
generativeqc_status classify_periodic_dft_error_status(const std::string& detail) noexcept {
  if (detail.find("memory budget") != std::string::npos ||
      detail.find("maximum_bytes") != std::string::npos ||
      detail.find("overflows size_t") != std::string::npos ||
      detail.find("byte count overflowed") != std::string::npos) {
    return GENERATIVEQC_STATUS_OUT_OF_MEMORY;
  }
  if (detail.find("not implemented") != std::string::npos ||
      detail.find("not yet admitted") != std::string::npos ||
      detail.find("not supported") != std::string::npos ||
      detail.find("currently supports") != std::string::npos ||
      detail.find("currently requires") != std::string::npos ||
      detail.find("has no qualified") != std::string::npos ||
      detail.find("has no compiled") != std::string::npos ||
      detail.find("only supported") != std::string::npos) {
    return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
  }
  if (detail.find("must be finite") != std::string::npos ||
      detail.find("strictly positive") != std::string::npos ||
      detail.find("invalid") != std::string::npos ||
      detail.find("incompatible") != std::string::npos ||
      detail.find("requires at least") != std::string::npos ||
      detail.find("fewer linearly independent") != std::string::npos) {
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  if (detail.find("did not converge") != std::string::npos ||
      detail.find("failed to converge") != std::string::npos) {
    return GENERATIVEQC_STATUS_NOT_CONVERGED;
  }
  return GENERATIVEQC_STATUS_INTERNAL_ERROR;
}

namespace {

class PeriodicPbePreparedCalculation final : public PreparedCalculation {
 public:
  PeriodicPbePreparedCalculation(const Capabilities& capabilities, core::ContextState& context,
                                 core::System system,
                                 const generativeqc_method_descriptor& descriptor,
                                 const core::System* auxiliary_basis,
                                 const named_ks::Dispersion* dispersion = nullptr,
                                 std::uint64_t dispersion_maximum_bytes = 0)
      : PreparedCalculation(context.requested_backend, context.device_id),
        capabilities_(capabilities),
        system_(std::move(system)),
        backend_(context.requested_backend),
        dispersion_maximum_bytes_(dispersion_maximum_bytes),
        device_id_(context.device_id),
        max_iterations_(descriptor.max_iterations == 0u ? 100u : descriptor.max_iterations),
        diis_history_(descriptor.diis_history == 0u ? 8u : descriptor.diis_history),
        energy_tolerance_(descriptor.energy_tolerance > 0.0 ? descriptor.energy_tolerance : 1.0e-9),
        density_tolerance_(descriptor.density_tolerance > 0.0 ? descriptor.density_tolerance
                                                              : 1.0e-6),
        screening_tolerance_(descriptor.screening_tolerance > 0.0 ? descriptor.screening_tolerance
                                                                  : 1.0e-13),
        df_memory_budget_bytes_(descriptor.density_fitting_memory_budget_bytes),
        df_metric_threshold_(descriptor.density_fitting_relative_threshold > 0.0
                                 ? descriptor.density_fitting_relative_threshold
                                 : 1.0e-9) {
    if (!std::isfinite(descriptor.energy_tolerance) ||
        !std::isfinite(descriptor.density_tolerance) ||
        !std::isfinite(descriptor.screening_tolerance) ||
        !std::isfinite(descriptor.density_fitting_relative_threshold) ||
        descriptor.density_fitting_relative_threshold < 0.0) {
      throw MethodError(GENERATIVEQC_STATUS_INVALID_ARGUMENT,
                        "DFT tolerances and density-fitting threshold must be finite and valid");
    }
    bool default_lda = false;
    bool default_pbe_d4 = false;
    if (descriptor.method == GENERATIVEQC_METHOD_PBE_RKS) {
      xc_functional_ = dft::PeriodicXcFunctional::Pbe;
      unrestricted_ = false;
    } else if (descriptor.method == GENERATIVEQC_METHOD_PBE_D4_RKS) {
      xc_functional_ = dft::PeriodicXcFunctional::Pbe;
      unrestricted_ = false;
      default_pbe_d4 = true;
    } else if (descriptor.method == GENERATIVEQC_METHOD_R2SCAN_RKS) {
      xc_functional_ = dft::PeriodicXcFunctional::R2scan;
      unrestricted_ = false;
    } else if (descriptor.method == GENERATIVEQC_METHOD_PBE_UKS) {
      xc_functional_ = dft::PeriodicXcFunctional::Pbe;
      unrestricted_ = true;
    } else if (descriptor.method == GENERATIVEQC_METHOD_R2SCAN_UKS) {
      xc_functional_ = dft::PeriodicXcFunctional::R2scan;
      unrestricted_ = true;
    } else if (descriptor.method == GENERATIVEQC_METHOD_LDA_RKS) {
      xc_functional_ = dft::PeriodicXcFunctional::Program;
      unrestricted_ = false;
      default_lda = true;
    } else if (descriptor.method == GENERATIVEQC_METHOD_LDA_UKS) {
      xc_functional_ = dft::PeriodicXcFunctional::Program;
      unrestricted_ = true;
      default_lda = true;
    } else {
      throw MethodError(
          GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
          "periodic Gaussian DFT requires a supported RKS/UKS semilocal or hybrid carrier");
    }
    if (dispersion != nullptr && dispersion->kind != 0u) {
      if (dispersion->kind != 1u && dispersion->kind != 2u && dispersion->kind != 3u) {
        throw MethodError(GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                          "periodic DFT dispersion currently admits only D3(BJ), D3(0), and D4");
      }
      if (dispersion->composite_profile != 0u) {
        throw MethodError(GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                          "periodic DFT does not yet admit composite gCP/3c dispersion profiles");
      }
      dispersion_ = *dispersion;
    } else if (default_pbe_d4) {
      const auto source = ::generativeqc::generated::method_parameters::pbeD4();
      named_ks::Dispersion pbe_d4{};
      pbe_d4.kind = 3u;
      pbe_d4.s6 = source.s6;
      pbe_d4.s8 = source.s8;
      pbe_d4.s9 = source.s9;
      pbe_d4.a1 = source.a1;
      pbe_d4.a2 = source.a2;
      pbe_d4.cn_cutoff = source.cn_cutoff;
      pbe_d4.pair_cutoff = source.pair_cutoff;
      pbe_d4.atm_cutoff = source.atm_cutoff;
      pbe_d4.ga = source.ga;
      pbe_d4.gc = source.gc;
      pbe_d4.charge_cn_cutoff = 25.0;
      pbe_d4.composite_profile = 0u;
      dispersion_ = pbe_d4;
    }
    if (descriptor.ks_options == nullptr && default_lda) {
      const generativeqc_ks_semilocal_component lda_comps[2]{{"LDA_X", 1.0}, {"LDA_C_PW", 1.0}};
      generativeqc_ks_options lda_ks{};
      lda_ks.semilocal_components = lda_comps;
      lda_ks.semilocal_component_count = 2u;
      const auto auto_entry = dft::generated::automatic_libxc_composition(lda_ks);
      if (!auto_entry) {
        throw MethodError(GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                          "periodic LDA requires a compiled LDA_X + LDA_C_PW point program");
      }
      xc_functional_ = dft::PeriodicXcFunctional::Program;
      semilocal_program_ = auto_entry.program;
      cuda_functional_code_ = auto_entry.functional_code;
      exact_exchange_fraction_ = 0.0;
    }
    if (descriptor.ks_options != nullptr) {
      const auto& ks = *descriptor.ks_options;
      if (ks.struct_size < sizeof(generativeqc_ks_options) ||
          ks.abi_version != GENERATIVEQC_ABI_VERSION) {
        throw MethodError(GENERATIVEQC_STATUS_ABI_MISMATCH, "KS execution-plan ABI mismatch");
      }
      const std::uint32_t expected_spin_channels = unrestricted_ ? 2u : 1u;
      if (ks.spin_channels != 0u && ks.spin_channels != expected_spin_channels) {
        throw MethodError(GENERATIVEQC_STATUS_INVALID_ARGUMENT,
                          "KS spin_channels does not match the periodic RKS/UKS method carrier");
      }
      if (ks.has_nonlocal_correlation != 0u || !std::isfinite(ks.semilocal_range_omega) ||
          ks.semilocal_range_omega < 0.0 || ks.semilocal_component_count == 0u ||
          ks.semilocal_components == nullptr) {
        throw MethodError(
            GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
            "periodic Gaussian DFT requires semilocal components without nonlocal VV10");
      }
      auto matches_comp = [&](std::string_view id, double coeff) -> bool {
        for (std::uint32_t i = 0; i < ks.semilocal_component_count; ++i) {
          const auto& c = ks.semilocal_components[i];
          if (c.component_id != nullptr && std::string_view(c.component_id) == id &&
              std::isfinite(c.coefficient) && std::abs(c.coefficient - coeff) <= 1.0e-12) {
            return true;
          }
        }
        return false;
      };
      bool matched_curated = false;
      if (ks.semilocal_component_count == 2u && ks.exchange_term_count == 0u &&
          ks.semilocal_range_omega == 0.0) {
        if (matches_comp("GGA_X_PBE", 1.0) && matches_comp("GGA_C_PBE", 1.0)) {
          xc_functional_ = dft::PeriodicXcFunctional::Pbe;
          exact_exchange_fraction_ = 0.0;
          matched_curated = true;
        } else if (matches_comp("MGGA_X_R2SCAN", 1.0) && matches_comp("MGGA_C_R2SCAN", 1.0)) {
          xc_functional_ = dft::PeriodicXcFunctional::R2scan;
          exact_exchange_fraction_ = 0.0;
          matched_curated = true;
        }
      } else if (ks.semilocal_component_count == 2u && ks.exchange_term_count == 1u &&
                 ks.exchange_terms != nullptr) {
        const auto& ex = ks.exchange_terms[0];
        const double expected_fock_coeff =
            unrestricted_ ? -ex.coefficient : (-0.5 * ex.coefficient);
        if (ex.operator_kind == GENERATIVEQC_KS_EXCHANGE_FULL_RANGE &&
            ks.semilocal_range_omega == 0.0 && std::isfinite(ex.coefficient) &&
            std::abs(ex.coefficient - 0.25) <= 1.0e-12 && std::isfinite(ex.fock_coefficient) &&
            std::abs(ex.fock_coefficient - expected_fock_coeff) <= 1.0e-12 &&
            std::isfinite(ex.omega) && ex.omega == 0.0 && matches_comp("GGA_X_PBE", 0.75) &&
            matches_comp("GGA_C_PBE", 1.0)) {
          xc_functional_ = dft::PeriodicXcFunctional::Pbe0;
          exact_exchange_fraction_ = 0.25;
          matched_curated = true;
        }
      } else if (ks.semilocal_component_count == 3u && ks.exchange_term_count == 1u &&
                 ks.exchange_terms != nullptr) {
        const auto& ex = ks.exchange_terms[0];
        const double expected_fock_coeff =
            unrestricted_ ? -ex.coefficient : (-0.5 * ex.coefficient);
        if (ex.operator_kind == GENERATIVEQC_KS_EXCHANGE_SHORT_RANGE &&
            std::isfinite(ex.coefficient) && std::abs(ex.coefficient - 0.25) <= 1.0e-12 &&
            std::isfinite(ex.fock_coefficient) &&
            std::abs(ex.fock_coefficient - expected_fock_coeff) <= 1.0e-12 &&
            std::isfinite(ex.omega) && ex.omega > 0.0 &&
            std::abs(ks.semilocal_range_omega - ex.omega) <= 1.0e-12 &&
            matches_comp("GGA_X_WPBEH_0", 1.0) && matches_comp("GGA_X_WPBEH", -0.25) &&
            matches_comp("GGA_C_PBE", 1.0)) {
          xc_functional_ = dft::PeriodicXcFunctional::Hse06;
          exchange_sr_omega_ = ex.omega;
          exact_exchange_fraction_ = 0.25;
          matched_curated = true;
        }
      }
      if (!matched_curated) {
        if (ks.semilocal_range_omega != 0.0 || ks.exchange_term_count > 1u) {
          throw MethodError(
              GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
              "periodic Gaussian DFT currently admits curated PBE/r2SCAN/PBE0/HSE06 and "
              "compiler-imported semilocal/global-hybrid functionals");
        }
        double exx_frac = 0.0;
        if (ks.exchange_term_count == 1u) {
          if (ks.exchange_terms == nullptr) {
            throw MethodError(GENERATIVEQC_STATUS_INVALID_ARGUMENT,
                              "periodic hybrid KS options require non-null exchange_terms");
          }
          const auto& ex = ks.exchange_terms[0];
          const double expected_fock_coeff =
              unrestricted_ ? -ex.coefficient : (-0.5 * ex.coefficient);
          if (ex.operator_kind != GENERATIVEQC_KS_EXCHANGE_FULL_RANGE ||
              !std::isfinite(ex.coefficient) || !(ex.coefficient > 0.0) || ex.coefficient > 1.0 ||
              !std::isfinite(ex.fock_coefficient) ||
              std::abs(ex.fock_coefficient - expected_fock_coeff) > 1.0e-12 ||
              !std::isfinite(ex.omega) || ex.omega != 0.0) {
            throw MethodError(
                GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                "periodic compiler-imported hybrids currently admit only full-range exact "
                "exchange");
          }
          exx_frac = ex.coefficient;
        }
        dft::generated::AutomaticLibxcEntry auto_entry{};
        if (ks.semilocal_component_count == 1u && ks.exchange_term_count == 0u &&
            ks.semilocal_components[0].component_id != nullptr &&
            std::isfinite(ks.semilocal_components[0].coefficient) &&
            std::abs(ks.semilocal_components[0].coefficient - 1.0) <= 1.0e-12) {
          auto_entry = dft::generated::automatic_libxc_entry(
              std::string_view(ks.semilocal_components[0].component_id));
        }
        if (!auto_entry) {
          auto_entry = dft::generated::automatic_libxc_composition(ks);
        }
        if (!auto_entry) {
          throw MethodError(
              GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
              "periodic Gaussian DFT has no compiled semilocal point program for this functional");
        }
        xc_functional_ = dft::PeriodicXcFunctional::Program;
        semilocal_program_ = auto_entry.program;
        cuda_functional_code_ = auto_entry.functional_code;
        exact_exchange_fraction_ = exx_frac;
      }
      if (ks.grid_version != 4u || ks.angular_polar != 0u) {
        throw MethodError(
            GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
            "periodic Gaussian DFT currently requires pruned grid_version == 4 (Treutler-Becke)");
      }
      dft::GridSpec parsed_grid = dft::default_grid_spec();
      parsed_grid.version = ks.grid_version;
      parsed_grid.radial_points = ks.radial_points;
      parsed_grid.angular_polar = ks.angular_polar;
      parsed_grid.angular_azimuth = ks.angular_azimuth;
      parsed_grid.partition_iterations = ks.partition_iterations;
      parsed_grid.coincident_tolerance = ks.coincident_tolerance;
      if ((ks.element_radii == nullptr) != (ks.element_radius_count == 0u) ||
          (ks.element_radii != nullptr &&
           ks.element_radius_count != parsed_grid.element_radii.size())) {
        throw MethodError(GENERATIVEQC_STATUS_INVALID_ARGUMENT,
                          "KS element radii require 119 entries or NULL/zero");
      }
      if (ks.element_radii != nullptr) {
        for (std::size_t z = 1; z < parsed_grid.element_radii.size(); ++z) {
          const double radius = ks.element_radii[z];
          if (!std::isfinite(radius) || radius < 0.0) {
            throw MethodError(GENERATIVEQC_STATUS_INVALID_ARGUMENT, "invalid KS element radius");
          }
          parsed_grid.element_radii[z] = radius;
        }
      }
      dft::validate_grid_spec(parsed_grid);
      grid_spec_ = parsed_grid;
      grid_level_ = static_cast<unsigned>(parsed_grid.radial_points);
    }
#if GENERATIVEQC_HAS_CUDA
    if (backend_ == GENERATIVEQC_BACKEND_CUDA &&
        xc_functional_ == dft::PeriodicXcFunctional::Program) {
      const auto* cuda_prog = dft::generated::automatic_cuda_point_entry(cuda_functional_code_);
      if (cuda_prog == nullptr || cuda_prog->launch_stationary == nullptr) {
        throw MethodError(
            GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
            "periodic CUDA DFT has no compiled CUDA stationary point program for this functional");
      }
    }
#endif
    if (backend_ != GENERATIVEQC_BACKEND_CPU_REFERENCE
#if GENERATIVEQC_HAS_CUDA
        && backend_ != GENERATIVEQC_BACKEND_CUDA
#endif
    ) {
      throw MethodError(GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                        "periodic DFT is currently qualified on CPU and CUDA only");
    }
    if (descriptor.precision_mode != GENERATIVEQC_PRECISION_FP64) {
      throw MethodError(GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                        "periodic DFT currently requires FP64 precision");
    }
    if (system_.charge != 0) {
      throw MethodError(GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                        "periodic DFT currently requires electrically neutral cells (charge == 0)");
    }
    if (unrestricted_) {
      if (system_.multiplicity < 1u || system_.electron_count <= 0) {
        throw MethodError(GENERATIVEQC_STATUS_INVALID_ARGUMENT,
                          "periodic UKS requires multiplicity >= 1 and a positive electron count");
      }
      const int spin_excess = static_cast<int>(system_.multiplicity) - 1;
      if (spin_excess > system_.electron_count ||
          ((system_.electron_count + spin_excess) % 2) != 0) {
        throw MethodError(
            GENERATIVEQC_STATUS_INVALID_ARGUMENT,
            "periodic UKS multiplicity is incompatible with the unit-cell electron count");
      }
    } else if (system_.periodic.is_smeared()) {
      if (system_.multiplicity != 1u || system_.electron_count <= 0) {
        throw MethodError(
            GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
            "smeared periodic RKS currently requires a spin-paired cell (multiplicity == 1) with "
            "at least one electron");
      }
    } else if (system_.multiplicity != 1u || system_.electron_count <= 0 ||
               (system_.electron_count % 2) != 0) {
      throw MethodError(GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                        "periodic RKS requires a closed-shell even-electron singlet cell");
    }
    if (auxiliary_basis != nullptr) {
      auxiliary_basis_ = *auxiliary_basis;
    }
  }

  [[nodiscard]] std::size_t atom_count() const noexcept override { return system_.atoms.size(); }
  [[nodiscard]] const Capabilities& capabilities() const noexcept override { return capabilities_; }
  [[nodiscard]] generativeqc_property_flags supported_properties() const noexcept override {
    return GENERATIVEQC_PROPERTY_ENERGY | GENERATIVEQC_PROPERTY_FORCES |
           GENERATIVEQC_PROPERTY_STRESS;
  }
  void invalidate_result() override { last_converged_state_.reset(); }
  [[nodiscard]] std::optional<std::size_t> periodic_band_capacity() const override {
    if (!last_converged_state_ || !last_converged_state_->converged) return std::nullopt;
    return last_converged_state_->unrestricted ? (2u * last_converged_state_->nbf)
                                               : last_converged_state_->nbf;
  }
  [[nodiscard]] PeriodicBandEvaluation evaluate_periodic_bands(
      const std::vector<core::PeriodicKPoint>& band_kpoints,
      bool compute_projections) const override {
    if (!last_converged_state_ || !last_converged_state_->converged) {
      throw MethodError(GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                        "periodic band evaluation requires a converged periodic SCF state");
    }
    dft::PeriodicRksOptions options;
    options.xc_functional = xc_functional_;
    options.unrestricted = unrestricted_;
    options.exchange_sr_omega = exchange_sr_omega_;
    options.semilocal_program = semilocal_program_;
    options.cuda_functional_code = cuda_functional_code_;
    options.exact_exchange_fraction = exact_exchange_fraction_;
    options.max_iterations = max_iterations_;
    options.diis_history = diis_history_;
    options.energy_tolerance = energy_tolerance_;
    options.density_tolerance = density_tolerance_;
    options.screening_tolerance = screening_tolerance_;
    options.grid_spec = grid_spec_;
    options.grid_level = grid_level_;
    options.df_metric_threshold = df_metric_threshold_;
    options.occupation_scheme = system_.periodic.occupation_scheme;
    options.smearing_width_eh = system_.periodic.smearing_width_eh;
    if (df_memory_budget_bytes_ > 0u) {
      options.df_memory_budget_bytes = static_cast<std::size_t>(df_memory_budget_bytes_);
    }

    dft::PeriodicBandStructureResult native_bands;
    std::string detail;
    bool ok = false;
    if (backend_ == GENERATIVEQC_BACKEND_CPU_REFERENCE) {
      ok = dft::evaluate_periodic_rks_bands_cpu(
          system_, auxiliary_basis_ ? &(*auxiliary_basis_) : nullptr, options,
          *last_converged_state_, band_kpoints, compute_projections, native_bands, detail);
    }
#if GENERATIVEQC_HAS_CUDA
    else if (backend_ == GENERATIVEQC_BACKEND_CUDA) {
      ok = dft::evaluate_periodic_rks_bands_cuda(
          system_, auxiliary_basis_ ? &(*auxiliary_basis_) : nullptr, device_id_, options,
          *last_converged_state_, band_kpoints, compute_projections, native_bands, detail);
    }
#endif
    if (!ok) {
      throw MethodError(classify_periodic_dft_error_status(detail),
                        detail.empty() ? "periodic band evaluation failed" : detail);
    }
    PeriodicBandEvaluation out;
    out.n_kpoints = native_bands.n_kpoints;
    out.n_bands = native_bands.n_bands;
    out.n_atoms = native_bands.n_atoms;
    out.eigenvalues = std::move(native_bands.eigenvalues);
    out.atom_projections = std::move(native_bands.atom_projections);
    return out;
  }
  [[nodiscard]] PeriodicCpksHvpEvaluation evaluate_periodic_cpks_hvp(
      const std::vector<double>& direction, double tolerance,
      unsigned max_iterations) const override {
    if (!last_converged_state_ || !last_converged_state_->converged) {
      throw MethodError(GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                        "periodic CPKS HVP requires a converged periodic SCF state");
    }
    dft::PeriodicRksOptions options;
    options.xc_functional = xc_functional_;
    options.unrestricted = unrestricted_;
    options.exchange_sr_omega = exchange_sr_omega_;
    options.semilocal_program = semilocal_program_;
    options.cuda_functional_code = cuda_functional_code_;
    options.exact_exchange_fraction = exact_exchange_fraction_;
    options.max_iterations = max_iterations_;
    options.diis_history = diis_history_;
    options.energy_tolerance = energy_tolerance_;
    options.density_tolerance = density_tolerance_;
    options.screening_tolerance = screening_tolerance_;
    options.grid_spec = grid_spec_;
    options.grid_level = grid_level_;
    options.df_metric_threshold = df_metric_threshold_;
    options.occupation_scheme = system_.periodic.occupation_scheme;
    options.smearing_width_eh = system_.periodic.smearing_width_eh;
    if (df_memory_budget_bytes_ > 0u) {
      options.df_memory_budget_bytes = static_cast<std::size_t>(df_memory_budget_bytes_);
    }

    dft::PeriodicResponseOptions resp_opts;
    resp_opts.tolerance = tolerance;
    resp_opts.max_iterations = max_iterations;
    resp_opts.dispersion_maximum_bytes = dispersion_maximum_bytes_;
#if GENERATIVEQC_HAS_CUDA
    resp_opts.use_cuda = (backend_ == GENERATIVEQC_BACKEND_CUDA);
    resp_opts.device_id = device_id_;
#endif
    dft::PeriodicCpksHvpResult native_res;
    std::string detail;
    if (!dft::solve_periodic_cpks_hvp(system_, auxiliary_basis_ ? &(*auxiliary_basis_) : nullptr,
                                      options, *last_converged_state_, dispersion_, direction,
                                      resp_opts, native_res, detail)) {
      const generativeqc_status st = native_res.failure_status != GENERATIVEQC_STATUS_SUCCESS
                                         ? native_res.failure_status
                                         : GENERATIVEQC_STATUS_INTERNAL_ERROR;
      throw MethodError(st, detail.empty() ? "periodic CPKS HVP failed" : detail);
    }
    PeriodicCpksHvpEvaluation out;
    out.converged = native_res.converged;
    out.iterations = native_res.iterations;
    out.residual = native_res.residual;
    out.hvp = std::move(native_res.hvp);
    return out;
  }
  [[nodiscard]] PeriodicDfptQPointEvaluation evaluate_periodic_dfpt_qpoint(
      const std::array<double, 3>& q_fractional, double tolerance,
      unsigned max_iterations) const override {
    if (!last_converged_state_ || !last_converged_state_->converged) {
      throw MethodError(GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                        "periodic q-point DFPT requires a converged periodic SCF state");
    }
    dft::PeriodicRksOptions options;
    options.xc_functional = xc_functional_;
    options.unrestricted = unrestricted_;
    options.exchange_sr_omega = exchange_sr_omega_;
    options.semilocal_program = semilocal_program_;
    options.cuda_functional_code = cuda_functional_code_;
    options.exact_exchange_fraction = exact_exchange_fraction_;
    options.max_iterations = max_iterations_;
    options.diis_history = diis_history_;
    options.energy_tolerance = energy_tolerance_;
    options.density_tolerance = density_tolerance_;
    options.screening_tolerance = screening_tolerance_;
    options.grid_spec = grid_spec_;
    options.grid_level = grid_level_;
    options.df_metric_threshold = df_metric_threshold_;
    options.occupation_scheme = system_.periodic.occupation_scheme;
    options.smearing_width_eh = system_.periodic.smearing_width_eh;
    if (df_memory_budget_bytes_ > 0u) {
      options.df_memory_budget_bytes = static_cast<std::size_t>(df_memory_budget_bytes_);
    }

    dft::PeriodicResponseOptions resp_opts;
    resp_opts.tolerance = tolerance;
    resp_opts.max_iterations = max_iterations;
    resp_opts.dispersion_maximum_bytes = dispersion_maximum_bytes_;
#if GENERATIVEQC_HAS_CUDA
    resp_opts.use_cuda = (backend_ == GENERATIVEQC_BACKEND_CUDA);
    resp_opts.device_id = device_id_;
#endif
    dft::PeriodicDfptQPointResult native_res;
    std::string detail;
    if (!dft::solve_periodic_dfpt_qpoint(system_, auxiliary_basis_ ? &(*auxiliary_basis_) : nullptr,
                                         options, *last_converged_state_, dispersion_, q_fractional,
                                         resp_opts, native_res, detail)) {
      const generativeqc_status st = native_res.failure_status != GENERATIVEQC_STATUS_SUCCESS
                                         ? native_res.failure_status
                                         : GENERATIVEQC_STATUS_INTERNAL_ERROR;
      throw MethodError(st, detail.empty() ? "periodic q-point DFPT failed" : detail);
    }
    PeriodicDfptQPointEvaluation out;
    out.converged = native_res.converged;
    out.total_iterations = native_res.total_iterations;
    out.max_residual = native_res.max_residual;
    out.raw_symmetry_error = native_res.raw_symmetry_error;
    out.natoms = native_res.natoms;
    const std::size_t n2 = native_res.force_constants_q.size();
    out.fc_re.resize(n2);
    out.fc_im.resize(n2);
    for (std::size_t i = 0; i < n2; ++i) {
      out.fc_re[i] = native_res.force_constants_q[i].real();
      out.fc_im[i] = native_res.force_constants_q[i].imag();
    }
    return out;
  }

 protected:
  void reset_execution_impl() override { last_converged_state_.reset(); }
  Result execute_impl(bool compute_forces) override {
    return execute_periodic_impl(compute_forces, false);
  }

  Result execute_periodic_impl(bool compute_forces, bool compute_stress) override {
    dft::PeriodicRksOptions options;
    options.xc_functional = xc_functional_;
    options.unrestricted = unrestricted_;
    options.exchange_sr_omega = exchange_sr_omega_;
    options.semilocal_program = semilocal_program_;
    options.cuda_functional_code = cuda_functional_code_;
    options.exact_exchange_fraction = exact_exchange_fraction_;
    options.max_iterations = max_iterations_;
    options.diis_history = diis_history_;
    options.energy_tolerance = energy_tolerance_;
    options.density_tolerance = density_tolerance_;
    options.screening_tolerance = screening_tolerance_;
    options.grid_spec = grid_spec_;
    options.grid_level = grid_level_;
    options.df_metric_threshold = df_metric_threshold_;
    options.compute_forces = compute_forces;
    options.compute_stress = compute_stress;
    options.occupation_scheme = system_.periodic.occupation_scheme;
    options.smearing_width_eh = system_.periodic.smearing_width_eh;
    if (df_memory_budget_bytes_ > 0u) {
      options.df_memory_budget_bytes = static_cast<std::size_t>(df_memory_budget_bytes_);
    }

    dft::PeriodicRksResult periodic_result;
    std::string detail;
    bool ok = false;
    if (backend_ == GENERATIVEQC_BACKEND_CPU_REFERENCE) {
      ok = dft::run_periodic_pbe_rks_cpu(system_, auxiliary_basis_ ? &(*auxiliary_basis_) : nullptr,
                                         options, periodic_result, detail);
    }
#if GENERATIVEQC_HAS_CUDA
    else if (backend_ == GENERATIVEQC_BACKEND_CUDA) {
      ok =
          dft::run_periodic_pbe_rks_cuda(system_, auxiliary_basis_ ? &(*auxiliary_basis_) : nullptr,
                                         device_id_, options, periodic_result, detail);
    }
#endif
    if (!ok) {
      throw MethodError(classify_periodic_dft_error_status(detail),
                        detail.empty() ? "periodic DFT execution failed" : detail);
    }

    Result result;
    result.energy = periodic_result.total_energy;
    if (compute_forces) {
      result.forces = std::move(periodic_result.forces);
    }
    if (compute_stress && periodic_result.has_stress) {
      result.stress = periodic_result.stress;
    }
    double dispersion_energy = 0.0;
    if (dispersion_.has_value() && dispersion_->kind != 0u) {
      core::PeriodicCell cell;
      std::string disp_err;
      if (!core::PeriodicCell::create(system_.periodic.lattice, system_.periodic.pbc, cell,
                                      disp_err)) {
        throw MethodError(GENERATIVEQC_STATUS_INVALID_ARGUMENT, disp_err);
      }
      dft::dispersion::PeriodicDispersionResult disp_res;
      bool budget_exceeded = false;
      bool disp_ok = false;
#if GENERATIVEQC_HAS_CUDA
      if (backend_ == GENERATIVEQC_BACKEND_CUDA) {
        disp_ok = dft::dispersion::evaluate_periodic_dispersion_cuda(
            cell, system_, *dispersion_, device_id_, compute_forces, compute_stress, disp_res,
            disp_err, dispersion_maximum_bytes_, &budget_exceeded);
      } else
#endif
      {
        disp_ok = dft::dispersion::evaluate_periodic_dispersion(
            cell, system_, *dispersion_, compute_forces, compute_stress, disp_res, disp_err,
            dispersion_maximum_bytes_, &budget_exceeded);
      }
      if (!disp_ok) {
        throw MethodError(budget_exceeded ? GENERATIVEQC_STATUS_OUT_OF_MEMORY
                                          : GENERATIVEQC_STATUS_INTERNAL_ERROR,
                          disp_err.empty() ? "periodic dispersion evaluation failed" : disp_err);
      }
      dispersion_energy = disp_res.energy;
      result.energy += disp_res.energy;
      if (compute_forces && disp_res.has_forces) {
        for (std::size_t i = 0; i < result.forces.size(); ++i) {
          result.forces[i] += disp_res.forces[i];
        }
      }
      if (compute_stress && disp_res.has_stress && result.stress.has_value()) {
        for (std::size_t i = 0; i < 9u; ++i) {
          (*result.stress)[i] += disp_res.stress[i];
        }
      }
    }
    result.convergence.iterations = periodic_result.iterations;
    result.convergence.energy_change = periodic_result.energy_change;
    result.convergence.residual_rms = periodic_result.density_rms;
    result.convergence.converged = periodic_result.converged;
    result.physical_residual_rms = periodic_result.residual_rms;
    result.executed_backend = backend_;
    if (periodic_result.converged && periodic_result.has_smearing) {
      generativeqc_periodic_occupation_diagnostic_v1 occ_diag{};
      occ_diag.struct_size = sizeof(generativeqc_periodic_occupation_diagnostic_v1);
      occ_diag.abi_version = GENERATIVEQC_ABI_VERSION;
      occ_diag.available = 1;
      occ_diag.scheme = static_cast<std::uint32_t>(system_.periodic.occupation_scheme);
      occ_diag.smearing_width_eh = system_.periodic.smearing_width_eh;
      occ_diag.fermi_level_eh = periodic_result.fermi_level;
      occ_diag.entropy_energy_eh = periodic_result.entropy_energy;
      occ_diag.internal_energy_eh = periodic_result.internal_energy + dispersion_energy;
      occ_diag.free_energy_eh = periodic_result.total_energy + dispersion_energy;
      result.periodic_occupation_diagnostic = occ_diag;
    }
    if (periodic_result.converged) {
      last_converged_state_ = std::move(periodic_result);
    } else {
      last_converged_state_.reset();
    }
    return result;
  }

 private:
  Capabilities capabilities_;
  core::System system_;
  std::optional<core::System> auxiliary_basis_;
  std::optional<dft::PeriodicRksResult> last_converged_state_;
  generativeqc_backend backend_{GENERATIVEQC_BACKEND_CPU_REFERENCE};
  dft::PeriodicXcFunctional xc_functional_{dft::PeriodicXcFunctional::Pbe};
  bool unrestricted_{false};
  double exchange_sr_omega_{0.11};
  const dft::SemilocalPointProgram* semilocal_program_{nullptr};
  std::uint32_t cuda_functional_code_{0};
  double exact_exchange_fraction_{0.0};
  std::optional<named_ks::Dispersion> dispersion_;
  std::uint64_t dispersion_maximum_bytes_{0};
  int device_id_{0};
  unsigned max_iterations_{100};
  unsigned diis_history_{8};
  double energy_tolerance_{1.0e-9};
  double density_tolerance_{1.0e-6};
  double screening_tolerance_{1.0e-13};
  std::uint64_t df_memory_budget_bytes_{0};
  double df_metric_threshold_{1.0e-9};
  dft::GridSpec grid_spec_{dft::default_grid_spec()};
  unsigned grid_level_{dft::kDefaultTreutlerLevel};
};

}  // namespace

std::unique_ptr<PreparedCalculation> prepare_periodic_pbe_calculation(
    const Capabilities& capabilities, core::ContextState& context, core::System system,
    const generativeqc_method_descriptor& descriptor, const core::System* auxiliary_basis,
    const named_ks::Dispersion* dispersion, std::uint64_t dispersion_maximum_bytes) {
  return std::make_unique<PeriodicPbePreparedCalculation>(capabilities, context, std::move(system),
                                                          descriptor, auxiliary_basis, dispersion,
                                                          dispersion_maximum_bytes);
}

}  // namespace generativeqc::methods::detail
