#pragma once

#include <algorithm>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <string_view>
#include <vector>

#include "api/host_resources.hpp"
#include "api/named_ks_inputs.hpp"
#include "core/types.hpp"
#include "dft/dispersion/d4_resources.hpp"
#include "methods/dft_method_preparation.hpp"
#include "methods/method.hpp"
#include "molecule/basis.hpp"
#include "runtime/bounded_workspace.hpp"
#include "scf/ks_host_resources.hpp"

namespace generativeqc::api {

/** Native admission for qualified all-electron Direct CPU named KS batches.
 * The direct primal and optional analytic-force layouts come from the shared
 * KS fleet inventory; Hessian response storage is intentionally not part of
 * this lease. The prepared plan must independently authenticate force support.
 */
class CpuKsDirectHostAdmission {
 public:
  CpuKsDirectHostAdmission(const NamedKsInputs& named, generativeqc_backend backend,
                           const generativeqc_host_resources& resources, std::uint64_t limit,
                           generativeqc_property_flags properties)
      : limit_(limit), properties_(properties), shared_(resources.ledger) {
    constexpr auto energy = GENERATIVEQC_PROPERTY_ENERGY;
    constexpr auto energy_and_forces = energy | GENERATIVEQC_PROPERTY_FORCES;
    if (!shared_ || limit_ > std::numeric_limits<std::int64_t>::max() ||
        (properties_ != energy && properties_ != energy_and_forces))
      throw methods::MethodError(GENERATIVEQC_STATUS_INVALID_ARGUMENT,
                                 "invalid Direct CPU KS host admission controls");

    const auto* program = named.program;
    const auto* direct_program =
        program ? methods::named_ks::cpu_df_energy_program(program->identity) : nullptr;
    const auto& method = named.method.base;
    const bool full_range_hybrid = program && matches_full_range_hybrid(*program);
    r2scan3c_ = program && methods::named_ks::cpu_r2scan3c_host_program(program->identity);
    const bool native_d4 = program && matches_d4(*program);
    const bool semilocal =
        direct_program && program->spin == direct_program->spin && !program->exchange_count;
    if (backend != GENERATIVEQC_BACKEND_CPU_REFERENCE || !program ||
        (!semilocal && !full_range_hybrid && !native_d4 && !r2scan3c_) ||
        (program->dispersion.kind && !native_d4 && !r2scan3c_) || program->nonlocal.variant ||
        named.selection.cpu_packed_eri_maximum_bytes || named.selection.cpu_df_host_maximum_bytes ||
        named.selection.cpu_df_host_properties || named.selection.host_resources ||
        method.density_fitting_auxiliary_basis ||
        (method.initial_guess && method.initial_guess->kind))
      throw methods::MethodError(
          GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
          "shared host lease requires qualified named all-electron Direct CPU KS");

    methods::detail::NativeKsExecutionPlan plan;
    auto options = methods::detail::dft_options(method, backend, plan);
    if (options.density_fitting_mode != GENERATIVEQC_DENSITY_FITTING_NONE ||
        options.precision_mode != GENERATIVEQC_PRECISION_FP64 || options.incremental_direct_jk ||
        options.preliminary_guess || plan.nonlocal_correlation || plan.range_exchange ||
        plan.dispersion.kind || plan.spin_channels != program->spin)
      throw methods::MethodError(
          GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
          "shared host lease requires ordinary strict-FP64 Direct CPU KS execution");

    grid_ = methods::detail::ks_grid_options(method, options, plan);
    first_ao_derivatives_ = plan.semilocal_family != dft::SemilocalFamily::Lda;
    spins_ = plan.spin_channels;
    diis_ = options.diis_history;
    iterations_ = options.max_iterations;
    tile_ = options.xc_tile_points;
    // Meta-GGA uses the tiled tau path, not the legacy restricted GGA cache.
    const bool meta_gga = dft::semilocal_family_requires_tau(plan.semilocal_family);
    ao_cache_bytes_ = (r2scan3c_ || meta_gga) ? 0 : options.cpu_rks_ao_cache_bytes;
    execution_ = scf::cpu_ks_host_execution(false, forces());
    if (native_d4 || r2scan3c_) correction_cap_ = named.selection.dispersion_maximum_bytes;
  }

  void append(const core::System& system) {
    if (has_ecp(system))
      throw methods::MethodError(GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                                 "shared Direct CPU KS host lease requires all-electron systems");
    const auto orbital = describe(system);
    const scf::CpuKsHostResourceShape shape{system.atoms.size(),
                                            orbital.aos,
                                            orbital.cartesian_aos,
                                            orbital.shells,
                                            orbital.primitives,
                                            spins_,
                                            orbital.maximum_angular,
                                            0,
                                            dft::grid_point_count(system, grid_),
                                            grid_.radial_points,
                                            grid_.angular_polar,
                                            tile_,
                                            diis_,
                                            iterations_,
                                            first_ao_derivatives_,
                                            false,
                                            0};
    fleet_.append(shape, 1, execution_, ao_cache_bytes_);
    if (correction_cap_) {
      if (system.atoms.empty() || !dft::dispersion::d4_runtime_atom_count_indexable(
                                      GENERATIVEQC_BACKEND_CPU_REFERENCE, system.atoms.size()))
        throw methods::MethodError(GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                                   "Direct CPU D4 lease exceeds the per-item atom domain");
      correction_atoms_.push_back(static_cast<std::uint32_t>(system.atoms.size()));
    }
    if (fleet_.inventory()[14] > limit_)
      throw methods::MethodError(GENERATIVEQC_STATUS_OUT_OF_MEMORY,
                                 "native Direct CPU KS host capacity exceeds the local limit");
  }

  generativeqc_property_flags properties() const noexcept { return properties_; }
  bool forces() const noexcept { return properties_ & GENERATIVEQC_PROPERTY_FORCES; }

  std::unique_lock<std::mutex> use_workspace() const { return shared_->use_workspace(); }

  std::shared_ptr<runtime::HostResourceLease> reserve() const {
    const auto inventory = fleet_.inventory();
    auto retained = inventory[12];
    if (correction_cap_) {
      constexpr auto backend = GENERATIVEQC_BACKEND_CPU_REFERENCE;
      const auto correction = [&] {
        if (r2scan3c_)
          return dft::dispersion::ks_r2scan3c_resource_usage(backend, correction_atoms_);
        const auto d4 = dft::dispersion::ks_d4_resource_usage(backend, correction_atoms_);
        return dft::dispersion::R2scan3cCorrectionResourceUsage{d4, 0, 0, d4.maximum_bytes};
      }();
      if (correction.minimum_maximum_bytes > *correction_cap_)
        throw methods::MethodError(GENERATIVEQC_STATUS_OUT_OF_MEMORY,
                                   "Direct CPU KS fleet exceeds its equal-share correction cap");
      // The prepared correction owners remain live while another batch uses KS scratch.
      retained = runtime::size_add(retained, correction.d4.plan_host_bytes);
      retained = runtime::size_add(retained, correction.d4.execution_host_bytes);
      retained = runtime::size_add(retained, correction.gcp_host_bytes);
    }
    if (runtime::size_add(retained, inventory[13]) > limit_)
      throw methods::MethodError(GENERATIVEQC_STATUS_OUT_OF_MEMORY,
                                 "native Direct CPU KS host capacity exceeds the local limit");
    try {
      return std::make_shared<runtime::HostResourceLease>(shared_, retained, inventory[13]);
    } catch (const std::bad_alloc&) {
      throw methods::MethodError(GENERATIVEQC_STATUS_OUT_OF_MEMORY,
                                 "shared host capacity exceeded");
    }
  }

 private:
  /** Exact catalog identities share one dense full-range ERI block for J/K.
   * A carrier, a hybrid label or an exchange fraction alone is not admission.
   */
  static bool matches_full_range_hybrid(const methods::named_ks::Method& program) {
    constexpr std::string_view names[] = {"pbe0-rks",   "pbe0-uks",   "b3lyp-rks", "b3lyp-uks",
                                          "m06-2x-rks", "m06-2x-uks", "mn15-rks",  "mn15-uks"};
    for (const auto name : names) {
      const auto* candidate = methods::named_ks::find_method(name);
      if (candidate && candidate->cpu && program.identity == candidate->identity &&
          program.spin == candidate->spin)
        return true;
    }
    return false;
  }

  static bool matches_d4(const methods::named_ks::Method& program) {
    if (program.dispersion.kind != 3 || program.dispersion.composite_profile) return false;
    constexpr std::string_view names[] = {"pbe-d4(bj-eeq-atm)-rks",    "pbe-d4(bj-eeq-atm)-uks",
                                          "pbe0-d4(bj-eeq-atm)-rks",   "pbe0-d4(bj-eeq-atm)-uks",
                                          "b3lyp-d4(bj-eeq-atm)-rks",  "b3lyp-d4(bj-eeq-atm)-uks",
                                          "r2scan-d4(bj-eeq-atm)-rks", "r2scan-d4(bj-eeq-atm)-uks"};
    for (const auto name : names) {
      const auto* candidate = methods::named_ks::find_method(name);
      if (candidate && candidate->cpu && program.identity == candidate->identity &&
          program.spin == candidate->spin)
        return true;
    }
    return false;
  }

  struct OrbitalShape {
    std::uint64_t aos{}, cartesian_aos{}, shells{}, primitives{}, maximum_angular{};
  };

  static bool has_ecp(const core::System& system) {
    return !system.ecp_terms.empty() ||
           std::any_of(system.atoms.begin(), system.atoms.end(),
                       [](const auto& atom) { return atom.ecp_core != 0; });
  }

  static OrbitalShape describe(const core::System& system) {
    OrbitalShape shape{molecule::ao_count(system), molecule::cartesian_ao_count(system),
                       system.shells.size(), 0, 0};
    for (const auto& shell : system.shells) {
      shape.primitives = runtime::size_add(shape.primitives, shell.primitives.size());
      shape.maximum_angular =
          std::max<std::uint64_t>(shape.maximum_angular, shell.angular_momentum);
    }
    return shape;
  }

  std::uint64_t limit_;
  generativeqc_property_flags properties_;
  std::shared_ptr<runtime::HostResourceLedger> shared_;
  std::optional<std::uint64_t> correction_cap_;
  std::vector<std::uint32_t> correction_atoms_;
  dft::GridSpec grid_;
  std::uint64_t spins_{}, diis_{}, iterations_{}, tile_{}, ao_cache_bytes_{};
  bool first_ao_derivatives_{}, r2scan3c_{};
  scf::KsHostExecution execution_{scf::KsHostExecution::cpu};
  scf::CpuKsHostFleetResources fleet_;
};

}  // namespace generativeqc::api
