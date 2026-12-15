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
#include "dft/dispersion/d3_resources.hpp"
#include "dft/dispersion/d4_resources.hpp"
#include "methods/dft_method_preparation.hpp"
#include "methods/method.hpp"
#include "molecule/basis.hpp"
#include "runtime/bounded_workspace.hpp"
#include "scf/initial_guess/huckel_capacity.hpp"
#include "scf/ks_host_resources.hpp"
#include "scf/preliminary_guess.hpp"

namespace generativeqc::api {

/** Native admission for qualified Direct CPU named KS batches.
 *
 * Covers ordinary strict-FP64 Direct CPU LDA/PBE, full-range hybrids
 * (PBE0/B3LYP), named Direct D3/D4 and r2SCAN-3c composites, admitted packed
 * spherical ERIs (retaining the independent packed ERI cap), uncorrected
 * scalar ECPs, and admitted preliminary initial guesses. Hessian response
 * storage is intentionally excluded. The prepared plan must independently
 * authenticate force support for every item.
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
    native_d4_ = program && matches_d4(*program);
    native_d3_ = program && matches_d3(*program);
    const bool semilocal =
        direct_program && program->spin == direct_program->spin && !program->exchange_count;
    packed_cap_ = named.selection.cpu_packed_eri_maximum_bytes;
    if (backend != GENERATIVEQC_BACKEND_CPU_REFERENCE || !program ||
        (!semilocal && !full_range_hybrid && !native_d4_ && !native_d3_ && !r2scan3c_) ||
        (program->dispersion.kind && !native_d4_ && !native_d3_ && !r2scan3c_) ||
        program->pt2.active() || program->nonlocal.variant ||
        named.selection.cpu_df_host_maximum_bytes || named.selection.cpu_df_host_properties ||
        named.selection.host_resources || method.density_fitting_auxiliary_basis ||
        methods::detail::correlation_auxiliary_handle(method))
      throw methods::MethodError(GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                                 "shared host lease requires qualified named Direct CPU KS");
    if (packed_cap_ && (r2scan3c_ || matches_hybrid_d4(*program)))
      throw methods::MethodError(
          GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
          "packed spherical ERIs exclude r2SCAN-3c and hybrid D4 Direct CPU KS leases");

    methods::detail::NativeKsExecutionPlan plan;
    auto options = methods::detail::dft_options(method, backend, plan);
    if (options.density_fitting_mode != GENERATIVEQC_DENSITY_FITTING_NONE ||
        options.precision_mode != GENERATIVEQC_PRECISION_FP64 || options.incremental_direct_jk ||
        plan.nonlocal_correlation || plan.range_exchange || plan.dispersion.kind ||
        plan.spin_channels != program->spin)
      throw methods::MethodError(
          GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
          "shared host lease requires ordinary strict-FP64 Direct CPU KS execution");

    preliminary_ = scf::initial_guess::preliminary_options(method.initial_guess);
    if (preliminary_) {
      if (r2scan3c_)
        throw methods::MethodError(
            GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
            "r2SCAN-3c Direct CPU KS host lease excludes preliminary guesses");
      if (!preliminary_->automatic_cpu && plan.spin_channels != 1)
        throw methods::MethodError(
            GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
            "Direct CPU KS host lease supports explicit preliminary guesses only for RKS");
    }

    grid_ = methods::detail::ks_grid_options(method, options, plan);
    first_ao_derivatives_ = plan.semilocal_family != dft::SemilocalFamily::Lda;
    spins_ = plan.spin_channels;
    diis_ = options.diis_history;
    iterations_ = options.max_iterations;
    tile_ = options.xc_tile_points;
    // Meta-GGA uses the tiled tau path, not the legacy restricted GGA cache.
    const bool meta_gga = dft::semilocal_family_requires_tau(plan.semilocal_family);
    ao_cache_bytes_ = (r2scan3c_ || meta_gga) ? 0 : options.cpu_rks_ao_cache_bytes;
    execution_ = scf::cpu_ks_host_execution(packed_cap_ != 0, forces());
    if (native_d4_ || native_d3_ || r2scan3c_)
      correction_cap_ = named.selection.dispersion_maximum_bytes;
  }

  void append(const core::System& system) {
    const bool ecp = has_ecp(system);
    if (ecp && (native_d4_ || native_d3_ || r2scan3c_))
      throw methods::MethodError(
          GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
          "corrected Direct CPU KS host lease requires all-electron systems");
    const auto orbital = describe(system);
    if (packed_cap_ &&
        (system.basis_representation != core::kSphericalBasis || orbital.maximum_angular > 3))
      throw methods::MethodError(
          GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
          "packed Coulomb ERIs require a real spherical s/p/d/f orbital basis");
    if (packed_cap_) {
      packed_total_ = runtime::size_add(packed_total_, scf::cpu_ks_packed_value_bytes(orbital.aos));
      if (packed_total_ > packed_cap_)
        throw methods::MethodError(GENERATIVEQC_STATUS_OUT_OF_MEMORY,
                                   "packed spherical ERI capacity exceeded");
    }
    std::uint64_t ecp_workspace = 0;
    if (!system.ecp_terms.empty()) {
      if (generativeqc_resource_ecp_workspace_v1(orbital.aos, orbital.cartesian_aos,
                                                 system.atoms.size(), orbital.primitives,
                                                 system.ecp_terms.size(), 0, &ecp_workspace) != 0)
        throw std::overflow_error("Direct CPU KS ECP host workspace overflows native bounds");
    }
    const scf::CpuKsHostResourceShape shape{system.atoms.size(),
                                            orbital.aos,
                                            orbital.cartesian_aos,
                                            orbital.shells,
                                            orbital.primitives,
                                            spins_,
                                            orbital.maximum_angular,
                                            system.ecp_terms.size(),
                                            dft::grid_point_count(system, grid_),
                                            grid_.radial_points,
                                            grid_.angular_polar,
                                            tile_,
                                            diis_,
                                            iterations_,
                                            first_ao_derivatives_,
                                            false,
                                            ecp_workspace};
    fleet_.append(shape, 1, execution_, ao_cache_bytes_);
    if (preliminary_) {
      std::vector<std::int32_t> atomic_numbers;
      atomic_numbers.reserve(system.atoms.size());
      for (const auto& atom : system.atoms) atomic_numbers.push_back(atom.atomic_number);
      std::vector<scf::initial_guess::HuckelShellShape> shell_shapes;
      if (preliminary_->kind == scf::initial_guess::PreliminaryKind::Huckel) {
        shell_shapes.reserve(system.shells.size());
        for (const auto& shell : system.shells)
          shell_shapes.push_back(
              {shell.atom_index, shell.angular_momentum, shell.primitives.size()});
      }
      const scf::initial_guess::CpuPreliminaryBasisShape prelim_shape{
          system.atoms.size(),
          static_cast<std::size_t>(orbital.aos),
          static_cast<std::size_t>(orbital.cartesian_aos),
          static_cast<std::size_t>(orbital.shells),
          static_cast<std::size_t>(orbital.primitives),
          static_cast<unsigned>(orbital.maximum_angular)};
      const auto inv = scf::initial_guess::cpu_direct_preliminary_inventory(
          prelim_shape, *preliminary_, atomic_numbers, shell_shapes, system.basis_representation,
          system.electron_count, system.multiplicity, ecp, static_cast<unsigned>(spins_));
      preliminary_retained_ = runtime::size_add(preliminary_retained_, inv.seed_bytes);
      preliminary_workspace_ = std::max(preliminary_workspace_, inv.workspace_bytes);
    }
    if (correction_cap_) {
      if (system.atoms.empty() ||
          std::any_of(system.atoms.begin(), system.atoms.end(), [](const auto& atom) {
            return atom.atomic_number < 1 || atom.atomic_number > 86;
          }))
        throw methods::MethodError(
            GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
            "Direct CPU KS correction lease rejects the element or atom domain");
      if ((native_d4_ || r2scan3c_) && !dft::dispersion::d4_runtime_atom_count_indexable(
                                           GENERATIVEQC_BACKEND_CPU_REFERENCE, system.atoms.size()))
        throw methods::MethodError(GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                                   "Direct CPU D4 lease exceeds the per-item atom domain");
      correction_atoms_.push_back(static_cast<std::uint32_t>(system.atoms.size()));
    }
    const auto inventory = fleet_.inventory();
    const auto retained = runtime::size_add(inventory[12], preliminary_retained_);
    const auto workspace = runtime::size_add(inventory[13], preliminary_workspace_);
    if (runtime::size_add(retained, workspace) > limit_)
      throw methods::MethodError(GENERATIVEQC_STATUS_OUT_OF_MEMORY,
                                 "native Direct CPU KS host capacity exceeds the local limit");
  }

  generativeqc_property_flags properties() const noexcept { return properties_; }
  bool forces() const noexcept { return properties_ & GENERATIVEQC_PROPERTY_FORCES; }

  std::unique_lock<std::mutex> use_workspace() const { return shared_->use_workspace(); }

  std::shared_ptr<runtime::HostResourceLease> reserve() const {
    const auto inventory = fleet_.inventory();
    auto retained = runtime::size_add(inventory[12], preliminary_retained_);
    const auto workspace = runtime::size_add(inventory[13], preliminary_workspace_);
    if (correction_cap_) {
      constexpr auto backend = GENERATIVEQC_BACKEND_CPU_REFERENCE;
      if (native_d3_) {
        const auto d3 = dft::dispersion::ks_d3_resource_usage(backend, correction_atoms_);
        if (d3.maximum_bytes > *correction_cap_)
          throw methods::MethodError(GENERATIVEQC_STATUS_OUT_OF_MEMORY,
                                     "Direct CPU KS fleet exceeds its equal-share correction cap");
        retained = runtime::size_add(retained, d3.plan_host_bytes);
        retained = runtime::size_add(retained, d3.execution_host_bytes);
      } else {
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
    }
    if (runtime::size_add(retained, workspace) > limit_)
      throw methods::MethodError(GENERATIVEQC_STATUS_OUT_OF_MEMORY,
                                 "native Direct CPU KS host capacity exceeds the local limit");
    try {
      return std::make_shared<runtime::HostResourceLease>(shared_, retained, workspace);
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

  static bool matches_d3(const methods::named_ks::Method& program) {
    if (program.dispersion.kind != 1 && program.dispersion.kind != 2) return false;
    constexpr std::string_view names[] = {"pbe-d3(bj)-rks",   "pbe-d3(bj)-uks",  "pbe-d3(0)-rks",
                                          "pbe-d3(0)-uks",    "pbe0-d3(bj)-rks", "pbe0-d3(bj)-uks",
                                          "b3lyp-d3(bj)-rks", "b3lyp-d3(bj)-uks"};
    for (const auto name : names) {
      const auto* candidate = methods::named_ks::find_method(name);
      if (candidate && candidate->cpu && program.identity == candidate->identity &&
          program.spin == candidate->spin)
        return true;
    }
    return false;
  }

  static bool matches_hybrid_d4(const methods::named_ks::Method& program) {
    if (program.dispersion.kind != 3 || program.dispersion.composite_profile) return false;
    constexpr std::string_view names[] = {"pbe0-d4(bj-eeq-atm)-rks", "pbe0-d4(bj-eeq-atm)-uks",
                                          "b3lyp-d4(bj-eeq-atm)-rks", "b3lyp-d4(bj-eeq-atm)-uks"};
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
  std::uint64_t packed_cap_{0}, packed_total_{0};
  std::optional<std::uint64_t> correction_cap_;
  std::vector<std::uint32_t> correction_atoms_;
  dft::GridSpec grid_;
  std::uint64_t spins_{}, diis_{}, iterations_{}, tile_{}, ao_cache_bytes_{};
  bool first_ao_derivatives_{}, r2scan3c_{}, native_d4_{}, native_d3_{};
  std::optional<scf::initial_guess::PreliminaryOptions> preliminary_;
  std::uint64_t preliminary_retained_{0}, preliminary_workspace_{0};
  scf::KsHostExecution execution_{scf::KsHostExecution::cpu};
  scf::CpuKsHostFleetResources fleet_;
};

}  // namespace generativeqc::api
