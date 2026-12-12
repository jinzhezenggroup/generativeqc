#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <vector>

#include "api/host_resources.hpp"
#include "methods/method.hpp"
#include "methods/scf_common_options.hpp"
#include "molecule/basis.hpp"
#include "scf/hf_host_resources.hpp"
#include "scf/initial_guess/huckel_capacity.hpp"
#include "scf/preliminary_guess.hpp"

namespace generativeqc::api {

/** Native admission for qualified FP64 CPU RHF/UHF calculations and batches.
 *
 * Covers Direct all-electron and scalar-ECP RHF/UHF, all-electron CPU
 * density-fitted RHF/UHF (with explicit or orbital auxiliary basis), and
 * supported preliminary initial-guess seeds/scratch (explicit/automatic CPU
 * guesses on Direct RHF and Hcore/Huckel on fitted RHF). Capacity is derived
 * solely from validated native systems and method controls before any provider
 * preparation allocates storage.
 */
class CpuHfHostAdmission {
 public:
  CpuHfHostAdmission(core::Backend backend, const generativeqc_method_descriptor& method,
                     const generativeqc_host_resources& resources,
                     std::uint64_t limit = std::numeric_limits<std::int64_t>::max())
      : limit_(limit), shared_(resources.ledger) {
    if (!shared_ || limit_ > std::numeric_limits<std::int64_t>::max())
      throw methods::MethodError(GENERATIVEQC_STATUS_INVALID_ARGUMENT,
                                 "invalid CPU HF host admission controls");
    const auto df_mode = methods::detail::checked_density_fitting_mode(method);
    const auto precision = methods::detail::checked_precision_mode(method);
    if (backend != GENERATIVEQC_BACKEND_CPU_REFERENCE ||
        (method.method != GENERATIVEQC_METHOD_RHF && method.method != GENERATIVEQC_METHOD_UHF) ||
        (df_mode != GENERATIVEQC_DENSITY_FITTING_NONE &&
         df_mode != GENERATIVEQC_DENSITY_FITTING_CPU_REFERENCE) ||
        precision != GENERATIVEQC_PRECISION_FP64 || method.ks_options ||
        methods::detail::correlation_auxiliary_handle(method) ||
        (df_mode == GENERATIVEQC_DENSITY_FITTING_NONE && method.density_fitting_auxiliary_basis))
      throw methods::MethodError(GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                                 "host lease requires Direct or CPU-fitted FP64 CPU RHF or UHF");

    fitted_ = df_mode == GENERATIVEQC_DENSITY_FITTING_CPU_REFERENCE;
    spins_ = method.method == GENERATIVEQC_METHOD_UHF ? 2u : 1u;
    diis_history_ = methods::detail::common_scf_options(method).diis_history;
    preliminary_ = scf::initial_guess::preliminary_options(method.initial_guess);
    if (preliminary_ && !preliminary_->automatic_cpu) {
      if (spins_ != 1)
        throw methods::MethodError(
            GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
            "CPU HF host lease supports explicit preliminary guesses only for restricted RHF");
      if (fitted_ && preliminary_->kind != scf::initial_guess::PreliminaryKind::Huckel)
        throw methods::MethodError(
            GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
            "fitted CPU RHF host lease admits only Hcore or Huckel preliminary guesses");
    }
  }

  void append(const core::System& system, const core::System* auxiliary) {
    using scf::hf_host_resource_detail::sum;
    if (system.atoms.empty() || system.shells.empty())
      throw methods::MethodError(GENERATIVEQC_STATUS_INVALID_ARGUMENT,
                                 "CPU HF host lease requires a nonempty molecular basis");
    const auto unpaired = static_cast<std::int64_t>(system.multiplicity) - 1;
    if ((spins_ == 1 && unpaired != 0) || system.electron_count < 0 ||
        unpaired > system.electron_count || (system.electron_count - unpaired) % 2 != 0)
      throw methods::MethodError(GENERATIVEQC_STATUS_INVALID_ARGUMENT,
                                 "invalid spin or electron count for CPU HF host lease");

    const auto orbital = describe(system);
    if (orbital.angular > 4)
      throw methods::MethodError(GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                                 "CPU HF host lease requires a through-g orbital basis");
    if (static_cast<std::uint64_t>((system.electron_count + unpaired) / 2) > orbital.aos)
      throw methods::MethodError(GENERATIVEQC_STATUS_INVALID_ARGUMENT,
                                 "electron count exceeds CPU HF orbital basis capacity");

    const bool ecp = has_ecp(system);
    if (fitted_ && ecp)
      throw methods::MethodError(GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                                 "ECP density-fitting CPU HF host lease is not qualified");

    std::uint64_t ecp_workspace = 0;
    if (!system.ecp_terms.empty()) {
      if (generativeqc_resource_ecp_workspace_v1(orbital.aos, orbital.cartesian_aos,
                                                 system.atoms.size(), orbital.primitives,
                                                 system.ecp_terms.size(), 0, &ecp_workspace) != 0)
        throw std::overflow_error("CPU HF ECP host workspace overflows native bounds");
    }

    if (fitted_) {
      if (auxiliary) validate_auxiliary(system, *auxiliary);
      const core::System& aux_system = auxiliary ? *auxiliary : system;
      if (has_ecp(aux_system))
        throw methods::MethodError(GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                                   "fitted CPU HF auxiliary basis cannot contain ECP potentials");
      const auto aux = describe(aux_system);
      if (aux.angular > 4)
        throw methods::MethodError(GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                                   "fitted CPU HF host lease requires a through-g auxiliary basis");
      fleet_.append({{system.atoms.size(), orbital.aos, orbital.cartesian_aos, spins_,
                      orbital.angular, diis_history_, aux.aos, aux.cartesian_aos, aux.angular, 0},
                     orbital.shells,
                     orbital.primitives,
                     aux.shells,
                     aux.primitives});
    } else {
      fleet_.append({{system.atoms.size(), orbital.aos, orbital.cartesian_aos, spins_,
                      orbital.angular, diis_history_, 0, 0, 0, ecp_workspace},
                     orbital.shells,
                     orbital.primitives,
                     0,
                     0});
    }

    if (preliminary_) {
      // Automatic non-Huckel policies (such as AUTO_CPU / MINAO) decline cleanly
      // to Hcore on fitted targets inside resolve_automatic_preliminary_guess.
      const bool auto_declined_fitted =
          fitted_ && preliminary_->automatic_cpu &&
          preliminary_->kind != scf::initial_guess::PreliminaryKind::Huckel;
      if (!auto_declined_fitted) {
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
        const scf::initial_guess::CpuPreliminaryBasisShape shape{
            system.atoms.size(),
            static_cast<std::size_t>(orbital.aos),
            static_cast<std::size_t>(orbital.cartesian_aos),
            static_cast<std::size_t>(orbital.shells),
            static_cast<std::size_t>(orbital.primitives),
            static_cast<unsigned>(orbital.angular)};
        const auto inv = scf::initial_guess::cpu_direct_preliminary_inventory(
            shape, *preliminary_, atomic_numbers, shell_shapes, system.basis_representation,
            system.electron_count, system.multiplicity, ecp, spins_);
        preliminary_retained_ = sum({preliminary_retained_, inv.seed_bytes});
        preliminary_workspace_ = std::max(preliminary_workspace_, inv.workspace_bytes);
      }
    }

    if (inventory()[2] > limit_)
      throw methods::MethodError(GENERATIVEQC_STATUS_OUT_OF_MEMORY,
                                 "CPU HF host capacity exceeds the local limit");
  }

  /** Retained bytes, serialized workspace bytes, and total peak bytes. */
  [[nodiscard]] std::array<std::uint64_t, 3> inventory() const {
    using scf::hf_host_resource_detail::sum;
    const auto base = fleet_.inventory();
    const auto retained = sum({base[0], preliminary_retained_});
    const auto workspace = sum({base[1], preliminary_workspace_});
    return {retained, workspace, sum({retained, workspace})};
  }

  std::unique_lock<std::mutex> use_workspace() const { return shared_->use_workspace(); }

  std::shared_ptr<runtime::HostResourceLease> reserve() const {
    const auto [retained, workspace, peak] = inventory();
    if (peak > limit_)
      throw methods::MethodError(GENERATIVEQC_STATUS_OUT_OF_MEMORY,
                                 "CPU HF host capacity exceeds the local limit");
    try {
      return std::make_shared<runtime::HostResourceLease>(shared_, retained, workspace);
    } catch (const std::bad_alloc&) {
      throw methods::MethodError(GENERATIVEQC_STATUS_OUT_OF_MEMORY,
                                 "CPU HF shared host capacity exceeds the limit");
    }
  }

 private:
  struct BasisShape {
    std::uint64_t aos{}, cartesian_aos{}, shells{}, primitives{}, angular{};
  };

  static bool has_ecp(const core::System& system) {
    return !system.ecp_terms.empty() ||
           std::ranges::any_of(system.atoms, [](const auto& atom) { return atom.ecp_core != 0; });
  }

  static BasisShape describe(const core::System& system) {
    BasisShape shape{molecule::ao_count(system), molecule::cartesian_ao_count(system),
                     system.shells.size(), 0, 0};
    for (const auto& shell : system.shells) {
      shape.angular = std::max<std::uint64_t>(shape.angular, shell.angular_momentum);
      shape.primitives =
          scf::hf_host_resource_detail::sum({shape.primitives, shell.primitives.size()});
    }
    return shape;
  }

  static void validate_auxiliary(const core::System& orbital, const core::System& auxiliary) {
    if (auxiliary.atoms.size() != orbital.atoms.size())
      throw methods::MethodError(GENERATIVEQC_STATUS_INVALID_ARGUMENT,
                                 "density-fitting auxiliary basis must contain the same atoms");
    for (std::size_t atom = 0; atom < orbital.atoms.size(); ++atom) {
      if (auxiliary.atoms[atom].atomic_number != orbital.atoms[atom].atomic_number ||
          auxiliary.atoms[atom].position != orbital.atoms[atom].position)
        throw methods::MethodError(
            GENERATIVEQC_STATUS_INVALID_ARGUMENT,
            "density-fitting auxiliary basis must share the system geometry");
    }
    for (const core::Shell& shell : auxiliary.shells) {
      if (shell.atom_index >= orbital.atoms.size())
        throw methods::MethodError(GENERATIVEQC_STATUS_INVALID_ARGUMENT,
                                   "density-fitting auxiliary shell atom is out of range");
    }
  }

  std::uint64_t limit_;
  std::shared_ptr<runtime::HostResourceLedger> shared_;
  bool fitted_{};
  std::uint32_t spins_{1};
  std::uint32_t diis_history_{};
  std::optional<scf::initial_guess::PreliminaryOptions> preliminary_;
  scf::CpuHfHostFleetResources fleet_;
  std::uint64_t preliminary_retained_{0}, preliminary_workspace_{0};
};

}  // namespace generativeqc::api
