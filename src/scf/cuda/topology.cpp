#include "scf/cuda/topology.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>

#include "generated_direct_resident_psss_schedule.cuh"
#include "molecule/basis.hpp"
#include "runtime/bounded_workspace.hpp"
#include "scf/cuda/direct_constants.hpp"

namespace generativeqc::scf::cuda_execution {

static_assert(kResidentPsssThreads >= kMinimumResidentPsssKetChunk,
              "resident PSSS chunks must be wide enough for the host capacity quote");

std::size_t checked_expanded_primitive_references(const std::vector<core::System>& systems) {
  std::size_t expanded_primitive_references = 0;
  for (const core::System& system : systems) {
    for (const core::Shell& shell : system.shells) {
      std::size_t shell_references = 0;
      if (!generativeqc::runtime::checked_multiply(
              molecule::cartesian_count(shell.angular_momentum), shell.primitives.size(),
              shell_references) ||
          !generativeqc::runtime::checked_add(expanded_primitive_references, shell_references,
                                              expanded_primitive_references)) {
        throw std::overflow_error("expanded CUDA primitive reference count overflowed");
      }
    }
  }

  return expanded_primitive_references;
}

/** Prepare immutable batch metadata without CUDA compilation; numerical kernels consume the
 * resulting views. */
bool make_direct_force_resident_bra_schedule(const HostBatch& host,
                                             std::vector<PsssResidentTask>& tasks,
                                             std::vector<std::uint32_t>& ket_pairs,
                                             std::size_t& bra_primitive_pair_capacity,
                                             std::size_t byte_budget, bool include_tasks) {
  tasks.clear();
  ket_pairs.clear();
  bra_primitive_pair_capacity = 0U;
  const auto& offsets = host.system_shell_pair_offsets;
  const auto pairs = host.shell_pair_first.size();
  if (offsets.empty() || offsets.front() != 0 || offsets.back() < 0 ||
      static_cast<std::size_t>(offsets.back()) != pairs || host.shell_pair_second.size() != pairs ||
      host.shell_pair_primitive_offsets.size() != pairs + 1U)
    return false;
  std::size_t task_count = 0U, ket_count = 0U, maximum_bra_pairs = 0U;
  for (std::size_t system = 0; system + 1U < offsets.size(); ++system) {
    if (offsets[system] < 0 || offsets[system + 1U] < offsets[system] ||
        static_cast<std::size_t>(offsets[system + 1U]) > pairs)
      return false;
    std::size_t bras = 0U, kets = 0U;
    for (auto pair = offsets[system]; pair < offsets[system + 1U]; ++pair) {
      if (static_cast<std::size_t>(pair) > std::numeric_limits<std::uint32_t>::max()) return false;
      const auto first = host.shell_pair_first[pair], second = host.shell_pair_second[pair];
      if (first < 0 || second < 0 || static_cast<std::size_t>(first) >= host.shell_angular.size() ||
          static_cast<std::size_t>(second) >= host.shell_angular.size())
        return false;
      const unsigned order = host.shell_angular[first] + host.shell_angular[second];
      if (order == 0U) ++kets;
      if (order == 1U) {
        const auto primitives =
            host.shell_pair_primitive_offsets[pair + 1U] - host.shell_pair_primitive_offsets[pair];
        if (primitives <= 0) return false;
        maximum_bra_pairs = std::max(maximum_bra_pairs, static_cast<std::size_t>(primitives));
        ++bras;
      }
    }
    const std::size_t chunks = kets / kResidentPsssThreads + (kets % kResidentPsssThreads != 0U);
    std::size_t system_tasks = 0U;
    if ((include_tasks && !runtime::checked_multiply(bras, chunks, system_tasks)) ||
        !runtime::checked_add(task_count, system_tasks, task_count) ||
        !runtime::checked_add(ket_count, kets, ket_count) ||
        task_count > std::numeric_limits<std::uint32_t>::max() ||
        ket_count > std::numeric_limits<std::uint32_t>::max())
      return false;
  }
  std::size_t task_bytes = 0U, ket_bytes = 0U, bytes = 0U;
  if (!runtime::checked_multiply(task_count, sizeof(PsssResidentTask), task_bytes) ||
      !runtime::checked_multiply(ket_count, sizeof(std::uint32_t), ket_bytes) ||
      !runtime::checked_add(task_bytes, ket_bytes, bytes) || bytes > byte_budget)
    return false;

  tasks.reserve(task_count);
  ket_pairs.reserve(ket_count);
  for (std::size_t system = 0; system + 1U < offsets.size(); ++system) {
    const auto ket_begin = ket_pairs.size();
    for (auto pair = offsets[system]; pair < offsets[system + 1U]; ++pair) {
      const auto first = host.shell_pair_first[pair], second = host.shell_pair_second[pair];
      if (host.shell_angular[first] + host.shell_angular[second] == 0U)
        ket_pairs.push_back(static_cast<std::uint32_t>(pair));
    }
    if (!include_tasks) continue;
    const auto system_kets = ket_pairs.size() - ket_begin;
    for (auto pair = offsets[system]; pair < offsets[system + 1U]; ++pair) {
      const auto first = host.shell_pair_first[pair], second = host.shell_pair_second[pair];
      if (host.shell_angular[first] + host.shell_angular[second] != 1U) continue;
      for (std::size_t ket = 0; ket < system_kets; ket += kResidentPsssThreads) {
        tasks.push_back({static_cast<std::uint32_t>(pair),
                         static_cast<std::uint32_t>(ket_begin + ket),
                         static_cast<std::uint32_t>(
                             std::min<std::size_t>(kResidentPsssThreads, system_kets - ket))});
      }
    }
  }
  bra_primitive_pair_capacity = maximum_bra_pairs;
  return true;
}

bool pack_host_batch(const std::vector<core::System>& systems,
                     const std::vector<const std::vector<double>*>& initial_densities,
                     HostBatch& host, bool unrestricted, bool matrix_direct,
                     bool require_direct_transform, ResidentPsssPolicy resident_psss,
                     HostBasisPacking packing, const runtime::CudaTargetInfo& target,
                     cuda_policy::SmallHfProfitabilityProfile profile,
                     const cuda_policy::HfMatrixProfileAdmission& matrix_profile,
                     bool allow_persistent_eri) {
  if (systems.empty() || systems.size() != initial_densities.size()) return false;
  const bool df_values = packing == HostBasisPacking::DfValues;
  // The DF owner independently expands public spherical AOs after packing.
  // Enforce Cartesian metadata here so the legacy three-term AO ABI remains
  // valid; g public transforms have their own bounded six-term records.
  if (packing != HostBasisPacking::Scf &&
      ((unrestricted && df_values) || !matrix_direct || require_direct_transform ||
       std::any_of(systems.begin(), systems.end(),
                   [](const auto& system) {
                     return system.basis_representation != GENERATIVEQC_BASIS_CARTESIAN;
                   }) ||
       std::any_of(initial_densities.begin(), initial_densities.end(),
                   [](const auto* density) { return density != nullptr; })))
    return false;
  if (std::any_of(systems.begin(), systems.end(),
                  [](const auto& s) { return !s.ecp_terms.empty(); }))
    host.ecp_systems = systems;
  host.nbf = molecule::ao_count(systems.front());
  host.direct_nbf = molecule::cartesian_ao_count(systems.front());
  host.spin_count = unrestricted ? 2 : 1;
  host.persistent_force_angular_order_count = kPersistentForceAngularOrderCount;
  host.persistent_fock_angular_order_count = kPersistentFockAngularOrderCount;
  std::size_t fock_states = 0;
  if (!runtime::checked_multiply(systems.size(), host.spin_count, fock_states)) return false;
  if (!df_values && !matrix_direct) {
    if (const auto* admitted =
            matrix_profile.for_workload(target, host.nbf, systems.size(), fock_states)) {
      host.matrix_profile = *admitted;
      profile.matrix = host.matrix_profile->matrix_profile();
      const auto& topology = host.matrix_profile->direct_jk;
      profile.fallback_persistent_eri_ao_limit = topology.persistent_eri_ao_limit;
      profile.maximum_persistent_eri_bytes = topology.maximum_persistent_eri_bytes;
      host.persistent_force_angular_order_count = topology.force_angular_order_count;
      host.persistent_fock_angular_order_count = topology.fock_angular_order_count;
    }
    const auto resolved = cuda_policy::resolve_small_hf_profitability(
        target, {host.nbf, fock_states, systems.size(), fock_states}, profile);
    host.persistent_eri = allow_persistent_eri && resolved.persistent_eri;
    host.matrix_admission = resolved.matrix;
  } else if (!df_values) {
    // Matrix-only reference exporters own a separate capacity/initialization
    // contract. Keep that path free of Direct-HF calibration and ERI policy.
    host.matrix_admission =
        tensor::CudaMatrixProductAdmission::resolve(target, host.nbf, fock_states, profile.matrix);
  }
  if (host.nbf == 0 || host.direct_nbf == 0 ||
      host.nbf > static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
      host.direct_nbf > static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
      systems.size() > static_cast<std::size_t>(std::numeric_limits<int>::max()))
    return false;
  const std::size_t matrix_size = host.nbf * host.nbf;
  host.atom_offsets.push_back(0);
  host.system_shell_offsets.push_back(0);
  host.shell_ao_offsets.push_back(0);
  host.shell_direct_ao_offsets.push_back(0);
  host.shell_primitive_offsets.push_back(0);
  host.system_shell_pair_offsets.push_back(0);
  host.system_shell_quartet_offsets.push_back(0);
  host.system_shell_pair_block_offsets.push_back(0);
  host.system_shell_pair_block_quartet_offsets.push_back(0);
  host.shell_pair_primitive_offsets.push_back(0);
  if (!df_values) host.warm_density.resize(systems.size() * host.spin_count * matrix_size, 0.0);
  // A resource/profile rejection must prepare the same Cartesian transform
  // used by the direct execution fallback, even below the default AO crossover.
  if (!matrix_direct && host.direct_nbf != host.nbf &&
      (require_direct_transform || !host.persistent_eri)) {
    host.ao_to_direct_transform.resize(systems.size() * host.nbf * host.direct_nbf, 0.0);
  }
  for (std::size_t system_index = 0; system_index < systems.size(); ++system_index) {
    const core::System& system = systems[system_index];
    if (molecule::ao_count(system) != host.nbf ||
        molecule::cartesian_ao_count(system) != host.direct_nbf || system.electron_count <= 0) {
      return false;
    }
    const int spin_excess = static_cast<int>(system.multiplicity) - 1;
    if ((!unrestricted && (system.electron_count % 2 != 0 || system.multiplicity != 1)) ||
        (unrestricted && (spin_excess < 0 || spin_excess > system.electron_count ||
                          ((system.electron_count + spin_excess) & 1) != 0))) {
      return false;
    }
    const std::int64_t atom_base = static_cast<std::int64_t>(host.atomic_numbers.size());
    for (const core::Atom& atom : system.atoms) {
      host.atom_systems.push_back(static_cast<std::int32_t>(system_index));
      host.atomic_numbers.push_back(atom.ionic_charge());
      host.positions.insert(host.positions.end(), atom.position.begin(), atom.position.end());
    }
    host.atom_offsets.push_back(static_cast<std::int64_t>(host.atomic_numbers.size()));
    const std::size_t system_ao_begin = host.ao_shells.size();
    const std::size_t system_direct_ao_begin = host.direct_ao_shells.size();
    const std::size_t system_shell_begin = host.shell_atoms.size();
    for (const core::Shell& shell : system.shells) {
      const auto maximum_angular = packing == HostBasisPacking::DfValues ? 5U
                                   : packing == HostBasisPacking::OneElectronValues
                                       ? 4U
                                       : kMaximumAngularMomentum;
      if (shell.angular_momentum > maximum_angular || shell.atom_index >= system.atoms.size())
        return false;
      if (host.shell_atoms.size() >=
          static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) {
        return false;
      }
      const std::int32_t shell_index = static_cast<std::int32_t>(host.shell_atoms.size());
      host.shell_atoms.push_back(atom_base + static_cast<std::int64_t>(shell.atom_index));
      host.shell_angular.push_back(static_cast<std::uint8_t>(shell.angular_momentum));
      for (const core::Primitive& primitive : shell.primitives) {
        host.primitive_exponents.push_back(primitive.exponent);
        host.primitive_coefficients.push_back(primitive.coefficient);
      }
      host.shell_primitive_offsets.push_back(
          static_cast<std::int64_t>(host.primitive_exponents.size()));
      const std::vector<molecule::CartesianComponent> cartesian_components =
          molecule::cartesian_components(shell.angular_momentum);
      const std::size_t direct_shell_begin = host.direct_ao_shells.size() - system_direct_ao_begin;
      for (const molecule::CartesianComponent& component : cartesian_components) {
        host.direct_ao_shells.push_back(shell_index);
        host.direct_ao_angular.push_back(static_cast<std::uint8_t>(component[0]));
        host.direct_ao_angular.push_back(static_cast<std::uint8_t>(component[1]));
        host.direct_ao_angular.push_back(static_cast<std::uint8_t>(component[2]));
        host.direct_ao_coefficients.push_back(
            molecule::cartesian_component_normalization(component));
      }
      host.shell_direct_ao_offsets.push_back(
          static_cast<std::int64_t>(host.direct_ao_shells.size()));
      for (const molecule::AoExpansion& expansion :
           molecule::ao_expansions(shell.angular_momentum, system.basis_representation)) {
        if (expansion.empty() || expansion.size() > kMaximumAoExpansionTerms) {
          return false;
        }
        const std::size_t target_ao = host.ao_shells.size() - system_ao_begin;
        host.ao_shells.push_back(shell_index);
        host.ao_term_counts.push_back(static_cast<std::uint8_t>(expansion.size()));
        for (std::size_t term_index = 0; term_index < kMaximumAoExpansionTerms; ++term_index) {
          if (term_index < expansion.size()) {
            const molecule::CartesianExpansionTerm& term = expansion[term_index];
            host.ao_term_angular.push_back(static_cast<std::uint8_t>(term.component[0]));
            host.ao_term_angular.push_back(static_cast<std::uint8_t>(term.component[1]));
            host.ao_term_angular.push_back(static_cast<std::uint8_t>(term.component[2]));
            host.ao_term_coefficients.push_back(
                term.coefficient * molecule::cartesian_component_normalization(term.component));
            if (!host.ao_to_direct_transform.empty()) {
              const auto component = std::find(cartesian_components.begin(),
                                               cartesian_components.end(), term.component);
              if (component == cartesian_components.end()) return false;
              const std::size_t direct_ao =
                  direct_shell_begin +
                  static_cast<std::size_t>(component - cartesian_components.begin());
              const std::size_t transform_offset = system_index * host.nbf * host.direct_nbf;
              host.ao_to_direct_transform[transform_offset + target_ao + direct_ao * host.nbf] =
                  term.coefficient;
            }
          } else {
            host.ao_term_angular.insert(host.ao_term_angular.end(), {0, 0, 0});
            host.ao_term_coefficients.push_back(0.0);
          }
        }
      }
      host.shell_ao_offsets.push_back(static_cast<std::int64_t>(host.ao_shells.size()));
    }
    if (host.ao_shells.size() - system_ao_begin != host.nbf ||
        host.direct_ao_shells.size() - system_direct_ao_begin != host.direct_nbf) {
      return false;
    }
    host.system_shell_offsets.push_back(static_cast<std::int64_t>(host.shell_atoms.size()));
    // Values do not consume shell pairs, quartets, occupation or warm state.
    // Skip their construction, rather than merely omitting device uploads.
    if (df_values) continue;
    if (matrix_direct && resident_psss == ResidentPsssPolicy::Skip) {
      // The DF source knows its complete pair inventory before packing. Avoid
      // old/new vector-buffer overlap that a construction preflight cannot
      // infer from a final capacity sample. Other SCF packing modes are unchanged.
      const auto shells = host.shell_atoms.size() - system_shell_begin;
      std::size_t plus_one = 0, pairs = 0, total = 0, offsets = 0;
      if (!runtime::checked_add(shells, 1, plus_one) ||
          !runtime::checked_multiply(shells, plus_one, pairs) ||
          !runtime::checked_add(host.shell_pair_first.size(), pairs / 2, total) ||
          !runtime::checked_add(total, 1, offsets))
        return false;
      host.shell_pair_systems.reserve(total);
      host.shell_pair_first.reserve(total);
      host.shell_pair_second.reserve(total);
      host.shell_pair_primitive_offsets.reserve(offsets);
    }
    for (std::size_t first = system_shell_begin; first < host.shell_atoms.size(); ++first) {
      for (std::size_t second = system_shell_begin; second <= first; ++second) {
        host.shell_pair_systems.push_back(static_cast<std::int32_t>(system_index));
        host.shell_pair_first.push_back(static_cast<std::int32_t>(first));
        host.shell_pair_second.push_back(static_cast<std::int32_t>(second));
        const std::int64_t first_primitive_count =
            host.shell_primitive_offsets[first + 1] - host.shell_primitive_offsets[first];
        const std::int64_t second_primitive_count =
            host.shell_primitive_offsets[second + 1] - host.shell_primitive_offsets[second];
        if (first_primitive_count <= 0 || second_primitive_count <= 0 ||
            first_primitive_count >
                std::numeric_limits<std::int64_t>::max() / second_primitive_count) {
          return false;
        }
        const std::int64_t pair_primitive_count = first_primitive_count * second_primitive_count;
        if (host.shell_pair_primitive_offsets.back() >
            std::numeric_limits<std::int64_t>::max() - pair_primitive_count) {
          return false;
        }
        host.shell_pair_primitive_offsets.push_back(host.shell_pair_primitive_offsets.back() +
                                                    pair_primitive_count);
      }
    }
    const std::size_t system_shell_pair_end = host.shell_pair_first.size();
    const std::size_t system_shell_pair_begin =
        static_cast<std::size_t>(host.system_shell_pair_offsets.back());
    const std::size_t system_shell_pair_count = system_shell_pair_end - system_shell_pair_begin;
    host.system_shell_pair_offsets.push_back(static_cast<std::int64_t>(system_shell_pair_end));
    const std::size_t system_shell_pair_block_count = detail::bounded_direct_queue_refill_count(
        system_shell_pair_count, detail::kBoundedDirectShellPairBlockSize);
    const std::int64_t previous_block_offset = host.system_shell_pair_block_offsets.back();
    if (system_shell_pair_block_count >
        static_cast<std::size_t>(std::numeric_limits<std::int64_t>::max() -
                                 previous_block_offset)) {
      return false;
    }
    host.system_shell_pair_block_offsets.push_back(
        previous_block_offset + static_cast<std::int64_t>(system_shell_pair_block_count));
    std::size_t system_shell_pair_block_plus_one = 0;
    std::size_t system_shell_pair_block_quartet_count = 0;
    if (!generativeqc::runtime::checked_add(system_shell_pair_block_count, 1,
                                            system_shell_pair_block_plus_one) ||
        !generativeqc::runtime::checked_multiply(system_shell_pair_block_count,
                                                 system_shell_pair_block_plus_one,
                                                 system_shell_pair_block_quartet_count)) {
      return false;
    }
    system_shell_pair_block_quartet_count /= 2;
    const std::int64_t previous_block_quartet_offset =
        host.system_shell_pair_block_quartet_offsets.back();
    if (system_shell_pair_block_quartet_count >
        static_cast<std::size_t>(std::numeric_limits<std::int64_t>::max() -
                                 previous_block_quartet_offset)) {
      return false;
    }
    host.system_shell_pair_block_quartet_offsets.push_back(
        previous_block_quartet_offset +
        static_cast<std::int64_t>(system_shell_pair_block_quartet_count));
    std::size_t system_shell_pair_plus_one = 0;
    std::size_t system_shell_quartet_count = 0;
    if (!generativeqc::runtime::checked_add(system_shell_pair_count, 1,
                                            system_shell_pair_plus_one) ||
        !generativeqc::runtime::checked_multiply(
            system_shell_pair_count, system_shell_pair_plus_one, system_shell_quartet_count)) {
      return false;
    }
    system_shell_quartet_count /= 2;
    const std::int64_t previous_quartet_offset = host.system_shell_quartet_offsets.back();
    if (system_shell_quartet_count >
        static_cast<std::size_t>(std::numeric_limits<std::int64_t>::max() -
                                 previous_quartet_offset)) {
      return false;
    }
    host.system_shell_quartet_offsets.push_back(
        previous_quartet_offset + static_cast<std::int64_t>(system_shell_quartet_count));
    if (unrestricted) {
      const int alpha = (system.electron_count + spin_excess) / 2;
      host.occupied.push_back(alpha);
      host.occupied.push_back(system.electron_count - alpha);
    } else {
      host.occupied.push_back(system.electron_count / 2);
    }
    const std::vector<double>* warm = initial_densities[system_index];
    const std::size_t warm_size = host.spin_count * matrix_size;
    // A supplied warm state is an explicit input, not an optional hint.  The
    // CPU path rejects malformed matrices; silently converting one to a cold
    // guess would make CUDA and CPU disagree and could hide a caller bug.
    if (warm != nullptr && (warm->size() != warm_size ||
                            !std::all_of(warm->begin(), warm->end(),
                                         [](double value) { return std::isfinite(value); }))) {
      return false;
    }
    const bool valid_warm = warm != nullptr;
    host.warm_mask.push_back(valid_warm ? 1 : 0);
    if (valid_warm) {
      std::copy(warm->begin(), warm->end(), host.warm_density.begin() + system_index * warm_size);
    }
  }
  if (resident_psss == ResidentPsssPolicy::Build && !df_values) {
    // Resident psss tasks feed only the fixed-topology quartet queue. A quartet
    // count beyond the fixed tile grid always selects bounded streaming, whose
    // exact psss page consumer never reads them, so do not build (or later
    // reserve arena space for) one record per psss bra and ss-ket chunk there.
    const bool fixed_topology_possible = !detail::direct_topology_requires_bounded_streaming(
        static_cast<std::size_t>(host.system_shell_quartet_offsets.back()));
    std::size_t bra_primitive_pair_capacity = 0U;
    if (!make_direct_force_resident_bra_schedule(
            host, host.psss_resident_tasks, host.psss_resident_ket_pairs,
            bra_primitive_pair_capacity, std::numeric_limits<std::size_t>::max(),
            !matrix_direct && fixed_topology_possible))
      return false;
  }
  return true;
}

bool same_topology(const HostBatch& first, const HostBatch& second) {
  if (first.ecp_systems.size() != second.ecp_systems.size()) return false;
  for (std::size_t i = 0; i < first.ecp_systems.size(); ++i)
    if (first.ecp_systems[i].ecp_terms != second.ecp_systems[i].ecp_terms) return false;
  return first.nbf == second.nbf && first.direct_nbf == second.direct_nbf &&
         first.matrix_admission == second.matrix_admission &&
         first.matrix_profile == second.matrix_profile &&
         first.persistent_eri == second.persistent_eri &&
         first.persistent_force_angular_order_count ==
             second.persistent_force_angular_order_count &&
         first.persistent_fock_angular_order_count == second.persistent_fock_angular_order_count &&
         first.spin_count == second.spin_count && first.atom_offsets == second.atom_offsets &&
         first.atom_systems == second.atom_systems &&
         first.atomic_numbers == second.atomic_numbers &&
         first.system_shell_offsets == second.system_shell_offsets &&
         first.shell_atoms == second.shell_atoms && first.shell_angular == second.shell_angular &&
         first.shell_ao_offsets == second.shell_ao_offsets &&
         first.shell_direct_ao_offsets == second.shell_direct_ao_offsets &&
         first.shell_primitive_offsets == second.shell_primitive_offsets &&
         first.system_shell_pair_offsets == second.system_shell_pair_offsets &&
         first.system_shell_quartet_offsets == second.system_shell_quartet_offsets &&
         first.system_shell_pair_block_offsets == second.system_shell_pair_block_offsets &&
         first.system_shell_pair_block_quartet_offsets ==
             second.system_shell_pair_block_quartet_offsets &&
         first.shell_pair_systems == second.shell_pair_systems &&
         first.shell_pair_first == second.shell_pair_first &&
         first.shell_pair_second == second.shell_pair_second &&
         first.shell_pair_primitive_offsets == second.shell_pair_primitive_offsets &&
         first.ao_shells == second.ao_shells && first.ao_term_counts == second.ao_term_counts &&
         first.ao_term_angular == second.ao_term_angular &&
         first.ao_term_coefficients == second.ao_term_coefficients &&
         first.direct_ao_shells == second.direct_ao_shells &&
         first.direct_ao_angular == second.direct_ao_angular &&
         first.direct_ao_coefficients == second.direct_ao_coefficients &&
         first.ao_to_direct_transform == second.ao_to_direct_transform &&
         first.primitive_exponents == second.primitive_exponents &&
         first.primitive_coefficients == second.primitive_coefficients &&
         first.occupied == second.occupied;
}

}  // namespace generativeqc::scf::cuda_execution
