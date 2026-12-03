#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <weighted_eri.cuh>

#include "scf/cuda/boys_table.cuh"
#include "scf/cuda/direct_constants.hpp"
#include "scf/cuda/direct_force_density.cuh"
#include "scf/cuda/direct_metadata.hpp"
#include "scf/cuda/direct_queue_index.cuh"
#include "scf/cuda/gaussian_geometry.cuh"
#include "scf/cuda/matrix_index.cuh"
#include "scf/cuda/packed_basis.hpp"

// Runtime task adapters for order-three (ppps/dsps/dpss/fsss) Direct-HF force tiles.
// Shell/component canonicalization, cached geometry, density weights, AO
// normalization, primitive-pair contraction, force roots, and translational
// scatter are compiler-owned.

namespace generativeqc::scf::cuda_execution {

template <bool Unrestricted, unsigned TargetShellClass>
__device__ inline __noinline__ void contract_two_electron_force_order3_class_task_scaled(
    const DeviceBatch& batch, ActiveShellQuartetTile task, double screening_tolerance,
    const double* schwarz_bounds, const double* density, const std::uint8_t* active, double* forces,
    double coulomb_coefficient, double exchange_coefficient) {
  static_assert(TargetShellClass == kPppsShellClass || TargetShellClass == kDspsShellClass ||
                TargetShellClass == kDpssShellClass || TargetShellClass == kFsssShellClass);
  if (task.tile != 0U) return;

  const std::size_t first_pair = task.first_pair;
  const std::size_t second_pair = task.second_pair;
  const std::int32_t system = batch.shell_pair_systems[first_pair];
  if (active[system] == 0) return;

  const std::int32_t raw_shell[4] = {
      batch.shell_pair_first[first_pair],
      batch.shell_pair_second[first_pair],
      batch.shell_pair_first[second_pair],
      batch.shell_pair_second[second_pair],
  };
  unsigned canonical_raw_slot[4];
  generated_weighted_eri::canonicalize_direct_shell_slots(batch.shell_angular, raw_shell,
                                                          canonical_raw_slot);
  std::int32_t canonical_shell[4];
  std::int32_t canonical_center_atoms[4];
  std::size_t canonical_component_begin[4];
  unsigned canonical_component_count[4];
  const std::size_t n = static_cast<std::size_t>(batch.direct_nbf);
  const std::size_t matrix_size = n * n;
  const std::size_t physical_offset = static_cast<std::size_t>(system) * matrix_size;
  const std::size_t spin_offset = static_cast<std::size_t>(system) * 2 * matrix_size;
  const std::size_t system_ao_begin = static_cast<std::size_t>(system) * n;
#pragma unroll
  for (unsigned center = 0; center < 4U; ++center) {
    canonical_shell[center] = raw_shell[canonical_raw_slot[center]];
    canonical_center_atoms[center] = batch.shell_atoms[canonical_shell[center]];
    canonical_component_begin[center] =
        static_cast<std::size_t>(batch.shell_direct_ao_offsets[canonical_shell[center]]) -
        system_ao_begin;
    const unsigned angular = batch.shell_angular[canonical_shell[center]];
    canonical_component_count[center] = (angular + 1U) * (angular + 2U) / 2U;
  }
  const std::size_t canonical_pair[2] = {
      canonical_raw_slot[0] < 2U ? first_pair : second_pair,
      canonical_raw_slot[2] < 2U ? first_pair : second_pair,
  };
  std::int32_t unique_center_atoms[4];
  const unsigned unique_center_count =
      direct_force_unique_center_atoms(canonical_center_atoms, unique_center_atoms);
  if (unique_center_count == 1) return;

  const DirectShellAoQuartetLayout ao_quartet_layout =
      direct_shell_ao_quartet_layout(batch, first_pair, second_pair);

  double component_weight[27]{};
  bool any_component = false;
  for (std::size_t ordinal = 0; ordinal < ao_quartet_layout.quartet_count; ++ordinal) {
    std::size_t raw_ao[4];
    decode_shell_ao_quartet(batch, first_pair, second_pair, ao_quartet_layout, ordinal,
                            system_ao_begin, raw_ao);
    if (schwarz_bounds[physical_offset + matrix_index(raw_ao[0], raw_ao[1], n)] *
            schwarz_bounds[physical_offset + matrix_index(raw_ao[2], raw_ao[3], n)] <
        screening_tolerance) {
      continue;
    }

    const double density_coefficient = direct_force_density_coefficient_scaled<Unrestricted>(
        n, physical_offset, spin_offset, density, raw_ao[0], raw_ao[1], raw_ao[2], raw_ao[3],
        coulomb_coefficient, exchange_coefficient, batch.direct_force_seed);
    if (density_coefficient == 0.0) continue;

    unsigned output = 0U;
    if (!generated_weighted_eri::canonical_component_index(
            canonical_raw_slot, canonical_component_begin, canonical_component_count, raw_ao, 27U,
            output)) {
      return;
    }
    component_weight[output] +=
        direct_force_component_weight(batch.direct_ao_coefficients, system_ao_begin, raw_ao[0],
                                      raw_ao[1], raw_ao[2], raw_ao[3], density_coefficient);
    any_component = true;
  }
  if (!any_component) return;

  const Vec3<double> position[4] = {
      atom_position<double>(batch, canonical_center_atoms[0], -1),
      atom_position<double>(batch, canonical_center_atoms[1], -1),
      atom_position<double>(batch, canonical_center_atoms[2], -1),
      atom_position<double>(batch, canonical_center_atoms[3], -1),
  };
  const bool reverse_first = batch.shell_pair_first[canonical_pair[0]] != canonical_shell[0];
  const bool reverse_second = batch.shell_pair_first[canonical_pair[1]] != canonical_shell[2];
  const bool source_active[1] = {true};
  generated_weighted_eri::IndependentGradient result[1]{};
  generated_weighted_eri::contract_weighted_primitive_pairs(
      batch.shell_pair_primitive_offsets[canonical_pair[0]],
      batch.shell_pair_primitive_offsets[canonical_pair[0] + 1],
      batch.shell_pair_primitive_offsets[canonical_pair[1]],
      batch.shell_pair_primitive_offsets[canonical_pair[1] + 1], reverse_first, reverse_second,
      position, source_active,
      [&](long long idx) { return batch.shell_primitive_pairs[idx]; },
      [&](long long idx) { return batch.shell_primitive_pairs[idx]; },
      [&](double arg, generated_weighted_eri::Geometry& geom) { boys_values<4>(arg, geom.boys); },
      [&](unsigned, const generated_weighted_eri::Geometry& geom) {
        return generated_weighted_eri::LowOrderSourceRoots<TargetShellClass>::evaluate(
            geom, component_weight);
      },
      result);

  scatter_direct_force_independent_gradient(canonical_center_atoms, unique_center_atoms,
                                            unique_center_count, result[0], forces);
}

template <bool Unrestricted>
__device__ inline __noinline__ void contract_two_electron_force_order3_task_scaled(
    const DeviceBatch& batch, ActiveShellQuartetTile task, double screening_tolerance,
    const double* schwarz_bounds, const double* density, const std::uint8_t* active, double* forces,
    std::uint64_t generated_shell_class_mask, double coulomb_coefficient,
    double exchange_coefficient) {
  if (task.tile != 0U) return;
  const std::size_t first_pair = task.first_pair;
  const std::size_t second_pair = task.second_pair;
  const std::int32_t raw_shell[4] = {
      batch.shell_pair_first[first_pair],
      batch.shell_pair_second[first_pair],
      batch.shell_pair_first[second_pair],
      batch.shell_pair_second[second_pair],
  };
  const unsigned shell_class = direct_quartet_shell_class_device(
      batch.shell_angular[raw_shell[0]], batch.shell_angular[raw_shell[1]],
      batch.shell_angular[raw_shell[2]], batch.shell_angular[raw_shell[3]]);
  if ((generated_shell_class_mask & (std::uint64_t{1} << shell_class)) != 0U) return;

  switch (shell_class) {
    case kPppsShellClass:
      contract_two_electron_force_order3_class_task_scaled<Unrestricted, kPppsShellClass>(
          batch, task, screening_tolerance, schwarz_bounds, density, active, forces,
          coulomb_coefficient, exchange_coefficient);
      break;
    case kDspsShellClass:
      contract_two_electron_force_order3_class_task_scaled<Unrestricted, kDspsShellClass>(
          batch, task, screening_tolerance, schwarz_bounds, density, active, forces,
          coulomb_coefficient, exchange_coefficient);
      break;
    case kDpssShellClass:
      contract_two_electron_force_order3_class_task_scaled<Unrestricted, kDpssShellClass>(
          batch, task, screening_tolerance, schwarz_bounds, density, active, forces,
          coulomb_coefficient, exchange_coefficient);
      break;
    case kFsssShellClass:
      contract_two_electron_force_order3_class_task_scaled<Unrestricted, kFsssShellClass>(
          batch, task, screening_tolerance, schwarz_bounds, density, active, forces,
          coulomb_coefficient, exchange_coefficient);
      break;
    default:
      break;
  }
}

template <bool Unrestricted>
__device__ inline __noinline__ void contract_two_electron_force_order3_task(
    const DeviceBatch& batch, ActiveShellQuartetTile task, double screening_tolerance,
    const double* schwarz_bounds, const double* density, const std::uint8_t* active, double* forces,
    std::uint64_t generated_shell_class_mask) {
  constexpr double exchange_coefficient = Unrestricted ? -1.0 : -0.5;
  contract_two_electron_force_order3_task_scaled<Unrestricted>(
      batch, task, screening_tolerance, schwarz_bounds, density, active, forces,
      generated_shell_class_mask, 1.0, exchange_coefficient);
}

}  // namespace generativeqc::scf::cuda_execution
