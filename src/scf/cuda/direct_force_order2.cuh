#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <weighted_eri.cuh>

#include "scf/cuda/boys_table.cuh"
#include "scf/cuda/direct_constants.hpp"
#include "scf/cuda/direct_force_density.cuh"
#include "scf/cuda/direct_gradient_types.cuh"
#include "scf/cuda/direct_metadata.hpp"
#include "scf/cuda/direct_queue_index.cuh"
#include "scf/cuda/gaussian_geometry.cuh"
#include "scf/cuda/matrix_index.cuh"
#include "scf/cuda/packed_basis.hpp"

// Runtime task adapters for order-two (psps/ppss/dsss) Direct-HF force tiles.
// Shell/component canonicalization, cached geometry, density weights, AO
// normalization, primitive-pair contraction, force roots, and translational
// recovery/scatter are compiler-owned.

namespace generativeqc::scf::cuda_execution {

/** Bind one canonical order-two class to the compiler-generated primitive loop. */
template <unsigned TargetShellClass>
__device__ inline __noinline__ generated_weighted_eri::IndependentGradient
contract_order2_weighted_force_pairs(const DeviceBatch& batch, std::size_t first_shell_pair,
                                     std::size_t second_shell_pair, std::int32_t first_shell,
                                     std::int32_t second_shell, std::int32_t third_shell,
                                     std::int32_t fourth_shell, const double* component_weight) {
  static_assert(TargetShellClass == kPspsShellClass || TargetShellClass == kPpssShellClass ||
                TargetShellClass == kDsssShellClass);
  const Vec3<double> position[4] = {
      atom_position<double>(batch, batch.shell_atoms[first_shell], -1),
      atom_position<double>(batch, batch.shell_atoms[second_shell], -1),
      atom_position<double>(batch, batch.shell_atoms[third_shell], -1),
      atom_position<double>(batch, batch.shell_atoms[fourth_shell], -1),
  };
  const bool reverse_first = batch.shell_pair_first[first_shell_pair] != first_shell;
  const bool reverse_second = batch.shell_pair_first[second_shell_pair] != third_shell;
  const bool source_active[1] = {true};
  generated_weighted_eri::IndependentGradient result[1]{};
  generated_weighted_eri::contract_weighted_primitive_pairs(
      batch.shell_pair_primitive_offsets[first_shell_pair],
      batch.shell_pair_primitive_offsets[first_shell_pair + 1],
      batch.shell_pair_primitive_offsets[second_shell_pair],
      batch.shell_pair_primitive_offsets[second_shell_pair + 1], reverse_first, reverse_second,
      position, source_active, [&](long long idx) { return batch.shell_primitive_pairs[idx]; },
      [&](long long idx) { return batch.shell_primitive_pairs[idx]; },
      [&](double arg, generated_weighted_eri::Geometry& geom) { boys_values<3>(arg, geom.boys); },
      [&](unsigned, const generated_weighted_eri::Geometry& geom) {
        return generated_weighted_eri::LowOrderSourceRoots<TargetShellClass>::evaluate(
            geom, component_weight);
      },
      result);
  return result[0];
}

/**
 * Evaluate one exact order-two AO-quartet gradient through compiler-owned force roots.
 *
 * The generic force fallback supplies a one-hot Cartesian component weight. Shell/pair
 * canonicalization, primitive contraction, and fourth-center recovery are compiler-owned.
 */
__device__ inline CartesianQuartetGradient
contracted_eri_cartesian_source_order2_generated_gradient(const DeviceBatch& batch,
                                                          std::int32_t system, std::int32_t i,
                                                          std::int32_t j, std::int32_t k,
                                                          std::int32_t l) {
  const std::size_t n = static_cast<std::size_t>(batch.direct_nbf);
  const std::size_t system_ao_begin = static_cast<std::size_t>(system) * n;
  const std::size_t raw_ao[4] = {
      static_cast<std::size_t>(i),
      static_cast<std::size_t>(j),
      static_cast<std::size_t>(k),
      static_cast<std::size_t>(l),
  };
  const std::int32_t raw_shell[4] = {
      batch.direct_ao_shells[system_ao_begin + raw_ao[0]],
      batch.direct_ao_shells[system_ao_begin + raw_ao[1]],
      batch.direct_ao_shells[system_ao_begin + raw_ao[2]],
      batch.direct_ao_shells[system_ao_begin + raw_ao[3]],
  };
  const unsigned shell_class = direct_quartet_shell_class_device(
      batch.shell_angular[raw_shell[0]], batch.shell_angular[raw_shell[1]],
      batch.shell_angular[raw_shell[2]], batch.shell_angular[raw_shell[3]]);

  if (shell_class != kPspsShellClass && shell_class != kPpssShellClass &&
      shell_class != kDsssShellClass) {
    return {};
  }
  unsigned canonical_raw_slot[4];
  generated_weighted_eri::canonicalize_direct_shell_slots(batch.shell_angular, raw_shell,
                                                          canonical_raw_slot);
  std::int32_t canonical_shell[4];
  std::size_t component_begin[4];
  unsigned component_count[4];
#pragma unroll
  for (unsigned center = 0; center < 4U; ++center) {
    canonical_shell[center] = raw_shell[canonical_raw_slot[center]];
    component_begin[center] =
        static_cast<std::size_t>(batch.shell_direct_ao_offsets[canonical_shell[center]]) -
        system_ao_begin;
    const unsigned angular = batch.shell_angular[canonical_shell[center]];
    component_count[center] = (angular + 1U) * (angular + 2U) / 2U;
  }
  unsigned output = 0U;
  if (!generated_weighted_eri::canonical_component_index(canonical_raw_slot, component_begin,
                                                         component_count, raw_ao, 9U, output)) {
    return {};
  }

  const std::size_t canonical_pair[2] = {
      system_shell_pair_index(batch, system, canonical_shell[0], canonical_shell[1]),
      system_shell_pair_index(batch, system, canonical_shell[2], canonical_shell[3]),
  };
  double component_weight[9]{};
  component_weight[output] =
      direct_force_component_weight(batch.direct_ao_coefficients, system_ao_begin, raw_ao[0],
                                    raw_ao[1], raw_ao[2], raw_ao[3], 1.0);

  generated_weighted_eri::IndependentGradient gradient{};
  if (shell_class == kPspsShellClass) {
    gradient = contract_order2_weighted_force_pairs<kPspsShellClass>(
        batch, canonical_pair[0], canonical_pair[1], canonical_shell[0], canonical_shell[1],
        canonical_shell[2], canonical_shell[3], component_weight);
  } else if (shell_class == kPpssShellClass) {
    gradient = contract_order2_weighted_force_pairs<kPpssShellClass>(
        batch, canonical_pair[0], canonical_pair[1], canonical_shell[0], canonical_shell[1],
        canonical_shell[2], canonical_shell[3], component_weight);
  } else {
    gradient = contract_order2_weighted_force_pairs<kDsssShellClass>(
        batch, canonical_pair[0], canonical_pair[1], canonical_shell[0], canonical_shell[1],
        canonical_shell[2], canonical_shell[3], component_weight);
  }

  return recover_direct_force_cartesian_gradient<CartesianQuartetGradient>(canonical_raw_slot,
                                                                           gradient);
}

/** Evaluate one closed psps, ppss, or dsss shell task over its exact AO domain. */
template <bool Unrestricted, unsigned TargetShellClass>
__device__ inline __noinline__ void contract_two_electron_force_order2_class_task_scaled(
    const DeviceBatch& batch, ActiveShellQuartetTile task, double screening_tolerance,
    const double* schwarz_bounds, const double* density, const std::uint8_t* active, double* forces,
    std::uint64_t generated_shell_class_mask, double coulomb_coefficient,
    double exchange_coefficient) {
  static_assert(TargetShellClass == kPspsShellClass || TargetShellClass == kPpssShellClass ||
                TargetShellClass == kDsssShellClass);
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
  const unsigned shell_class = direct_quartet_shell_class_device(
      batch.shell_angular[raw_shell[0]], batch.shell_angular[raw_shell[1]],
      batch.shell_angular[raw_shell[2]], batch.shell_angular[raw_shell[3]]);
  if (shell_class != TargetShellClass) return;
  if ((generated_shell_class_mask & (std::uint64_t{1} << TargetShellClass)) != 0U) {
    return;
  }

  unsigned canonical_raw_slot[4];
  generated_weighted_eri::canonicalize_direct_shell_slots(batch.shell_angular, raw_shell,
                                                          canonical_raw_slot);
  std::int32_t canonical_shell[4];
  std::int32_t canonical_center_atoms[4];
  std::size_t component_begin[4];
  unsigned component_count[4];
  const std::size_t n = static_cast<std::size_t>(batch.direct_nbf);
  const std::size_t matrix_size = n * n;
  const std::size_t physical_offset = static_cast<std::size_t>(system) * matrix_size;
  const std::size_t spin_offset = static_cast<std::size_t>(system) * 2 * matrix_size;
  const std::size_t system_ao_begin = static_cast<std::size_t>(system) * n;
#pragma unroll
  for (unsigned center = 0; center < 4U; ++center) {
    canonical_shell[center] = raw_shell[canonical_raw_slot[center]];
    canonical_center_atoms[center] = batch.shell_atoms[canonical_shell[center]];
    component_begin[center] =
        static_cast<std::size_t>(batch.shell_direct_ao_offsets[canonical_shell[center]]) -
        system_ao_begin;
    const unsigned angular = batch.shell_angular[canonical_shell[center]];
    component_count[center] = (angular + 1U) * (angular + 2U) / 2U;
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

  double component_weight[9]{};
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
            canonical_raw_slot, component_begin, component_count, raw_ao,
            generated_weighted_eri::LowOrderSourceRoots<TargetShellClass>::component_count,
            output)) {
      return;
    }
    component_weight[output] +=
        direct_force_component_weight(batch.direct_ao_coefficients, system_ao_begin, raw_ao[0],
                                      raw_ao[1], raw_ao[2], raw_ao[3], density_coefficient);
    any_component = true;
  }
  if (!any_component) return;

  const auto gradient = contract_order2_weighted_force_pairs<TargetShellClass>(
      batch, canonical_pair[0], canonical_pair[1], canonical_shell[0], canonical_shell[1],
      canonical_shell[2], canonical_shell[3], component_weight);
  scatter_direct_force_independent_gradient(canonical_center_atoms, unique_center_atoms,
                                            unique_center_count, gradient, forces);
}

template <bool Unrestricted>
__device__ inline __noinline__ void contract_two_electron_force_psps_task_scaled(
    const DeviceBatch& batch, ActiveShellQuartetTile task, double screening_tolerance,
    const double* schwarz_bounds, const double* density, const std::uint8_t* active, double* forces,
    std::uint64_t generated_shell_class_mask, double coulomb_coefficient,
    double exchange_coefficient) {
  contract_two_electron_force_order2_class_task_scaled<Unrestricted, kPspsShellClass>(
      batch, task, screening_tolerance, schwarz_bounds, density, active, forces,
      generated_shell_class_mask, coulomb_coefficient, exchange_coefficient);
}

template <bool Unrestricted>
__device__ inline __noinline__ void contract_two_electron_force_psps_task(
    const DeviceBatch& batch, ActiveShellQuartetTile task, double screening_tolerance,
    const double* schwarz_bounds, const double* density, const std::uint8_t* active, double* forces,
    std::uint64_t generated_shell_class_mask) {
  constexpr double exchange_coefficient = Unrestricted ? -1.0 : -0.5;
  contract_two_electron_force_psps_task_scaled<Unrestricted>(
      batch, task, screening_tolerance, schwarz_bounds, density, active, forces,
      generated_shell_class_mask, 1.0, exchange_coefficient);
}

template <bool Unrestricted, unsigned TargetShellClass>
__device__ inline __noinline__ void contract_two_electron_force_pair_order2_task_scaled(
    const DeviceBatch& batch, ActiveShellQuartetTile task, double screening_tolerance,
    const double* schwarz_bounds, const double* density, const std::uint8_t* active, double* forces,
    std::uint64_t generated_shell_class_mask, double coulomb_coefficient,
    double exchange_coefficient) {
  static_assert(TargetShellClass == kPpssShellClass || TargetShellClass == kDsssShellClass);
  contract_two_electron_force_order2_class_task_scaled<Unrestricted, TargetShellClass>(
      batch, task, screening_tolerance, schwarz_bounds, density, active, forces,
      generated_shell_class_mask, coulomb_coefficient, exchange_coefficient);
}

template <bool Unrestricted, unsigned TargetShellClass>
__device__ inline __noinline__ void contract_two_electron_force_pair_order2_task(
    const DeviceBatch& batch, ActiveShellQuartetTile task, double screening_tolerance,
    const double* schwarz_bounds, const double* density, const std::uint8_t* active, double* forces,
    std::uint64_t generated_shell_class_mask) {
  constexpr double exchange_coefficient = Unrestricted ? -1.0 : -0.5;
  contract_two_electron_force_pair_order2_task_scaled<Unrestricted, TargetShellClass>(
      batch, task, screening_tolerance, schwarz_bounds, density, active, forces,
      generated_shell_class_mask, 1.0, exchange_coefficient);
}

}  // namespace generativeqc::scf::cuda_execution
