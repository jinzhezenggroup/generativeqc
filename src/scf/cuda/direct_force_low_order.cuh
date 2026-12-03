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

// Runtime task adapters for low-order (ssss/psss) Direct-HF force tiles.
// Shell canonicalization, cached geometry, density weights, AO normalization,
// primitive-pair contraction, force roots, and translational scatter are all
// compiler-owned; this file owns only tile/screening/resident-bra dispatch.

namespace generativeqc::scf::cuda_execution {

/** Evaluate and write one complete density-weighted ssss force shell task. */
template <bool Unrestricted>
__device__ __forceinline__ void contract_two_electron_force_ssss_task_scaled(
    const DeviceBatch& batch, ActiveShellQuartetTile task, double screening_tolerance,
    const double* schwarz_bounds, const double* density, const std::uint8_t* active, double* forces,
    double coulomb_coefficient, double exchange_coefficient) {
  if (task.tile != 0U) return;
  const std::size_t first_pair = task.first_pair;
  const std::size_t second_pair = task.second_pair;
  const std::int32_t system = batch.shell_pair_systems[first_pair];
  if (active[system] == 0) return;

  const std::int32_t shells[4] = {
      batch.shell_pair_first[first_pair],
      batch.shell_pair_second[first_pair],
      batch.shell_pair_first[second_pair],
      batch.shell_pair_second[second_pair],
  };
  for (unsigned slot = 0; slot < 4; ++slot) {
    if (batch.shell_angular[shells[slot]] != 0U) return;
  }

  const std::int32_t center_atoms[4] = {
      batch.shell_atoms[shells[0]],
      batch.shell_atoms[shells[1]],
      batch.shell_atoms[shells[2]],
      batch.shell_atoms[shells[3]],
  };
  std::int32_t unique_center_atoms[4];
  const unsigned unique_center_count =
      direct_force_unique_center_atoms(center_atoms, unique_center_atoms);
  if (unique_center_count == 1) return;

  const std::size_t n = static_cast<std::size_t>(batch.direct_nbf);
  const std::size_t matrix_size = n * n;
  const std::size_t physical_offset = static_cast<std::size_t>(system) * matrix_size;
  const std::size_t spin_offset = static_cast<std::size_t>(system) * 2 * matrix_size;
  const std::size_t system_ao_begin = static_cast<std::size_t>(system) * n;
  const std::size_t ao[4] = {
      static_cast<std::size_t>(batch.shell_direct_ao_offsets[shells[0]]) - system_ao_begin,
      static_cast<std::size_t>(batch.shell_direct_ao_offsets[shells[1]]) - system_ao_begin,
      static_cast<std::size_t>(batch.shell_direct_ao_offsets[shells[2]]) - system_ao_begin,
      static_cast<std::size_t>(batch.shell_direct_ao_offsets[shells[3]]) - system_ao_begin,
  };
  if (schwarz_bounds[physical_offset + matrix_index(ao[0], ao[1], n)] *
          schwarz_bounds[physical_offset + matrix_index(ao[2], ao[3], n)] <
      screening_tolerance) {
    return;
  }
  const double density_coefficient = direct_force_density_coefficient_scaled<Unrestricted>(
      n, physical_offset, spin_offset, density, ao[0], ao[1], ao[2], ao[3], coulomb_coefficient,
      exchange_coefficient, batch.direct_force_seed);
  if (density_coefficient == 0.0) return;

  const double weights[1] = {
      direct_force_component_weight(batch.direct_ao_coefficients, system_ao_begin, ao[0], ao[1],
                                    ao[2], ao[3], density_coefficient),
  };
  const Vec3<double> position[4] = {
      atom_position<double>(batch, center_atoms[0], -1),
      atom_position<double>(batch, center_atoms[1], -1),
      atom_position<double>(batch, center_atoms[2], -1),
      atom_position<double>(batch, center_atoms[3], -1),
  };
  const bool source_active[1] = {true};
  generated_weighted_eri::IndependentGradient result[1]{};
  generated_weighted_eri::contract_weighted_primitive_pairs(
      batch.shell_pair_primitive_offsets[first_pair],
      batch.shell_pair_primitive_offsets[first_pair + 1],
      batch.shell_pair_primitive_offsets[second_pair],
      batch.shell_pair_primitive_offsets[second_pair + 1], false, false, position, source_active,
      [&](long long idx) { return batch.shell_primitive_pairs[idx]; },
      [&](long long idx) { return batch.shell_primitive_pairs[idx]; },
      [&](double arg, generated_weighted_eri::Geometry& geom) { boys_values<1>(arg, geom.boys); },
      [&](unsigned, const generated_weighted_eri::Geometry& geom) {
        return generated_weighted_eri::LowOrderSourceRoots<kSsssShellClass>::evaluate(geom,
                                                                                      weights);
      },
      result);

  scatter_direct_force_independent_gradient(center_atoms, unique_center_atoms, unique_center_count,
                                            result[0], forces);
}

template <bool Unrestricted>
__device__ __forceinline__ void contract_two_electron_force_ssss_task(
    const DeviceBatch& batch, ActiveShellQuartetTile task, double screening_tolerance,
    const double* schwarz_bounds, const double* density, const std::uint8_t* active,
    double* forces) {
  constexpr double exchange_coefficient = Unrestricted ? -1.0 : -0.5;
  contract_two_electron_force_ssss_task_scaled<Unrestricted>(batch, task, screening_tolerance,
                                                             schwarz_bounds, density, active,
                                                             forces, 1.0, exchange_coefficient);
}

/** Evaluate and write one complete density-weighted psss force shell task. */
template <bool Unrestricted, bool ResidentBra = false>
__device__ inline __noinline__ void contract_two_electron_force_psss_task_scaled(
    const DeviceBatch& batch, ActiveShellQuartetTile task, double screening_tolerance,
    const double* schwarz_bounds, const double* density, const std::uint8_t* active, double* forces,
    std::uint64_t generated_shell_class_mask, double coulomb_coefficient,
    double exchange_coefficient, const PrimitivePairData* resident_first_pairs = nullptr,
    std::int64_t resident_first_pair_count = 0) {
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
  if (shell_class != kPsssShellClass) return;
  if (shell_class < 64U && (generated_shell_class_mask & (std::uint64_t{1} << shell_class)) != 0U) {
    return;
  }

  unsigned canonical_raw_slot[4];
  generated_weighted_eri::canonicalize_direct_shell_slots(batch.shell_angular, raw_shell,
                                                          canonical_raw_slot);
  const std::int32_t slots[4] = {
      raw_shell[canonical_raw_slot[0]],
      raw_shell[canonical_raw_slot[1]],
      raw_shell[canonical_raw_slot[2]],
      raw_shell[canonical_raw_slot[3]],
  };
  const std::size_t canonical_pair[2] = {
      canonical_raw_slot[0] < 2U ? first_pair : second_pair,
      canonical_raw_slot[2] < 2U ? first_pair : second_pair,
  };
  const unsigned p_slot = canonical_raw_slot[0];

  const std::int32_t center_atoms[4] = {
      batch.shell_atoms[raw_shell[0]],
      batch.shell_atoms[raw_shell[1]],
      batch.shell_atoms[raw_shell[2]],
      batch.shell_atoms[raw_shell[3]],
  };
  std::int32_t unique_center_atoms[4];
  const unsigned unique_center_count =
      direct_force_unique_center_atoms(center_atoms, unique_center_atoms);
  if (unique_center_count == 1) return;

  const std::size_t n = static_cast<std::size_t>(batch.direct_nbf);
  const std::size_t matrix_size = n * n;
  const std::size_t physical_offset = static_cast<std::size_t>(system) * matrix_size;
  const std::size_t spin_offset = static_cast<std::size_t>(system) * 2 * matrix_size;
  const std::size_t system_ao_begin = static_cast<std::size_t>(system) * n;
  std::size_t raw_ao[4] = {
      static_cast<std::size_t>(batch.shell_direct_ao_offsets[raw_shell[0]]) - system_ao_begin,
      static_cast<std::size_t>(batch.shell_direct_ao_offsets[raw_shell[1]]) - system_ao_begin,
      static_cast<std::size_t>(batch.shell_direct_ao_offsets[raw_shell[2]]) - system_ao_begin,
      static_cast<std::size_t>(batch.shell_direct_ao_offsets[raw_shell[3]]) - system_ao_begin,
  };
  const std::size_t p_ao_begin = raw_ao[p_slot];
  double component_weight[3]{};
  for (unsigned axis = 0; axis < 3; ++axis) {
    raw_ao[p_slot] = p_ao_begin + axis;
    if (schwarz_bounds[physical_offset + matrix_index(raw_ao[0], raw_ao[1], n)] *
            schwarz_bounds[physical_offset + matrix_index(raw_ao[2], raw_ao[3], n)] <
        screening_tolerance) {
      continue;
    }
    const double density_coefficient = direct_force_density_coefficient_scaled<Unrestricted>(
        n, physical_offset, spin_offset, density, raw_ao[0], raw_ao[1], raw_ao[2], raw_ao[3],
        coulomb_coefficient, exchange_coefficient, batch.direct_force_seed);
    component_weight[axis] =
        direct_force_component_weight(batch.direct_ao_coefficients, system_ao_begin, raw_ao[0],
                                      raw_ao[1], raw_ao[2], raw_ao[3], density_coefficient);
  }
  if (component_weight[0] == 0.0 && component_weight[1] == 0.0 && component_weight[2] == 0.0) {
    return;
  }

  const std::int32_t canonical_center_atoms[4] = {
      batch.shell_atoms[slots[0]],
      batch.shell_atoms[slots[1]],
      batch.shell_atoms[slots[2]],
      batch.shell_atoms[slots[3]],
  };
  const Vec3<double> position[4] = {
      atom_position<double>(batch, canonical_center_atoms[0], -1),
      atom_position<double>(batch, canonical_center_atoms[1], -1),
      atom_position<double>(batch, canonical_center_atoms[2], -1),
      atom_position<double>(batch, canonical_center_atoms[3], -1),
  };
  const bool reverse_first = batch.shell_pair_first[canonical_pair[0]] != slots[0];
  const bool reverse_second = batch.shell_pair_first[canonical_pair[1]] != slots[2];
  const std::int64_t first_begin =
      ResidentBra ? 0 : batch.shell_pair_primitive_offsets[canonical_pair[0]];
  const std::int64_t first_end = ResidentBra
                                     ? resident_first_pair_count
                                     : batch.shell_pair_primitive_offsets[canonical_pair[0] + 1];
  const bool source_active[1] = {true};
  generated_weighted_eri::IndependentGradient result[1]{};
  generated_weighted_eri::contract_weighted_primitive_pairs(
      first_begin, first_end, batch.shell_pair_primitive_offsets[canonical_pair[1]],
      batch.shell_pair_primitive_offsets[canonical_pair[1] + 1], reverse_first, reverse_second,
      position, source_active,
      [&](long long idx) {
        return ResidentBra ? resident_first_pairs[idx] : batch.shell_primitive_pairs[idx];
      },
      [&](long long idx) { return batch.shell_primitive_pairs[idx]; },
      [&](double arg, generated_weighted_eri::Geometry& geom) { boys_values<2>(arg, geom.boys); },
      [&](unsigned, const generated_weighted_eri::Geometry& geom) {
        return generated_weighted_eri::LowOrderSourceRoots<kPsssShellClass>::evaluate(
            geom, component_weight);
      },
      result);

  scatter_direct_force_independent_gradient(canonical_center_atoms, unique_center_atoms,
                                            unique_center_count, result[0], forces);
}

template <bool Unrestricted, bool ResidentBra = false>
__device__ inline __noinline__ void contract_two_electron_force_psss_task(
    const DeviceBatch& batch, ActiveShellQuartetTile task, double screening_tolerance,
    const double* schwarz_bounds, const double* density, const std::uint8_t* active, double* forces,
    std::uint64_t generated_shell_class_mask,
    const PrimitivePairData* resident_first_pairs = nullptr,
    std::int64_t resident_first_pair_count = 0) {
  constexpr double exchange_coefficient = Unrestricted ? -1.0 : -0.5;
  contract_two_electron_force_psss_task_scaled<Unrestricted, ResidentBra>(
      batch, task, screening_tolerance, schwarz_bounds, density, active, forces,
      generated_shell_class_mask, 1.0, exchange_coefficient, resident_first_pairs,
      resident_first_pair_count);
}

}  // namespace generativeqc::scf::cuda_execution
