#pragma once

#include "order5_weighted_eri.cuh"
#include "scf/cuda/direct_force_low_order_sources.cuh"

// Runtime class-dispatch adapter for compiler-generated order-five force roots.

namespace generativeqc::scf::cuda_execution {

using generated_weighted_eri::Order5SourceRoots;

/** Closed s/p/d order-five domain. f-containing and higher classes retain
 * their existing bounded Cartesian derivative consumer. */
__host__ __device__ inline constexpr bool weighted_order5_source_class(unsigned shell_class) {
  return shell_class == kDpppShellClass || shell_class == kDpdsShellClass ||
         shell_class == kDdpsShellClass;
}

template <bool Unrestricted, DirectForceOutputMode Mode = DirectForceOutputMode::Separate,
          bool LongRange = false>
__device__ inline void contract_two_electron_force_order5_sources(
    unsigned shell_class, const DeviceBatch& batch, ActiveShellQuartetTile task,
    double screening_tolerance, const double* schwarz_bounds, const double* density,
    const std::uint8_t* active, double* forces, double coulomb_coefficient,
    double exchange_coefficient, double omega = 0.0) {
#define GENERATIVEQC_ORDER5_SOURCE_CASE(ShellClass)                                          \
  case ShellClass:                                                                           \
    contract_two_electron_force_low_order_sources_task<Unrestricted, ShellClass, LongRange,  \
                                                       Order5SourceRoots<ShellClass>, Mode>( \
        batch, task, screening_tolerance, schwarz_bounds, density, active, forces,           \
        coulomb_coefficient, exchange_coefficient, omega);                                   \
    break
  switch (shell_class) {
    GENERATIVEQC_ORDER5_SOURCE_CASE(kDpppShellClass);
    GENERATIVEQC_ORDER5_SOURCE_CASE(kDpdsShellClass);
    GENERATIVEQC_ORDER5_SOURCE_CASE(kDdpsShellClass);
    default:
      break;
  }
#undef GENERATIVEQC_ORDER5_SOURCE_CASE
}

}  // namespace generativeqc::scf::cuda_execution
