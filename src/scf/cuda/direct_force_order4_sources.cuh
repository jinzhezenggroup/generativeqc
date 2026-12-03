#pragma once

#include "order4_weighted_eri.cuh"
#include "scf/cuda/direct_force_low_order_sources.cuh"

// Runtime class-dispatch adapter for compiler-generated order-four force roots.

namespace generativeqc::scf::cuda_execution {

using generated_weighted_eri::Order4SourceRoots;

/** Closed s/p/d order-four domain. f-containing and higher classes retain
 * their existing bounded Cartesian derivative consumer. */
__host__ __device__ inline constexpr bool weighted_order4_source_class(unsigned shell_class) {
  return shell_class == kPpppShellClass || shell_class == kDsppShellClass ||
         shell_class == kDsdsShellClass || shell_class == kDppsShellClass ||
         shell_class == kDdssShellClass;
}

template <bool Unrestricted, DirectForceOutputMode Mode = DirectForceOutputMode::Separate,
          bool LongRange = false>
__device__ inline void contract_two_electron_force_order4_sources(
    unsigned shell_class, const DeviceBatch& batch, ActiveShellQuartetTile task,
    double screening_tolerance, const double* schwarz_bounds, const double* density,
    const std::uint8_t* active, double* forces, double coulomb_coefficient,
    double exchange_coefficient, double omega = 0.0) {
#define GENERATIVEQC_ORDER4_SOURCE_CASE(ShellClass)                                          \
  case ShellClass:                                                                           \
    contract_two_electron_force_low_order_sources_task<Unrestricted, ShellClass, LongRange,  \
                                                       Order4SourceRoots<ShellClass>, Mode>( \
        batch, task, screening_tolerance, schwarz_bounds, density, active, forces,           \
        coulomb_coefficient, exchange_coefficient, omega);                                   \
    break
  switch (shell_class) {
    GENERATIVEQC_ORDER4_SOURCE_CASE(kPpppShellClass);
    GENERATIVEQC_ORDER4_SOURCE_CASE(kDsppShellClass);
    GENERATIVEQC_ORDER4_SOURCE_CASE(kDsdsShellClass);
    GENERATIVEQC_ORDER4_SOURCE_CASE(kDppsShellClass);
    GENERATIVEQC_ORDER4_SOURCE_CASE(kDdssShellClass);
    default:
      break;
  }
#undef GENERATIVEQC_ORDER4_SOURCE_CASE
}

}  // namespace generativeqc::scf::cuda_execution
