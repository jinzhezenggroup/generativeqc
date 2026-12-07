#pragma once

#include "scf/cuda_derivative_sources.hpp"
#include "scf/df_value_storage.hpp"
#include "scf/fock_build.hpp"

namespace generativeqc::scf {

constexpr bool compact_ks_spectral_panel(bool in_scope, bool packed_by_policy,
                                         DfPairStorage storage, CudaDerivativeSourceKind slot,
                                         const FockTermSpec& exchange,
                                         bool response_valid) noexcept {
  return in_scope && packed_by_policy && storage == DfPairStorage::SymmetricLowerSingle &&
         slot == CudaDerivativeSourceKind::RangeCorrection &&
         exchange.op == FockOperator::LongRange && exchange.omega > 0.0 &&
         exchange.approximation == FockApproximation::DensityFitted && response_valid;
}

}  // namespace generativeqc::scf
