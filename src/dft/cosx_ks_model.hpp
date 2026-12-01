#pragma once

#include "dft/global_hybrid_fock.hpp"

namespace generativeqc::dft {

/** Admission requires a matched host XC value and stationary derivative in
 * both spin modes. Other CUDA global hybrids do not inherit this qualification.
 */
constexpr bool cosx_ks_family_admitted(SemilocalFamily family) noexcept {
  return family == SemilocalFamily::Pbe || family == SemilocalFamily::B3lyp;
}

/** The public exchange grid belongs to the provider version, not the XC family. */
inline scf::FockCosxSpec public_cosx_v1_spec() { return scf::make_cosx_v1_spec(6, 4, 8, 3, 1e-12); }

constexpr bool cosx_ks_fock_matches(const scf::ResolvedFockBuild& fock, SemilocalFamily family,
                                    std::uint32_t spins, double exchange_scale,
                                    double correlation_scale) noexcept {
  return cosx_ks_family_admitted(family) && fock.backend == scf::FockBackend::Cuda &&
         fock.schedule == scf::FockSchedule::CudaIndependent &&
         fock.precision == scf::FockPrecision::Float64 && fock.spec.derivative_order <= 1 &&
         fock.spec.exchange.approximation == scf::FockApproximation::SeminumericalCosx &&
         global_hybrid_coefficients_match(fock.spec, semilocal_family_code(family), spins,
                                          exchange_scale, correlation_scale,
                                          fock.spec.derivative_order);
}

}  // namespace generativeqc::dft
