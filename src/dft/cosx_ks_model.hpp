#pragma once

#include "dft/global_hybrid_fock.hpp"

namespace generativeqc::dft {

/** Curated semilocal families with native host XC and full-range COSX K. */
constexpr bool cosx_ks_family_admitted(SemilocalFamily family) noexcept {
  return family == SemilocalFamily::Pbe || family == SemilocalFamily::B3lyp;
}

/** Orthogonal functional admission for COSX-v1: any full-range global hybrid
 * (curated PBE0/B3LYP, split-hybrid M06-2X/MN15, or automatic Libxc hybrid)
 * shares the same CUDA RI-J + COSX-K provider and host XC evaluation contract. */
constexpr bool cosx_ks_functional_admitted(std::uint32_t functional) noexcept {
  return global_hybrid_composition(functional).present;
}

/** The public exchange grid belongs to the provider version, not the XC family. */
inline scf::FockCosxSpec public_cosx_v1_spec() { return scf::make_cosx_v1_spec(6, 4, 8, 3, 1e-12); }

constexpr bool cosx_ks_fock_matches(const scf::ResolvedFockBuild& fock, std::uint32_t functional,
                                    std::uint32_t spins, double exchange_scale,
                                    double correlation_scale) noexcept {
  return cosx_ks_functional_admitted(functional) && fock.backend == scf::FockBackend::Cuda &&
         fock.schedule == scf::FockSchedule::CudaIndependent &&
         fock.precision == scf::FockPrecision::Float64 && fock.spec.derivative_order <= 1 &&
         fock.spec.exchange.approximation == scf::FockApproximation::SeminumericalCosx &&
         global_hybrid_coefficients_match(fock.spec, functional, spins, exchange_scale,
                                          correlation_scale, fock.spec.derivative_order);
}

constexpr bool cosx_ks_fock_matches(const scf::ResolvedFockBuild& fock, SemilocalFamily family,
                                    std::uint32_t spins, double exchange_scale,
                                    double correlation_scale) noexcept {
  return cosx_ks_family_admitted(family) &&
         cosx_ks_fock_matches(fock, semilocal_family_code(family), spins, exchange_scale,
                              correlation_scale);
}

}  // namespace generativeqc::dft
