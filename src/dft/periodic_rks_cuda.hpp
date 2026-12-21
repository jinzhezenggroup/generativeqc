#ifndef GENERATIVEQC_DFT_PERIODIC_RKS_CUDA_HPP
#define GENERATIVEQC_DFT_PERIODIC_RKS_CUDA_HPP

#include <string>

#include "core/types.hpp"
#include "dft/periodic_rks.hpp"

namespace generativeqc::dft {

/** Run native CUDA Gamma-point all-electron periodic RKS PBE on `device_id`.
 *
 * Uses device-resident periodic Bloch-sum AO grid evaluation, the shared
 * compiler-owned `__host__ __device__` `generativeqc::dft::point::evaluate`
 * PBE XC evaluator, cuBLAS GGA V_xc and half-transformed RS-GDF Coulomb
 * contractions, cuBLAS/cuSOLVER canonical Roothaan diagonalization, DIIS
 * acceleration, and strict final verification.
 */
bool run_periodic_pbe_rks_cuda(const core::System& orbital_system,
                               const core::System* auxiliary_basis, int device_id,
                               const PeriodicRksOptions& options, PeriodicRksResult& result,
                               std::string& error);

}  // namespace generativeqc::dft

#endif  // GENERATIVEQC_DFT_PERIODIC_RKS_CUDA_HPP
