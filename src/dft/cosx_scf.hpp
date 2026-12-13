#ifndef GENERATIVEQC_DFT_COSX_SCF_HPP
#define GENERATIVEQC_DFT_COSX_SCF_HPP

#include <vector>

#include "dft/ao_grid.hpp"
#include "dft/cosx_fock_provider.hpp"
#include "dft/semilocal_family.hpp"
#include "dft/xc.hpp"
#include "scf/types.hpp"

namespace generativeqc::dft {

/** Host-controlled RHF using the prepared RI-J/COSX-K value/force provider. */
scf::ScfResult run_cosx_rhf(PreparedCosxFockPlan& plan, const scf::ScfOptions& options,
                            const std::vector<double>* initial_density = nullptr);

/** Host-controlled UHF using independent alpha/beta COSX value/force exchange. */
scf::ScfResult run_cosx_uhf(PreparedCosxFockPlan& plan, const scf::ScfOptions& options,
                            const std::vector<double>* initial_density = nullptr);

}  // namespace generativeqc::dft

namespace generativeqc::scf {

/** Host-controlled RKS with the family's native XC and a matched full-range COSX K. */
ScfResult run_global_hybrid_cosx_rks(dft::PreparedCosxFockPlan& plan, const dft::AoBasis& basis,
                                     const dft::MolecularGrid& grid, const ScfOptions& options,
                                     dft::SemilocalFamily family,
                                     const std::vector<double>* initial_density = nullptr);

/** Spin-polarized counterpart of run_global_hybrid_cosx_rks. */
ScfResult run_global_hybrid_cosx_uks(dft::PreparedCosxFockPlan& plan, const dft::AoBasis& basis,
                                     const dft::MolecularGrid& grid, const ScfOptions& options,
                                     dft::SemilocalFamily family,
                                     const std::vector<double>* initial_density = nullptr);

/** Host-controlled RKS pairing any global-hybrid SemilocalPointProgram with COSX-v1. */
ScfResult run_program_cosx_rks(dft::PreparedCosxFockPlan& plan, const dft::AoBasis& basis,
                               const dft::MolecularGrid& grid, const ScfOptions& options,
                               std::uint32_t functional, const dft::SemilocalPointProgram& program,
                               const std::vector<double>* initial_density = nullptr);

/** Spin-polarized counterpart of run_program_cosx_rks. */
ScfResult run_program_cosx_uks(dft::PreparedCosxFockPlan& plan, const dft::AoBasis& basis,
                               const dft::MolecularGrid& grid, const ScfOptions& options,
                               std::uint32_t functional, const dft::SemilocalPointProgram& program,
                               const std::vector<double>* initial_density = nullptr);

}  // namespace generativeqc::scf

#endif
