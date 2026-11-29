#pragma once

#include <array>
#include <span>
#include <string>

#include "scf/cuda/final_validation_kernels.hpp"
#include "scf/cuda/matrix_library.hpp"
#include "scf/solver/final_state.hpp"

namespace generativeqc::scf::cuda_execution {
/** Borrowed, serialized scratch; matrices hold n*n doubles and must not
 * alias inputs or one another. The fifth holds the root for canonical proofs.
 * Partial storage contains the three bounded
 * reduction stages and one result packet. The caller charges and owns it. */
struct ResidentFinalValidationWorkspace {
  std::array<double*, 5> matrices{};
  cuda_df::ValidationPartial* partial{};
  std::size_t partial_count{};
};

inline std::size_t resident_final_validation_partial_count(std::size_t dimension) {
  return 3 * cuda_df::validation_block_count(dimension) + 1;
}

/** Observed submitted packet copies and successful drains, including rejected
 * numerical/provider evidence. Pre-submission validation leaves both zero. */
struct ResidentFinalValidationTransfers {
  std::size_t device_to_host_bytes{};
  std::uint64_t synchronizations{};
};

/** Compute evidence for the shared final-state gates, never accept a state.
 * Inputs belong to one authenticated physical frame. C is column-major;
 * transposed_operators explicitly marks row-major F/S/H/D buffer interpretation.
 * Canonical proofs borrow the common symmetric S^(-1/2) in column-major storage.
 * The owner proves identity/lifetime; this adapter checks solver status and
 * numerical products. Uses the owner's cuBLAS handle when present and its
 * bounded native matrix kernel otherwise; allocates no device
 * storage, rejects capture, and drains all submitted work even on exceptions.
 * Scratch is overwritten; consumers must stage their own retained data later. */
bool resident_final_state_products(MatrixLibraryResources resources,
                                   std::span<const cuda_df::ValidationInputs> spins,
                                   ResidentFinalValidationWorkspace workspace,
                                   const double* orthogonalizer, bool canonical,
                                   double nuclear, solver::FinalStateDiagnostic& diagnostic,
                                   std::string& detail,
                                   ResidentFinalValidationTransfers* transfers = nullptr);
}  // namespace generativeqc::scf::cuda_execution
