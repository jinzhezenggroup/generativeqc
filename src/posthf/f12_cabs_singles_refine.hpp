#pragma once

#include "posthf/f12_runtime.hpp"

namespace generativeqc::f12::detail {

// Apply the same refinement to an initial solve from either backend.
// Return true if the reported amplitudes, residual and energy were refined.
[[nodiscard]] bool refine_cabs_singles_if_needed(std::size_t n_occ, std::size_t n_ri,
                                                 std::span<const double> fock,
                                                 const tensor::CpuSymmetricEigenResult& eig_occ,
                                                 const tensor::CpuSymmetricEigenResult& eig_ext,
                                                 CabsSinglesResult& result);

}  // namespace generativeqc::f12::detail
