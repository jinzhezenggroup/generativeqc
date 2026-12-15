#ifndef GENERATIVEQC_POSTHF_KS_PT2_HPP
#define GENERATIVEQC_POSTHF_KS_PT2_HPP

#include <cstddef>
#include <cstdint>
#include <vector>

#include "core/types.hpp"
#include "dft/cuda_ks_final_state.hpp"

namespace generativeqc::posthf {

/** Spin-resolved canonical PT2 correlation energy components (Hartree). */
struct KsPt2SpinEnergies {
  double opposite_spin{};
  double same_spin{};
};

/** Evaluate opposite-spin and same-spin PT2 correlation energies on converged
 * canonical Kohn-Sham orbitals (restricted RKS or unrestricted UKS) using
 * exact native 4-center MO integrals within a bounded host memory budget.
 *
 * Shared by both the KS snapshot C API and native double-hybrid DFT execution
 * so there is a single authoritative post-SCF PT2 evaluator.
 */
[[nodiscard]] KsPt2SpinEnergies evaluate_ks_pt2_spin_energies(
    const core::System& system, const dft::VerifiedKsFinalState& state,
    const std::vector<double>& overlap, std::uint32_t frozen_core = 0,
    double denominator_threshold = 1.0e-10, std::size_t budget_bytes = 0);

}  // namespace generativeqc::posthf

#endif  // GENERATIVEQC_POSTHF_KS_PT2_HPP
