#ifndef GENERATIVEQC_XTB_MODEL_COMMON_STO_HPP
// xtbloom's CUDA/MKL additional permission is in CUDA_MKL_LINKING_EXCEPTION.

#define GENERATIVEQC_XTB_MODEL_COMMON_STO_HPP

#include <cstddef>
#include <cstdint>

namespace generativeqc::xtb::detail::common {

inline constexpr std::size_t kMaximumContractedPrimitives = 12;

/*
 * STO-nG coefficient set matching tblite's sto_expansion selector:
 * - kGfn2: separate Stewart (1970) expansions for all shells;
 * - kGfn1: shared-exponent 4sp/5sp STO-6G (xtb 6.2 / Pietro et al. 1980-1981),
 *   and Stewart (1970) for all other shells.
 */
enum class StoExpansion : std::uint8_t {
  kGfn2 = 1u,
  kGfn1 = 2u,
};

/* Select one pinned tblite Stewart STO-nG row. */
bool sto_table(std::uint8_t n, std::uint8_t l, std::uint8_t ng, const double*& alpha,
               const double*& coefficients, StoExpansion expansion = StoExpansion::kGfn2) noexcept;

/*
 * Expand and Cartesian-normalize one STO-nG shell. A false return means the
 * requested pinned table row does not exist; output arrays are then untouched.
 */
bool expand_sto_shell(std::uint8_t n, std::uint8_t l, std::uint8_t ng, double slater, double* alpha,
                      double* coefficients, StoExpansion expansion = StoExpansion::kGfn2) noexcept;

/* Apply tblite's first-matching-shell orthogonalization and renormalization. */
void orthogonalize_to_first(const double* first_alpha, const double* first_coefficients,
                            std::size_t first_count, double* alpha, double* coefficients,
                            std::size_t base_count) noexcept;

}  // namespace generativeqc::xtb::detail::common

#endif  // GENERATIVEQC_XTB_MODEL_COMMON_STO_HPP
