#pragma once

#include <limits>

#include "runtime/bounded_workspace.hpp"

namespace generativeqc::dft {

struct FittedCoulombWork {
  std::size_t affine_terms{}, matrix_products{};
};

/** Quote two AO symmetry passes and B, W, W^T, B^T matrix-vector products.
 * The flattened AO-pair extent and auxiliary extent are signed BLAS sizes. */
inline bool quote_fitted_coulomb_work(std::size_t pairs, std::size_t auxiliary,
                                      FittedCoulombWork& result) noexcept {
  constexpr auto blas_limit = static_cast<std::size_t>(std::numeric_limits<int>::max());
  std::size_t reduction{}, products{};
  FittedCoulombWork quote;
  if (!pairs || !auxiliary || pairs > blas_limit || auxiliary > blas_limit ||
      !runtime::checked_add(pairs, auxiliary, reduction) ||
      !runtime::checked_multiply(auxiliary, reduction, products) ||
      !runtime::checked_multiply(2, products, quote.matrix_products) ||
      !runtime::checked_multiply(2, pairs, quote.affine_terms))
    return false;
  result = quote;
  return true;
}

}  // namespace generativeqc::dft
