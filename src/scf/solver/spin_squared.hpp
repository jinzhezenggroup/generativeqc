#ifndef GENERATIVEQC_SCF_SOLVER_SPIN_SQUARED_HPP
#define GENERATIVEQC_SCF_SOLVER_SPIN_SQUARED_HPP

#include <cstddef>
#include <optional>
#include <vector>

#include "scf/types.hpp"
#include "tensor/cpu_linalg.hpp"

namespace generativeqc::scf::solver {

/** Compute exact unrestricted <S^2> from AO spin densities and overlap matrix.
 *
 * Expects dense row-major nbf x nbf matrices in the normalized AO basis where
 * Tr(D_a S) = alpha_occupied and Tr(D_b S) = beta_occupied.
 */
[[nodiscard]] inline std::optional<double> unrestricted_spin_squared(
    std::size_t nbf, std::size_t alpha_occupied, std::size_t beta_occupied,
    const std::vector<double>& alpha_density, const std::vector<double>& beta_density,
    const std::vector<double>& overlap) {
  const std::size_t elements = nbf * nbf;
  if (alpha_density.size() != elements || beta_density.size() != elements ||
      overlap.size() != elements) {
    return std::nullopt;
  }
  if (nbf == 0U || alpha_occupied == 0U || beta_occupied == 0U) {
    return unrestricted_spin_squared_from_overlap_trace(alpha_occupied, beta_occupied, 0.0);
  }
  std::vector<double> da_s(elements, 0.0);
  std::vector<double> db_s(elements, 0.0);
  if (nbf >= 16U) {
    const tensor::CpuLinalgPlan plan{tensor::CpuLinalgProvider::automatic,
                                     tensor::CpuLinalgThreadOwnership::task_parallel, 1};
    tensor::cpu_gemm('N', 'N', nbf, nbf, nbf, alpha_density.data(), overlap.data(), da_s.data(),
                     1.0, 0.0, plan);
    tensor::cpu_gemm('N', 'N', nbf, nbf, nbf, beta_density.data(), overlap.data(), db_s.data(), 1.0,
                     0.0, plan);
  } else {
    for (std::size_t i = 0; i < nbf; ++i) {
      for (std::size_t k = 0; k < nbf; ++k) {
        const double aik = alpha_density[i * nbf + k];
        const double bik = beta_density[i * nbf + k];
        if (aik == 0.0 && bik == 0.0) continue;
        for (std::size_t j = 0; j < nbf; ++j) {
          const double skj = overlap[k * nbf + j];
          da_s[i * nbf + j] += aik * skj;
          db_s[i * nbf + j] += bik * skj;
        }
      }
    }
  }
  // Tr((D_a S)(D_b S)) = sum_{i,j} (D_a S)_{ij} (D_b S)_{ji}.
  double trace = 0.0;
  for (std::size_t i = 0; i < nbf; ++i) {
    for (std::size_t j = 0; j < nbf; ++j) {
      trace += da_s[i * nbf + j] * db_s[j * nbf + i];
    }
  }
  return unrestricted_spin_squared_from_overlap_trace(alpha_occupied, beta_occupied, trace);
}

}  // namespace generativeqc::scf::solver

#endif
