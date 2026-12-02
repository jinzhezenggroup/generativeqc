#pragma once

#include <cstddef>
#include <string>
#include <vector>

#include "scf/initial_guess/eigen_operation.hpp"

namespace generativeqc::scf::solver {
/** Backend-neutral evidence for one real symmetric/generalized eigenframe. */
struct EigenFrameDiagnostic {
  double maximum_eigen_residual{}, scaled_eigen_residual{}, maximum_metric_error{};
  int solver_info{};
};
/** Restore ascending presentation of finite row-major eigenpairs in place.
 * Successful device solves can return roundoff-scale inversions in large
 * degenerate eigenspaces. Move entire coefficient columns with their values;
 * never round, clamp or recompute either. Equal values retain provider order.
 * Malformed/nonfinite/aliased storage returns false without mutation. This is
 * not numerical acceptance: callers must check solver info and validate the
 * reordered frame against the original inputs. Scratch storage is O(n). */
bool order_eigenpairs(std::vector<double>& eigenvalues, std::vector<double>& coefficients,
                      std::size_t dimension);
/** Apply the common absolute/scaled gates to finite backend-produced evidence.
 * Product overflow must be reported by the producer before calling this gate. */
bool accept_eigen_frame(const EigenFrameDiagnostic& diagnostic, std::string& detail,
                        bool require_eigen_residual = true);

/** Validate the returned frame independently of the production eigen backend.
 * A null overlap means I. The existing physical-reference absolute 1e-8
 * eigen/metric gates also apply here, alongside a scaled 1e-12 residual.
 * Eigenvector signs and rotations inside degenerate subspaces are immaterial.
 * Nonzero solver info, missing outputs and nonfinite data always fail. */
bool validate_eigen_frame(const std::vector<double>& matrix, const std::vector<double>* overlap,
                          const std::vector<double>& eigenvalues,
                          const std::vector<double>& coefficients, std::size_t n,
                          EigenFrameDiagnostic& diagnostic, std::string& detail,
                          bool require_eigen_residual = true,
                          const initial_guess::MatrixProductOperation& products = {});
/** Check the same physical eigenpair gates with energy ordering within, not
 * across, the integer-occupied and virtual blocks of a root-followed frame. */
bool validate_occupation_ordered_eigen_frame(const std::vector<double>& matrix,
                                             const std::vector<double>& overlap,
                                             const std::vector<double>& values,
                                             const std::vector<double>& coefficients, std::size_t n,
                                             std::size_t occupied, EigenFrameDiagnostic& diagnostic,
                                             std::string& detail, bool require_eigen_residual);
}  // namespace generativeqc::scf::solver
