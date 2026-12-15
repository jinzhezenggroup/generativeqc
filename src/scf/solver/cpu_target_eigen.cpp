#include "scf/solver/cpu_target_eigen.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

#include "scf/solver/eigen_frame.hpp"
#include "solver/cpu/generalized_eigen.hpp"
#include "tensor/cpu_linalg.hpp"

namespace generativeqc::scf::solver {
std::size_t cpu_target_eigen_workspace_bytes(std::size_t n) {
  constexpr auto limit = std::numeric_limits<std::size_t>::max();
  constexpr auto value_bytes = sizeof(double), index_bytes = sizeof(std::size_t);
  if (n == 0 || n > limit / n || n * n > limit / (4 * value_bytes) ||
      n > limit / (value_bytes + index_bytes))
    throw std::overflow_error("CPU target eigen workspace dimensions overflow");
  const auto matrix_bytes = n * n * value_bytes;
  const auto vectors_bytes = n * (value_bytes + index_bytes);
  if (4 * matrix_bytes > limit - vectors_bytes)
    throw std::overflow_error("CPU target eigen workspace dimensions overflow");
  // Scalar sorting: input + rotations + sorted C + values + sort indices.
  // Validation: C + SC + transpose(C) + Gram + values; FC is not yet allocated.
  return std::max(3 * matrix_bytes + vectors_bytes, 4 * matrix_bytes + n * value_bytes);
}

namespace {
reference::EigenResult cpu_target_eigen_impl(const reference::Matrix& matrix,
                                             const reference::Matrix* overlap,
                                             const reference::Matrix* orthogonalizer, std::size_t n,
                                             const tensor::CpuLinalgPlan& plan) {
  (void)cpu_target_eigen_workspace_bytes(n);  // Check all products before allocation.
  const auto valid = [n](const auto& values) {
    return values.size() == n * n &&
           std::all_of(values.begin(), values.end(), [](double v) { return std::isfinite(v); });
  };
  if (!valid(matrix) || bool(overlap) != bool(orthogonalizer) ||
      (overlap && (!valid(*overlap) || !valid(*orthogonalizer))))
    throw std::invalid_argument("CPU target eigen inputs require matching finite F/S/X matrices");
  namespace shared = ::generativeqc::solver;
  const shared::GeneralizedEigenDomain domain{n, 1, 1, shared::GeneralizedEigenLayout::row_major};
  const auto basis = orthogonalizer ? shared::GeneralizedEigenBasis::canonical_x
                                    : shared::GeneralizedEigenBasis::identity;
  reference::Matrix transformed(n * n);
  {
    // The transform workspace is released before entering the scalar leaf.
    reference::Matrix workspace(orthogonalizer ? n * n : 0);
    const shared::GeneralizedEigenMatrices matrices{
        matrix.data(),
        orthogonalizer ? orthogonalizer->data() : nullptr,
        workspace.data(),
        transformed.data(),
        nullptr,
        matrix.size(),
        orthogonalizer ? orthogonalizer->size() : 0,
        workspace.size(),
        transformed.size(),
        0};
    if (shared::reduce_generalized_eigen(
            basis, shared::cpu::GeneralizedEigenLowering{domain, matrices, plan}) != 0)
      throw std::invalid_argument("CPU target eigen reduction binding is invalid");
  }
  auto frame =
      tensor::cpu_symmetric_eigen(std::move(transformed), n, plan,
                                  plan.provider == tensor::CpuLinalgProvider::scalar ? 1e-14 : 0.0);
  if (orthogonalizer) {
    reference::Matrix coefficients(n * n);
    const shared::GeneralizedEigenMatrices matrices{
        nullptr, orthogonalizer->data(), nullptr, frame.vectors.data(), coefficients.data(),
        0,       orthogonalizer->size(), 0,       frame.vectors.size(), coefficients.size()};
    if (shared::recover_generalized_eigen(
            basis, shared::cpu::GeneralizedEigenLowering{domain, matrices, plan}) != 0)
      throw std::invalid_argument("CPU target eigen recovery binding is invalid");
    frame.vectors = std::move(coefficients);
  }
  EigenFrameDiagnostic diagnostic;
  std::string detail;
  initial_guess::MatrixProductOperation validation_products;
  const bool use_fast_validation = plan.provider != tensor::CpuLinalgProvider::scalar
#ifdef __EMSCRIPTEN__
                                   || (n >= 16 && tensor::cpu_dense_provider_available())
#endif
      ;
  if (use_fast_validation) {
    validation_products = [plan](const reference::Matrix& a, const reference::Matrix& b,
                                 std::size_t order, bool trans_a, bool trans_b) {
      reference::Matrix product(order * order);
      tensor::cpu_gemm(trans_a ? 'T' : 'N', trans_b ? 'T' : 'N', order, order, order, a.data(),
                       b.data(), product.data(), 1.0, 0.0, plan);
      return product;
    };
  }
  if (!validate_eigen_frame(matrix, overlap, frame.values, frame.vectors, n, diagnostic, detail,
                            true, validation_products))
    throw std::runtime_error(detail);
  return {std::move(frame.values), std::move(frame.vectors)};
}
}  // namespace

reference::EigenResult cpu_target_eigen(const reference::Matrix& matrix,
                                        const reference::Matrix* overlap,
                                        const reference::Matrix* orthogonalizer, std::size_t n) {
  // Small systems (n < 16) keep the scalar Jacobi schedule to avoid provider
  // dispatch overhead and preserve small-basis scalar test contracts.
  // Larger systems dispatch to OpenBLAS/LAPACKE (native CPU) or Eigen SIMD128
  // (Emscripten) while enforcing the exact same validate_eigen_frame gates.
  constexpr std::size_t kDenseTargetEigenMinimum = 16;
#ifdef __EMSCRIPTEN__
  const auto provider = (n >= kDenseTargetEigenMinimum && tensor::cpu_dense_provider_available())
                            ? tensor::CpuLinalgProvider::automatic
                            : tensor::CpuLinalgProvider::scalar;
#else
  const auto provider = n >= kDenseTargetEigenMinimum
                            ? tensor::resolve_cpu_linalg_provider({}, true)
                            : tensor::CpuLinalgProvider::scalar;
#endif
  return cpu_target_eigen_impl(matrix, overlap, orthogonalizer, n,
                               {provider, tensor::CpuLinalgThreadOwnership::task_parallel, 1});
}

reference::EigenResult cpu_preliminary_eigen(const reference::Matrix& matrix,
                                             const reference::Matrix* overlap,
                                             const reference::Matrix* orthogonalizer,
                                             std::size_t n) {
  // Provider resolution precedes execution; an unavailable LAPACK/thread-control
  // provider keeps the incumbent scalar owner. Numerical failures never switch
  // providers, and the original F/S residual gates validate either result.
#ifdef __EMSCRIPTEN__
  const auto provider = (n >= 16 && tensor::cpu_dense_provider_available())
                            ? tensor::CpuLinalgProvider::automatic
                            : tensor::CpuLinalgProvider::scalar;
#else
  const auto provider = tensor::resolve_cpu_linalg_provider({}, true);
#endif
  return cpu_target_eigen_impl(matrix, overlap, orthogonalizer, n,
                               {provider, tensor::CpuLinalgThreadOwnership::task_parallel, 1});
}
reference::Matrix cpu_preliminary_density(const reference::Matrix& coefficients, std::size_t n,
                                          std::size_t occupied) {
  (void)cpu_target_eigen_workspace_bytes(n);
  if (!occupied || occupied > n || coefficients.size() != n * occupied)
    throw std::invalid_argument("preliminary density requires n-by-occupied coefficients");
  reference::Matrix density(n * n, 0.0);
  // D = 2 Cocc Cocc^T. Publish both triangles so the strict seed symmetry
  // gate stays independent of the provider's one-triangle storage contract.
  tensor::cpu_syrk('L', 'N', n, occupied, coefficients.data(), density.data(), 2.0);
  for (std::size_t row = 0; row < n; ++row)
    for (std::size_t column = 0; column < row; ++column)
      density[column * n + row] = density[row * n + column];
  return density;
}

reference::Matrix cpu_symmetric_orthogonalizer(const reference::Matrix& overlap, std::size_t n) {
  const auto eigen = cpu_preliminary_eigen(overlap, nullptr, nullptr, n);
  reference::Matrix scaled = eigen.vectors;
  for (std::size_t column = 0; column < n; ++column) {
    if (eigen.values[column] < 1.0e-10)
      throw std::runtime_error("overlap matrix is singular or severely linearly dependent");
    const double factor = 1.0 / std::sqrt(eigen.values[column]);
    for (std::size_t row = 0; row < n; ++row) scaled[row * n + column] *= factor;
  }
  reference::Matrix orthogonalizer(n * n, 0.0);
  const tensor::CpuLinalgPlan plan{tensor::CpuLinalgProvider::automatic,
                                   tensor::CpuLinalgThreadOwnership::task_parallel, 1};
  tensor::cpu_gemm('N', 'T', n, n, n, scaled.data(), eigen.vectors.data(), orthogonalizer.data(),
                   1.0, 0.0, plan);
  return orthogonalizer;
}

reference::Matrix cpu_commutator_residual(const reference::Matrix& fock,
                                          const reference::Matrix& density,
                                          const reference::Matrix& overlap, std::size_t n) {
  if (!n || fock.size() != n * n || density.size() != n * n || overlap.size() != n * n)
    throw std::invalid_argument("CPU commutator residual requires matching square matrices");
  const tensor::CpuLinalgPlan plan{tensor::CpuLinalgProvider::automatic,
                                   tensor::CpuLinalgThreadOwnership::task_parallel, 1};
  reference::Matrix tmp(n * n);
  reference::Matrix fps(n * n);
  reference::Matrix spf(n * n);
  tensor::cpu_gemm('N', 'N', n, n, n, fock.data(), density.data(), tmp.data(), 1.0, 0.0, plan);
  tensor::cpu_gemm('N', 'N', n, n, n, tmp.data(), overlap.data(), fps.data(), 1.0, 0.0, plan);
  tensor::cpu_gemm('N', 'N', n, n, n, overlap.data(), density.data(), tmp.data(), 1.0, 0.0, plan);
  tensor::cpu_gemm('N', 'N', n, n, n, tmp.data(), fock.data(), spf.data(), 1.0, 0.0, plan);
  for (std::size_t i = 0; i < fps.size(); ++i) fps[i] -= spf[i];
  return fps;
}
}  // namespace generativeqc::scf::solver
