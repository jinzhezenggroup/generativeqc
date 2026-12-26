#include "scf/solver/cpu_target_eigen.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>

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
constexpr std::size_t kDenseEigenMinimum = 16;

// Decompose a symmetric matrix into disconnected blocks when exact or
// machine-epsilon-zero sparsity decouples symmetry sectors (e.g. axial pi_x/pi_y
// or planar sigma/pi blocks). Dense Householder dsyevd otherwise mixes
// degenerate subspaces across zero-coupled sectors, breaking discrete-grid
// subgroup alignment (such as axial OH C2v) and increasing O(n^3) work.
bool try_block_diagonal_symmetric_eigen(const reference::Matrix& matrix, std::size_t n,
                                        const tensor::CpuLinalgPlan& plan,
                                        tensor::CpuSymmetricEigenResult& out) {
  double max_abs = 0.0;
  double frob_sq = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    const double diag = matrix[i * n + i];
    max_abs = std::max(max_abs, std::abs(diag));
    frob_sq += diag * diag;
    for (std::size_t j = i + 1; j < n; ++j) {
      // Symmetrize both triangles for adjacency so neither upper- nor lower-
      // triangle roundoff drops a real coupling.
      const double aij = std::max(std::abs(matrix[i * n + j]), std::abs(matrix[j * n + i]));
      max_abs = std::max(max_abs, aij);
      frob_sq += 2.0 * aij * aij;
    }
  }
  if (max_abs == 0.0) return false;
  const double edge_tol = 1.0e-15 * max_abs;

  std::vector<int> component_of(n, -1);
  std::vector<std::vector<std::size_t>> components;
  std::vector<std::size_t> queue;
  queue.reserve(n);
  for (std::size_t seed = 0; seed < n; ++seed) {
    if (component_of[seed] >= 0) continue;
    const int comp_id = static_cast<int>(components.size());
    std::vector<std::size_t> block;
    queue.clear();
    queue.push_back(seed);
    component_of[seed] = comp_id;
    for (std::size_t head = 0; head < queue.size(); ++head) {
      const std::size_t u = queue[head];
      block.push_back(u);
      for (std::size_t v = 0; v < n; ++v) {
        if (component_of[v] >= 0) continue;
        if (std::abs(matrix[u * n + v]) > edge_tol || std::abs(matrix[v * n + u]) > edge_tol) {
          component_of[v] = comp_id;
          queue.push_back(v);
        }
      }
    }
    std::sort(block.begin(), block.end());
    components.push_back(std::move(block));
    // Early exit when the first component already spans the full matrix.
    if (components.back().size() == n) return false;
  }
  if (components.size() <= 1) return false;

  // Verify that the neglected off-block entries contribute <= 1e-13 relative
  // Frobenius norm so the decoupled solve cannot violate the 1e-12 residual gate.
  double dropped_sq = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = i + 1; j < n; ++j) {
      if (component_of[i] == component_of[j]) continue;
      const double aij = std::max(std::abs(matrix[i * n + j]), std::abs(matrix[j * n + i]));
      dropped_sq += 2.0 * aij * aij;
    }
  }
  if (dropped_sq > 1.0e-26 * frob_sq) return false;

  const tensor::CpuLinalgPlan scalar_plan{tensor::CpuLinalgProvider::scalar,
                                          tensor::CpuLinalgThreadOwnership::task_parallel, 1};
  std::vector<double> raw_values(n, 0.0);
  std::vector<double> raw_vectors(n * n, 0.0);
  std::size_t col_offset = 0;
  for (const auto& block : components) {
    const std::size_t m = block.size();
    if (m == 1) {
      const std::size_t idx = block[0];
      raw_values[col_offset] = matrix[idx * n + idx];
      raw_vectors[idx * n + col_offset] = 1.0;
      ++col_offset;
      continue;
    }
    reference::Matrix sub(m * m);
    for (std::size_t r = 0; r < m; ++r)
      for (std::size_t c = 0; c < m; ++c) sub[r * m + c] = matrix[block[r] * n + block[c]];
    const bool dense_block =
        m >= kDenseEigenMinimum && plan.provider != tensor::CpuLinalgProvider::scalar;
    const auto sub_frame = tensor::cpu_symmetric_eigen(
        std::move(sub), m, dense_block ? plan : scalar_plan, dense_block ? 0.0 : 1.0e-14);
    for (std::size_t c = 0; c < m; ++c) {
      raw_values[col_offset + c] = sub_frame.values[c];
      for (std::size_t r = 0; r < m; ++r)
        raw_vectors[block[r] * n + (col_offset + c)] = sub_frame.vectors[r * m + c];
    }
    col_offset += m;
  }

  std::vector<std::size_t> order(n);
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(),
                   [&](std::size_t a, std::size_t b) { return raw_values[a] < raw_values[b]; });
  out.values.resize(n);
  out.vectors.assign(n * n, 0.0);
  for (std::size_t col = 0; col < n; ++col) {
    const std::size_t src = order[col];
    out.values[col] = raw_values[src];
    for (std::size_t row = 0; row < n; ++row)
      out.vectors[row * n + col] = raw_vectors[row * n + src];
  }
  return true;
}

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
  std::string detail;
  const bool try_blocks =
      n >= kDenseEigenMinimum && plan.provider != tensor::CpuLinalgProvider::scalar;
  for (int attempt = 0; attempt < 2; ++attempt) {
    tensor::CpuSymmetricEigenResult frame;
    const bool used_blocks = attempt == 0 && try_blocks &&
                             try_block_diagonal_symmetric_eigen(transformed, n, plan, frame);
    if (!used_blocks) {
      frame = tensor::cpu_symmetric_eigen(
          std::move(transformed), n, plan,
          plan.provider == tensor::CpuLinalgProvider::scalar ? 1e-14 : 0.0);
    }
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
    initial_guess::MatrixProductOperation validation_products;
    const bool use_fast_validation =
        plan.provider != tensor::CpuLinalgProvider::scalar
#ifdef __EMSCRIPTEN__
        || (n >= kDenseEigenMinimum && tensor::cpu_dense_provider_available())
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
    if (validate_eigen_frame(matrix, overlap, frame.values, frame.vectors, n, diagnostic, detail,
                             true, validation_products))
      return {std::move(frame.values), std::move(frame.vectors)};
    // Bounded fallback: if the block-diagonal solve fails validation, retry full
    // unsplit eigensolve once before failing.
    if (!used_blocks) break;
  }
  throw std::runtime_error(detail);
}

tensor::CpuLinalgProvider resolve_scf_dense_provider(std::size_t n, bool require_lapack) {
  if (n < kDenseEigenMinimum) return tensor::CpuLinalgProvider::scalar;
#ifdef __EMSCRIPTEN__
  (void)require_lapack;
  return tensor::cpu_dense_provider_available() ? tensor::CpuLinalgProvider::automatic
                                                : tensor::CpuLinalgProvider::scalar;
#else
  return tensor::resolve_cpu_linalg_provider({}, require_lapack);
#endif
}

tensor::CpuLinalgPlan resolve_scf_dense_plan(std::size_t n, bool require_lapack) {
  const auto provider = resolve_scf_dense_provider(n, require_lapack);
#ifdef __EMSCRIPTEN__
  // On Emscripten pthreads builds, allow top-level SCF dense GEMM and
  // eigensolver calls to fan out across the persistent web worker pool
  // (nested calls inside parallel regions automatically stay serial).
  const auto ownership = provider == tensor::CpuLinalgProvider::scalar
                             ? tensor::CpuLinalgThreadOwnership::task_parallel
                             : tensor::CpuLinalgThreadOwnership::provider_parallel;
  return {provider, ownership, 1};
#else
  return {provider, tensor::CpuLinalgThreadOwnership::task_parallel, 1};
#endif
}
}  // namespace

reference::EigenResult cpu_target_eigen(const reference::Matrix& matrix,
                                        const reference::Matrix* overlap,
                                        const reference::Matrix* orthogonalizer, std::size_t n) {
  // Small systems (n < 16) keep the scalar Jacobi schedule to avoid provider
  // dispatch overhead and preserve small-basis scalar test contracts.
  // Larger systems dispatch to OpenBLAS/LAPACKE (native CPU) or Eigen SIMD128
  // (Emscripten) while enforcing the exact same validate_eigen_frame gates.
  return cpu_target_eigen_impl(matrix, overlap, orthogonalizer, n, resolve_scf_dense_plan(n, true));
}

reference::EigenResult cpu_preliminary_eigen(const reference::Matrix& matrix,
                                             const reference::Matrix* overlap,
                                             const reference::Matrix* orthogonalizer,
                                             std::size_t n) {
  // Provider resolution precedes execution; small systems (n < 16) and
  // unavailable LAPACK/thread-control providers keep the deterministic scalar
  // owner. Numerical failures never switch providers, and the original F/S
  // residual gates validate either result.
  return cpu_target_eigen_impl(matrix, overlap, orthogonalizer, n, resolve_scf_dense_plan(n, true));
}
reference::Matrix cpu_preliminary_density(const reference::Matrix& coefficients, std::size_t n,
                                          std::size_t occupied) {
  (void)cpu_target_eigen_workspace_bytes(n);
  if (!occupied || occupied > n || coefficients.size() != n * occupied)
    throw std::invalid_argument("preliminary density requires n-by-occupied coefficients");
  reference::Matrix density(n * n, 0.0);
  // D = 2 Cocc Cocc^T. Publish both triangles so the strict seed symmetry
  // gate stays independent of the provider's one-triangle storage contract.
#ifdef __EMSCRIPTEN__
  tensor::cpu_syrk('L', 'N', n, occupied, coefficients.data(), density.data(), 2.0, 0.0,
                   resolve_scf_dense_plan(n, false));
#else
  tensor::cpu_syrk('L', 'N', n, occupied, coefficients.data(), density.data(), 2.0);
#endif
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
  const auto plan = resolve_scf_dense_plan(n, false);
  tensor::cpu_gemm('N', 'T', n, n, n, scaled.data(), eigen.vectors.data(), orthogonalizer.data(),
                   1.0, 0.0, plan);
  return orthogonalizer;
}

reference::Matrix cpu_commutator_residual(const reference::Matrix& fock,
                                          const reference::Matrix& density,
                                          const reference::Matrix& overlap, std::size_t n) {
  if (!n || fock.size() != n * n || density.size() != n * n || overlap.size() != n * n)
    throw std::invalid_argument("CPU commutator residual requires matching square matrices");
  const auto plan = resolve_scf_dense_plan(n, false);
  // For finite symmetric F, D, S: S*D*F = (F*D*S)^T, so computing A = (F*D)*S
  // and returning A - A^T halves the GEMM count (4 -> 2) while guaranteeing
  // exact antisymmetry. Any asymmetric or non-finite input falls back to the
  // explicit 4-GEMM commutator so untrusted validation preserves full semantics.
  const auto is_finite_symmetric = [n](const reference::Matrix& m) {
    for (std::size_t i = 0; i < n; ++i) {
      for (std::size_t j = i; j < n; ++j) {
        if (!(m[i * n + j] - m[j * n + i] == 0.0)) return false;
      }
    }
    return true;
  };
  reference::Matrix tmp(n * n);
  reference::Matrix fps(n * n);
  tensor::cpu_gemm('N', 'N', n, n, n, fock.data(), density.data(), tmp.data(), 1.0, 0.0, plan);
  tensor::cpu_gemm('N', 'N', n, n, n, tmp.data(), overlap.data(), fps.data(), 1.0, 0.0, plan);
  if (is_finite_symmetric(fock) && is_finite_symmetric(density) && is_finite_symmetric(overlap)) {
    for (std::size_t i = 0; i < n; ++i) {
      fps[i * n + i] = 0.0;
      for (std::size_t j = i + 1; j < n; ++j) {
        const double diff = fps[i * n + j] - fps[j * n + i];
        fps[i * n + j] = diff;
        fps[j * n + i] = -diff;
      }
    }
    return fps;
  }
  reference::Matrix spf(n * n);
  tensor::cpu_gemm('N', 'N', n, n, n, overlap.data(), density.data(), tmp.data(), 1.0, 0.0, plan);
  tensor::cpu_gemm('N', 'N', n, n, n, tmp.data(), fock.data(), spf.data(), 1.0, 0.0, plan);
  for (std::size_t i = 0; i < fps.size(); ++i) fps[i] -= spf[i];
  return fps;
}
}  // namespace generativeqc::scf::solver
