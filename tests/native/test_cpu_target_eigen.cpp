#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string_view>

#include "scf/reference/linalg.hpp"
#include "scf/solver/cpu_target_eigen.hpp"
#include "tensor/cpu_linalg.hpp"

namespace {
using namespace generativeqc;
using scf::reference::Matrix;
void require(bool value, const char* detail) {
  if (!value) throw std::runtime_error(detail);
}
template <class F>
void rejects(F&& operation) {
  bool failed = false;
  try {
    operation();
  } catch (const std::exception&) {
    failed = true;
  }
  require(failed, "malformed target eigen input accepted");
}
void analytic_frames() {
  // Analytic 45-degree two-dimensional rotations and diagonal SPD metrics.
  // Eigenvalues are independently prescribed, including exact degeneracy.
  for (const auto values :
       {Matrix{-3, 7}, Matrix{2, 2}, Matrix{-1e-10, 3e-10}, Matrix{-1e5, 3e5}}) {
    for (const auto metric : {Matrix{1, 1}, Matrix{.25, 4}, Matrix{1e-4, 1e4}}) {
      const double a = .5 * (values[0] + values[1]);
      const double b = .5 * (values[0] - values[1]);
      const Matrix f{metric[0] * a, std::sqrt(metric[0] * metric[1]) * b,
                     std::sqrt(metric[0] * metric[1]) * b, metric[1] * a};
      const Matrix s{metric[0], 0, 0, metric[1]};
      const Matrix x{1 / std::sqrt(metric[0]), 0, 0, 1 / std::sqrt(metric[1])};
      const auto before_f = f, before_s = s, before_x = x;
      try {
        const auto result = scf::solver::cpu_target_eigen(f, &s, &x, 2);
        for (std::size_t k = 0; k != 2; ++k)
          require(std::abs(result.values[k] - values[k]) < 2e-10,
                  "independent analytic spectrum disagrees");
      } catch (const std::runtime_error& error) {
        // Large metric-scaled matrices must still obey absolute residual gates.
        if (metric[1] != 1e4 || std::abs(values[1]) < 1e5 ||
            std::string_view(error.what()) !=
                "DF eigensystem failed physical eigen residual or metric orthogonality checks")
          throw;
      }
      require(f == before_f && s == before_s && x == before_x, "input changed");
    }
  }
  const auto scalar = scf::solver::cpu_target_eigen(Matrix{4}, nullptr, nullptr, 1);
  require(scalar.values == Matrix{4} && scalar.vectors == Matrix{1}, "one-dimensional frame");
  const Matrix f{2, 1, 1, 2}, x{1, 0, 0, 1};
  const auto ordinary = scf::solver::cpu_target_eigen(f, nullptr, nullptr, 2);
  require(std::abs(ordinary.values[0] - 1) < 1e-14 && std::abs(ordinary.values[1] - 3) < 1e-14,
          "ordinary spectrum");
  rejects([&] { scf::solver::cpu_target_eigen(f, &x, nullptr, 2); });
  rejects([&] { scf::solver::cpu_target_eigen(f, nullptr, &x, 2); });
  rejects([&] { scf::solver::cpu_target_eigen(Matrix{1}, nullptr, nullptr, 2); });
  rejects([&] { scf::solver::cpu_target_eigen(f, nullptr, nullptr, 0); });
  rejects([&] {
    scf::solver::cpu_target_eigen_workspace_bytes(std::numeric_limits<std::size_t>::max());
  });
  auto bad = f;
  bad[0] = std::numeric_limits<double>::infinity();
  rejects([&] { scf::solver::cpu_target_eigen(bad, nullptr, nullptr, 2); });
  bad = Matrix{1, 0, 0, 2};
  rejects([&] { scf::solver::cpu_target_eigen(f, &bad, &x, 2); });
  bad = Matrix{1, 2, 3, 4};
  rejects([&] { scf::solver::cpu_target_eigen(bad, nullptr, nullptr, 2); });
}
void strict_scalar_cap() {
  using namespace tensor;
  const CpuLinalgPlan scalar{CpuLinalgProvider::scalar, CpuLinalgThreadOwnership::task_parallel, 1};
  // The default relative threshold skips this coupling; the explicit cap must
  // retain the independently known +/- off-diagonal splitting.
  const Matrix a{1e6, 1e-9, 1e-9, 1e6};
  const auto capped = cpu_symmetric_eigen(a, 2, scalar, 1e-14);
  require(capped.values[0] < 1e6 && capped.values[1] > 1e6, "absolute cap ignored");
  const auto legacy = cpu_symmetric_eigen(a, 2, scalar);
  const auto zero = cpu_symmetric_eigen(a, 2, scalar, 0.0);
  require(legacy.values == zero.values && legacy.vectors == zero.vectors, "default changed");
  rejects([&] { (void)cpu_symmetric_eigen(a, 2, {}, 1e-14); });
  rejects([&] { (void)cpu_symmetric_eigen(a, 2, scalar, -1); });
  rejects(
      [&] { (void)cpu_symmetric_eigen(a, 2, scalar, std::numeric_limits<double>::infinity()); });
}
void dense_scf_helpers() {
  // Verify cpu_target_eigen, cpu_preliminary_eigen, cpu_symmetric_orthogonalizer,
  // and cpu_commutator_residual above the n=16 dense provider crossover.
  constexpr std::size_t n = 24;
  Matrix overlap(n * n, 0.0);
  Matrix fock(n * n, 0.0);
  Matrix density(n * n, 0.0);
  for (std::size_t i = 0; i < n; ++i) {
    overlap[i * n + i] = 1.0 + 0.05 * static_cast<double>(i);
    fock[i * n + i] = -2.0 + 0.25 * static_cast<double>(i);
    density[i * n + i] = 0.5;
    for (std::size_t j = i + 1; j < n; ++j) {
      const double off_s = 0.02 / static_cast<double>(1 + (j - i) * (j - i));
      const double off_f =
          0.1 * std::sin(0.3 * static_cast<double>(i + 1) + 0.7 * static_cast<double>(j + 1));
      const double off_d = 0.03 * std::cos(0.5 * static_cast<double>(i + j + 1));
      overlap[i * n + j] = overlap[j * n + i] = off_s;
      fock[i * n + j] = fock[j * n + i] = off_f;
      density[i * n + j] = density[j * n + i] = off_d;
    }
  }
  const auto x = scf::solver::cpu_symmetric_orthogonalizer(overlap, n);
  const auto x_ref = scf::reference::symmetric_orthogonalizer(overlap, n);
  for (std::size_t i = 0; i < n * n; ++i)
    require(std::abs(x[i] - x_ref[i]) < 1e-12,
            "cpu_symmetric_orthogonalizer disagrees with oracle");

  const auto eig_target = scf::solver::cpu_target_eigen(fock, &overlap, &x, n);
  const auto eig_prelim = scf::solver::cpu_preliminary_eigen(fock, &overlap, &x, n);
  const auto eig_ref = scf::reference::generalized_eigen(fock, x_ref, n);
  for (std::size_t k = 0; k < n; ++k) {
    require(std::abs(eig_target.values[k] - eig_ref.values[k]) < 1e-12,
            "cpu_target_eigen dense spectrum disagrees with oracle");
    require(std::abs(eig_prelim.values[k] - eig_ref.values[k]) < 1e-12,
            "cpu_preliminary_eigen dense spectrum disagrees with oracle");
  }

  const auto res = scf::solver::cpu_commutator_residual(fock, density, overlap, n);
  const auto fps = scf::reference::multiply(scf::reference::multiply(fock, density, n), overlap, n);
  const auto spf = scf::reference::multiply(scf::reference::multiply(overlap, density, n), fock, n);
  for (std::size_t i = 0; i < n * n; ++i)
    require(std::abs(res[i] - (fps[i] - spf[i])) < 1e-12,
            "cpu_commutator_residual disagrees with oracle");
  // Verify exact antisymmetry of the 2-GEMM symmetric fast path and parity of
  // the 4-GEMM fallback when an input matrix is asymmetric.
  for (std::size_t i = 0; i < n; ++i) {
    require(res[i * n + i] == 0.0, "symmetric commutator diagonal must be zero");
    for (std::size_t j = i + 1; j < n; ++j)
      require(res[i * n + j] == -res[j * n + i],
              "symmetric commutator residual must be exactly antisymmetric");
  }
  Matrix asym_fock = fock;
  asym_fock[0 * n + 1] += 0.37;
  const auto asym_res = scf::solver::cpu_commutator_residual(asym_fock, density, overlap, n);
  const auto asym_fps =
      scf::reference::multiply(scf::reference::multiply(asym_fock, density, n), overlap, n);
  const auto asym_spf =
      scf::reference::multiply(scf::reference::multiply(overlap, density, n), asym_fock, n);
  for (std::size_t i = 0; i < n * n; ++i)
    require(std::abs(asym_res[i] - (asym_fps[i] - asym_spf[i])) < 1e-12,
            "asymmetric cpu_commutator_residual fallback disagrees with oracle");
}
void block_diagonal_symmetry_preservation() {
  // Verify that block-diagonal symmetric matrices of order >= 16 with exact
  // degenerate sectors (e.g. axial pi_x / pi_y) never mix across zero-coupled
  // blocks under dense LAPACK/Eigen providers.
  constexpr std::size_t n = 20;
  // Blocks: [0..10] (size 11), [11..14] (size 4), [15..18] (size 4), [19] (size 1).
  // Blocks [11..14] and [15..18] are identical (degenerate pi_x / pi_y pair).
  Matrix s(n * n, 0.0), f(n * n, 0.0);
  auto fill_block = [&](std::size_t offset, std::size_t size, double shift) {
    for (std::size_t i = 0; i < size; ++i) {
      s[(offset + i) * n + (offset + i)] = 1.0 + 0.04 * static_cast<double>(i);
      f[(offset + i) * n + (offset + i)] = shift + 0.3 * static_cast<double>(i);
      for (std::size_t j = i + 1; j < size; ++j) {
        const double sv = 0.03 / static_cast<double>(1 + (j - i));
        const double fv = 0.12 * std::cos(0.4 * static_cast<double>(i + j + 1));
        s[(offset + i) * n + (offset + j)] = s[(offset + j) * n + (offset + i)] = sv;
        f[(offset + i) * n + (offset + j)] = f[(offset + j) * n + (offset + i)] = fv;
      }
    }
  };
  fill_block(0, 11, -1.5);
  fill_block(11, 4, -0.4);
  fill_block(15, 4, -0.4);
  fill_block(19, 1, 0.7);
  auto sector = [](std::size_t idx) -> int {
    if (idx < 11) return 0;
    if (idx < 15) return 1;
    if (idx < 19) return 2;
    return 3;
  };
  const auto x = scf::solver::cpu_symmetric_orthogonalizer(s, n);
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t j = 0; j < n; ++j)
      if (sector(i) != sector(j))
        require(x[i * n + j] == 0.0, "block-diagonal orthogonalizer leaked across sectors");

  for (const auto& frame : {scf::solver::cpu_target_eigen(f, &s, &x, n),
                            scf::solver::cpu_preliminary_eigen(f, &s, &x, n)}) {
    for (std::size_t col = 0; col < n; ++col) {
      int active_sector = -1;
      for (std::size_t row = 0; row < n; ++row) {
        if (std::abs(frame.vectors[row * n + col]) > 0.0) {
          if (active_sector < 0)
            active_sector = sector(row);
          else
            require(active_sector == sector(row),
                    "degenerate block-diagonal eigenvector mixed across decoupled sectors");
        }
      }
      require(active_sector >= 0, "eigenvector column is identically zero");
    }
  }
}
void large_dense_scf_frame() {
  // Exercise the n >= 192 large-matrix path (parallel blocked WY + D&C on WASM-MT,
  // OpenBLAS/LAPACKE on native CPU) with exact physical residual/orthogonality gates.
  constexpr std::size_t n = 200;
  Matrix overlap(n * n, 0.0);
  Matrix fock(n * n, 0.0);
  for (std::size_t i = 0; i < n; ++i) {
    overlap[i * n + i] = 1.0 + 0.01 * static_cast<double>(i % 7);
    fock[i * n + i] = -3.0 + 0.04 * static_cast<double>(i);
    for (std::size_t j = i + 1; j < n; ++j) {
      const double dist = static_cast<double>(j - i);
      const double off_s = 0.04 / (1.0 + dist * dist);
      const double off_f =
          0.08 * std::sin(0.19 * static_cast<double>(i + 1) + 0.37 * static_cast<double>(j + 1)) /
          (1.0 + 0.1 * dist);
      overlap[i * n + j] = overlap[j * n + i] = off_s;
      fock[i * n + j] = fock[j * n + i] = off_f;
    }
  }
  const auto x = scf::solver::cpu_symmetric_orthogonalizer(overlap, n);
  const auto eig_target = scf::solver::cpu_target_eigen(fock, &overlap, &x, n);
  const auto eig_prelim = scf::solver::cpu_preliminary_eigen(fock, &overlap, &x, n);
  for (std::size_t k = 0; k + 1 < n; ++k) {
    require(eig_target.values[k] <= eig_target.values[k + 1], "eigenvalues not sorted ascending");
  }
  for (std::size_t k = 0; k < n; ++k) {
    require(std::abs(eig_target.values[k] - eig_prelim.values[k]) < 1e-12,
            "large target/preliminary spectra disagree");
  }
}
}  // namespace
int main() {
  try {
    analytic_frames();
    strict_scalar_cap();
    dense_scf_helpers();
    block_diagonal_symmetry_preservation();
    large_dense_scf_frame();
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
  std::cout << "CPU target eigen analytic and cap tests passed\n";
}
