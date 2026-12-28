// Standalone CPU regression. Compare each column with the matrix-free operator
// and independent long-double scalar contractions, including a hidden negative mode.
#include <cstdio>
#include <random>

#include "solver/rhf_external_bound.hpp"

using namespace generativeqc;
using namespace generativeqc::scf;
using namespace rhf_bound;
static void require(bool ok) {
  if (!ok) throw std::runtime_error("RHF external bound regression");
}
static UhfStabilityResult partial(size_t n) {
  UhfStabilityResult r;
  r.searched_subspace_dim = 1;
  r.total_rotation_dim = n;
  r.lowest_eigenvalue = 0.8;
  return r;
}
int main() {
  tensor::CpuLinalgPlan plan{tensor::CpuLinalgProvider::automatic,
                             tensor::CpuLinalgThreadOwnership::provider_parallel, 1};
  std::mt19937 gen(21989);
  std::uniform_real_distribution<double> draw(-0.003, 0.003);
  double worst_action = 0, worst_scalar = 0;
  size_t cols = 0;
  auto test = [&](size_t o, size_t v, size_t k) {
    const size_t m = o + v, n = o * v;
    vector<double> b(k * m * m), e(m, 0.5);
    std::fill_n(e.begin(), o, -0.25);
    for (size_t p = 0; p < k; ++p)
      for (size_t i = 0; i < m; ++i)
        for (size_t j = 0; j <= i; ++j) b[(p * m + i) * m + j] = b[(p * m + j) * m + i] = draw(gen);
    auto h = assemble(k, m, o, e, b, plan);
    for (size_t col = 0; col < n; ++col) {
      vector<double> x(n);
      x[col] = 1;
      auto y = apply_df_rhf_external_stability_hessian(k, m, o, e, b, x, plan);
      for (size_t row = 0; row < n; ++row) {
        size_t i = row / v, j = col / v, a = o + row % v, t = o + col % v;
        long double z = row == col ? e[a] - e[i] : 0;
        for (size_t p = 0; p < k; ++p) {
          const auto* w = b.data() + p * m * m;
          z -= static_cast<long double>(w[i * m + j]) * w[a * m + t] +
               static_cast<long double>(w[i * m + t]) * w[j * m + a];
        }
        const double act_diff = std::abs(h[row * n + col] - y[row]);
        const double sca_diff = double(std::abs(h[row * n + col] - z));
        require(std::isfinite(act_diff) && std::isfinite(sca_diff));
        worst_action = std::max(worst_action, act_diff);
        worst_scalar = std::max(worst_scalar, sca_diff);
      }
      ++cols;
    }
    auto q = partial(n);
    auto r = inspect(k, m, o, e, b, plan, q, workspace(k, m, o));
    require(r.outcome == Outcome::Positive && r.lower > 0 && r.lower <= 1e-4);
    auto eig = tensor::cpu_symmetric_eigen(std::move(h), n, plan);
    require(eig.values[0] >= r.lower);
    require(inspect(k, m, o, e, b, plan, q, r.workspace_bytes - 1).outcome == Outcome::Budget);
  };
  test(1, 3, 1);
  test(2, 7, 9);
  test(5, 3, 4);
  test(7, 13, 17);
  test(6, 17, 14);
  require(cols == 225 && worst_action < 2e-14 && worst_scalar < 2e-14);
  std::printf("%zu columns, action %.17g, scalar %.17g\n", cols, worst_action, worst_scalar);

  vector<double> b(62 * 62), e(62, 0.25);
  e[0] = 0;
  auto q = partial(61);
  auto run = [&]() { return inspect(1, 62, 1, e, b, plan, q, workspace(1, 62, 1)); };
  require(inspect(1, 62, 1, e, b, plan, q, 0).outcome == Outcome::Disabled);
  require(!workspace(SIZE_MAX, 3, 1) && !workspace(1, SIZE_MAX, 1) && !workspace(1, 3, SIZE_MAX) &&
          !workspace(4096, 1024, 2));
  b[61] = b[61 * 62] = 1.;
  vector<double> omitted(61);
  omitted.back() = 1;
  require(apply_df_rhf_external_stability_hessian(1, 62, 1, e, b, omitted, plan).back() == -0.75);
  auto hidden = run();
  require(hidden.outcome == Outcome::NonpositivePivot && hidden.pivot == 61);
  b[61] = b[61 * 62] = 0;
  for (double gap : {0., 1e-6, 1e-4}) {
    e[61] = gap;
    require(run().outcome == Outcome::NonpositivePivot);
  }
  e[61] = 0.25;
  b[0] = 1e6;
  require(run().outcome == Outcome::Unresolved);
  b[0] = 1;
  b[65] = 1;
  require(run().outcome == Outcome::Invalid);
  b[65] = 0;
  b[0] = NAN;
  require(run().outcome == Outcome::Invalid);
  b[0] = 0;
  e[3] = INFINITY;
  require(run().outcome == Outcome::Invalid);
  e[3] = 0.25;
  require(std::fesetround(FE_UPWARD) == 0 && run().outcome == Outcome::Invalid);
  require(std::fesetround(FE_TONEAREST) == 0);
  q.status = OrbitalStabilityStatus::Unstable;
  require(run().outcome == Outcome::NotApplicable);
  q = partial(61);
  q.residual_norm = NAN;
  require(run().outcome == Outcome::Invalid);
  q = partial(61);
  q.lowest_eigenvalue = 1e-9;
  require(run().outcome == Outcome::Invalid);
  q = partial(61);
  b.pop_back();
  require(run().outcome == Outcome::Invalid);
  std::puts(
      "hidden curvature, marginal gap, rounding, finite inputs, skew, search and budget passed");
}
