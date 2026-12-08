#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <fstream>
#include <functional>
#include <limits>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(__unix__) || defined(__APPLE__)
#include <unistd.h>
#endif

#include "response/linear_problem.hpp"
#include "response/native_gmres.hpp"
#include "response/resident_minres.hpp"
#include "response/solve.hpp"

namespace generativeqc::f12::detail {

/**
 * Query available physical host RAM in bytes for auto-sizing iterative linear solvers
 * when the caller passes an explicit budget of `0` (auto-size). Falls back to 4 GiB
 * if OS memory probes are unavailable.
 */
inline std::size_t query_available_host_memory_bytes() {
#if defined(__linux__)
  {
    std::ifstream meminfo("/proc/meminfo");
    std::string line;
    while (std::getline(meminfo, line)) {
      if (line.rfind("MemAvailable:", 0) == 0) {
        std::istringstream iss(line.substr(13));
        std::size_t kb = 0;
        if (iss >> kb && kb > 0) {
          if (kb <= std::numeric_limits<std::size_t>::max() / 1024ULL) {
            return kb * 1024ULL;
          }
        }
        break;
      }
    }
  }
#endif
#if defined(_SC_AVPHYS_PAGES) && defined(_SC_PAGESIZE)
  {
    const long pages = sysconf(_SC_AVPHYS_PAGES);
    const long page_size = sysconf(_SC_PAGESIZE);
    if (pages > 0 && page_size > 0) {
      const auto upages = static_cast<std::size_t>(pages);
      const auto upsize = static_cast<std::size_t>(page_size);
      if (upages <= std::numeric_limits<std::size_t>::max() / upsize) {
        return upages * upsize;
      }
    }
  }
#endif
  return 4ULL << 30;
}

/**
 * Resolve host iterative-solver workspace limit in bytes.
 *
 * When `explicit_host_budget_bytes > 0`, the caller's exact budget is enforced.
 * When `0`, auto-size to half of available physical host memory (minimum 256 MiB)
 * instead of falling back to hardcoded `64 MiB` or `1 GiB` solver caps (#3602 §5.1–§5.2).
 */
inline std::size_t resolve_host_solver_workspace_bytes(std::size_t explicit_host_budget_bytes) {
  if (explicit_host_budget_bytes > 0) {
    return explicit_host_budget_bytes;
  }
  const std::size_t avail = query_available_host_memory_bytes();
  return std::max<std::size_t>(256ULL << 20, avail / 2);
}

/**
 * Reusable host `ResidentKrylovBackend` for symmetric preconditioned MINRES CPHF solves.
 * Uses a constant 9-vector workspace (`O(9 * dim * 8)` bytes) with no Krylov restart growth.
 */
class HostLinearMinresBackend final : public response::ResidentKrylovBackend {
 public:
  HostLinearMinresBackend(std::size_t dim, std::span<const double> diag_precond,
                          std::function<void(std::span<const double>, std::span<double>)> apply_fn)
      : dim_(dim),
        slots_(response::kMinresVectorSlots, std::vector<double>(dim, 0.0)),
        inv_diag_(dim, 1.0),
        apply_fn_(std::move(apply_fn)) {
    for (std::size_t k = 0; k < dim; ++k) {
      const double d = diag_precond[k];
      inv_diag_[k] = 1.0 / std::max(std::abs(std::isfinite(d) ? d : 1.0), 1.0e-2);
    }
  }

  std::size_t dimension() const noexcept override { return dim_; }
  std::size_t vector_slots() const noexcept override { return slots_.size(); }
  std::size_t owned_resident_bytes() const noexcept override {
    return (slots_.size() + 1) * dim_ * sizeof(double);
  }
  void upload(std::size_t slot, std::span<const double> src) override {
    std::copy(src.begin(), src.end(), slots_[slot].begin());
  }
  void download(std::size_t slot, std::span<double> dst) override {
    std::copy(slots_[slot].begin(), slots_[slot].end(), dst.begin());
  }
  void zero(std::size_t slot) override { std::fill(slots_[slot].begin(), slots_[slot].end(), 0.0); }
  void copy(std::size_t dst, std::size_t src) override { slots_[dst] = slots_[src]; }
  void scale(std::size_t slot, double alpha) override {
    for (double& v : slots_[slot]) v *= alpha;
  }
  void axpy(std::size_t dst, double alpha, std::size_t src) override {
    for (std::size_t k = 0; k < dim_; ++k) slots_[dst][k] += alpha * slots_[src][k];
  }
  double dot(std::size_t lhs, std::size_t rhs) override {
    double s = 0.0;
    for (std::size_t k = 0; k < dim_; ++k) s += slots_[lhs][k] * slots_[rhs][k];
    return s;
  }
  double norm(std::size_t slot) override { return std::sqrt(dot(slot, slot)); }
  void apply(std::size_t dst, std::size_t src) override { apply_fn_(slots_[src], slots_[dst]); }
  bool has_right_preconditioner() const noexcept override { return true; }
  void precondition(std::size_t dst, std::size_t src) override {
    for (std::size_t k = 0; k < dim_; ++k) slots_[dst][k] = inv_diag_[k] * slots_[src][k];
  }

 private:
  std::size_t dim_;
  std::vector<std::vector<double>> slots_;
  std::vector<double> inv_diag_;
  std::function<void(std::span<const double>, std::span<double>)> apply_fn_;
};

/**
 * Run restarted GMRES governed by
 * `resolve_host_solver_workspace_bytes(explicit_host_budget_bytes)`, dynamically shrinking
 * `restart` down to `2` if needed to stay inside the resolved workspace limit.
 */
inline response::GmresResult solve_budgeted_gmres(
    const response::LinearResponseProblem& problem, std::span<const double> rhs,
    std::span<const double> diag_precond, std::size_t explicit_host_budget_bytes,
    std::size_t max_restart = 64, double rel_tol = 1.0e-12, double abs_tol = 1.0e-14,
    std::size_t max_iterations = 0) {
  const std::size_t dim = problem.dimension();
  response::GmresOptions gmres_opts{};
  gmres_opts.relative_tolerance = rel_tol;
  gmres_opts.absolute_tolerance = abs_tol;
  gmres_opts.max_workspace_bytes = resolve_host_solver_workspace_bytes(explicit_host_budget_bytes);
  gmres_opts.max_iterations =
      (max_iterations > 0) ? max_iterations : std::max<std::size_t>(256, 4 * dim);
  std::size_t restart = std::min<std::size_t>(std::max<std::size_t>(dim, 1), max_restart);
  gmres_opts.restart = restart;

  auto plan = response::prepare_response(problem, gmres_opts);
  while (plan.workspace_bytes > gmres_opts.max_workspace_bytes && restart > 2) {
    restart = std::max<std::size_t>(2, restart / 2);
    gmres_opts.restart = restart;
    plan = response::prepare_response(problem, gmres_opts);
  }
  return response::solve_response(plan, problem, rhs, {}, diag_precond);
}

struct CphfSolveResult {
  std::vector<double> solution{};
  bool converged{false};
  bool used_minres{false};
  std::size_t iterations{0};
  double true_residual_norm{0.0};
  response::GmresStatus gmres_status{response::GmresStatus::converged};
};

/**
 * Solve symmetric CPHF Z-vector equation `A z = rhs` on the host using preconditioned MINRES
 * (`O(9 * dim)` memory) as primary and physical-RAM/caller-budgeted restarted GMRES as fallback
 * (lifting the implicit `64 MiB` `GmresOptions` default cap from #3602 §5.2).
 */
inline CphfSolveResult solve_symmetric_cphf_host(
    const response::LinearResponseProblem& problem, std::span<const double> diag_precond,
    std::span<const double> rhs, std::size_t explicit_host_budget_bytes,
    bool use_minres_primary = true, double rel_tol = 1.0e-12, double abs_tol = 1.0e-14) {
  CphfSolveResult out{};
  const std::size_t dim = problem.dimension();
  if (dim == 0) {
    out.converged = true;
    return out;
  }
  out.solution.assign(dim, 0.0);

  if (use_minres_primary) {
    const std::size_t minres_bytes = (response::kMinresVectorSlots + 1) * dim * sizeof(double);
    if (explicit_host_budget_bytes > 0 && minres_bytes > explicit_host_budget_bytes) {
      out.converged = false;
      out.gmres_status = response::GmresStatus::workspace_limit;
      return out;
    }
    HostLinearMinresBackend backend(dim, diag_precond, problem.apply());
    response::MinresOptions minres_opts{};
    minres_opts.rtol = rel_tol;
    minres_opts.max_iterations = std::max<std::size_t>(128, 4 * dim);
    const auto minres_res = response::solve_minres_resident(backend, rhs, minres_opts);
    const double true_res = response::minres_true_residual(backend, 2);
    const double rhs_norm = backend.norm(1);
    if (minres_res.converged() && std::isfinite(true_res) &&
        true_res <= 1.0e-9 * std::max(1.0, rhs_norm)) {
      backend.download(0, out.solution);
      out.converged = true;
      out.used_minres = true;
      out.iterations = minres_res.iterations;
      out.true_residual_norm = true_res;
      out.gmres_status = response::GmresStatus::converged;
      return out;
    }
  }

  const auto gmres_res = solve_budgeted_gmres(problem, rhs, diag_precond,
                                              explicit_host_budget_bytes, 64, rel_tol, abs_tol);
  out.converged = gmres_res.converged();
  out.used_minres = false;
  out.iterations = gmres_res.iterations;
  out.true_residual_norm = gmres_res.residual_norm;
  out.gmres_status = gmres_res.status;
  if (gmres_res.converged()) {
    out.solution.assign(gmres_res.solution.begin(), gmres_res.solution.end());
  }
  return out;
}

struct LambdaSolveResult {
  std::vector<double> solution{};
  bool converged{false};
  std::size_t iterations{0};
  double true_residual_norm{0.0};
  std::size_t diis_history_depth{0};
  bool used_gmres_fallback{false};
  std::string status_detail{};
};

/**
 * Solve small dense `(m+1) x (m+1)` Pulay DIIS normal equations with partial pivoting.
 */
inline bool solve_small_diis_system(std::vector<double> mat, std::vector<double>& rhs,
                                    std::size_t n) {
  for (std::size_t col = 0; col < n; ++col) {
    std::size_t pivot = col;
    double best = std::abs(mat[col * n + col]);
    for (std::size_t row = col + 1; row < n; ++row) {
      const double cand = std::abs(mat[row * n + col]);
      if (cand > best) {
        best = cand;
        pivot = row;
      }
    }
    if (!std::isfinite(best) || best < 1.0e-15) {
      return false;
    }
    if (pivot != col) {
      for (std::size_t j = col; j < n; ++j) std::swap(mat[col * n + j], mat[pivot * n + j]);
      std::swap(rhs[col], rhs[pivot]);
    }
    const double diag = mat[col * n + col];
    for (std::size_t row = col + 1; row < n; ++row) {
      const double factor = mat[row * n + col] / diag;
      mat[row * n + col] = 0.0;
      for (std::size_t j = col + 1; j < n; ++j) mat[row * n + j] -= factor * mat[col * n + j];
      rhs[row] -= factor * rhs[col];
    }
  }
  for (std::size_t row = n; row-- > 0;) {
    double sum = rhs[row];
    for (std::size_t j = row + 1; j < n; ++j) sum -= mat[row * n + j] * rhs[j];
    rhs[row] = sum / mat[row * n + row];
    if (!std::isfinite(rhs[row])) return false;
  }
  return true;
}

/**
 * Solve the coupled-cluster Λ linear response equation `A^T λ = rhs` without any fixed `1 GiB`
 * GMRES workspace refusal (#3602 §5.1).
 *
 * Strategy:
 * 1. Budget-scaled preconditioned DIIS on `A^T λ = rhs`, where `diag_precond` holds positive
 *    approximate diagonal entries (`eps_a - eps_i` / `eps_a + eps_b - eps_i - eps_j`).
 *    The DIIS history depth scales automatically to fit `resolve_host_solver_workspace_bytes`
 *    (up to 8 vectors) and gracefully disables DIIS (`m_diis = 0`, 3 working vectors only)
 *    when the budget is tight.
 * 2. If DIIS stalls or diverges (e.g. strongly coupled or near-indefinite Jacobian), falls back
 *    to caller/physical-RAM-budgeted restarted GMRES (`solve_budgeted_gmres`).
 */
inline LambdaSolveResult solve_lambda_budgeted_diis_or_gmres(
    const response::LinearResponseProblem& problem, std::span<const double> rhs,
    std::span<const double> diag_precond, std::size_t explicit_host_budget_bytes,
    std::size_t max_diis_iterations = 100, double rel_tol = 1.0e-12, double abs_tol = 1.0e-14) {
  LambdaSolveResult out{};
  const std::size_t dim = problem.dimension();
  if (dim == 0) {
    out.converged = true;
    out.status_detail = "converged";
    return out;
  }

  const std::size_t vec_bytes = dim * sizeof(double);
  const std::size_t core_bytes = 3ULL * vec_bytes;  // x, r/y, delta
  const std::size_t budget_bytes = resolve_host_solver_workspace_bytes(explicit_host_budget_bytes);
  if (explicit_host_budget_bytes > 0 && core_bytes > explicit_host_budget_bytes) {
    out.converged = false;
    out.status_detail = "workspace_limit";
    return out;
  }

  std::size_t max_diis = 0;
  if (budget_bytes > 4ULL * vec_bytes && vec_bytes > 0) {
    max_diis = std::min<std::size_t>(8, (budget_bytes - 4ULL * vec_bytes) / (2ULL * vec_bytes));
    if (max_diis < 2) max_diis = 0;  // DIIS needs at least 2 history states; otherwise disable.
  }
  out.diis_history_depth = max_diis;

  double rhs_norm_sq = 0.0;
  for (std::size_t k = 0; k < dim; ++k) rhs_norm_sq += rhs[k] * rhs[k];
  const double rhs_norm = std::sqrt(rhs_norm_sq);
  const double target_tol = abs_tol + rel_tol * rhs_norm;
  if (rhs_norm <= abs_tol) {
    out.solution.assign(dim, 0.0);
    out.converged = true;
    out.true_residual_norm = rhs_norm;
    out.status_detail = "converged";
    return out;
  }

  // Initial guess: x_0 = D^{-1} rhs.
  std::vector<double> x(dim, 0.0);
  std::vector<double> r(dim, 0.0);
  std::vector<double> delta(dim, 0.0);
  for (std::size_t k = 0; k < dim; ++k) {
    const double d = (std::isfinite(diag_precond[k]) && std::abs(diag_precond[k]) >= 1.0e-12)
                         ? diag_precond[k]
                         : 1.0;
    x[k] = rhs[k] / d;
  }

  std::vector<std::vector<double>> hist_x;
  std::vector<std::vector<double>> hist_e;
  if (max_diis >= 2) {
    hist_x.reserve(max_diis);
    hist_e.reserve(max_diis);
  }
  std::size_t ring_pos = 0;
  double last_res = std::numeric_limits<double>::infinity();

  for (std::size_t iter = 0; iter < max_diis_iterations; ++iter) {
    problem.apply()(x, r);
    double res_sq = 0.0;
    for (std::size_t k = 0; k < dim; ++k) {
      r[k] -= rhs[k];
      res_sq += r[k] * r[k];
    }
    const double res_norm = std::sqrt(res_sq);
    last_res = res_norm;
    out.iterations = iter + 1;
    out.true_residual_norm = res_norm;

    if (!std::isfinite(res_norm)) {
      break;
    }
    if (res_norm <= target_tol) {
      out.solution = std::move(x);
      out.converged = true;
      out.status_detail = "converged_diis";
      return out;
    }
    if (res_norm > 1.0e6 * std::max(1.0, rhs_norm)) {
      break;
    }

    // Preconditioned fixed-point step: x_next = x - D^{-1} r.
    double x_next_norm_sq = 0.0;
    for (std::size_t k = 0; k < dim; ++k) {
      const double d = (std::isfinite(diag_precond[k]) && std::abs(diag_precond[k]) >= 1.0e-12)
                           ? diag_precond[k]
                           : 1.0;
      const double step = -r[k] / d;
      delta[k] = step;
      x[k] += step;
      x_next_norm_sq += x[k] * x[k];
    }

    if (max_diis >= 2) {
      if (hist_x.size() < max_diis) {
        hist_x.push_back(x);
        hist_e.push_back(delta);
      } else {
        hist_x[ring_pos] = x;
        hist_e[ring_pos] = delta;
        ring_pos = (ring_pos + 1) % max_diis;
      }

      const std::size_t m = hist_x.size();
      if (m >= 2) {
        const std::size_t nsys = m + 1;
        std::vector<double> bmat(nsys * nsys, 0.0);
        std::vector<double> brhs(nsys, 0.0);
        double max_diag = 0.0;
        for (std::size_t i = 0; i < m; ++i) {
          for (std::size_t j = i; j < m; ++j) {
            double dot = 0.0;
            const auto& ei = hist_e[i];
            const auto& ej = hist_e[j];
            for (std::size_t k = 0; k < dim; ++k) dot += ei[k] * ej[k];
            bmat[i * nsys + j] = dot;
            bmat[j * nsys + i] = dot;
          }
          max_diag = std::max(max_diag, std::abs(bmat[i * nsys + i]));
          bmat[i * nsys + m] = -1.0;
          bmat[m * nsys + i] = -1.0;
        }
        brhs[m] = -1.0;
        if (max_diag > 0.0 && std::isfinite(max_diag)) {
          const double inv_scale = 1.0 / max_diag;
          for (std::size_t i = 0; i < m; ++i) {
            for (std::size_t j = 0; j < m; ++j) {
              bmat[i * nsys + j] *= inv_scale;
            }
            bmat[i * nsys + i] += 1.0e-14;
          }
          if (solve_small_diis_system(bmat, brhs, nsys)) {
            bool coeffs_ok = true;
            double coeff_l1 = 0.0;
            for (std::size_t i = 0; i < m; ++i) {
              if (!std::isfinite(brhs[i])) coeffs_ok = false;
              coeff_l1 += std::abs(brhs[i]);
            }
            if (coeffs_ok && coeff_l1 <= 1.0e4) {
              // Reuse delta as scratch for the DIIS extrapolate so we stay within budget.
              std::fill(delta.begin(), delta.end(), 0.0);
              for (std::size_t i = 0; i < m; ++i) {
                const double ci = brhs[i];
                const auto& xi = hist_x[i];
                for (std::size_t k = 0; k < dim; ++k) delta[k] += ci * xi[k];
              }
              double ext_norm_sq = 0.0;
              for (std::size_t k = 0; k < dim; ++k) ext_norm_sq += delta[k] * delta[k];
              if (std::isfinite(ext_norm_sq) &&
                  ext_norm_sq <= 100.0 * std::max(1.0, x_next_norm_sq)) {
                x.swap(delta);
              }
            }
          }
        }
      }
    }
  }

  // Release DIIS history before attempting budgeted GMRES fallback.
  hist_x.clear();
  hist_x.shrink_to_fit();
  hist_e.clear();
  hist_e.shrink_to_fit();
  x.clear();
  x.shrink_to_fit();
  r.clear();
  r.shrink_to_fit();
  delta.clear();
  delta.shrink_to_fit();

  out.used_gmres_fallback = true;
  const auto gmres_res = solve_budgeted_gmres(problem, rhs, diag_precond,
                                              explicit_host_budget_bytes, 64, rel_tol, abs_tol);
  out.iterations += gmres_res.iterations;
  out.true_residual_norm = gmres_res.converged() ? gmres_res.residual_norm : last_res;
  out.converged = gmres_res.converged();
  out.status_detail = response::gmres_status_name(gmres_res.status);
  if (gmres_res.converged()) {
    out.solution.assign(gmres_res.solution.begin(), gmres_res.solution.end());
  }
  return out;
}

}  // namespace generativeqc::f12::detail
