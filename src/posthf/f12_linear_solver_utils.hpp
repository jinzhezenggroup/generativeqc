#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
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

#include "posthf/f12_diis_gram.hpp"
#include "response/linear_problem.hpp"
#include "response/native_gmres.hpp"
#include "response/resident_minres.hpp"
#include "response/solve.hpp"
#include "solver/dense_linear.hpp"
#include "tensor/cuda_ozaki_ii.hpp"

namespace generativeqc::f12::detail {

/**
 * Query remaining container cgroup memory headroom in bytes (cgroup v2 then v1).
 * Returns `std::numeric_limits<std::size_t>::max()` when no finite cgroup limit is configured.
 */
inline std::size_t query_cgroup_available_memory_bytes(
    const std::string& cgroup_v2_dir = "/sys/fs/cgroup",
    const std::string& cgroup_v1_dir = "/sys/fs/cgroup/memory") {
  constexpr std::size_t kUnlimited = std::numeric_limits<std::size_t>::max();
  auto read_u64 = [](const std::string& path, std::uint64_t& out) -> bool {
    std::ifstream ifs(path);
    std::string tok;
    if (!(ifs >> tok) || tok.empty() || tok == "max") return false;
    // Reject signs and non-digits explicitly because std::stoull wraps negative tokens modulo 2^64.
    for (char ch : tok) {
      if (ch < '0' || ch > '9') return false;
    }
    try {
      std::size_t pos = 0;
      const unsigned long long v = std::stoull(tok, &pos, 10);
      if (pos != tok.size()) return false;
      out = static_cast<std::uint64_t>(v);
      return true;
    } catch (...) {
      return false;
    }
  };
  auto clamp_to_size_t = [kUnlimited](std::uint64_t rem) noexcept -> std::size_t {
    const auto max_sz = static_cast<std::uint64_t>(kUnlimited);
    return static_cast<std::size_t>(std::min<std::uint64_t>(rem, max_sz));
  };
  // cgroup v2: memory.max & memory.current
  {
    std::uint64_t max_b = 0, cur_b = 0;
    if (read_u64(cgroup_v2_dir + "/memory.max", max_b) && max_b > 0 &&
        max_b < (std::uint64_t{1} << 60) && read_u64(cgroup_v2_dir + "/memory.current", cur_b)) {
      return clamp_to_size_t((max_b > cur_b) ? (max_b - cur_b) : 0ULL);
    }
  }
  // cgroup v1: memory.limit_in_bytes & memory.usage_in_bytes
  {
    std::uint64_t lim_b = 0, use_b = 0;
    if (read_u64(cgroup_v1_dir + "/memory.limit_in_bytes", lim_b) && lim_b > 0 &&
        lim_b < (std::uint64_t{1} << 60) &&
        read_u64(cgroup_v1_dir + "/memory.usage_in_bytes", use_b)) {
      return clamp_to_size_t((lim_b > use_b) ? (lim_b - use_b) : 0ULL);
    }
  }
  return kUnlimited;
}

inline constexpr std::size_t kDefaultHostSolverReserveBytes =
    sizeof(std::size_t) >= 8 ? static_cast<std::size_t>(4ULL << 30)
                             : (static_cast<std::size_t>(1) << 30);

/** Query current process resident set size (RSS) in bytes via /proc/self/statm on Linux. */
inline std::size_t query_process_rss_bytes() {
#if defined(__linux__) && defined(_SC_PAGESIZE)
  std::ifstream ifs("/proc/self/statm");
  std::size_t size_pages = 0, rss_pages = 0;
  if (ifs >> size_pages >> rss_pages) {
    const long page_size = sysconf(_SC_PAGESIZE);
    if (page_size > 0) {
      const auto ps = static_cast<std::size_t>(page_size);
      if (rss_pages <= std::numeric_limits<std::size_t>::max() / ps) {
        return rss_pages * ps;
      }
    }
  }
#endif
  return 0ULL;
}

/**
 * Query available host RAM in bytes for auto-sizing iterative linear solvers when the caller
 * passes an explicit budget of `0`. Clamps `/proc/meminfo` `MemAvailable` against any active
 * Linux cgroup v2/v1 memory ceiling so containers never oversize DIIS/GMRES histories to the
 * underlying physical host's RAM. Falls back to 4 GiB if OS memory probes are unavailable.
 */
inline std::size_t query_available_host_memory_bytes() {
  std::size_t avail = 0ULL;
#if defined(__linux__)
  {
    std::ifstream meminfo("/proc/meminfo");
    std::string line;
    while (std::getline(meminfo, line)) {
      if (line.rfind("MemAvailable:", 0) == 0) {
        std::istringstream iss(line.substr(13));
        std::size_t kb = 0;
        if (iss >> kb && kb > 0 && kb <= std::numeric_limits<std::size_t>::max() / 1024ULL) {
          avail = kb * 1024ULL;
        }
        break;
      }
    }
  }
#endif
#if defined(_SC_AVPHYS_PAGES) && defined(_SC_PAGESIZE)
  if (avail == 0ULL) {
    const long pages = sysconf(_SC_AVPHYS_PAGES);
    const long page_size = sysconf(_SC_PAGESIZE);
    if (pages > 0 && page_size > 0) {
      const auto upages = static_cast<std::size_t>(pages);
      const auto upsize = static_cast<std::size_t>(page_size);
      if (upages <= std::numeric_limits<std::size_t>::max() / upsize) {
        avail = upages * upsize;
      }
    }
  }
#endif
  if (avail == 0ULL) avail = kDefaultHostSolverReserveBytes;
#if defined(__linux__)
  const std::size_t cg_avail = query_cgroup_available_memory_bytes();
  if (cg_avail < avail) avail = cg_avail;
#endif
  return avail;
}

/**
 * Resolve host iterative-solver workspace limit in bytes.
 *
 * When `explicit_host_budget_bytes > 0`, the caller's exact budget is enforced.
 * When `0`, auto-size to half of available cgroup/host memory (minimum 256 MiB)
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
 * Compute remaining host solver headroom in bytes given an optional process-wide budget
 * (`explicit_host_budget_bytes`), the live process RSS, and live cgroup/OS available memory,
 * preserving `reserve_bytes` of safety cushion below the cgroup/OS ceiling.
 */
inline std::size_t resolve_live_host_solver_budget_bytes(
    std::size_t explicit_host_budget_bytes,
    std::size_t reserve_bytes = kDefaultHostSolverReserveBytes) {
  const std::size_t avail = query_available_host_memory_bytes();
  // Use avail - avail / 4 instead of (avail * 3) / 4 to avoid size_t multiplication overflow.
  const std::size_t os_headroom =
      (avail > reserve_bytes) ? std::min(avail - (avail / 4), avail - reserve_bytes) : (avail / 2);
  if (explicit_host_budget_bytes > 0) {
    const std::size_t rss = query_process_rss_bytes();
    const std::size_t budget_rem =
        (explicit_host_budget_bytes > rss) ? (explicit_host_budget_bytes - rss) : 0ULL;
    return std::min(budget_rem, os_headroom);
  }
  return os_headroom;
}

/**
 * Compute Pulay DIIS history depth (each entry holds one state + one error vector = `2 *
 * vec_bytes`) that stays inside live host/cgroup headroom without slowing down normal-sized frames.
 */
inline std::size_t compute_budgeted_diis_capacity(
    std::size_t vec_bytes, std::size_t explicit_host_budget_bytes,
    std::size_t max_cap = DiisGram::capacity, std::size_t already_held_slots = 0,
    std::size_t reserve_bytes = kDefaultHostSolverReserveBytes) {
  if (vec_bytes == 0 || max_cap < 2) return max_cap;
  const std::size_t headroom =
      resolve_live_host_solver_budget_bytes(explicit_host_budget_bytes, reserve_bytes);
  // Divide before halving so 2 * vec_bytes cannot overflow or wrap to zero.
  const std::size_t extra_slots = (headroom / vec_bytes) / 2;
  const std::size_t capped_extra = std::min(extra_slots, max_cap);
  const std::size_t total_slots =
      (already_held_slots >= max_cap || capped_extra >= max_cap - already_held_slots)
          ? max_cap
          : (already_held_slots + capped_extra);
  if (total_slots < 2) return 0;
  return total_slots;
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
  // Avoid replaying a second full physical operator action on every Arnoldi step;
  // native_gmres still forces an exact true residual on convergence, restart, breakdown,
  // and exhaustion.
  gmres_opts.true_residual_every = std::max<std::size_t>(1, std::min<std::size_t>(restart, 8));

  auto plan = response::prepare_response(problem, gmres_opts);
  while (plan.workspace_bytes > gmres_opts.max_workspace_bytes && restart > 2) {
    restart = std::max<std::size_t>(2, restart / 2);
    gmres_opts.restart = restart;
    gmres_opts.true_residual_every = std::max<std::size_t>(1, std::min<std::size_t>(restart, 8));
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
  bool used_mixed_precision_ir{false};
  std::size_t outer_ir_rounds{0};
  std::size_t inner_approx_evals{0};
  std::string status_detail{};
};

/**
 * Solve small dense `(m+1) x (m+1)` Pulay DIIS normal equations with partial pivoting.
 */
inline bool solve_small_diis_system(std::vector<double> mat, std::vector<double>& rhs,
                                    std::size_t n) {
  return solver::solve_dense_linear_in_place(std::move(mat), rhs, n, 1.0e-15);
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
    std::size_t max_diis_iterations = 100, double rel_tol = 1.0e-12, double abs_tol = 1.0e-14,
    std::span<const double> initial_guess = {}) {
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
    max_diis = std::min<std::size_t>(DiisGram::capacity,
                                     (budget_bytes - 4ULL * vec_bytes) / (2ULL * vec_bytes));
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

  // Initial guess: optional finite warm start, otherwise x_0 = D^{-1} rhs.
  std::vector<double> x(dim, 0.0);
  std::vector<double> r(dim, 0.0);
  std::vector<double> delta(dim, 0.0);
  const bool use_warm =
      initial_guess.size() == dim && std::all_of(initial_guess.begin(), initial_guess.end(),
                                                 [](double v) { return std::isfinite(v); });
  if (use_warm) {
    std::copy(initial_guess.begin(), initial_guess.end(), x.begin());
  } else {
    for (std::size_t k = 0; k < dim; ++k) {
      const double d = (std::isfinite(diag_precond[k]) && std::abs(diag_precond[k]) >= 1.0e-12)
                           ? diag_precond[k]
                           : 1.0;
      x[k] = rhs[k] / d;
    }
  }

  std::vector<std::vector<double>> hist_x;
  std::vector<std::vector<double>> hist_e;
  if (max_diis >= 2) {
    hist_x.reserve(max_diis);
    hist_e.reserve(max_diis);
  }
  DiisGram gram;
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
      const auto slot = hist_x.size() < max_diis ? hist_x.size() : ring_pos;
      if (hist_x.size() < max_diis) {
        hist_x.push_back(x);
        hist_e.push_back(delta);
      } else {
        hist_x[ring_pos] = x;
        hist_e[ring_pos] = delta;
        ring_pos = (ring_pos + 1) % max_diis;
      }

      gram.update(hist_e, slot);
      const std::size_t m = hist_x.size();
      if (m >= 2) {
        const std::size_t nsys = m + 1;
        std::vector<double> bmat(nsys * nsys, 0.0);
        std::vector<double> brhs(nsys, 0.0);
        const double max_diag = gram.fill_augmented(bmat);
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
              if (std::isfinite(ext_norm_sq) && std::isfinite(x_next_norm_sq) &&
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

/**
 * Mixed-precision iterative refinement (defect-correction) driver for linear coupled-cluster
 * Lambda equations `A^T λ = rhs`:
 *
 * - Outer loop maintains FP64 solution `λ_k` and exact FP64 residual `r_k = rhs - A^T_{FP64} λ_k`
 *   (starting from `λ_0 = 0`, `r_0 = rhs` so zero initial FP64 action is spent).
 * - Before each inner solve, `r_k` is normalized by `s_k = ||r_k||_2` into unit-norm `r_hat`
 *   so tiny outer residuals (`1e-10`..`1e-30`) never underflow or enter subnormals in FP32.
 * - Inner solve approximates `A^T_{FP32} δλ_hat = r_hat` via preconditioned DIIS (with bounded
 *   FP32 GMRES fallback if inner DIIS stalls on strongly coupled / near-indefinite systems).
 * - Every candidate update `λ_{k+1} = λ_k + s_k * δλ_hat` is certified against the exact FP64
 *   operator `A^T_{FP64}` with the exact original tolerance `abs_tol + rel_tol * ||rhs||_2`.
 * - Any inner refusal, non-finite value, slow outer contraction (`||r_{k+1}|| >= 0.5 ||r_k||`),
 *   or outer round exhaustion seamlessly hands the best FP64 iterate to the original pure-FP64
 *   `solve_lambda_budgeted_diis_or_gmres` solver without losing progress or relaxing precision.
 */
inline LambdaSolveResult solve_lambda_mixed_precision_ir(
    const response::LinearResponseProblem& exact_problem,
    const std::function<bool(std::span<const double>, std::span<double>)>& approx_apply,
    std::span<const double> rhs, std::span<const double> diag_precond,
    std::size_t explicit_host_budget_bytes, std::size_t max_diis_iterations = 100,
    double rel_tol = 1.0e-12, double abs_tol = 1.0e-14, std::size_t max_outer_rounds = 6,
    std::size_t max_inner_diis_iters = 32, double inner_rel_tol = 1.5e-6) {
  const std::size_t dim = exact_problem.dimension();
  if (dim == 0 || !approx_apply) {
    return solve_lambda_budgeted_diis_or_gmres(exact_problem, rhs, diag_precond,
                                               explicit_host_budget_bytes, max_diis_iterations,
                                               rel_tol, abs_tol);
  }

  const std::size_t vec_bytes = dim * sizeof(double);
  const std::size_t core_ir_bytes = 8ULL * vec_bytes;
  const std::size_t budget_bytes = resolve_host_solver_workspace_bytes(explicit_host_budget_bytes);
  if (explicit_host_budget_bytes > 0 && core_ir_bytes > explicit_host_budget_bytes) {
    return solve_lambda_budgeted_diis_or_gmres(exact_problem, rhs, diag_precond,
                                               explicit_host_budget_bytes, max_diis_iterations,
                                               rel_tol, abs_tol);
  }

  constexpr std::size_t kParMinChunk = 32768;
  const double rhs_norm_sq =
      host_parallel_reduce_sum(dim, kParMinChunk, [&](std::size_t b, std::size_t e) {
        double s = 0.0;
        for (std::size_t k = b; k < e; ++k) s += rhs[k] * rhs[k];
        return s;
      });
  const double rhs_norm = std::sqrt(rhs_norm_sq);
  if (!std::isfinite(rhs_norm)) {
    return solve_lambda_budgeted_diis_or_gmres(exact_problem, rhs, diag_precond,
                                               explicit_host_budget_bytes, max_diis_iterations,
                                               rel_tol, abs_tol);
  }
  const double target_tol = abs_tol + rel_tol * rhs_norm;
  if (rhs_norm <= abs_tol) {
    LambdaSolveResult out{};
    out.solution.assign(dim, 0.0);
    out.converged = true;
    out.true_residual_norm = rhs_norm;
    out.status_detail = "converged";
    return out;
  }

  std::size_t inner_max_diis = 0;
  if (budget_bytes > core_ir_bytes && vec_bytes > 0) {
    inner_max_diis = std::min<std::size_t>(LambdaIrDiisGram::capacity,
                                           (budget_bytes - core_ir_bytes) / (2ULL * vec_bytes));
    if (inner_max_diis < 2) inner_max_diis = 0;
  }

  std::vector<double> x(dim, 0.0);
  std::vector<double> r(rhs.begin(), rhs.end());
  std::vector<double> x_best(dim, 0.0);
  std::vector<double> r_hat(dim, 0.0);
  std::vector<double> dx(dim, 0.0);
  std::vector<double> dr(dim, 0.0);
  std::vector<double> delta(dim, 0.0);
  std::vector<double> best_dx(dim, 0.0);

  // Reusable DIIS history buffers across outer rounds to avoid repeated large allocations.
  std::vector<std::vector<double>> hist_x;
  std::vector<std::vector<double>> hist_e;
  if (inner_max_diis >= 2) {
    hist_x.reserve(inner_max_diis);
    hist_e.reserve(inner_max_diis);
  }

  double res_norm = rhs_norm;
  double best_res = rhs_norm;
  bool have_improved_best = false;
  std::size_t exact_evals = 0;
  std::size_t outer_rounds = 0;
  std::size_t total_approx_evals = 0;

  for (std::size_t round = 0; round < max_outer_rounds; ++round) {
    const double s_k = res_norm;
    if (!(s_k > 0.0) || !std::isfinite(s_k)) break;
    const double inv_s = 1.0 / s_k;
    if (!std::isfinite(inv_s)) break;
    host_parallel_for_chunks(dim, kParMinChunk, [&](std::size_t b, std::size_t e) {
      for (std::size_t k = b; k < e; ++k) {
        r_hat[k] = r[k] * inv_s;
        const double d = (std::isfinite(diag_precond[k]) && std::abs(diag_precond[k]) >= 1.0e-12)
                             ? diag_precond[k]
                             : 1.0;
        dx[k] = r_hat[k] / d;
      }
    });

    const double needed_factor = target_tol / res_norm;
    const double inner_target =
        std::clamp(std::max(inner_rel_tol, 0.25 * needed_factor), 1.0e-6, 0.1);

    bool approx_ok = true;
    double best_inner_res = std::numeric_limits<double>::infinity();
    std::size_t stall_count = 0;
    {
      // Reset logical history depth while keeping backing capacities warm across outer rounds.
      std::size_t active_hist = 0;
      std::vector<std::vector<double>> round_x;
      std::vector<std::vector<double>> round_e;
      LambdaIrDiisGram gram;
      std::size_t ring_pos = 0;

      for (std::size_t iter = 0; iter < max_inner_diis_iters; ++iter) {
        if (!approx_apply(dx, dr)) {
          approx_ok = false;
          break;
        }
        ++total_approx_evals;
        const double res_sq =
            host_parallel_reduce_sum(dim, kParMinChunk, [&](std::size_t b, std::size_t e) {
              double s = 0.0;
              for (std::size_t k = b; k < e; ++k) {
                const double v = dr[k] - r_hat[k];
                dr[k] = v;
                s += v * v;
              }
              return s;
            });
        const double inner_res = std::sqrt(res_sq);
        if (!std::isfinite(inner_res)) {
          approx_ok = false;
          break;
        }
        if (inner_res < best_inner_res) {
          if (inner_res < 0.98 * best_inner_res) {
            stall_count = 0;
          } else {
            ++stall_count;
          }
          best_inner_res = inner_res;
          host_parallel_for_chunks(dim, kParMinChunk, [&](std::size_t b, std::size_t e) {
            std::copy(dx.begin() + static_cast<std::ptrdiff_t>(b),
                      dx.begin() + static_cast<std::ptrdiff_t>(e),
                      best_dx.begin() + static_cast<std::ptrdiff_t>(b));
          });
        } else {
          ++stall_count;
        }
        if (inner_res <= inner_target) break;
        if (inner_res > 1.0e4) break;
        if (best_inner_res < 3.0e-5 && stall_count >= 2) break;
        if (best_inner_res < 5.0e-3 && stall_count >= 4) break;
        if (stall_count >= 8) break;

        const double dx_next_norm_sq =
            host_parallel_reduce_sum(dim, kParMinChunk, [&](std::size_t b, std::size_t e) {
              double s = 0.0;
              for (std::size_t k = b; k < e; ++k) {
                const double d =
                    (std::isfinite(diag_precond[k]) && std::abs(diag_precond[k]) >= 1.0e-12)
                        ? diag_precond[k]
                        : 1.0;
                const double step = -dr[k] / d;
                delta[k] = step;
                const double nx = dx[k] + step;
                dx[k] = nx;
                s += nx * nx;
              }
              return s;
            });

        if (inner_max_diis >= 2) {
          const auto slot = active_hist < inner_max_diis ? active_hist : ring_pos;
          if (active_hist < inner_max_diis) {
            if (active_hist < hist_x.size()) {
              round_x.push_back(std::move(hist_x[active_hist]));
              round_e.push_back(std::move(hist_e[active_hist]));
            } else {
              round_x.emplace_back(dim, 0.0);
              round_e.emplace_back(dim, 0.0);
            }
            ++active_hist;
          } else {
            ring_pos = (ring_pos + 1) % inner_max_diis;
          }
          host_parallel_for_chunks(dim, kParMinChunk, [&](std::size_t b, std::size_t e) {
            std::copy(dx.begin() + static_cast<std::ptrdiff_t>(b),
                      dx.begin() + static_cast<std::ptrdiff_t>(e),
                      round_x[slot].begin() + static_cast<std::ptrdiff_t>(b));
            std::copy(delta.begin() + static_cast<std::ptrdiff_t>(b),
                      delta.begin() + static_cast<std::ptrdiff_t>(e),
                      round_e[slot].begin() + static_cast<std::ptrdiff_t>(b));
          });

          gram.update(round_e, slot);
          const std::size_t m = round_x.size();
          if (m >= 2) {
            const std::size_t nsys = m + 1;
            std::vector<double> bmat(nsys * nsys, 0.0);
            std::vector<double> brhs(nsys, 0.0);
            const double max_diag = gram.fill_augmented(bmat);
            brhs[m] = -1.0;
            if (max_diag > 0.0 && std::isfinite(max_diag)) {
              const double inv_scale = 1.0 / max_diag;
              for (std::size_t i = 0; i < m; ++i) {
                for (std::size_t j = 0; j < m; ++j) bmat[i * nsys + j] *= inv_scale;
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
                  const double ext_norm_sq = host_parallel_reduce_sum(
                      dim, kParMinChunk, [&](std::size_t b, std::size_t e) {
                        double s = 0.0;
                        for (std::size_t k = b; k < e; ++k) {
                          double acc = 0.0;
                          for (std::size_t i = 0; i < m; ++i) acc += brhs[i] * round_x[i][k];
                          delta[k] = acc;
                          s += acc * acc;
                        }
                        return s;
                      });
                  if (std::isfinite(ext_norm_sq) && std::isfinite(dx_next_norm_sq) &&
                      ext_norm_sq <= 100.0 * std::max(1.0, dx_next_norm_sq)) {
                    dx.swap(delta);
                  }
                }
              }
            }
          }
        }
      }
      // Return allocated DIIS vectors to the persistent outer pool for the next IR round.
      for (std::size_t i = 0; i < round_x.size(); ++i) {
        if (i < hist_x.size()) {
          hist_x[i] = std::move(round_x[i]);
          hist_e[i] = std::move(round_e[i]);
        } else {
          hist_x.push_back(std::move(round_x[i]));
          hist_e.push_back(std::move(round_e[i]));
        }
      }
    }

    // If inner FP32 DIIS stalled (e.g. near-indefinite RHF frame), try bounded inner FP32 GMRES
    // before falling back to expensive FP64 solves.
    if (approx_ok && (!std::isfinite(best_inner_res) || best_inner_res > 0.1)) {
      hist_x.clear();
      hist_e.clear();
      bool gmres_approx_ok = true;
      const response::LinearResponseProblem approx_problem(
          dim, [&](std::span<const double> vx, std::span<double> vy) {
            if (!gmres_approx_ok || !approx_apply(vx, vy)) {
              gmres_approx_ok = false;
              std::fill(vy.begin(), vy.end(), std::numeric_limits<double>::quiet_NaN());
              return;
            }
            ++total_approx_evals;
          });
      const std::size_t gmres_budget = explicit_host_budget_bytes > core_ir_bytes
                                           ? (explicit_host_budget_bytes - core_ir_bytes)
                                           : (explicit_host_budget_bytes == 0 ? 0 : 1);
      if (gmres_budget == 0 || gmres_budget > 6ULL * vec_bytes) {
        const auto gres = solve_budgeted_gmres(approx_problem, r_hat, diag_precond, gmres_budget,
                                               32, inner_target, 1.0e-7, 48);
        if (gmres_approx_ok && std::isfinite(gres.residual_norm) &&
            gres.residual_norm < best_inner_res && gres.solution.size() == dim) {
          best_inner_res = gres.residual_norm;
          std::copy(gres.solution.begin(), gres.solution.end(), best_dx.begin());
        } else if (!gmres_approx_ok) {
          approx_ok = false;
        }
      }
    }

    if (!approx_ok || !std::isfinite(best_inner_res) || best_inner_res >= 0.8) {
      break;
    }

    // Form candidate FP64 iterate and certify with a full exact native FP64 residual evaluation.
    host_parallel_for_chunks(dim, kParMinChunk, [&](std::size_t b, std::size_t e) {
      for (std::size_t k = b; k < e; ++k) dx[k] = x[k] + s_k * best_dx[k];
    });
    {
      tensor::ozaki_ii::ScopedExactFp64Gemm exact_cert_guard(true);
      exact_problem.apply()(dx, dr);
    }
    ++exact_evals;
    const double new_res_sq =
        host_parallel_reduce_sum(dim, kParMinChunk, [&](std::size_t b, std::size_t e) {
          double s = 0.0;
          for (std::size_t k = b; k < e; ++k) {
            const double v = rhs[k] - dr[k];
            dr[k] = v;
            s += v * v;
          }
          return s;
        });
    const double new_res_norm = std::sqrt(new_res_sq);
    if (!std::isfinite(new_res_norm)) break;
    ++outer_rounds;

    if (new_res_norm < best_res) {
      best_res = new_res_norm;
      host_parallel_for_chunks(dim, kParMinChunk, [&](std::size_t b, std::size_t e) {
        std::copy(dx.begin() + static_cast<std::ptrdiff_t>(b),
                  dx.begin() + static_cast<std::ptrdiff_t>(e),
                  x_best.begin() + static_cast<std::ptrdiff_t>(b));
      });
      have_improved_best = true;
    }

    if (new_res_norm <= target_tol) {
      LambdaSolveResult out{};
      out.solution = std::move(dx);
      out.converged = true;
      out.iterations = exact_evals;
      out.true_residual_norm = new_res_norm;
      out.diis_history_depth = inner_max_diis;
      out.used_mixed_precision_ir = true;
      out.outer_ir_rounds = outer_rounds;
      out.inner_approx_evals = total_approx_evals;
      out.status_detail = "converged_ir_fp32";
      return out;
    }

    if (new_res_norm >= 0.5 * res_norm) {
      break;
    }

    x.swap(dx);
    r.swap(dr);
    res_norm = new_res_norm;
  }

  // Release IR working buffers prior to exact FP64 fallback so peak host memory stays bounded.
  std::vector<std::vector<double>>().swap(hist_x);
  std::vector<std::vector<double>>().swap(hist_e);
  std::vector<double>().swap(x);
  std::vector<double>().swap(r);
  std::vector<double>().swap(r_hat);
  std::vector<double>().swap(dx);
  std::vector<double>().swap(dr);
  std::vector<double>().swap(delta);
  std::vector<double>().swap(best_dx);

  tensor::ozaki_ii::ScopedExactFp64Gemm exact_fallback_guard(true);
  auto fb = solve_lambda_budgeted_diis_or_gmres(
      exact_problem, rhs, diag_precond, explicit_host_budget_bytes, max_diis_iterations, rel_tol,
      abs_tol, have_improved_best ? std::span<const double>(x_best) : std::span<const double>{});
  fb.iterations += exact_evals;
  fb.used_mixed_precision_ir = (outer_rounds > 0);
  fb.outer_ir_rounds = outer_rounds;
  fb.inner_approx_evals = total_approx_evals;
  return fb;
}

}  // namespace generativeqc::f12::detail
