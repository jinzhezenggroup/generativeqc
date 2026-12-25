#pragma once

// Resident Paige-Saunders preconditioned MINRES over the method-neutral
// ResidentKrylovBackend interface (#3531).
//
// Keeps all 9 Krylov/work vectors resident in the backend (CPU or CUDA) while
// keeping only recurrence scalars on the host. Supports diagonal/symmetric
// positive-definite preconditioning M^{-1}, breakdown detection, and explicit
// post-solve true residual verification ||A x - b||_2.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>

#include "response/resident_krylov.hpp"

namespace generativeqc::response {

/** Exact resident vector-slot count required by solve_minres_resident().
 *
 * Slot 0 holds the solution `x`, slot 1 holds the original RHS `b` (preserved
 * untouched for post-solve true residual verification), and slots 2..8 hold
 * the 7 Lanczos/MINRES work vectors (`r1, r2, y/v, w, w1, w2`, spare).
 */
inline constexpr std::size_t kMinresVectorSlots = 9;

enum class MinresStatus {
  ConvergedRtol = 1,
  ConvergedLeastSquares = 2,
  ConvergedMachinePrecision = 3,
  ConvergedConditionLimit = 4,
  ConvergedExactFirstStep = 5,
  ZeroRhs = 0,
  MaxIterations = 6,
  IndefinitePreconditioner = 10,
  NonSymmetricOperator = 11,
  NonFiniteScalar = 12,
};

struct MinresOptions {
  double rtol{1.0e-12};
  std::size_t max_iterations{0};  // 0 -> max(128, 4 * dim)
};

struct MinresResult {
  MinresStatus status{MinresStatus::MaxIterations};
  std::size_t iterations{0};
  double estimated_residual{0.0};
  double rhs_norm{0.0};
  double anorm{0.0};
  double acond{1.0};

  [[nodiscard]] bool converged() const noexcept {
    return status == MinresStatus::ZeroRhs || status == MinresStatus::ConvergedRtol ||
           status == MinresStatus::ConvergedLeastSquares ||
           status == MinresStatus::ConvergedMachinePrecision ||
           status == MinresStatus::ConvergedConditionLimit ||
           status == MinresStatus::ConvergedExactFirstStep;
  }
};

inline const char* minres_status_name(MinresStatus status) noexcept {
  switch (status) {
    case MinresStatus::ZeroRhs:
      return "zero_rhs";
    case MinresStatus::ConvergedRtol:
      return "converged_rtol";
    case MinresStatus::ConvergedLeastSquares:
      return "converged_least_squares";
    case MinresStatus::ConvergedMachinePrecision:
      return "converged_machine_precision";
    case MinresStatus::ConvergedConditionLimit:
      return "converged_condition_limit";
    case MinresStatus::ConvergedExactFirstStep:
      return "converged_exact_first_step";
    case MinresStatus::MaxIterations:
      return "max_iterations";
    case MinresStatus::IndefinitePreconditioner:
      return "indefinite_preconditioner";
    case MinresStatus::NonSymmetricOperator:
      return "non_symmetric_operator";
    case MinresStatus::NonFiniteScalar:
      return "non_finite_scalar";
  }
  return "unknown";
}

/** Solve symmetric linear system `A x = b` with optional SPD preconditioner `M^{-1}`
 * using Paige-Saunders MINRES on a resident Krylov backend (#3531).
 *
 * Precondition: `backend.vector_slots() >= kMinresVectorSlots` and `rhs` has
 * already been uploaded to slot 1 (or pass `rhs_host` to upload automatically).
 * Upon return, slot 0 holds the solution `x` and slot 1 still holds `b`.
 */
inline MinresResult solve_minres_resident(ResidentKrylovBackend& backend,
                                          std::span<const double> rhs_host = {},
                                          const MinresOptions& options = {}) {
  const std::size_t n = backend.dimension();
  if (backend.vector_slots() < kMinresVectorSlots) {
    throw std::invalid_argument("solve_minres_resident requires at least 9 resident vector slots");
  }
  if (!rhs_host.empty()) {
    if (rhs_host.size() != n) {
      throw std::invalid_argument("solve_minres_resident RHS dimension mismatch");
    }
    backend.upload(1, rhs_host);
  }

  constexpr std::size_t kSlotX = 0;
  constexpr std::size_t kSlotB = 1;
  std::size_t slot_r1 = 2;
  std::size_t slot_r2 = 3;
  std::size_t slot_y = 4;
  std::size_t slot_v = 5;
  std::size_t slot_w = 6;
  std::size_t slot_w1 = 7;
  std::size_t slot_w2 = 8;

  backend.zero(kSlotX);
  MinresResult out{};
  if (n == 0) {
    out.status = MinresStatus::ZeroRhs;
    return out;
  }

  const double eps = std::numeric_limits<double>::epsilon();
  const std::size_t maxiter =
      options.max_iterations > 0 ? options.max_iterations : std::max<std::size_t>(128, 4 * n);
  const bool use_precond = backend.has_right_preconditioner();

  backend.copy(slot_r1, kSlotB);
  backend.copy(slot_r2, kSlotB);
  if (use_precond) {
    backend.precondition(slot_y, slot_r1);
  } else {
    backend.copy(slot_y, slot_r1);
  }

  const double beta1_sq = backend.dot(slot_r1, slot_y);
  if (!std::isfinite(beta1_sq)) {
    out.status = MinresStatus::NonFiniteScalar;
    return out;
  }
  if (beta1_sq < 0.0) {
    out.status = MinresStatus::IndefinitePreconditioner;
    return out;
  }
  if (beta1_sq == 0.0) {
    out.status = MinresStatus::ZeroRhs;
    return out;
  }

  const double beta1 = std::sqrt(beta1_sq);
  out.rhs_norm = beta1;

  double oldb = 0.0;
  double beta = beta1;
  double dbar = 0.0;
  double epsln = 0.0;
  double qrnorm = beta1;
  double phibar = beta1;
  double tnorm2 = 0.0;
  double gmax = 0.0;
  double gmin = std::numeric_limits<double>::max();
  double cs = -1.0;
  double sn = 0.0;
  double anorm = 0.0;
  double ynorm = 0.0;
  double acond = 1.0;

  backend.zero(slot_w);
  backend.zero(slot_w2);

  for (std::size_t itn = 1; itn <= maxiter; ++itn) {
    out.iterations = itn;

    // Lanczos vector v = (1 / beta) * y.
    backend.copy(slot_v, slot_y);
    backend.scale(slot_v, 1.0 / beta);

    // y_new = A * v.
    backend.apply(slot_y, slot_v);
    if (itn >= 2) {
      backend.axpy(slot_y, -(beta / oldb), slot_r1);
    }

    const double alfa = backend.dot(slot_v, slot_y);
    if (!std::isfinite(alfa)) {
      out.status = MinresStatus::NonFiniteScalar;
      return out;
    }

    backend.axpy(slot_y, -(alfa / beta), slot_r2);

    // Rotate residual slots: r1 <- r2, r2 <- y_new; precondition y <- M^{-1} r2.
    const std::size_t old_r1 = slot_r1;
    slot_r1 = slot_r2;
    slot_r2 = slot_y;
    slot_y = old_r1;
    if (use_precond) {
      backend.precondition(slot_y, slot_r2);
    } else {
      backend.copy(slot_y, slot_r2);
    }

    oldb = beta;
    const double beta_sq = backend.dot(slot_r2, slot_y);
    if (!std::isfinite(beta_sq)) {
      out.status = MinresStatus::NonFiniteScalar;
      return out;
    }
    if (beta_sq < 0.0) {
      // r_2^T M^{-1} r_2 < 0 proves M^{-1} is indefinite (matching beta1_sq < 0).
      out.status = MinresStatus::IndefinitePreconditioner;
      return out;
    }
    beta = std::sqrt(beta_sq);
    // On iteration 1, oldb == beta1 is the RHS norm rather than a subdiagonal
    // of T_k; exclude it so ||b|| >> ||A|| cannot inflate anorm.
    tnorm2 += alfa * alfa + (itn > 1 ? oldb * oldb : 0.0) + beta * beta;

    // Apply previous plane rotation Q_{k-1} to column k of T_k.
    const double oldeps = epsln;
    const double delta = cs * dbar + sn * alfa;
    const double gbar = sn * dbar - cs * alfa;
    epsln = sn * beta;
    dbar = -cs * beta;
    const double root = std::hypot(gbar, dbar);

    // Compute next plane rotation Q_k eliminating beta_{k+1}.
    const double gamma_raw = std::hypot(gbar, beta);
    double gamma = gamma_raw;
    double phi = 0.0;
    if (gamma_raw == 0.0) {
      // Singular T_k column (e.g. A b = 0 with b != 0): keep an orthogonal
      // rotation (cs = 0, sn = 1) so |phibar| preserves the true residual norm
      // and leave x unchanged at the minimum-norm least-squares iterate.
      cs = 0.0;
      sn = 1.0;
      gamma = eps;
    } else {
      const double inv_gamma = 1.0 / gamma_raw;
      if (!std::isfinite(inv_gamma)) {
        out.status = MinresStatus::NonFiniteScalar;
        return out;
      }
      cs = gbar * inv_gamma;
      sn = beta * inv_gamma;
      phi = cs * phibar;
      phibar = sn * phibar;

      // Update search direction w and iterate x:
      //   w_new = (v - oldeps * w1 - delta * w2) / gamma
      //   x    += phi * w_new
      const std::size_t prev_w1 = slot_w1;
      slot_w1 = slot_w2;
      slot_w2 = slot_w;
      slot_w = prev_w1;
      backend.copy(slot_w, slot_v);
      if (itn >= 3) {
        backend.axpy(slot_w, -oldeps, slot_w1);
      }
      if (itn >= 2) {
        backend.axpy(slot_w, -delta, slot_w2);
      }
      backend.scale(slot_w, inv_gamma);
      backend.axpy(kSlotX, phi, slot_w);

      // Update condition estimate.
      if (itn == 1) {
        gmax = gamma;
        gmin = gamma;
      } else {
        gmax = std::max(gmax, gamma);
        gmin = std::min(gmin, gamma);
      }
    }

    anorm = std::sqrt(tnorm2);
    // Measure exact iterate norm ||x_k||_2 (matching SciPy/Paige-Saunders
    // MINRES) rather than the forward-solve SYMMLQ bound, which can overshoot
    // ||x_k|| on ill-conditioned steps and trigger premature rtol exits.
    ynorm = backend.norm(kSlotX);
    if (!std::isfinite(ynorm)) {
      out.status = MinresStatus::NonFiniteScalar;
      return out;
    }
    const double epsa = anorm * eps;
    const double epsx = epsa * ynorm;
    const double epsr = epsa * ynorm * options.rtol;
    const double diag = (gbar == 0.0) ? epsa : gbar;
    (void)diag;
    (void)epsr;

    qrnorm = std::abs(phibar);
    const double rnorm = qrnorm;
    const double denom1 = anorm * ynorm;
    const double test1 =
        (denom1 > 0.0) ? (rnorm / denom1) : std::numeric_limits<double>::infinity();
    const double test2 = (anorm > 0.0) ? (root / anorm) : std::numeric_limits<double>::infinity();
    acond = (gmin > 0.0 && gmax > 0.0) ? (gmax / gmin) : std::numeric_limits<double>::infinity();

    out.estimated_residual = rnorm;
    out.anorm = anorm;
    out.acond = acond;

    if (!std::isfinite(rnorm) || !std::isfinite(anorm)) {
      out.status = MinresStatus::NonFiniteScalar;
      return out;
    }
    if (gamma_raw == 0.0) {
      out.status = MinresStatus::ConvergedLeastSquares;
      return out;
    }
    if (itn == 1 && std::abs(gbar) > 0.0 && beta / beta1 <= 10.0 * eps) {
      out.status = MinresStatus::ConvergedExactFirstStep;
      return out;
    }
    if (test1 <= options.rtol) {
      out.status = MinresStatus::ConvergedRtol;
      return out;
    }
    if (test2 <= options.rtol) {
      out.status = MinresStatus::ConvergedLeastSquares;
      return out;
    }
    if (epsx >= beta1) {
      out.status = MinresStatus::ConvergedMachinePrecision;
      return out;
    }
    if (acond >= 0.1 / eps) {
      out.status = MinresStatus::ConvergedConditionLimit;
      return out;
    }
    if (beta == 0.0) {
      out.status =
          (rnorm == 0.0) ? MinresStatus::ConvergedRtol : MinresStatus::ConvergedLeastSquares;
      return out;
    }
  }

  out.status = MinresStatus::MaxIterations;
  return out;
}

/** Compute exact Euclidean residual norm `||A x - b||_2` on the resident backend
 * after `solve_minres_resident()` using slot 0 (`x`), slot 1 (`b`), and `spare_slot` (>= 2).
 */
[[nodiscard]] inline double minres_true_residual(ResidentKrylovBackend& backend,
                                                 std::size_t spare_slot = 2) {
  if (spare_slot < 2 || spare_slot >= backend.vector_slots()) {
    throw std::invalid_argument("minres_true_residual requires a valid spare slot >= 2");
  }
  backend.apply(spare_slot, 0);
  backend.axpy(spare_slot, -1.0, 1);
  return backend.norm(spare_slot);
}

}  // namespace generativeqc::response
