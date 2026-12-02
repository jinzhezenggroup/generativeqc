"""Closed Gaussian ECP projectors via exact factorized generating-function recurrences.

This is the power-two residual-radial specialization of ``ecp_projector``.
Cartesian raising differentiates the same seed as the primal operator:
    R(a + e_i, b) = (d/dA_i R(a, b) + a_i R(a - e_i, b)) / (2 alpha),
    R(a, b + e_i) = (d/dB_i R(a, b) + b_i R(a, b - e_i)) / (2 beta).

Its exact exponential generating function is
    G(u, v) = exp(|u|^2 / (4 alpha) + |v|^2 / (4 beta)) * S(A + u/(2 alpha), B + v/(2 beta))
            = sum_{a, b} R(a, b) u^a v^b / (a! b!).

Two algebraic identities make evaluation compact and singularity-free:
1. For the local channel (channel == -1), S is a 3D Gaussian that factors
   completely into three independent 1D Obara-Saika recurrences.
2. For nonlocal projectors (channel in {0, 1, 2}), the scaled branch
   exp(E_scaled) * (exp(-u_arg) F_m(y)) is identically equal to the unscaled
   branch exp(E_unscaled) * F_m(y), so all +/- grad(s |A| |B|) terms cancel
   algebraically to zero.  With tilde_A = A + u/(2 alpha), tilde_B = B + v/(2 beta),
   p(u) = |tilde_A|^2 - |A|^2, and q(v) = |tilde_B|^2 - |B|^2:
     - the combined Gaussian exponent separates into 1D quadratics in u_i and v_i;
     - the Bessel argument shift Delta_y = s^2 (B^2 p + A^2 q + p q) couples u
       and v only through a small (first+1) x (second+1) scalar matrix W(r, c);
     - the angular polynomial P_l(tilde_A, tilde_B) acts via 2-term/4-term shifts
       on the 56-term tetrahedral Taylor polynomials U[r](u) and V[c](v).

Native execution supplies bounded radial leaves and contracts nuclear
derivatives; neither a second AD engine nor an independent runtime algebra is
introduced.
"""

from pathlib import Path

from .ecp_policy import GAUSSIAN_MAX_SCRATCH_DOUBLES

# Fixed scratch layout inside each projector evaluation (all degrees <= 5):
#   U[6][56] (336) + V[6][56] (336) + W[6][6] (36) + Q[6][6] (36) +
#   Qnext[6][6] (36) + M[6][21] (126) + U_sel[6][21] (126) + V_sel[6][21] (126)
# = 1158 doubles (~9.3 KiB), bounded below GAUSSIAN_MAX_SCRATCH_DOUBLES (2048).
_ECP_GAUSSIAN_SCRATCH_DOUBLES = 1158


def gaussian_ecp_specs() -> tuple[tuple[int, int, int, bool], ...]:
    """Enumerate s--f pairs and every shift reachable by two derivatives."""
    return tuple(
        (first, second, channel, scaled)
        for first in range(6)
        for second in range(min(first, 8 - first) + 1)
        for channel in (-1, 0, 1, 2)
        for scaled in ((False,) if channel == -1 else (False, True))
    )


def gaussian_ecp_name(spec: tuple[int, int, int, bool]) -> str:
    """Return a deterministic, installation-independent kernel symbol."""
    first, second, channel, scaled = spec
    label = "local" if channel == -1 else f"projector{channel}"
    return f"ecp_gaussian_{first}_{second}_{label}_{int(scaled)}"


def gaussian_ecp_support_cpp() -> str:
    """Emit the bounded external leaves and Cartesian derivative schedule.

    The seed's radial leaves are scaled modified spherical Bessels divided by
    argument**l. The positive regular series avoids cancellation at the origin;
    upward recurrence is used only beyond 50, above every required order.
    Derivative terms implement the Gaussian raising/lowering identity used by
    ``gaussian_roots``; contraction and physical-atom scatter remain native.
    """
    return r"""
inline bool ecp_gaussian_frontier(double alpha, double beta, double zeta,
    const double* centers, unsigned order, double* radial) {
  const double argument = (2 * alpha * beta / (alpha + beta + zeta)) *
      std::hypot(centers[0], centers[1], centers[2]) *
      std::hypot(centers[3], centers[4], centers[5]);
  if (!std::isfinite(argument) || order > 10)
    throw std::invalid_argument("Gaussian ECP radial frontier outside bounded domain");
  if (argument > 50) {
    const double tail = std::exp(-2 * argument);
    double previous = -std::expm1(-2 * argument) / (2 * argument);
    radial[0] = previous;
    double current = ((argument - 1) + (argument + 1) * tail) /
        (2 * argument * argument);
    if (order) radial[1] = current / argument;
    double denominator = argument;
    for (unsigned index = 1; index < order; ++index) {
      const double following = previous - (2 * index + 1) * current / argument;
      previous = current;
      current = following;
      denominator *= argument;
      radial[index + 1] = following / denominator;
    }
    return true;
  }
  for (unsigned index = 0; index <= order; ++index) {
    double term = 1;
    for (unsigned factor = 1; factor <= 2 * index + 1; factor += 2) term /= factor;
    double sum = term, correction = 0;
    bool converged = false;
    for (unsigned iteration = 1; iteration <= 512; ++iteration) {
      term *= argument * argument / (2 * iteration * (2 * index + 2 * iteration + 1));
      const double adjusted = term - correction;
      const double next = sum + adjusted;
      correction = (next - sum) - adjusted;
      sum = next;
      if (term <= 2e-17 * sum) { converged = true; break; }
    }
    if (!converged || !std::isfinite(sum))
      throw std::runtime_error("Gaussian ECP radial series did not converge");
    radial[index] = sum;
  }
  return false;
}
using EcpGaussianPowers = std::array<unsigned, 6>;
struct EcpGaussianMonomial { EcpGaussianPowers powers; double weight; };
inline unsigned ecp_gaussian_differentiate(
    const EcpGaussianMonomial* terms, unsigned count, unsigned axis,
    double alpha, double beta, EcpGaussianMonomial* output) {
  unsigned written = 0;
  for (unsigned index = 0; index < count; ++index) {
    const auto& term = terms[index];
    auto raised = term;
    ++raised.powers[axis];
    raised.weight *= 2 * (axis < 3 ? alpha : beta);
    output[written++] = raised;
    if (term.powers[axis]) {
      auto lowered = term;
      --lowered.powers[axis];
      lowered.weight *= -static_cast<double>(term.powers[axis]);
      output[written++] = lowered;
    }
  }
  return written;
}
template<class Getter>
inline std::array<double, 43> ecp_gaussian_component_jet(
    const EcpGaussianPowers& powers, unsigned order, double alpha, double beta,
    Getter&& get) {
  std::array<double, 43> result{};
  result[0] = get(powers);
  const EcpGaussianMonomial base{powers, 1};
  const auto sum = [&](const EcpGaussianMonomial* terms, unsigned count) {
    double value = 0, correction = 0;
    for (unsigned index = 0; index < count; ++index) {
      const double adjusted = terms[index].weight * get(terms[index].powers) - correction;
      const double next = value + adjusted;
      correction = (next - value) - adjusted;
      value = next;
    }
    return value;
  };
  if (order) for (unsigned axis = 0; axis < 6; ++axis) {
    EcpGaussianMonomial first[2];
    const unsigned count = ecp_gaussian_differentiate(&base, 1, axis, alpha, beta, first);
    result[1 + axis] = sum(first, count);
    if (order == 2) for (unsigned other = axis; other < 6; ++other) {
      EcpGaussianMonomial second[4];
      const unsigned size = ecp_gaussian_differentiate(first, count, other, alpha, beta, second);
      const double entry = sum(second, size);
      result[7 + 6 * axis + other] = entry;
      result[7 + 6 * other + axis] = entry;
    }
  }
  return result;
}
"""


def _gaussian_ecp_kernels_cpp() -> str:
    """Emit the single compact C++ implementation for all Gaussian ECP blocks."""
    specs = gaussian_ecp_specs()
    definitions = []
    for spec in specs:
        first, second, channel, scaled = spec
        name = gaussian_ecp_name(spec)
        if channel == -1:
            definitions.append(
                f"void {name}(double alpha, double beta, double zeta, "
                f"const double* centers, const double* /*radial*/, "
                f"double* /*scratch*/, double* out) {{\n"
                f"  eval_local({first}U, {second}U, alpha, beta, zeta, centers, out);\n"
                f"}}"
            )
        else:
            scaled_lit = "true" if scaled else "false"
            definitions.append(
                f"void {name}(double alpha, double beta, double zeta, "
                f"const double* centers, const double* radial, "
                f"double* scratch, double* out) {{\n"
                f"  eval_projector<{channel}>({first}U, {second}U, {scaled_lit}, "
                f"alpha, beta, zeta, centers, radial, scratch, out);\n"
                f"}}"
            )
    body = r"""#include "generated_ecp_gaussian.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>

namespace generativeqc::generated {
namespace {

constexpr double kPi = 3.141592653589793238462643383279502884;
constexpr unsigned kMaxDeg = 5U;
constexpr unsigned kPolySize = 56U;   // C(5 + 3, 3)
constexpr unsigned kMaxComp = 21U;    // C(5 + 2, 2)
constexpr double kFactorial[6] = {1.0, 1.0, 2.0, 6.0, 24.0, 120.0};

constexpr unsigned deg_offset(unsigned deg) noexcept {
  return deg * (deg + 1U) * (deg + 2U) / 6U;
}

constexpr unsigned comp_count(unsigned deg) noexcept {
  return (deg + 1U) * (deg + 2U) / 2U;
}

// Canonical tetrahedral index: degree-major, matching cartesian_components(deg)
// (ax descending from deg to 0, ay descending from deg - ax to 0, az ascending).
constexpr unsigned mono_index(unsigned ax, unsigned ay, unsigned az) noexcept {
  const unsigned deg = ax + ay + az;
  const unsigned rem = ay + az;
  return deg_offset(deg) + rem * (rem + 1U) / 2U + az;
}

void eval_local(unsigned first, unsigned second, double alpha, double beta,
                double zeta, const double* centers, double* out) noexcept {
  const double* A = centers;
  const double* B = centers + 3;
  const double a2 = A[0] * A[0] + A[1] * A[1] + A[2] * A[2];
  const double b2 = B[0] * B[0] + B[1] * B[1] + B[2] * B[2];
  const double dx = A[0] - B[0];
  const double dy = A[1] - B[1];
  const double dz = A[2] - B[2];
  const double diff2 = dx * dx + dy * dy + dz * dz;
  const double total = alpha + beta + zeta;
  const double inv_total = 1.0 / total;
  const double ratio = kPi * inv_total;
  const double pref = ratio * std::sqrt(ratio);
  const double base =
      pref * std::exp(-(alpha * beta * diff2 + alpha * zeta * a2 + beta * zeta * b2) * inv_total);
  const double inv_2t = 0.5 * inv_total;

  // Separable 1D Obara-Saika tables along each Cartesian axis.
  double T[3][kMaxDeg + 1U][kMaxDeg + 1U];
  for (unsigned axis = 0U; axis < 3U; ++axis) {
    const double P = (alpha * A[axis] + beta * B[axis]) * inv_total;
    const double PA = P - A[axis];
    const double PB = P - B[axis];
    T[axis][0][0] = 1.0;
    for (unsigned a = 0U; a < first; ++a) {
      double val = PA * T[axis][a][0];
      if (a > 0U) val += static_cast<double>(a) * inv_2t * T[axis][a - 1U][0];
      T[axis][a + 1U][0] = val;
    }
    for (unsigned b = 0U; b < second; ++b) {
      for (unsigned a = 0U; a <= first; ++a) {
        double val = PB * T[axis][a][b];
        if (a > 0U) val += static_cast<double>(a) * inv_2t * T[axis][a - 1U][b];
        if (b > 0U) val += static_cast<double>(b) * inv_2t * T[axis][a][b - 1U];
        T[axis][a][b + 1U] = val;
      }
    }
  }

  std::size_t idx = 0U;
  for (int ax = static_cast<int>(first); ax >= 0; --ax) {
    for (int ay = static_cast<int>(first) - ax; ay >= 0; --ay) {
      const unsigned az = first - static_cast<unsigned>(ax) - static_cast<unsigned>(ay);
      for (int bx = static_cast<int>(second); bx >= 0; --bx) {
        for (int by = static_cast<int>(second) - bx; by >= 0; --by) {
          const unsigned bz = second - static_cast<unsigned>(bx) - static_cast<unsigned>(by);
          out[idx++] = base * T[0][ax][bx] * T[1][ay][by] * T[2][az][bz];
        }
      }
    }
  }
}

void build_exp_poly3d(double c_over_exp, const double* C, double inv_4t,
                      unsigned max_deg, double* poly) noexcept {
  double g[3][kMaxDeg + 1U];
  for (unsigned axis = 0U; axis < 3U; ++axis) {
    const double c1 = -c_over_exp * C[axis];
    g[axis][0] = 1.0;
    for (unsigned n = 0U; n < max_deg; ++n) {
      double val = c1 * g[axis][n];
      if (n >= 1U) val += 2.0 * inv_4t * g[axis][n - 1U];
      g[axis][n + 1U] = val / static_cast<double>(n + 1U);
    }
  }
  const unsigned total_terms = deg_offset(max_deg + 1U);
  std::fill_n(poly, total_terms, 0.0);
  for (unsigned deg = 0U; deg <= max_deg; ++deg) {
    for (int ax = static_cast<int>(deg); ax >= 0; --ax) {
      for (int ay = static_cast<int>(deg) - ax; ay >= 0; --ay) {
        const unsigned az = deg - static_cast<unsigned>(ax) - static_cast<unsigned>(ay);
        poly[mono_index(static_cast<unsigned>(ax), static_cast<unsigned>(ay), az)] =
            g[0][ax] * g[1][ay] * g[2][az];
      }
    }
  }
}

void mul_poly3d_by_p(const double* src, unsigned max_deg, const double* C,
                     double exp_val, double* dst) noexcept {
  const unsigned total_terms = deg_offset(max_deg + 1U);
  std::fill_n(dst, total_terms, 0.0);
  const double inv_e = 1.0 / exp_val;
  const double inv_4e2 = 0.25 * inv_e * inv_e;
  const double lin0 = C[0] * inv_e;
  const double lin1 = C[1] * inv_e;
  const double lin2 = C[2] * inv_e;

  for (unsigned deg = 0U; deg < max_deg; ++deg) {
    for (int ax = static_cast<int>(deg); ax >= 0; --ax) {
      for (int ay = static_cast<int>(deg) - ax; ay >= 0; --ay) {
        const unsigned ux = static_cast<unsigned>(ax);
        const unsigned uy = static_cast<unsigned>(ay);
        const unsigned uz = deg - ux - uy;
        const double v = src[mono_index(ux, uy, uz)];
        if (v == 0.0) continue;
        dst[mono_index(ux + 1U, uy, uz)] += v * lin0;
        dst[mono_index(ux, uy + 1U, uz)] += v * lin1;
        dst[mono_index(ux, uy, uz + 1U)] += v * lin2;
        if (deg + 2U <= max_deg) {
          const double qv = v * inv_4e2;
          dst[mono_index(ux + 2U, uy, uz)] += qv;
          dst[mono_index(ux, uy + 2U, uz)] += qv;
          dst[mono_index(ux, uy, uz + 2U)] += qv;
        }
      }
    }
  }
}

// Extract exact-degree slice of P * (C[axis] + u[axis] / (2 * exp_val)).
void extract_mul_coord(const double* poly, unsigned deg, const double* C,
                       double inv_2e, unsigned axis, double* slice) noexcept {
  const double c_ax = C[axis];
  unsigned idx = 0U;
  for (int ax = static_cast<int>(deg); ax >= 0; --ax) {
    for (int ay = static_cast<int>(deg) - ax; ay >= 0; --ay) {
      const unsigned ux = static_cast<unsigned>(ax);
      const unsigned uy = static_cast<unsigned>(ay);
      const unsigned uz = deg - ux - uy;
      double val = c_ax * poly[mono_index(ux, uy, uz)];
      if (axis == 0U && ux > 0U) {
        val += inv_2e * poly[mono_index(ux - 1U, uy, uz)];
      } else if (axis == 1U && uy > 0U) {
        val += inv_2e * poly[mono_index(ux, uy - 1U, uz)];
      } else if (axis == 2U && uz > 0U) {
        val += inv_2e * poly[mono_index(ux, uy, uz - 1U)];
      }
      slice[idx++] = val;
    }
  }
}

// Extract exact-degree slice of
//   P * (C[j] + u[j]/(2e)) * (C[k] + u[k]/(2e)).
void extract_mul_coord2(const double* poly, unsigned deg, const double* C,
                        double inv_2e, unsigned j, unsigned k,
                        double* slice) noexcept {
  const double cj = C[j];
  const double ck = C[k];
  const double cjk = cj * ck;
  const double cj_inv = cj * inv_2e;
  const double ck_inv = ck * inv_2e;
  const double inv2 = inv_2e * inv_2e;
  unsigned idx = 0U;
  for (int ax = static_cast<int>(deg); ax >= 0; --ax) {
    for (int ay = static_cast<int>(deg) - ax; ay >= 0; --ay) {
      const unsigned p[3] = {
          static_cast<unsigned>(ax), static_cast<unsigned>(ay),
          deg - static_cast<unsigned>(ax) - static_cast<unsigned>(ay)};
      double val = cjk * poly[mono_index(p[0], p[1], p[2])];
      if (p[k] > 0U) {
        unsigned q[3] = {p[0], p[1], p[2]};
        --q[k];
        val += cj_inv * poly[mono_index(q[0], q[1], q[2])];
      }
      if (p[j] > 0U) {
        unsigned q[3] = {p[0], p[1], p[2]};
        --q[j];
        val += ck_inv * poly[mono_index(q[0], q[1], q[2])];
        if (q[k] > 0U) {
          --q[k];
          val += inv2 * poly[mono_index(q[0], q[1], q[2])];
        }
      }
      slice[idx++] = val;
    }
  }
}

void contract_accumulate(unsigned first, unsigned second, double scale,
                         const double* U_slices, const double* V_slices,
                         const double* W, double* M, double* out) noexcept {
  const unsigned nA = comp_count(first);
  const unsigned nB = comp_count(second);
  for (unsigned r = 0U; r <= first; ++r) {
    double* m_row = M + r * kMaxComp;
    std::fill_n(m_row, nB, 0.0);
    for (unsigned c = 0U; c <= second; ++c) {
      const double w = W[r * (kMaxDeg + 1U) + c];
      if (w == 0.0) continue;
      const double* v_row = V_slices + c * kMaxComp;
      for (unsigned ib = 0U; ib < nB; ++ib) {
        m_row[ib] += w * v_row[ib];
      }
    }
  }
  for (unsigned ia = 0U; ia < nA; ++ia) {
    double* out_row = out + ia * nB;
    for (unsigned r = 0U; r <= first; ++r) {
      const double ua = scale * U_slices[r * kMaxComp + ia];
      if (ua == 0.0) continue;
      const double* m_row = M + r * kMaxComp;
      for (unsigned ib = 0U; ib < nB; ++ib) {
        out_row[ib] += ua * m_row[ib];
      }
    }
  }
}

template <int Channel>
void eval_projector(unsigned first, unsigned second, bool scaled, double alpha,
                    double beta, double zeta, const double* centers,
                    const double* radial, double* scratch, double* out) noexcept {
  const double* A = centers;
  const double* B = centers + 3;
  const double a2 = A[0] * A[0] + A[1] * A[1] + A[2] * A[2];
  const double b2 = B[0] * B[0] + B[1] * B[1] + B[2] * B[2];
  const double total = alpha + beta + zeta;
  const double inv_total = 1.0 / total;
  const double s = 2.0 * alpha * beta * inv_total;
  const double s2 = s * s;
  const double ratio = kPi * inv_total;
  const double pref = ratio * std::sqrt(ratio);

  double exp_arg = 0.0;
  if (scaled) {
    const double rA = std::sqrt(a2);
    const double rB = std::sqrt(b2);
    const double dr = rA - rB;
    exp_arg = -(alpha * zeta * a2 + beta * zeta * b2 + alpha * beta * dr * dr) * inv_total;
  } else {
    exp_arg = -(alpha * (beta + zeta) * a2 + beta * (alpha + zeta) * b2) * inv_total;
  }
  const double f_base = pref * std::exp(exp_arg);

  // Partition caller-owned scratch (1158 doubles total).
  double* U = scratch;                            // 6 * 56 = 336
  double* V = U + (kMaxDeg + 1U) * kPolySize;     // 6 * 56 = 336
  double* W = V + (kMaxDeg + 1U) * kPolySize;     // 6 * 6  = 36
  double* Q = W + (kMaxDeg + 1U) * (kMaxDeg + 1U);      // 36
  double* Qnext = Q + (kMaxDeg + 1U) * (kMaxDeg + 1U);  // 36
  double* M = Qnext + (kMaxDeg + 1U) * (kMaxDeg + 1U);  // 6 * 21 = 126
  double* U_sel = M + (kMaxDeg + 1U) * kMaxComp;        // 6 * 21 = 126
  double* V_sel = U_sel + (kMaxDeg + 1U) * kMaxComp;    // 6 * 21 = 126

  constexpr unsigned kStride = kMaxDeg + 1U;
  std::fill_n(W, kStride * kStride, 0.0);
  std::fill_n(Q, kStride * kStride, 0.0);
  Q[0] = 1.0;

  const unsigned max_k = first + second;
  const double c_p = s2 * b2;
  const double c_q = s2 * a2;
  double denom = 1.0;
  for (unsigned k = 0U; k <= max_k; ++k) {
    const double coeff = f_base * radial[static_cast<unsigned>(Channel) + k] / denom;
    for (unsigned r = 0U; r <= first; ++r) {
      for (unsigned c = 0U; c <= second; ++c) {
        const double qv = Q[r * kStride + c];
        if (qv != 0.0) W[r * kStride + c] += coeff * qv;
      }
    }
    if (k < max_k) {
      std::fill_n(Qnext, kStride * kStride, 0.0);
      for (unsigned r = 0U; r <= first; ++r) {
        for (unsigned c = 0U; c <= second; ++c) {
          const double qv = Q[r * kStride + c];
          if (qv == 0.0) continue;
          if (r + 1U <= first) Qnext[(r + 1U) * kStride + c] += qv * c_p;
          if (c + 1U <= second) Qnext[r * kStride + (c + 1U)] += qv * c_q;
          if (r + 1U <= first && c + 1U <= second) {
            Qnext[(r + 1U) * kStride + (c + 1U)] += qv * s2;
          }
        }
      }
      std::swap(Q, Qnext);
      denom *= 2.0 * static_cast<double>(k + 1U);
    }
  }

  const double cA_over_a = (beta + zeta) * inv_total;
  const double cB_over_b = (alpha + zeta) * inv_total;
  const double inv_4t = 0.25 * inv_total;

  build_exp_poly3d(cA_over_a, A, inv_4t, first, U);
  for (unsigned r = 0U; r < first; ++r) {
    mul_poly3d_by_p(U + r * kPolySize, first, A, alpha, U + (r + 1U) * kPolySize);
  }
  build_exp_poly3d(cB_over_b, B, inv_4t, second, V);
  for (unsigned c = 0U; c < second; ++c) {
    mul_poly3d_by_p(V + c * kPolySize, second, B, beta, V + (c + 1U) * kPolySize);
  }

  const unsigned nA = comp_count(first);
  const unsigned nB = comp_count(second);
  std::fill_n(out, static_cast<std::size_t>(nA) * nB, 0.0);

  if constexpr (Channel == 0) {
    const unsigned offA = deg_offset(first);
    const unsigned offB = deg_offset(second);
    for (unsigned r = 0U; r <= first; ++r) {
      std::copy_n(U + r * kPolySize + offA, nA, U_sel + r * kMaxComp);
    }
    for (unsigned c = 0U; c <= second; ++c) {
      std::copy_n(V + c * kPolySize + offB, nB, V_sel + c * kMaxComp);
    }
    contract_accumulate(first, second, 1.0, U_sel, V_sel, W, M, out);
  } else if constexpr (Channel == 1) {
    const double inv_2a = 0.5 / alpha;
    const double inv_2b = 0.5 / beta;
    const double scale1 = 3.0 * s;
    for (unsigned j = 0U; j < 3U; ++j) {
      for (unsigned r = 0U; r <= first; ++r) {
        extract_mul_coord(U + r * kPolySize, first, A, inv_2a, j, U_sel + r * kMaxComp);
      }
      for (unsigned c = 0U; c <= second; ++c) {
        extract_mul_coord(V + c * kPolySize, second, B, inv_2b, j, V_sel + c * kMaxComp);
      }
      contract_accumulate(first, second, scale1, U_sel, V_sel, W, M, out);
    }
  } else if constexpr (Channel == 2) {
    const double inv_2a = 0.5 / alpha;
    const double inv_2b = 0.5 / beta;
    const double pref2 = 2.5 * s2;
    for (unsigned j = 0U; j < 3U; ++j) {
      for (unsigned k = j; k < 3U; ++k) {
        const double mult = (j == k) ? 3.0 : 6.0;
        for (unsigned r = 0U; r <= first; ++r) {
          extract_mul_coord2(U + r * kPolySize, first, A, inv_2a, j, k, U_sel + r * kMaxComp);
        }
        for (unsigned c = 0U; c <= second; ++c) {
          extract_mul_coord2(V + c * kPolySize, second, B, inv_2b, j, k, V_sel + c * kMaxComp);
        }
        contract_accumulate(first, second, pref2 * mult, U_sel, V_sel, W, M, out);
      }
    }
    // Subtract (5/2) s^2 |tilde_A|^2 |tilde_B|^2 using |tilde_A|^2 = A^2 + p(u).
    // Because p(u) has zero constant term, p(u) * U[first] has minimum degree
    // first + 1 and vanishes identically at exact degree first.
    const unsigned offA = deg_offset(first);
    const unsigned offB = deg_offset(second);
    for (unsigned r = 0U; r <= first; ++r) {
      const double* ur = U + r * kPolySize + offA;
      const double* ur1 = (r < first) ? (U + (r + 1U) * kPolySize + offA) : nullptr;
      double* dst = U_sel + r * kMaxComp;
      for (unsigned ia = 0U; ia < nA; ++ia) {
        dst[ia] = a2 * ur[ia] + (ur1 ? ur1[ia] : 0.0);
      }
    }
    for (unsigned c = 0U; c <= second; ++c) {
      const double* vc = V + c * kPolySize + offB;
      const double* vc1 = (c < second) ? (V + (c + 1U) * kPolySize + offB) : nullptr;
      double* dst = V_sel + c * kMaxComp;
      for (unsigned ib = 0U; ib < nB; ++ib) {
        dst[ib] = b2 * vc[ib] + (vc1 ? vc1[ib] : 0.0);
      }
    }
    contract_accumulate(first, second, -pref2, U_sel, V_sel, W, M, out);
  }

  // Convert generating-function Taylor coefficients into Cartesian raising derivatives (a! b!).
  std::size_t idx = 0U;
  for (int ax = static_cast<int>(first); ax >= 0; --ax) {
    for (int ay = static_cast<int>(first) - ax; ay >= 0; --ay) {
      const unsigned az = first - static_cast<unsigned>(ax) - static_cast<unsigned>(ay);
      const double fa = kFactorial[ax] * kFactorial[ay] * kFactorial[az];
      for (int bx = static_cast<int>(second); bx >= 0; --bx) {
        for (int by = static_cast<int>(second) - bx; by >= 0; --by) {
          const unsigned bz = second - static_cast<unsigned>(bx) - static_cast<unsigned>(by);
          const double fb = kFactorial[bx] * kFactorial[by] * kFactorial[bz];
          out[idx++] *= fa * fb;
        }
      }
    }
  }
}

}  // namespace
"""
    return (
        body
        + "\n"
        + "\n".join(definitions)
        + "\n}  // namespace generativeqc::generated\n"
    )


def emit_gaussian_ecp_sources(directory: Path) -> None:
    """Emit the compact header and single structured C++ source for Gaussian ECP blocks."""
    directory.mkdir(parents=True, exist_ok=True)
    if _ECP_GAUSSIAN_SCRATCH_DOUBLES > GAUSSIAN_MAX_SCRATCH_DOUBLES:
        raise ValueError("Gaussian ECP lowering exceeds the scratch capacity policy")
    arguments = (
        "double alpha, double beta, double zeta, const double* centers, "
        "const double* radial, double* scratch, double* out"
    )
    declarations, dispatch = [], []
    for spec in gaussian_ecp_specs():
        name = gaussian_ecp_name(spec)
        declarations.append(f"void {name}({arguments});")
        first, second, channel, scaled = spec
        code = (first * 6 + second) * 8 + (channel + 1) * 2 + int(scaled)
        dispatch.append(f"case {code}: return &{name};")
        if channel == -1:
            dispatch.append(f"case {code + 1}: return &{name};")
    header = "\n".join(
        [
            "#pragma once",
            "#include <cstddef>",
            "#include <array>",
            "#include <cmath>",
            "#include <stdexcept>",
            "namespace generativeqc::generated {",
            *declarations,
            (
                "using EcpGaussianKernel = void (*)(double, double, double, "
                "const double*, const double*, double*, double*);"
            ),
            f"inline constexpr std::size_t ecp_gaussian_scratch_doubles = {_ECP_GAUSSIAN_SCRATCH_DOUBLES};",
            (
                "inline EcpGaussianKernel ecp_gaussian_kernel(unsigned first, "
                "unsigned second, int channel, bool scaled) {"
            ),
            "switch ((first * 6 + second) * 8 + (channel + 1) * 2 + unsigned(scaled)) {",
            *dispatch,
            "default: return nullptr;",
            "}",
            "}",
            gaussian_ecp_support_cpp(),
            "}",
            "",
        ]
    )
    header_path = directory / "generated_ecp_gaussian.hpp"
    if not header_path.exists() or header_path.read_text() != header:
        header_path.write_text(header)

    source_text = _gaussian_ecp_kernels_cpp()
    source_path = directory / "ecp_gaussian_kernels.cpp"
    if not source_path.exists() or source_path.read_text() != source_text:
        source_path.write_text(source_text)
