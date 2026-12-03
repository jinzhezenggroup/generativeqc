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

from .ecp_gaussian_recurrence import (
    build_ecp_gaussian_recurrence_module,
    ecp_gaussian_scratch_layout,
)
from .ecp_policy import GAUSSIAN_MAX_SCRATCH_DOUBLES
from .recurrence_cpp import emit_recurrence_module_cpp

# Exact scratch layout derived symbolically from max_degree=5 by Recurrence IR:
#   U[6][56] + V[6][56] + W[6][6] + Q[2][6][6] + M[6][21] + U_sel[6][21] + V_sel[6][21]
# = 1158 doubles (~9.3 KiB), bounded below GAUSSIAN_MAX_SCRATCH_DOUBLES (2048).
_ECP_GAUSSIAN_SCRATCH_DOUBLES = ecp_gaussian_scratch_layout(5)["total"]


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
    """Emit all Gaussian ECP local and projector blocks from Recurrence IR."""
    module = build_ecp_gaussian_recurrence_module(
        gaussian_ecp_specs(),
        gaussian_ecp_name,
        max_degree=5,
    )
    ir_body = emit_recurrence_module_cpp(
        module,
        device_qualifier="inline",
        public_qualifier="",
    )
    return (
        '#include "generated_ecp_gaussian.hpp"\n\n'
        "#include <cmath>\n"
        "#include <cstddef>\n\n"
        "namespace generativeqc::generated {\n"
        f"{ir_body}\n"
        "}  // namespace generativeqc::generated\n"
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
