"""Generate strict FP64 high-accuracy Rys quadrature tables for nroots=1..7.

Computes degree-17 Chebyshev interpolation tables on 2.5-wide intervals plus
small-argument Taylor constants (T < 1e-8) and large-argument half-range
Gauss-Hermite constants (T > 35 + 5*nroots) at 90 decimal digits using
Stieltjes orthogonalization.  Emits a self-contained CUDA header
``src/scf/cuda/direct_rys_tables.cuh`` supporting both full-range (1/r) and
exact long-range (erf(omega*r)/r) Rys roots/weights.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import mpmath as mp

SMALL_T_THRESHOLD = 1.0e-8
DEGREE = 17


def stieltjes_rys(argument: mp.mpf, nroots: int) -> tuple[list[mp.mpf], list[mp.mpf]]:
    """Return decreasing squared nodes t_r in (0, 1) and weights w_r."""
    half = mp.mpf("0.5")
    if argument == 0:
        moments = [mp.mpf(1) / (2 * k + 1) for k in range(2 * nroots)]
    else:
        moments = [
            mp.gammainc(k + half, 0, argument) / (2 * argument ** (k + half))
            for k in range(2 * nroots)
        ]

    def inner(first: list[mp.mpf], second: list[mp.mpf], shift: int = 0) -> mp.mpf:
        return mp.fsum(
            a * b * moments[i + j + shift]
            for i, a in enumerate(first)
            for j, b in enumerate(second)
        )

    jacobi = mp.matrix(nroots)
    previous: list[mp.mpf] = []
    polynomial = [1 / mp.sqrt(moments[0])]
    beta = mp.mpf(0)
    for order in range(nroots):
        alpha = inner(polynomial, polynomial, 1)
        jacobi[order, order] = alpha
        if order + 1 == nroots:
            break
        residual = [mp.mpf(0), *polynomial]
        for i, coeff in enumerate(polynomial):
            residual[i] -= alpha * coeff
        for i, coeff in enumerate(previous):
            residual[i] -= beta * coeff
        beta = mp.sqrt(inner(residual, residual))
        jacobi[order, order + 1] = jacobi[order + 1, order] = beta
        previous, polynomial = polynomial, [c / beta for c in residual]
    nodes, vectors = mp.eigsy(jacobi)
    t = [nodes[i] for i in reversed(range(nroots))]
    w = [moments[0] * vectors[0, i] ** 2 for i in reversed(range(nroots))]
    return t, w


def small_t_taylor(
    nroots: int,
) -> tuple[list[float], list[float], list[float], list[float]]:
    """Compute r0, r1, w0, w1 at T=0 via 90-digit finite difference h=1e-25."""
    t0, w0 = stieltjes_rys(mp.mpf(0), nroots)
    h = mp.mpf("1e-25")
    tp, wp = stieltjes_rys(h, nroots)
    r1 = [(tp[i] - t0[i]) / h for i in range(nroots)]
    w1 = [(wp[i] - w0[i]) / h for i in range(nroots)]
    return (
        [float(x) for x in t0],
        [float(x) for x in r1],
        [float(x) for x in w0],
        [float(x) for x in w1],
    )


def large_t_asymptotic(nroots: int) -> tuple[list[float], list[float]]:
    """Half-range Gauss-Hermite nodes y_r^2 and normalized weights (sum = 1)."""
    half = mp.mpf("0.5")
    moments = [mp.gamma(k + half) / mp.sqrt(mp.pi) for k in range(2 * nroots)]

    def inner(first: list[mp.mpf], second: list[mp.mpf], shift: int = 0) -> mp.mpf:
        return mp.fsum(
            a * b * moments[i + j + shift]
            for i, a in enumerate(first)
            for j, b in enumerate(second)
        )

    jacobi = mp.matrix(nroots)
    previous: list[mp.mpf] = []
    polynomial = [mp.mpf(1)]
    beta = mp.mpf(0)
    for order in range(nroots):
        alpha = inner(polynomial, polynomial, 1)
        jacobi[order, order] = alpha
        if order + 1 == nroots:
            break
        residual = [mp.mpf(0), *polynomial]
        for i, coeff in enumerate(polynomial):
            residual[i] -= alpha * coeff
        for i, coeff in enumerate(previous):
            residual[i] -= beta * coeff
        beta = mp.sqrt(inner(residual, residual))
        jacobi[order, order + 1] = jacobi[order + 1, order] = beta
        previous, polynomial = polynomial, [c / beta for c in residual]
    nodes, vectors = mp.eigsy(jacobi)
    t = [float(nodes[i]) for i in reversed(range(nroots))]
    w = [float(vectors[0, i] ** 2) for i in reversed(range(nroots))]
    return t, w


def format_array(values: list[float], cols: int = 4) -> str:
    lines = []
    for i in range(0, len(values), cols):
        chunk = ", ".join(f"{v:.17e}" for v in values[i : i + cols])
        lines.append(f"    {chunk},")
    return "\n".join(lines)


def generate_header() -> str:
    count = DEGREE + 1
    parts: list[str] = [
        "#pragma once",
        "",
        "// High-accuracy strict FP64 Rys quadrature tables for nroots=1..7.",
        "// Generated deterministically by tools/generate_direct_rys_tables.py",
        "// at 90 decimal digits (Stieltjes orthogonalization, degree-17 Chebyshev",
        "// on 2.5-wide intervals, exact small-T Taylor < 1e-8 and large-T",
        "// half-range Gauss-Hermite > 35 + 5*nroots).",
        "",
        "#include <cmath>",
        "",
        "namespace generativeqc::scf::cuda_execution {",
        "namespace direct_rys_tables {",
        "",
        f"inline constexpr double kRysSmallThreshold = {SMALL_T_THRESHOLD:.17e};",
        "inline constexpr double kRysSqrtPiOver4 = 0.88622692545275801364908374167057;",
        "inline constexpr double kRysPiOver4 = 0.78539816339744830961566084581988;",
        "",
    ]

    with mp.workdps(90):
        angles = [mp.pi * (j + mp.mpf("0.5")) / count for j in range(count)]
        cosines = [[mp.cos(k * angle) for angle in angles] for k in range(count)]

        for nroots in range(2, 8):
            large_cut = 35 + 5 * nroots
            intervals = large_cut * 2 // 5 + 1
            small_r0, small_r1, small_w0, small_w1 = small_t_taylor(nroots)
            large_r, large_w = large_t_asymptotic(nroots)
            coeffs: dict[tuple[int, int, int], float] = {}
            for interval in range(intervals):
                samples = []
                for a in angles:
                    t, w = stieltjes_rys(
                        mp.mpf("2.5") * (interval + (1 + mp.cos(a)) / 2), nroots
                    )
                    interleaved = []
                    for ti, wi in zip(t, w, strict=True):
                        interleaved.extend((ti, wi))
                    samples.append(interleaved)
                for series in range(2 * nroots):
                    for k in range(count):
                        coeffs[series, k, interval] = float(
                            mp.fsum(
                                samples[j][series] * cosines[k][j] for j in range(count)
                            )
                            * (1 if k == 0 else 2)
                            / count
                        )
            rw = [
                coeffs[series, k, interval]
                for series in range(2 * nroots)
                for k in range(count)
                for interval in range(intervals)
            ]

            # Self-check Boys moments before emitting
            max_rel = 0.0
            for arg in (
                0.0,
                1e-9,
                9.99e-9,
                1.01e-8,
                0.5,
                2.5,
                12.3,
                float(large_cut) - 1e-6,
                float(large_cut) + 1e-6,
                200.0,
            ):
                if arg < SMALL_T_THRESHOLD:
                    tt = [small_r0[i] + small_r1[i] * arg for i in range(nroots)]
                    ww = [small_w0[i] + small_w1[i] * arg for i in range(nroots)]
                elif arg > float(large_cut):
                    sc = math.sqrt(math.pi / (4.0 * arg))
                    tt = [large_r[i] / arg for i in range(nroots)]
                    ww = [large_w[i] * sc for i in range(nroots)]
                else:
                    iv = int(arg * 0.4)
                    tr = (arg - iv * 2.5) * 0.8 - 1.0
                    tw = 2.0 * tr
                    out = [0.0] * (2 * nroots)
                    for s in range(2 * nroots):
                        base = s * count * intervals
                        c0 = rw[base + iv + DEGREE * intervals]
                        c1 = rw[base + iv + (DEGREE - 1) * intervals]
                        for d in range(DEGREE - 2, 0, -2):
                            c2 = rw[base + iv + d * intervals] - c1
                            c3 = c0 + c1 * tw
                            c1 = c2 + c3 * tw
                            c0 = rw[base + iv + (d - 1) * intervals] - c3
                        out[s] = c0 + c1 * tr
                    tt, ww = out[0::2], out[1::2]
                mp_arg = mp.mpf(arg)
                for k in range(2 * nroots):
                    exact = (
                        mp.mpf(1) / (2 * k + 1)
                        if arg == 0.0
                        else mp.gammainc(k + mp.mpf("0.5"), 0, mp_arg)
                        / (2 * mp_arg ** (k + mp.mpf("0.5")))
                    )
                    approx = sum(wi * (ti**k) for ti, wi in zip(tt, ww, strict=True))
                    rel = abs(approx - float(exact)) / max(abs(float(exact)), 1e-300)
                    max_rel = max(max_rel, rel)
            if max_rel > 2.0e-14:
                raise RuntimeError(
                    f"nroots={nroots} failed accuracy gate: max_rel={max_rel:.3e}"
                )
            print(f"Verified nroots={nroots}: max_rel_moment_err={max_rel:.3e}")

            p = f"kRys{nroots}"
            parts.extend(
                [
                    f"inline constexpr int {p}Intervals = {intervals};",
                    f"inline constexpr double {p}LargeCutoff = {large_cut}.0;",
                    f"static __device__ __constant__ double {p}SmallR0[{nroots}] = {{",
                    format_array(small_r0, nroots),
                    "};",
                    f"static __device__ __constant__ double {p}SmallR1[{nroots}] = {{",
                    format_array(small_r1, nroots),
                    "};",
                    f"static __device__ __constant__ double {p}SmallW0[{nroots}] = {{",
                    format_array(small_w0, nroots),
                    "};",
                    f"static __device__ __constant__ double {p}SmallW1[{nroots}] = {{",
                    format_array(small_w1, nroots),
                    "};",
                    f"static __device__ __constant__ double {p}LargeR[{nroots}] = {{",
                    format_array(large_r, nroots),
                    "};",
                    f"static __device__ __constant__ double {p}LargeW[{nroots}] = {{",
                    format_array(large_w, nroots),
                    "};",
                    f"static __device__ const double {p}Rw[{len(rw)}] = {{",
                    format_array(rw, 4),
                    "};",
                    "",
                ]
            )

    parts.extend(
        [
            "template <int NRoots>",
            "__device__ __forceinline__ constexpr double rys_large_cutoff() {",
            "  return static_cast<double>(35 + 5 * NRoots);",
            "}",
            "",
            "template <int NRoots, int Intervals>",
            "static __device__ __noinline__ void eval_rys_chebyshev(",
            "    double argument, const double* small_r0, const double* small_r1,",
            "    const double* small_w0, const double* small_w1,",
            "    const double* large_r, const double* large_w, const double* rw,",
            "    double* roots, double* weights) {",
            "  if (argument < kRysSmallThreshold) {",
            "#pragma unroll",
            "    for (int r = 0; r < NRoots; ++r) {",
            "      roots[r] = small_r0[r] + small_r1[r] * argument;",
            "      weights[r] = small_w0[r] + small_w1[r] * argument;",
            "    }",
            "    return;",
            "  }",
            "  if (argument > rys_large_cutoff<NRoots>()) {",
            "    const double inv_arg = 1.0 / argument;",
            "    const double scale = sqrt(kRysPiOver4 * inv_arg);",
            "#pragma unroll",
            "    for (int r = 0; r < NRoots; ++r) {",
            "      roots[r] = large_r[r] * inv_arg;",
            "      weights[r] = large_w[r] * scale;",
            "    }",
            "    return;",
            "  }",
            "  const int interval = static_cast<int>(argument * 0.4);",
            "  const double transformed =",
            "      (argument - static_cast<double>(interval) * 2.5) * 0.8 - 1.0;",
            "  const double twice_transformed = 2.0 * transformed;",
            "  for (int series = 0; series < 2 * NRoots; ++series) {",
            "    const double* coefficients = rw + series * 18 * Intervals;",
            "    double c0 = coefficients[interval + 17 * Intervals];",
            "    double c1 = coefficients[interval + 16 * Intervals];",
            "#pragma unroll",
            "    for (int deg = 15; deg > 0; deg -= 2) {",
            "      const double c2 = coefficients[interval + deg * Intervals] - c1;",
            "      const double c3 = c0 + c1 * twice_transformed;",
            "      c1 = c2 + c3 * twice_transformed;",
            "      c0 = coefficients[interval + (deg - 1) * Intervals] - c3;",
            "    }",
            "    const double value = c0 + c1 * transformed;",
            "    if ((series & 1) == 0)",
            "      roots[series >> 1] = value;",
            "    else",
            "      weights[series >> 1] = value;",
            "  }",
            "}",
            "",
            "template <int NRoots>",
            "static __device__ __noinline__ void direct_rys_roots(",
            "    double argument, double* roots, double* weights) {",
            "  if constexpr (NRoots == 1) {",
            "    if (argument < 0.05) {",
            "      // Exact 10-term alternating Taylor series for F0 and F1 (err < 1e-20).",
            "      double f0 = 1.0;",
            "      double f1 = 1.0 / 3.0;",
            "      double term = 1.0;",
            "#pragma unroll",
            "      for (int k = 1; k <= 10; ++k) {",
            "        term *= -argument / static_cast<double>(k);",
            "        f0 += term / static_cast<double>(2 * k + 1);",
            "        f1 += term / static_cast<double>(2 * k + 3);",
            "      }",
            "      weights[0] = f0;",
            "      roots[0] = f1 / f0;",
            "    } else {",
            "      const double s = sqrt(argument);",
            "      const double inv_s = 1.0 / s;",
            "      const double f0 = kRysSqrtPiOver4 * erf(s) * inv_s;",
            "      const double f1 = 0.5 * (f0 - exp(-argument)) / argument;",
            "      weights[0] = f0;",
            "      roots[0] = f1 / f0;",
            "    }",
            "  } else if constexpr (NRoots == 2) {",
            "    eval_rys_chebyshev<2, kRys2Intervals>(",
            "        argument, kRys2SmallR0, kRys2SmallR1, kRys2SmallW0, kRys2SmallW1,",
            "        kRys2LargeR, kRys2LargeW, kRys2Rw, roots, weights);",
            "  } else if constexpr (NRoots == 3) {",
            "    eval_rys_chebyshev<3, kRys3Intervals>(",
            "        argument, kRys3SmallR0, kRys3SmallR1, kRys3SmallW0, kRys3SmallW1,",
            "        kRys3LargeR, kRys3LargeW, kRys3Rw, roots, weights);",
            "  } else if constexpr (NRoots == 4) {",
            "    eval_rys_chebyshev<4, kRys4Intervals>(",
            "        argument, kRys4SmallR0, kRys4SmallR1, kRys4SmallW0, kRys4SmallW1,",
            "        kRys4LargeR, kRys4LargeW, kRys4Rw, roots, weights);",
            "  } else if constexpr (NRoots == 5) {",
            "    eval_rys_chebyshev<5, kRys5Intervals>(",
            "        argument, kRys5SmallR0, kRys5SmallR1, kRys5SmallW0, kRys5SmallW1,",
            "        kRys5LargeR, kRys5LargeW, kRys5Rw, roots, weights);",
            "  } else if constexpr (NRoots == 6) {",
            "    eval_rys_chebyshev<6, kRys6Intervals>(",
            "        argument, kRys6SmallR0, kRys6SmallR1, kRys6SmallW0, kRys6SmallW1,",
            "        kRys6LargeR, kRys6LargeW, kRys6Rw, roots, weights);",
            "  } else if constexpr (NRoots == 7) {",
            "    eval_rys_chebyshev<7, kRys7Intervals>(",
            "        argument, kRys7SmallR0, kRys7SmallR1, kRys7SmallW0, kRys7SmallW1,",
            "        kRys7LargeR, kRys7LargeW, kRys7Rw, roots, weights);",
            "  }",
            "}",
            "",
            "/** Exact long-range erf(omega*r)/r Rys roots and weights.",
            " * Uses theta = omega^2 / (rho + omega^2), T_lr = theta * T,",
            " * t_lr = theta * t'(T_lr), w_lr = sqrt(theta) * w'(T_lr).",
            " */",
            "template <int NRoots>",
            "__device__ __forceinline__ void direct_rys_roots_lr(",
            "    double argument, double rho, double omega, double* roots, double* weights) {",
            "  const double omega2 = omega * omega;",
            "  const double denom = rho + omega2;",
            "  const double theta = omega2 / denom;",
            "  const double sqrt_theta = omega / sqrt(denom);",
            "  direct_rys_roots<NRoots>(theta * argument, roots, weights);",
            "#pragma unroll",
            "  for (int r = 0; r < NRoots; ++r) {",
            "    roots[r] *= theta;",
            "    weights[r] *= sqrt_theta;",
            "  }",
            "}",
            "",
            "/** Asymptotic Gauss-Hermite cutoff approximation: when theta*T exceeds the",
            " * large-argument cutoff, the table evaluator uses its asymptotic Gauss-Hermite",
            " * branch and LR roots/weights match Full within FP64 tolerance (note: higher",
            " * Boys moments carry a small O(1e-16) short-range tail near the threshold,",
            " * so this is an asymptotic approximation rather than exact bit-identity). */",
            "template <int NRoots>",
            "__device__ __forceinline__ bool direct_rys_lr_equals_full(",
            "    double argument, double rho, double omega) {",
            "  if constexpr (NRoots == 1) {",
            "    // For nroots=1, erfc(sqrt(theta*T)) is below FP64 machine epsilon for theta*T > 42.",
            "    const double omega2 = omega * omega;",
            "    return (omega2 / (rho + omega2)) * argument > 42.0;",
            "  } else {",
            "    const double omega2 = omega * omega;",
            "    return (omega2 / (rho + omega2)) * argument > rys_large_cutoff<NRoots>();",
            "  }",
            "}",
            "",
            "}  // namespace direct_rys_tables",
            "}  // namespace generativeqc::scf::cuda_execution",
            "",
        ]
    )
    return "\n".join(parts)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("src/scf/cuda/direct_rys_tables.cuh"),
    )
    args = parser.parse_args()
    args.output.write_text(generate_header())
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
