"""Generate split-hybrid point values and analytic directional potentials."""

import argparse
import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from fractions import Fraction

from generativeqc_compiler.xc._generated_split_hybrids import SPLIT_HYBRIDS
from generativeqc_compiler.xc.split_hybrid_stationary import (
    emit_split_hybrid_stationary_point,
    split_hybrid_stationary_symbol,
)


def host_program(method: str, point_source: str) -> str:
    """Adapt the physical spin derivative to the host XC weak-form contract."""
    symbol = split_hybrid_stationary_symbol(method)
    recipe = SPLIT_HYBRIDS[method]
    (component_x, _), (component_c, _) = recipe["components"]
    exchange = float(Fraction(recipe["exact_exchange"]))
    digest = hashlib.sha256(point_source.encode()).hexdigest()
    domain = (
        "kCudaM062XVariationalDomain"
        if method == "M06-2X"
        else "kCudaMN15VariationalDomain"
    )
    return f"""
inline SemilocalPointValue {symbol}_host(const double rho[2],
                                        const double (&gradient)[2][3],
                                        const double tau[2]) {{
  const double point[]{{rho[0], rho[1], gradient[0][0], gradient[0][1], gradient[0][2],
                       gradient[1][0], gradient[1][1], gradient[1][2], tau[0], tau[1]}};
  const auto raw = {symbol}_value(point);
  const auto& d = raw.potential;
  return {{raw.energy, {{d[0], d[1]}}, {{{{d[2], d[3], d[4]}}, {{d[5], d[6], d[7]}}}},
           {{0.5 * d[8], 0.5 * d[9]}}}};
}}
inline constexpr std::string_view {symbol}_components[]{{"{component_x}", "{component_c}"}};
inline constexpr double {symbol}_exchange = {exchange};
inline constexpr std::uint32_t {symbol}_code = {recipe["functional_code"]};
inline constexpr SemilocalPointProgram {symbol}_program{{
    "{method}", "{digest}", 15U, {domain}, {symbol}_host}};
"""


def main() -> None:
    """Generate one header, optionally omitting the action for first-order owners."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", required=True, choices=("M06-2X", "MN15"))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--value-only", action="store_true")
    parser.add_argument("--host", action="store_true")
    args = parser.parse_args()
    if args.host and not args.value_only:
        parser.error("host execution only exports the first-order point")
    modes = (False,) if args.value_only else (False, True)
    points = tuple(
        emit_split_hybrid_stationary_point(
            args.method,
            with_action=action,
            qualifier="inline" if args.host else "__device__ inline",
        )
        for action in modes
    )
    text = "\n".join(
        (
            "#pragma once",
            "#include <cmath>",
            *(
                (
                    "#include <string_view>",
                    '#include "dft/xc.hpp"',
                    '#include "dft/split_hybrid_cuda_domain.hpp"',
                )
                if args.host
                else ()
            ),
            "namespace generativeqc::dft::generated {",
            *points,
            *((host_program(args.method, points[0]),) if args.host else ()),
            "}",
            "",
        )
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if not args.output.exists() or args.output.read_text() != text:
        args.output.write_text(text)


if __name__ == "__main__":
    main()
