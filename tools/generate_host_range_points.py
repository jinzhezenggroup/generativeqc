"""Emit host range-hybrid programs and their exact ABI recipe keys."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from generativeqc_compiler.method.host_range_point import points
from generativeqc_compiler.xc.host_range_point import DOMAIN, emit_point


def main() -> None:
    """Generate immutable points, with no runtime dependency on the compiler."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    recipes = []
    programs = []
    for item in points():
        plan = item.plan
        spec = plan.semilocal.functional
        key = f"{item.code:x}"
        programs.append(
            emit_point(spec, item.code, direct_libxc=item.uses_direct_libxc)
        )
        terms = ", ".join(
            f'{{"{name}", {float(value).hex()}}}' for name, value in spec.components
        )
        exchange = {term.operator: float(term.coefficient) for term in plan.exchange}
        nlc = plan.nonlocal_correlation
        if nlc is not None and nlc.spec.variant != "vv10":
            raise ValueError("host compiled nonlocal points currently require VV10")
        nonlocal_cpp = (
            f"nlc::Vv10Parameters{{nlc::Vv10Variant::vv10, {float(nlc.spec.b).hex()}, "
            f"{float(nlc.spec.c).hex()}, {float(nlc.coefficient).hex()}}}"
            if nlc is not None
            else "std::nullopt"
        )
        programs.append(
            f"inline constexpr generativeqc_ks_semilocal_component kTerms_{key}[]{{{terms}}};"
        )
        recipes.append(
            f"{{0x{key}U, &kPoint_{key}, kTerms_{key}, {float(spec.range_omega).hex()}, "
            f"{exchange.get('short-range', 0.0).hex()}, {exchange.get('long-range', 0.0).hex()}, "
            f"{nonlocal_cpp}}}"
        )
    text = "\n".join(
        (
            "#include <cmath>",
            '#include "dft/host_range_program.hpp"',
            "namespace generativeqc::dft::generated {",
            "namespace {",
            f'static_assert(std::string_view(kHostRangeDomain) == "{DOMAIN}");',
            *programs,
            "inline constexpr HostRangePoint kHostRangePoints[]{",
            ",\n".join(recipes),
            "};",
            "}",
            "std::span<const HostRangePoint> host_range_points() noexcept { return kHostRangePoints; }",
            "}",
            "",
        )
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if not args.output.exists() or args.output.read_text() != text:
        args.output.write_text(text)


if __name__ == "__main__":
    main()
