"""Generate native CUDA GQC-Rxn-3c semilocal E/vxc from shared Graph lowering."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "python"), str(ROOT)]

from generativeqc_compiler.method.spec import SemilocalXCPrimitive, resolve_method
from generativeqc_compiler.xc.gqc_rxn3c import (
    DENSITY_THRESHOLD,
    SIGMA_THRESHOLD,
    TAU_THRESHOLD,
)
from generativeqc_compiler.xc.semilocal_codegen import emit_polarized_semilocal


def emit_gqc_rxn3c_device() -> str:
    """Emit the exact rational GQC-Rxn-3c CUDA device point evaluator."""
    method = resolve_method("GQC-RXN-3C", spin="polarized")
    semilocal = next(
        primitive.functional
        for primitive in method.primitives
        if isinstance(primitive, SemilocalXCPrimitive)
    )
    body = emit_polarized_semilocal(
        semilocal,
        value_type="GqcRxn3cDeviceValue",
        function_name="gqc_rxn3c_device",
        identity_constant="kGqcRxn3cDeviceExpressionIdentity",
        production=True,
        function_qualifier="__device__ inline",
        declarations=(
            f"inline constexpr double kGqcRxn3cDeviceDensityThreshold = {DENSITY_THRESHOLD.hex()};",
            f"inline constexpr double kGqcRxn3cDeviceSigmaThreshold = {SIGMA_THRESHOLD.hex()};",
            f"inline constexpr double kGqcRxn3cDeviceTauThreshold = {TAU_THRESHOLD.hex()};",
        ),
    )
    return "\n".join(
        [
            "// Generated from exact rational GQC-Rxn-3c semilocal Graph.",
            "#pragma once",
            "#include <cmath>",
            "namespace generativeqc::dft::generated {",
            body.rstrip("\n"),
            "}  // namespace generativeqc::dft::generated",
            "",
        ]
    )


def write_if_changed(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists() or path.read_text() != text:
        path.write_text(text)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    write_if_changed(args.output, emit_gqc_rxn3c_device())


if __name__ == "__main__":
    main()
