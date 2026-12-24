"""Generate native CUDA GQC-Rxn-3c semilocal E/vxc from shared Graph lowering."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "python"), str(ROOT)]

from generativeqc_compiler.xc.gqc_rxn3c import (
    DENSITY_THRESHOLD,
    SIGMA_THRESHOLD,
    TAU_THRESHOLD,
)
from generativeqc_compiler.xc.gqc_rxn3c_stationary import (
    emit_gqc_rxn3c_fast_polarized,
)


def emit_gqc_rxn3c_device() -> str:
    """Emit the fast spin-decomposed, zero-pow GQC-Rxn-3c CUDA device point evaluator."""
    body = emit_gqc_rxn3c_fast_polarized(
        value_type="GqcRxn3cDeviceValue",
        function_name="gqc_rxn3c_device",
        identity_constant="kGqcRxn3cDeviceExpressionIdentity",
        function_qualifier="__device__ inline",
        helper_prefix="gqc_rxn3c_dev",
        declarations=(
            f"inline constexpr double kGqcRxn3cDeviceDensityThreshold = {DENSITY_THRESHOLD.hex()};",
            f"inline constexpr double kGqcRxn3cDeviceSigmaThreshold = {SIGMA_THRESHOLD.hex()};",
            f"inline constexpr double kGqcRxn3cDeviceTauThreshold = {TAU_THRESHOLD.hex()};",
        ),
        emit_equal_spin_entrypoint=True,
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
