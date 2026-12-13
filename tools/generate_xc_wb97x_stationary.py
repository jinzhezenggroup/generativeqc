"""Generate the variational WB97X point value and f_xc directional action header."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from generativeqc_compiler.xc.host_range_point import (
    DOMAIN_VERSION,
    emit_wb97x_stationary_point,
)


def main() -> None:
    """Emit CUDA device WB97X stationary value/action entry points."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    text = "\n".join(
        (
            "#pragma once",
            "#include <cmath>",
            '#include "dft/host_range_program.hpp"',
            "namespace generativeqc::dft::generated {",
            f"static_assert(kHostRangeDomainVersion == 0x{DOMAIN_VERSION:x}U);",
            *(
                emit_wb97x_stationary_point(
                    with_action=action, qualifier="__device__ inline"
                )
                for action in (False, True)
            ),
            "}  // namespace generativeqc::dft::generated",
            "",
        )
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if not args.output.exists() or args.output.read_text() != text:
        args.output.write_text(text)


if __name__ == "__main__":
    main()
