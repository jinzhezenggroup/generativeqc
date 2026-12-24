# Copyright (C) 2026 GenerativeQC contributors
# SPDX-License-Identifier: MPL-2.0
"""Generate the CUDA stationary value and f_xc directional action header for GQC-Rxn-3c."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "python"), str(ROOT)]

from generativeqc_compiler.xc.gqc_rxn3c_stationary import (
    emit_gqc_rxn3c_stationary_header,
)


def main() -> None:
    """Emit CUDA device GQC-Rxn-3c stationary value/action entry points."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    text = emit_gqc_rxn3c_stationary_header(qualifier="__device__ inline")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if not args.output.exists() or args.output.read_text() != text:
        args.output.write_text(text)


if __name__ == "__main__":
    main()
