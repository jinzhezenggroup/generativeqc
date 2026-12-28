"""Emit build-time compiler-owned l<=6 (through i-shell) CUDA DF & F12 integral headers.

This generator runs under ``python -S`` using only the Python standard library
and ``generativeqc_compiler.integral.df_derivatives_cuda``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path[:0] = [str(ROOT), str(ROOT / "python")]

from generativeqc_compiler.integral.df_derivatives_cuda import emit_df_derivatives_cuda


def write_if_changed(path: Path, text: str) -> None:
    """Retain object-cache reuse when generated content is unchanged."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists() or path.read_text(encoding="utf-8") != text:
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(text, encoding="utf-8")
        tmp.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--operator", choices=("coulomb", "geminal"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    source = emit_df_derivatives_cuda(
        cabs_i=True,
        maximum_orbital=6,
        fitted_geminal=(args.operator == "geminal"),
    )
    write_if_changed(args.output, source)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
