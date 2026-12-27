"""Emit canonical resident Coulomb contraction bindings without a runtime."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "python"))

import generativeqc_compiler  # noqa: F401
from generative_compiler.common.provenance import canonical_hash
from generative_compiler.tensor.metric_lowering import metric_header
from generative_compiler.tensor.vector_lowering import coulomb_header

try:
    from tools._compiler_source import resolve_compiler_source
except ModuleNotFoundError:
    from _compiler_source import (
        resolve_compiler_source,  # type: ignore[import-not-found]
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    output = parser.parse_args().output
    paths = (
        "src/tensor/cuda_vector_contraction.cpp",
        "src/tensor/cuda_vector_contraction.hpp",
        "src/tensor/native_contraction.hpp",
        "src/runtime/lowering_binding.hpp",
        "python/generativeqc_compiler/tensor/df_coulomb.py",
        "python/generativeqc_compiler/tensor/df_coulomb_metric.py",
        "python/generativeqc_compiler/tensor/metric_lowering.py",
        "python/generativeqc_compiler/tensor/contraction_update.py",
        "python/generativeqc_compiler/tensor/vector_lowering.py",
        "python/generativeqc_compiler/tensor/native_lowering.py",
        "python/generativeqc_compiler/tensor/lowering.py",
        "python/generativeqc_compiler/common/native_lowering.py",
    )
    identity = canonical_hash(
        {path: resolve_compiler_source(ROOT, path).read_text() for path in paths}
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(coulomb_header(identity) + "\n" + metric_header(identity))


if __name__ == "__main__":
    main()
