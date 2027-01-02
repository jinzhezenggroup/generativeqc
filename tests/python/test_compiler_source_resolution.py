"""Tests for external ``generative_compiler`` source resolution and codegen depfiles."""

from __future__ import annotations

from pathlib import Path

from tools import _compiler_source as cs
from tools import run_codegen

ROOT = Path(__file__).resolve().parents[2]


def test_resolve_compiler_source_follows_shims_to_real_implementations() -> None:
    """Thin tensor/*.py compatibility shims must resolve to canonical implementations."""
    cuda_plan = cs.resolve_compiler_source(
        ROOT, "python/generativeqc_compiler/tensor/cuda_plan.py"
    )
    cuda_execute = cs.resolve_compiler_source(
        ROOT, "python/generativeqc_compiler/tensor/cuda_execute.py"
    )
    ad_program = cs.resolve_compiler_source(
        ROOT, "python/generativeqc_compiler/tensor/ad_program.py"
    )

    assert "class TensorSchedule" in cuda_plan.read_text(encoding="utf-8")
    assert '"cuda-graph"' in cuda_execute.read_text(encoding="utf-8")
    assert "def linearize(" in ad_program.read_text(encoding="utf-8")


def test_resolve_compiler_source_ignores_pycache_only_local_dir(
    tmp_path: Path,
) -> None:
    """An empty local ``tensor/__pycache__`` directory must not shadow external sources."""
    (tmp_path / "python/generativeqc_compiler/tensor/__pycache__").mkdir(parents=True)
    resolved = cs.resolve_compiler_source(
        tmp_path, "python/generativeqc_compiler/tensor/cuda_plan.py"
    )
    assert resolved.is_file()
    assert "class TensorSchedule" in resolved.read_text(encoding="utf-8")


def test_iter_compiler_sources_merges_local_and_external_canonical_sources() -> None:
    """iter_compiler_sources includes both QC-owned tensor modules and external compiler files."""
    entries = dict(
        cs.iter_compiler_sources(ROOT, "python/generativeqc_compiler/tensor")
    )
    assert "python/generativeqc_compiler/tensor/scf.py" in entries
    assert "python/generativeqc_compiler/tensor/interpreter.py" in entries
    # The resolved interpreter path must be the real implementation, not a thin shim.
    interp_text = entries[
        "python/generativeqc_compiler/tensor/interpreter.py"
    ].read_text(encoding="utf-8")
    assert "def execute(" in interp_text


def test_run_codegen_tracks_loaded_external_compiler_modules() -> None:
    """run_codegen._local_python_dependencies includes loaded generative_compiler modules."""
    import generative_compiler.tensor.program  # noqa: F401

    deps = run_codegen._local_python_dependencies(ROOT)
    gc_root = run_codegen._compiler_package_root()
    assert gc_root is not None
    gc_deps = [p for p in deps if p.is_relative_to(gc_root)]
    assert gc_deps, (
        "expected loaded generative_compiler modules in codegen dependencies"
    )
