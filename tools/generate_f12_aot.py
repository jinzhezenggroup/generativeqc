"""Emit build-time dynamic-shape F12 C++/BLAS and CUDA/cuBLAS AOT headers (#3197).

This generator runs under ``python -S`` using only the Python standard library
and the repository-local ``generativeqc_compiler`` package.  Every emitted
header encodes symbolic TensorIR contractions and compiler-derived reverse-mode
adjoints lowered for arbitrary runtime orbital/auxiliary dimensions.
"""

from __future__ import annotations

import argparse
import multiprocessing
import os
import sys
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path[:0] = [str(ROOT), str(ROOT / "python")]

from generative_compiler.tensor.robust_density_fit import (
    emit_robust_df_pair_aot_cpu,
    emit_robust_df_pair_aot_cuda,
)
from generativeqc_compiler.cc.df_lambda import (
    emit_df_rccsd_core_aot_cpu,
    emit_df_rccsd_core_aot_cpu_split,
    emit_df_rccsd_core_aot_cuda,
    emit_df_rccsd_core_aot_cuda_split,
    emit_df_rccsd_virtual_tiled_aot_cuda,
)
from generativeqc_compiler.cc.f12_residual import (
    emit_ccsd_f12_pair_aot_cpu,
    emit_ccsd_f12_pair_aot_cuda,
    emit_ccsd_f12_v_tile_aot_cpu,
    emit_ccsd_f12_v_tile_aot_cuda,
)
from generativeqc_compiler.cc.f12_triples_aot import (
    emit_rhf_triples_aot_cpu,
    emit_rhf_triples_aot_cuda,
    emit_uhf_triples_aab_aot_cpu,
    emit_uhf_triples_aab_aot_cuda,
    emit_uhf_triples_ss_aot_cpu,
    emit_uhf_triples_ss_aot_cuda,
)
from generativeqc_compiler.cc.smooth_local_f12 import (
    emit_smooth_local_f12_aot_cpu,
    emit_smooth_local_f12_aot_cuda,
)
from generativeqc_compiler.cc.smooth_local_f12_uhf import (
    emit_smooth_local_f12_uhf_aot_cpu,
    emit_smooth_local_f12_uhf_aot_cuda,
)
from generativeqc_compiler.cc.smooth_local_triples import (
    emit_smooth_local_triples_aot_cpu,
    emit_smooth_local_triples_aot_cuda,
)
from generativeqc_compiler.cc.smooth_pno import (
    emit_smooth_pno_aot_cpu,
    emit_smooth_pno_aot_cuda,
)
from generativeqc_compiler.cc.smooth_sparse_cc import (
    emit_smooth_sparse_cc_aot_cpu,
    emit_smooth_sparse_cc_aot_cuda,
)
from generativeqc_compiler.cc.smooth_spatial import (
    emit_smooth_spatial_aot_cpu,
    emit_smooth_spatial_aot_cuda,
)
from generativeqc_compiler.cc.smooth_uhf_pno import (
    emit_smooth_uhf_pno_aot_cpu,
    emit_smooth_uhf_pno_aot_cuda,
)
from generativeqc_compiler.cc.tf12_kohn import (
    emit_kohn_tf12_aot_cpu,
    emit_kohn_tf12_aot_cuda,
)
from generativeqc_compiler.cc.tplus import emit_tplus_aot_cpu, emit_tplus_aot_cuda
from generativeqc_compiler.cc.uccsd_df_core import (
    emit_df_uccsd_core_aot_cpu,
    emit_df_uccsd_core_aot_cpu_split,
    emit_df_uccsd_core_aot_cuda,
    emit_df_uccsd_core_aot_cuda_split,
)
from generativeqc_compiler.cc.uccsd_df_virtual_ladder import (
    emit_uccsd_df_virtual_ladder_aot_cpu,
    emit_uccsd_df_virtual_ladder_aot_cuda,
)
from generativeqc_compiler.cc.uccsd_f12_residual import (
    emit_uccsd_f12_ab_aot_cpu,
    emit_uccsd_f12_ab_aot_cuda,
    emit_uccsd_f12_ss_aot_cpu,
    emit_uccsd_f12_ss_aot_cuda,
)
from generativeqc_compiler.method.f12_focal_extrapolation import (
    emit_focal_linear_combine_aot_cpu,
    emit_focal_linear_combine_aot_cuda,
)
from generativeqc_compiler.mp2.f12_cabs_singles import (
    emit_cabs_singles_aot_cpu,
    emit_cabs_singles_aot_cuda,
)
from generativeqc_compiler.mp2.f12_density_fitting import (
    emit_coulomb_fit_response_aot_cpu,
    emit_coulomb_fit_response_aot_cuda,
)
from generativeqc_compiler.mp2.f12_molecular_pair import (
    emit_molecular_pair_aot_cpu,
    emit_molecular_pair_aot_cpu_split,
    emit_molecular_pair_aot_cuda,
    emit_molecular_pair_aot_cuda_split,
)
from generativeqc_compiler.mp2.f12_opposite_spin import (
    emit_opposite_spin_pair_aot_cpu,
    emit_opposite_spin_pair_aot_cpu_split,
    emit_opposite_spin_pair_aot_cuda,
    emit_opposite_spin_pair_aot_cuda_split,
)
from generativeqc_compiler.mp2.f12_unrestricted import (
    emit_same_spin_pair_aot_cpu,
    emit_same_spin_pair_aot_cpu_split,
    emit_same_spin_pair_aot_cuda,
    emit_same_spin_pair_aot_cuda_split,
)
from generativeqc_compiler.mp2.ordinary_df_factors import (
    emit_ordinary_df_factors_aot_cpu,
    emit_ordinary_df_factors_aot_cuda,
)
from generativeqc_compiler.mp2.unrestricted_df_response import (
    emit_df_ump2_opp_spin_aot_cpu,
    emit_df_ump2_opp_spin_aot_cuda,
    emit_df_ump2_same_spin_aot_cpu,
    emit_df_ump2_same_spin_aot_cuda,
)

HeaderSpec = tuple[str, Callable[[], str]]
SplitSpec = tuple[str, str, int, Callable[[], tuple[str, tuple[str, ...]]]]


def _emit_same_spin_pair_cpu() -> str:
    return emit_same_spin_pair_aot_cpu(with_df=True)


def _emit_opposite_spin_pair_cpu() -> str:
    return emit_opposite_spin_pair_aot_cpu(with_df=True)


def _emit_same_spin_pair_cuda() -> str:
    return emit_same_spin_pair_aot_cuda(with_df=True)


def _emit_opposite_spin_pair_cuda() -> str:
    return emit_opposite_spin_pair_aot_cuda(with_df=True)


def _emit_df_uccsd_core_cpu_split() -> tuple[str, tuple[str, ...]]:
    return emit_df_uccsd_core_aot_cpu_split(
        header_include="f12/generated_f12_df_uccsd_core_cpu.hpp", shard_count=4
    )


def _emit_df_uccsd_core_cuda_split() -> tuple[str, tuple[str, ...]]:
    return emit_df_uccsd_core_aot_cuda_split(
        header_include="f12/generated_f12_df_uccsd_core_cuda.cuh", shard_count=5
    )


def _emit_df_rccsd_core_cpu_split() -> tuple[str, tuple[str, ...]]:
    return emit_df_rccsd_core_aot_cpu_split(
        header_include="f12/generated_f12_df_rccsd_core_cpu.hpp", shard_count=3
    )


def _emit_df_rccsd_core_cuda_split() -> tuple[str, tuple[str, ...]]:
    return emit_df_rccsd_core_aot_cuda_split(
        header_include="f12/generated_f12_df_rccsd_core_cuda.cuh", shard_count=3
    )


def _emit_mp2_molecular_pair_cpu_split() -> tuple[str, tuple[str, ...]]:
    return emit_molecular_pair_aot_cpu_split(
        header_include="f12/generated_f12_mp2_molecular_pair_cpu.hpp", shard_count=2
    )


def _emit_mp2_molecular_pair_cuda_split() -> tuple[str, tuple[str, ...]]:
    return emit_molecular_pair_aot_cuda_split(
        header_include="f12/generated_f12_mp2_molecular_pair_cuda.cuh", shard_count=2
    )


def _emit_mp2_same_spin_cpu_split() -> tuple[str, tuple[str, ...]]:
    return emit_same_spin_pair_aot_cpu_split(
        header_include="f12/generated_f12_mp2_same_spin_cpu.hpp",
        shard_count=2,
        with_df=True,
    )


def _emit_mp2_same_spin_cuda_split() -> tuple[str, tuple[str, ...]]:
    return emit_same_spin_pair_aot_cuda_split(
        header_include="f12/generated_f12_mp2_same_spin_cuda.cuh",
        shard_count=2,
        with_df=True,
    )


def _emit_mp2_opp_spin_cpu_split() -> tuple[str, tuple[str, ...]]:
    return emit_opposite_spin_pair_aot_cpu_split(
        header_include="f12/generated_f12_mp2_opp_spin_cpu.hpp",
        shard_count=1,
        with_df=True,
    )


def _emit_mp2_opp_spin_cuda_split() -> tuple[str, tuple[str, ...]]:
    return emit_opposite_spin_pair_aot_cuda_split(
        header_include="f12/generated_f12_mp2_opp_spin_cuda.cuh",
        shard_count=1,
        with_df=True,
    )


def _emit_tplus_cuda() -> str:
    return emit_tplus_aot_cuda(namespace="generativeqc::cc::tplus_cuda_aot")


CPU_HEADERS: tuple[HeaderSpec, ...] = (
    ("generated_f12_cabs_singles_cpu.hpp", emit_cabs_singles_aot_cpu),
    ("generated_f12_coulomb_fit_cpu.hpp", emit_coulomb_fit_response_aot_cpu),
    ("generated_f12_robust_df_pair_cpu.hpp", emit_robust_df_pair_aot_cpu),
    ("generated_f12_mp2_molecular_pair_cpu.hpp", emit_molecular_pair_aot_cpu),
    ("generated_f12_mp2_same_spin_cpu.hpp", _emit_same_spin_pair_cpu),
    ("generated_f12_mp2_opp_spin_cpu.hpp", _emit_opposite_spin_pair_cpu),
    ("generated_f12_ccsd_v_tile_cpu.hpp", emit_ccsd_f12_v_tile_aot_cpu),
    ("generated_f12_ccsd_pair_cpu.hpp", emit_ccsd_f12_pair_aot_cpu),
    ("generated_f12_df_rccsd_core_cpu.hpp", emit_df_rccsd_core_aot_cpu),
    ("generated_f12_df_uccsd_core_cpu.hpp", emit_df_uccsd_core_aot_cpu),
    ("generated_f12_ucc_f12_ss_cpu.hpp", emit_uccsd_f12_ss_aot_cpu),
    ("generated_f12_ucc_f12_ab_cpu.hpp", emit_uccsd_f12_ab_aot_cpu),
    ("generated_f12_ucc_df_ladder_cpu.hpp", emit_uccsd_df_virtual_ladder_aot_cpu),
    ("generated_f12_tplus_cpu.hpp", emit_tplus_aot_cpu),
    ("generated_f12_tf12_kohn_cpu.hpp", emit_kohn_tf12_aot_cpu),
    ("generated_f12_rhf_triples_cpu.hpp", emit_rhf_triples_aot_cpu),
    ("generated_f12_uhf_triples_ss_cpu.hpp", emit_uhf_triples_ss_aot_cpu),
    ("generated_f12_uhf_triples_aab_cpu.hpp", emit_uhf_triples_aab_aot_cpu),
    ("generated_f12_ordinary_df_factors_cpu.hpp", emit_ordinary_df_factors_aot_cpu),
    ("generated_f12_df_ump2_same_cpu.hpp", emit_df_ump2_same_spin_aot_cpu),
    ("generated_f12_df_ump2_opp_cpu.hpp", emit_df_ump2_opp_spin_aot_cpu),
    ("generated_f12_focal_combine_cpu.hpp", emit_focal_linear_combine_aot_cpu),
    ("generated_smooth_pno_cpu.hpp", emit_smooth_pno_aot_cpu),
    ("generated_smooth_local_f12_cpu.hpp", emit_smooth_local_f12_aot_cpu),
    ("generated_smooth_local_f12_uhf_cpu.hpp", emit_smooth_local_f12_uhf_aot_cpu),
    ("generated_smooth_sparse_cc_cpu.hpp", emit_smooth_sparse_cc_aot_cpu),
    ("generated_smooth_spatial_cpu.hpp", emit_smooth_spatial_aot_cpu),
    ("generated_smooth_local_triples_cpu.hpp", emit_smooth_local_triples_aot_cpu),
    ("generated_smooth_uhf_pno_cpu.hpp", emit_smooth_uhf_pno_aot_cpu),
)

CUDA_HEADERS: tuple[HeaderSpec, ...] = (
    ("generated_f12_cabs_singles_cuda.cuh", emit_cabs_singles_aot_cuda),
    ("generated_f12_coulomb_fit_cuda.cuh", emit_coulomb_fit_response_aot_cuda),
    ("generated_f12_robust_df_pair_cuda.cuh", emit_robust_df_pair_aot_cuda),
    ("generated_f12_mp2_molecular_pair_cuda.cuh", emit_molecular_pair_aot_cuda),
    ("generated_f12_mp2_same_spin_cuda.cuh", _emit_same_spin_pair_cuda),
    ("generated_f12_mp2_opp_spin_cuda.cuh", _emit_opposite_spin_pair_cuda),
    ("generated_f12_ccsd_v_tile_cuda.cuh", emit_ccsd_f12_v_tile_aot_cuda),
    ("generated_f12_ccsd_pair_cuda.cuh", emit_ccsd_f12_pair_aot_cuda),
    ("generated_f12_df_rccsd_core_cuda.cuh", emit_df_rccsd_core_aot_cuda),
    ("generated_f12_df_rccsd_tiled_cuda.cuh", emit_df_rccsd_virtual_tiled_aot_cuda),
    ("generated_f12_df_uccsd_core_cuda.cuh", emit_df_uccsd_core_aot_cuda),
    ("generated_f12_ucc_f12_ss_cuda.cuh", emit_uccsd_f12_ss_aot_cuda),
    ("generated_f12_ucc_f12_ab_cuda.cuh", emit_uccsd_f12_ab_aot_cuda),
    ("generated_f12_ucc_df_ladder_cuda.cuh", emit_uccsd_df_virtual_ladder_aot_cuda),
    ("generated_f12_tplus_cuda.cuh", _emit_tplus_cuda),
    ("generated_f12_tf12_kohn_cuda.cuh", emit_kohn_tf12_aot_cuda),
    ("generated_f12_rhf_triples_cuda.cuh", emit_rhf_triples_aot_cuda),
    ("generated_f12_uhf_triples_ss_cuda.cuh", emit_uhf_triples_ss_aot_cuda),
    ("generated_f12_uhf_triples_aab_cuda.cuh", emit_uhf_triples_aab_aot_cuda),
    ("generated_f12_ordinary_df_factors_cuda.cuh", emit_ordinary_df_factors_aot_cuda),
    ("generated_f12_df_ump2_same_cuda.cuh", emit_df_ump2_same_spin_aot_cuda),
    ("generated_f12_df_ump2_opp_cuda.cuh", emit_df_ump2_opp_spin_aot_cuda),
    ("generated_f12_focal_combine_cuda.cuh", emit_focal_linear_combine_aot_cuda),
    ("generated_smooth_pno_cuda.cuh", emit_smooth_pno_aot_cuda),
    ("generated_smooth_local_f12_cuda.cuh", emit_smooth_local_f12_aot_cuda),
    ("generated_smooth_local_f12_uhf_cuda.cuh", emit_smooth_local_f12_uhf_aot_cuda),
    ("generated_smooth_sparse_cc_cuda.cuh", emit_smooth_sparse_cc_aot_cuda),
    ("generated_smooth_spatial_cuda.cuh", emit_smooth_spatial_aot_cuda),
    ("generated_smooth_local_triples_cuda.cuh", emit_smooth_local_triples_aot_cuda),
    ("generated_smooth_uhf_pno_cuda.cuh", emit_smooth_uhf_pno_aot_cuda),
)


# Largest F12 AOT families (~70% of total emitted lines): emit compact
# declaration headers plus parallel compiled `.cpp`/`.cu` shards in `--sharded`
# mode to break single-TU compile bottlenecks and eliminate redundant inline
# compilation across multiple callers.
SHARDED_CPU_SPECS: dict[str, SplitSpec] = {
    "generated_f12_df_uccsd_core_cpu.hpp": (
        "generated_f12_df_uccsd_core_cpu",
        ".cpp",
        4,
        _emit_df_uccsd_core_cpu_split,
    ),
    "generated_f12_df_rccsd_core_cpu.hpp": (
        "generated_f12_df_rccsd_core_cpu",
        ".cpp",
        3,
        _emit_df_rccsd_core_cpu_split,
    ),
    "generated_f12_mp2_molecular_pair_cpu.hpp": (
        "generated_f12_mp2_molecular_pair_cpu",
        ".cpp",
        2,
        _emit_mp2_molecular_pair_cpu_split,
    ),
    "generated_f12_mp2_same_spin_cpu.hpp": (
        "generated_f12_mp2_same_spin_cpu",
        ".cpp",
        2,
        _emit_mp2_same_spin_cpu_split,
    ),
    "generated_f12_mp2_opp_spin_cpu.hpp": (
        "generated_f12_mp2_opp_spin_cpu",
        ".cpp",
        1,
        _emit_mp2_opp_spin_cpu_split,
    ),
}

SHARDED_CUDA_SPECS: dict[str, SplitSpec] = {
    "generated_f12_df_uccsd_core_cuda.cuh": (
        "generated_f12_df_uccsd_core_cuda",
        ".cu",
        5,
        _emit_df_uccsd_core_cuda_split,
    ),
    "generated_f12_df_rccsd_core_cuda.cuh": (
        "generated_f12_df_rccsd_core_cuda",
        ".cu",
        3,
        _emit_df_rccsd_core_cuda_split,
    ),
    "generated_f12_mp2_molecular_pair_cuda.cuh": (
        "generated_f12_mp2_molecular_pair_cuda",
        ".cu",
        2,
        _emit_mp2_molecular_pair_cuda_split,
    ),
    "generated_f12_mp2_same_spin_cuda.cuh": (
        "generated_f12_mp2_same_spin_cuda",
        ".cu",
        2,
        _emit_mp2_same_spin_cuda_split,
    ),
    "generated_f12_mp2_opp_spin_cuda.cuh": (
        "generated_f12_mp2_opp_spin_cuda",
        ".cu",
        1,
        _emit_mp2_opp_spin_cuda_split,
    ),
}

_ALL_SPECS_BY_NAME: dict[str, Callable[[], str]] = {
    name: emitter for name, emitter in (*CPU_HEADERS, *CUDA_HEADERS)
}
_ALL_SPLIT_SPECS_BY_NAME: dict[str, SplitSpec] = {
    **SHARDED_CPU_SPECS,
    **SHARDED_CUDA_SPECS,
}


def _emit_f12_item_worker(task: tuple[str, bool]) -> tuple[tuple[str, str], ...]:
    """Top-level picklable worker for parallel F12 AOT header/shard emission."""
    filename, sharded = task
    if sharded and filename in _ALL_SPLIT_SPECS_BY_NAME:
        stem, ext, shard_count, split_emitter = _ALL_SPLIT_SPECS_BY_NAME[filename]
        header_text, shard_texts = split_emitter()
        if len(shard_texts) != shard_count:
            raise ValueError(
                f"{filename}: expected {shard_count} shards, got {len(shard_texts)}"
            )
        outputs: list[tuple[str, str]] = [(filename, header_text)]
        for idx, shard_text in enumerate(shard_texts):
            outputs.append((f"{stem}_part{idx}{ext}", shard_text))
        return tuple(outputs)
    return ((filename, _ALL_SPECS_BY_NAME[filename]()),)


def _f12_worker_count(task_count: int) -> int:
    if task_count <= 1:
        return 1
    override = os.environ.get("GENERATIVEQC_CODEGEN_WORKERS")
    if override is not None:
        try:
            requested = int(override)
        except ValueError:
            requested = 1
        return max(1, min(requested, task_count))
    return max(1, min(os.cpu_count() or 1, 16, task_count))


def _write_if_changed(path: Path, text: str) -> bool:
    """Write text atomically only when the destination differs, preserving mtime."""

    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.read_text(encoding="utf-8") == text:
        return False
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)
    return True


def generate_f12_headers(
    output_dir: Path, backend: str, *, sharded: bool = False
) -> list[Path]:
    """Emit all build-time F12 AOT headers (and optional compiled shards) for ``cpu``, ``cuda``, or ``all``."""

    specs: list[HeaderSpec] = []
    if backend in ("cpu", "all"):
        specs.extend(CPU_HEADERS)
    if backend in ("cuda", "all"):
        specs.extend(CUDA_HEADERS)
    if not specs:
        raise ValueError(f"unsupported backend {backend!r}; expected cpu, cuda, or all")

    # Emit the first spec in-process so parent sys.modules captures any
    # transitive imports before spawning workers for the remaining headers.
    first_name, _ = specs[0]
    first_outputs = _emit_f12_item_worker((first_name, sharded))
    rest_tasks = [(name, sharded) for name, _ in specs[1:]]
    workers = _f12_worker_count(len(rest_tasks))
    if workers > 1 and all(name in _ALL_SPECS_BY_NAME for name, _ in rest_tasks):
        try:
            start_method = (
                "forkserver"
                if "forkserver" in multiprocessing.get_all_start_methods()
                else "spawn"
            )
            mp_ctx = multiprocessing.get_context(start_method)
            with ProcessPoolExecutor(max_workers=workers, mp_context=mp_ctx) as pool:
                rest_outputs = list(pool.map(_emit_f12_item_worker, rest_tasks))
        except (OSError, PermissionError):
            rest_outputs = [_emit_f12_item_worker(task) for task in rest_tasks]
    else:
        rest_outputs = [_emit_f12_item_worker(task) for task in rest_tasks]

    written: list[Path] = []
    for bundle in (first_outputs, *rest_outputs):
        for filename, text in bundle:
            destination = output_dir / filename
            _write_if_changed(destination, text)
            written.append(destination)
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory where generated F12 AOT headers are written.",
    )
    parser.add_argument(
        "--backend",
        choices=("cpu", "cuda", "all"),
        required=True,
        help="Backend header family to generate.",
    )
    parser.add_argument(
        "--sharded",
        action="store_true",
        help="Emit compact declaration headers plus parallel compiled .cpp/.cu shards for the largest F12 AOT families.",
    )
    args = parser.parse_args()
    generate_f12_headers(args.output_dir, args.backend, sharded=args.sharded)


if __name__ == "__main__":
    main()
