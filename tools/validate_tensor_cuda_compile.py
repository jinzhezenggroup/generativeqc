"""Compile the generated TensorIR ordinary/resident static-data ABI without a GPU."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import generativeqc_compiler  # noqa: F401
from generative_compiler.common.cuda_adapter import CudaCompilerAdapter
from generative_compiler.common.cuda_target import cuda_target_info
from generative_compiler.tensor import (
    Index,
    IndexSpace,
    Program,
    TensorSpec,
    constant,
    einsum,
    input_tensor,
    multiply,
    reduce_sum,
    scatter_add,
)
from generative_compiler.tensor.cuda_execute import compile_cuda
from generative_compiler.tensor.cuda_plan import TensorSchedule, plan_cuda
from generative_compiler.tensor.cuda_resident import compile_resident

from tools.tensor_reduction_qualification import qualification_reduction_plan


def _program() -> Program:
    source_space = IndexSpace("compile_source", "batch", 5)
    target_space = IndexSpace("compile_target", "batch", 3)
    source = Index("s", source_space)
    target = Index("t", target_space)
    values = input_tensor(
        "values",
        TensorSpec((source,), dtype="float64", role="input", differentiable=True),
    )
    weights = constant(
        ("1.25", "-0.5", "2.0", "0.75", "-1.5"),
        TensorSpec((source,), dtype="float64", role="constant"),
    )
    weighted = multiply(values, weights)
    reduced = scatter_add(weighted, 0, (0, 0, 1, 2, 2), target)
    return Program({"result": reduced})


def _rank2_program() -> Program:
    ao_space = IndexSpace("compile_ao", "ao", 7)
    mo_space = IndexSpace("compile_mo", "orbital", 7)
    coefficients = input_tensor(
        "rank2_coefficients",
        TensorSpec(
            (Index("mu", ao_space), Index("p", mo_space)),
            dtype="float64",
            role="input",
        ),
    )
    hcore = input_tensor(
        "rank2_hcore",
        TensorSpec(
            (Index("mu_h", ao_space), Index("nu", ao_space)),
            dtype="float64",
            role="input",
        ),
    )
    return Program(
        {"rank2_hcore_mo": einsum("mp,mn,nq->pq", coefficients, hcore, coefficients)}
    )


def _reduction_program() -> Program:
    row_space = IndexSpace("compile_reduction_row", "batch", 65)
    inner_space = IndexSpace("compile_reduction_inner", "batch", 129)
    row = Index("i", row_space)
    inner = Index("k", inner_space)
    values = input_tensor(
        "reduction_values",
        TensorSpec((row, inner), dtype="float64", role="input"),
    )
    return Program({"reduced": reduce_sum(values, (1,))})


def _streamed_einsum_program() -> Program:
    lane_space = IndexSpace("compile_stream_lane", "batch", 7)
    inner_space = IndexSpace("compile_stream_inner", "batch", 64)
    lane = Index("q", lane_space)
    inner = Index("k", inner_space)
    a = input_tensor(
        "streamed_einsum_a",
        TensorSpec((lane, inner), dtype="float64", role="input"),
    )
    b = input_tensor(
        "streamed_einsum_b",
        TensorSpec((lane, inner), dtype="float64", role="input"),
    )
    virtual = multiply(a, b)
    reduced = einsum("qk,qk->q", virtual, b)
    return Program({"result": reduce_sum(reduced, (0,))})


def _check_source(path: Path) -> None:
    source = path.read_text()
    if "tensor_static_initialize" not in source:
        raise RuntimeError("external TensorIR source lacks static-data ABI")
    if (
        "static const double constant_" in source
        or "static const I index_data_" in source
    ):
        raise RuntimeError(
            "external TensorIR source still embeds static payload literals"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nvcc", required=True, type=Path)
    parser.add_argument("--architecture", default="sm_120")
    parser.add_argument("--cache", required=True, type=Path)
    args = parser.parse_args()

    compiler = CudaCompilerAdapter(args.nvcc, cuda_target_info(args.architecture))
    plan = plan_cuda(_program(), compiler.target)
    ordinary = compile_cuda(plan, compiler, args.cache / "ordinary")
    resident = compile_resident(plan, compiler, args.cache / "resident")

    rank2_plan = plan_cuda(_rank2_program(), compiler.target)
    rank2_gemms = [step for step in rank2_plan.steps if step.gemm != "none"]
    if len(rank2_gemms) != 2:
        raise RuntimeError(
            "rank-2 CUDA reassociation did not produce exactly two GEMMs"
        )
    rank2 = compile_cuda(rank2_plan, compiler, args.cache / "rank2-reassociated")
    rank2_source = (rank2.library.parent / "program.cu").read_text()
    if rank2_source.count("gemm(ctx,") != 2:
        raise RuntimeError(
            "rank-2 CUDA source does not contain exactly two GEMM launches"
        )

    reduction = _reduction_program()
    generated_reduction_plan = plan_cuda(
        reduction,
        compiler.target,
        schedule=TensorSchedule(stream_reductions=True),
    )
    cub_reduction_plan = qualification_reduction_plan(
        generated_reduction_plan, compiler=compiler
    )
    generated_reduction = compile_cuda(
        generated_reduction_plan,
        compiler,
        args.cache / "reduction-generated",
    )
    cub_reduction = compile_cuda(
        cub_reduction_plan,
        compiler,
        args.cache / "reduction-cub",
    )

    streamed_einsum_plan = plan_cuda(
        _streamed_einsum_program(),
        compiler.target,
        schedule=TensorSchedule(
            stream_reductions=True,
            streamed_gemm_reduction=True,
        ),
        reassociate_contractions=False,
    )
    streamed_einsum = compile_cuda(
        streamed_einsum_plan,
        compiler,
        args.cache / "streamed-einsum-generated",
    )
    streamed_einsum_source = (streamed_einsum.library.parent / "program.cu").read_text()
    if (
        "for (I r = threadIdx.x; r < 64LL; r += blockDim.x)"
        not in streamed_einsum_source
    ):
        raise RuntimeError(
            "streamed einsum source lacks block-parallel reduction lowering"
        )
    if "gemm(ctx," in streamed_einsum_source:
        raise RuntimeError("streamed einsum unexpectedly retained GEMM lowering")

    if plan.static_data_bytes <= 0 or plan.host_bytes < plan.static_data_bytes:
        raise RuntimeError("TensorIR static-data resource accounting is incomplete")
    for artifact, filename in (
        (ordinary, "program.cu"),
        (resident, "resident.cu"),
    ):
        static_path = artifact.library.parent / "static.bin"
        if not static_path.is_file():
            raise RuntimeError("compiled TensorIR artifact lacks static.bin")
        if static_path.stat().st_size != artifact.metadata.get("static_data_bytes"):
            raise RuntimeError("compiled TensorIR static-data size mismatch")
        _check_source(artifact.library.parent / filename)

    generated_source = (generated_reduction.library.parent / "program.cu").read_text()
    cub_source = (cub_reduction.library.parent / "program.cu").read_text()
    if "#include <cub/block/block_reduce.cuh>" in generated_source:
        raise RuntimeError("generated reduction unexpectedly depends on CUB")
    if (
        "#include <cub/block/block_reduce.cuh>" not in cub_source
        or "cub::BlockReduce<" not in cub_source
    ):
        raise RuntimeError("CUB reduction source lacks BlockReduce lowering")
    if not cub_reduction.metadata["resources"]:
        raise RuntimeError("CUB reduction compile lacks PTXAS resource evidence")

    print(
        json.dumps(
            {
                "plan": plan.identity,
                "static_data_bytes": plan.static_data_bytes,
                "ordinary_source_bytes": ordinary.metadata["generated_source_bytes"],
                "ordinary_compile_seconds": ordinary.metadata["compile_seconds"],
                "resident_compile_seconds": resident.metadata["compile_seconds"],
                "rank2_plan": rank2_plan.identity,
                "rank2_source_bytes": rank2.metadata["generated_source_bytes"],
                "rank2_compile_seconds": rank2.metadata["compile_seconds"],
                "rank2_resources": rank2.metadata["resources"],
                "generated_reduction_plan": generated_reduction_plan.identity,
                "generated_reduction_source_bytes": generated_reduction.metadata[
                    "generated_source_bytes"
                ],
                "generated_reduction_compile_seconds": generated_reduction.metadata[
                    "compile_seconds"
                ],
                "generated_reduction_resources": generated_reduction.metadata[
                    "resources"
                ],
                "cub_reduction_plan": cub_reduction_plan.identity,
                "cub_reduction_source_bytes": cub_reduction.metadata[
                    "generated_source_bytes"
                ],
                "cub_reduction_compile_seconds": cub_reduction.metadata[
                    "compile_seconds"
                ],
                "cub_reduction_resources": cub_reduction.metadata["resources"],
                "streamed_einsum_plan": streamed_einsum_plan.identity,
                "streamed_einsum_source_bytes": streamed_einsum.metadata[
                    "generated_source_bytes"
                ],
                "streamed_einsum_compile_seconds": streamed_einsum.metadata[
                    "compile_seconds"
                ],
                "streamed_einsum_resources": streamed_einsum.metadata["resources"],
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
