"""Unrestricted same-spin triplet MP2-F12/3C(FIX) and UHF extended DF-Fock AOT (#3200)."""

from __future__ import annotations

from fractions import Fraction

from generative_compiler.tensor.ad_program import transpose_program
from generative_compiler.tensor.ir import (
    Node,
    add,
    einsum,
    input_tensor,
    multiply,
    slice_tensor,
    transpose,
)
from generative_compiler.tensor.program import Program
from generative_compiler.tensor.runtime_aot import (
    RuntimeAotFunction,
    emit_runtime_aot_cpu,
    emit_runtime_aot_cpu_split,
    emit_runtime_aot_cuda,
    emit_runtime_aot_cuda_split,
    prepare_runtime_program,
)
from generative_compiler.tensor.types import Index, IndexSpace, TensorSpec

from .f12_molecular_pair import (
    PAIR_REP_AUX,
    PAIR_REP_CABS,
    PAIR_REP_OCC,
    PAIR_REP_VIR,
    molecular_pair_shape_spec,
    projected_f12_pair,
)


def _field(name: str, *axes: Index) -> Node:
    return input_tensor(name, TensorSpec(axes, role="input", differentiable=True))


def unrestricted_extended_df_fock(
    nalpha: int, nbeta: int, orbitals: int, auxiliaries: int
) -> Program:
    """Form both UHF Fock matrices in their separate orthonormal OBS+CABS frames."""
    if (
        any(type(n) is not int for n in (nalpha, nbeta, orbitals, auxiliaries))
        or min(nalpha, nbeta) < 0
        or nalpha + nbeta < 1
        or max(nalpha, nbeta) >= orbitals
        or auxiliaries < 1
    ):
        raise ValueError("Need occupied electrons, nonempty virtual and fitting spaces")
    a = Index("a", IndexSpace("f12_fitting", "auxiliary", auxiliaries))
    traces = []
    fields = {}
    for spin, occupied in (("alpha", nalpha), ("beta", nbeta)):
        frame = IndexSpace("extended_" + spin, "orbital", orbitals, spin=spin)
        p, q = Index("p", frame), Index("q", frame)
        hcore = _field("hcore_" + spin, p, q)
        raw = _field("raw_coulomb_" + spin, a, p, q)
        if occupied:
            fit = _field("fit_" + spin, a, Index("i", frame, 0, occupied), q)
            occ_fit = slice_tensor(
                fit, ((0, auxiliaries), (0, occupied), (0, occupied))
            )
            traces.append(einsum("aii->a", occ_fit))
            occ_raw = slice_tensor(
                raw, ((0, auxiliaries), (0, occupied), (0, orbitals))
            )
            exchange = einsum("aip,aiq->pq", fit, occ_raw)
        else:
            exchange = add(hcore, coefficients=(0,))
        fields[spin] = (hcore, raw, exchange)

    charge = add(*traces)
    outputs = {}
    for spin, (hcore, raw, exchange) in fields.items():
        coulomb = einsum("apq,a->pq", raw, charge)
        outputs["fock_" + spin] = add(hcore, coulomb, exchange, coefficients=(1, 1, -1))
        outputs["exchange_" + spin] = exchange
    return Program(
        outputs,
        provenance={"method": "UHF occupied-fit extended DF Fock", "units": "Hartree"},
    )


def projected_same_spin_f12_pair(
    occupied: int,
    virtuals: int,
    cabs: int,
    *,
    auxiliaries: int | None = None,
    prefactored_metric: bool = False,
) -> Program:
    """Energy correction for one unordered pair of distinct like-spin occupied orbitals."""
    if type(occupied) is not int or occupied < 2:
        raise ValueError("A same-spin electron pair needs two occupied orbitals")
    terms = projected_f12_pair(
        occupied,
        virtuals,
        cabs,
        diagonal=False,
        auxiliaries=auxiliaries,
        prefactored_metric=prefactored_metric,
    ).outputs

    def difference(name: str) -> Node:
        return add(
            terms[name + "_direct"], terms[name + "_exchange"], coefficients=(1, -1)
        )

    coulomb = terms["g"]
    antisym_g = add(coulomb, transpose(coulomb, (1, 0)), coefficients=(1, -1))
    coupling = difference("c")
    scaled = multiply(coupling, terms["inverse_gap"])
    linear = add(
        difference("v"),
        einsum("ab,ab->", antisym_g, scaled),
        coefficients=(1, Fraction(-1, 2)),
    )
    shifted_b = add(
        difference("b"),
        multiply(terms["occupied_fock_sum"], difference("x")),
        coefficients=(1, -1),
    )
    quadratic = add(
        shifted_b,
        einsum("ab,ab->", coupling, scaled),
        coefficients=(1, Fraction(-1, 2)),
    )
    energy = add(linear, quadratic, coefficients=(Fraction(1, 2), Fraction(1, 16)))
    ordinary = einsum(
        "ab,ab->",
        antisym_g,
        multiply(antisym_g, terms["inverse_gap"]),
        coefficient=Fraction(-1, 2),
    )
    return Program(
        {
            "pair_energy": energy,
            "ordinary_pair_energy": ordinary,
        },
        provenance={
            "method": "unrestricted same-spin triplet MP2-F12/3C(FIX)",
            "units": "Hartree",
        },
    )


def _same_spin_aot_functions(
    backend: str, *, auxiliaries: int | None = None, prefactored_metric: bool = False
) -> tuple[RuntimeAotFunction, ...]:
    primal = projected_same_spin_f12_pair(
        PAIR_REP_OCC,
        PAIR_REP_VIR,
        PAIR_REP_CABS,
        auxiliaries=auxiliaries,
        prefactored_metric=prefactored_metric,
    )
    vjp = transpose_program(primal, ("pair_energy", "ordinary_pair_energy")).program
    functions = (
        RuntimeAotFunction(
            "mp2_f12_same_spin", prepare_runtime_program(primal, backend=backend)
        ),
        RuntimeAotFunction(
            "mp2_f12_same_spin_vjp", prepare_runtime_program(vjp, backend=backend)
        ),
    )
    if backend != "cpu" or auxiliaries is None:
        return functions

    ordinary = Program(
        {"ordinary_pair_energy": primal.outputs["ordinary_pair_energy"]},
        provenance=primal.provenance,
    )
    ordinary_vjp = transpose_program(ordinary, ("ordinary_pair_energy",)).program
    return (
        *functions,
        RuntimeAotFunction(
            "mp2_f12_same_spin_ordinary_vjp",
            prepare_runtime_program(ordinary_vjp, backend=backend),
        ),
    )


def emit_same_spin_pair_aot_cpu(
    *,
    with_df: bool = False,
    prefactored_metric: bool = False,
    namespace: str = "generativeqc::f12::same_spin_generated",
) -> str:
    """Emit dynamic-dimension C++/BLAS AOT kernels for UHF same-spin 3C(FIX) + VJP."""
    aux = PAIR_REP_AUX if with_df else None
    return emit_runtime_aot_cpu(
        _same_spin_aot_functions(
            "cpu", auxiliaries=aux, prefactored_metric=prefactored_metric
        ),
        molecular_pair_shape_spec(),
        namespace=namespace,
        banner="Generated by generativeqc_compiler.mp2.f12_unrestricted (#3200); do not edit.",
    )


def emit_same_spin_pair_aot_cuda(
    *,
    with_df: bool = False,
    prefactored_metric: bool = False,
    namespace: str = "generativeqc::f12::same_spin_cuda_generated",
) -> str:
    """Emit dynamic-dimension CUDA/cuBLAS AOT kernels for UHF same-spin 3C(FIX) + VJP."""
    aux = PAIR_REP_AUX if with_df else None
    return emit_runtime_aot_cuda(
        _same_spin_aot_functions(
            "cuda", auxiliaries=aux, prefactored_metric=prefactored_metric
        ),
        molecular_pair_shape_spec(),
        namespace=namespace,
        banner="Generated by generativeqc_compiler.mp2.f12_unrestricted (#3200); do not edit.",
    )


def emit_same_spin_pair_aot_cpu_split(
    *,
    header_include: str,
    shard_count: int = 2,
    with_df: bool = False,
    prefactored_metric: bool = False,
    namespace: str = "generativeqc::f12::same_spin_generated",
) -> tuple[str, tuple[str, ...]]:
    """Emit compact declaration header + parallel CPU `.cpp` shards for UHF same-spin MP2-F12."""
    aux = PAIR_REP_AUX if with_df else None
    return emit_runtime_aot_cpu_split(
        _same_spin_aot_functions(
            "cpu", auxiliaries=aux, prefactored_metric=prefactored_metric
        ),
        molecular_pair_shape_spec(),
        namespace=namespace,
        header_include=header_include,
        shard_count=shard_count,
        banner="Generated by generativeqc_compiler.mp2.f12_unrestricted (#3200); do not edit.",
    )


def emit_same_spin_pair_aot_cuda_split(
    *,
    header_include: str,
    shard_count: int = 2,
    with_df: bool = False,
    prefactored_metric: bool = False,
    namespace: str = "generativeqc::f12::same_spin_cuda_generated",
) -> tuple[str, tuple[str, ...]]:
    """Emit compact declaration header + parallel CUDA `.cu` shards for UHF same-spin MP2-F12."""
    aux = PAIR_REP_AUX if with_df else None
    return emit_runtime_aot_cuda_split(
        _same_spin_aot_functions(
            "cuda", auxiliaries=aux, prefactored_metric=prefactored_metric
        ),
        molecular_pair_shape_spec(),
        namespace=namespace,
        header_include=header_include,
        shard_count=shard_count,
        banner="Generated by generativeqc_compiler.mp2.f12_unrestricted (#3200); do not edit.",
    )
