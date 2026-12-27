"""Compiler-owned TensorIR equations, AD, and runtime-shape AOT for HF+CABS singles (#3199).

Implements the variational Hylleraas functional, residual, canonical-frame
amplitude recovery, and reverse-mode Fock cotangent for HF+CABS singles
(Knizia & Werner, J. Chem. Phys. 128, 154103 (2008); Valeev 2004), together
with the occupied-only extended-space DF-Fock build and its exact VJP.

Because the CABS singles energy functional
``L(t, F) = w * (2 <t, F_oe> + <t F_ee, t> - <F_oo t, t>)`` is symmetric
quadratic and variational in ``t``, its stationary point ``R(t*, F) = 0``
gives ``dE_CABS/dF = partial L(t*, F) / partial F`` directly through
:func:`transpose_program` without an extra Lambda solve.
"""

from __future__ import annotations

from fractions import Fraction

from generative_compiler.tensor.ad_program import transpose_program
from generative_compiler.tensor.ir import (
    Node,
    add,
    broadcast,
    divide,
    einsum,
    input_tensor,
    slice_tensor,
)
from generative_compiler.tensor.program import Program
from generative_compiler.tensor.runtime_aot import (
    RuntimeAotFunction,
    RuntimeShapeSpec,
    SpacePartition,
    emit_runtime_aot_cpu,
    emit_runtime_aot_cuda,
    prepare_runtime_program,
)
from generative_compiler.tensor.types import Index, IndexSpace, TensorSpec

# Distinct representative extents so every slice boundary maps uniquely.
CABS_REP_OCC = 2
CABS_REP_EXT = 3
CABS_REP_AUX = 4


def _spin_weight_fraction(spin_weight: int) -> Fraction:
    if spin_weight not in (1, 2):
        raise ValueError("CABS singles spin_weight must be 1 (UHF spin) or 2 (RHF)")
    return Fraction(spin_weight)


def build_cabs_singles_lagrangian_program(
    occupied: int, extended_virtual: int, *, spin_weight: int = 2
) -> Program:
    """Build the variational CABS singles functional L(t, F) and residual R(t, F).

    ``fock`` is the symmetric orthonormal-frame extended Fock matrix of shape
    ``(ri, ri)`` with ``ri = occupied + extended_virtual`` (occupied orbitals
    first, followed by OBS virtuals and orthonormal CABS orbitals).
    ``amplitudes`` has shape ``(occupied, extended_virtual)``.
    """
    if any(type(n) is not int or n < 1 for n in (occupied, extended_virtual)):
        raise ValueError("occupied and extended_virtual must be positive integers")
    weight = _spin_weight_fraction(spin_weight)
    ri = occupied + extended_virtual
    ri_space = IndexSpace("cabs_ri", "orbital", ri)
    p, q = Index("p", ri_space), Index("q", ri_space)
    i = Index("i", ri_space, 0, occupied)
    a = Index("a", ri_space, occupied, ri)

    fock = input_tensor("fock", TensorSpec((p, q), role="input", differentiable=True))
    t = input_tensor(
        "amplitudes", TensorSpec((i, a), role="input", differentiable=True)
    )

    f_oo = slice_tensor(fock, ((0, occupied), (0, occupied)))
    f_oe = slice_tensor(fock, ((0, occupied), (occupied, ri)))
    f_ee = slice_tensor(fock, ((occupied, ri), (occupied, ri)))

    t_fee = einsum("ib,ba->ia", t, f_ee)
    foo_t = einsum("ij,ja->ia", f_oo, t)
    residual = add(f_oe, t_fee, foo_t, coefficients=(1, 1, -1))

    linear = einsum("ia,ia->", t, f_oe, coefficient=2 * weight)
    quad_ee = einsum("ia,ia->", t, t_fee, coefficient=weight)
    quad_oo = einsum("ia,ia->", t, foo_t, coefficient=-weight)
    energy = add(linear, quad_ee, quad_oo)

    return Program(
        {"energy": energy, "residual": residual},
        provenance={
            "method": "HF+CABS singles",
            "reference": "Knizia & Werner, J. Chem. Phys. 128, 154103 (2008)",
            "spin_weight": spin_weight,
        },
    )


def build_cabs_singles_canonical_program(
    occupied: int, extended_virtual: int, *, spin_weight: int = 2
) -> Program:
    """Recover stationary amplitudes ``t`` and energy from decoupled F_oo/F_ee eigensystems.

    The caller supplies orthogonal eigenvectors ``u_occ`` (occ, occ) and
    ``u_ext`` (ext, ext) and eigenvalues ``eps_occ`` (occ,) and ``eps_ext``
    (ext,) satisfying ``F_oo U_o = U_o diag(eps_o)`` and
    ``F_ee U_e = U_e diag(eps_e)``.
    """
    if any(type(n) is not int or n < 1 for n in (occupied, extended_virtual)):
        raise ValueError("occupied and extended_virtual must be positive integers")
    weight = _spin_weight_fraction(spin_weight)
    ri = occupied + extended_virtual
    ri_space = IndexSpace("cabs_ri", "orbital", ri)
    o_can = IndexSpace("cabs_occ_can", "occupied", occupied)
    e_can = IndexSpace("cabs_ext_can", "virtual", extended_virtual)
    p, q = Index("p", ri_space), Index("q", ri_space)
    i = Index("i", ri_space, 0, occupied)
    a = Index("a", ri_space, occupied, ri)
    ic = Index("ic", o_can)
    ac = Index("ac", e_can)

    def feed(name: str, *axes: Index) -> Node:
        return input_tensor(name, TensorSpec(axes, role="input", differentiable=True))

    fock = feed("fock", p, q)
    u_occ = feed("u_occ", i, ic)
    u_ext = feed("u_ext", a, ac)
    eps_occ = feed("eps_occ", ic)
    eps_ext = feed("eps_ext", ac)

    f_oe = slice_tensor(fock, ((0, occupied), (occupied, ri)))
    # Transform F_oe into decoupled semi-canonical basis: F_tilde = U_o^T F_oe U_e.
    f_tilde = einsum("ij,ia->ja", u_occ, einsum("ib,ba->ia", f_oe, u_ext))
    # Denominator D_{ic, ac} = eps_occ[ic] - eps_ext[ac] so t_tilde = F_tilde / D.
    denom = add(
        broadcast(eps_occ, (ic, ac), (0,)),
        broadcast(eps_ext, (ic, ac), (1,)),
        coefficients=(1, -1),
    )
    t_tilde = divide(f_tilde, denom)
    # Transform back: t = U_o t_tilde U_e^T.
    amplitudes = einsum("ij,ja->ia", u_occ, einsum("jb,ab->ja", t_tilde, u_ext))
    energy = einsum("ia,ia->", amplitudes, f_oe, coefficient=weight)
    return Program(
        {"energy": energy, "amplitudes": amplitudes},
        provenance={
            "method": "HF+CABS singles decoupled solve",
            "spin_weight": spin_weight,
        },
    )


def build_cabs_singles_fock_vjp_program(
    occupied: int, extended_virtual: int, *, spin_weight: int = 2
) -> Program:
    """Derive exact stationary dE_CABS/dF via TensorIR reverse-mode AD on L(t, F).

    Returns both ``bar_fock`` (shape ``(ri, ri)``) and the symmetrized
    ``bar_fock_sym = 0.5 * (bar_fock + bar_fock^T)`` suitable for symmetric
    Fock contractions and AO/MO nuclear gradient pullbacks.
    """
    primal = build_cabs_singles_lagrangian_program(
        occupied, extended_virtual, spin_weight=spin_weight
    )
    vjp = transpose_program(primal, ("energy",), inputs=("fock",)).program
    bar_fock = vjp.outputs["bar_fock"]
    bar_fock_sym = add(
        bar_fock,
        einsum("pq->qp", bar_fock),
        coefficients=(Fraction(1, 2), Fraction(1, 2)),
    )
    return Program(
        {"bar_fock": bar_fock, "bar_fock_sym": bar_fock_sym},
        provenance={**vjp.provenance, "symmetrized": True},
    )


def build_extended_df_fock_program(
    occupied: int, extended_virtual: int, auxiliaries: int, *, restricted: bool = True
) -> Program:
    """Build extended-space DF Fock and positive exchange from occupied-only fits.

    ``fit`` has shape ``(aux, occ, ri)`` (solving ``J D = G`` for occupied rows
    and all extended-frame columns), ``raw_coulomb_all`` has shape
    ``(aux, ri, ri)``, and ``hcore`` has shape ``(ri, ri)``. For ``restricted``
    (RHF), ``F = h + 2 J - K``; for spin-resolved UHF (``restricted=False``),
    the caller provides the total density trace or adds opposite-spin Coulomb
    externally, so this operator returns ``coulomb = J_spin``,
    ``exchange = K_spin``, and ``fock = h + J_spin - K_spin`` (or ``h + 2J - K``
    for RHF).
    """
    if any(
        type(n) is not int or n < 1 for n in (occupied, extended_virtual, auxiliaries)
    ):
        raise ValueError("occupied, extended_virtual, and auxiliaries must be positive")
    ri = occupied + extended_virtual
    ri_space = IndexSpace("cabs_ri", "orbital", ri)
    aux_space = IndexSpace("cabs_aux", "auxiliary", auxiliaries)
    p, q = Index("p", ri_space), Index("q", ri_space)
    o = Index("i", ri_space, 0, occupied)
    a = Index("a", aux_space)

    def feed(name: str, *axes: Index) -> Node:
        return input_tensor(name, TensorSpec(axes, role="input", differentiable=True))

    hcore = feed("hcore", p, q)
    fit = feed("fit", a, o, q)
    raw = feed("raw_coulomb_all", a, p, q)

    fit_oo = slice_tensor(fit, ((0, auxiliaries), (0, occupied), (0, occupied)))
    tr = einsum("aii->a", fit_oo)
    coulomb = einsum("apq,a->pq", raw, tr, coefficient=2 if restricted else 1)
    occ_raw = slice_tensor(raw, ((0, auxiliaries), (0, occupied), (0, ri)))
    exchange = einsum("aip,aiq->pq", fit, occ_raw)
    fock = add(hcore, coulomb, exchange, coefficients=(1, 1, -1))
    return Program(
        {"fock": fock, "coulomb": coulomb, "exchange": exchange},
        provenance={
            "operation": "extended-space DF Fock and exchange",
            "restricted": restricted,
        },
    )


def cabs_singles_shape_spec(
    rep_occ: int = CABS_REP_OCC,
    rep_ext: int = CABS_REP_EXT,
) -> RuntimeShapeSpec:
    """Symbolic runtime shape spec for CABS singles and extended DF-Fock AOT."""
    rep_ri = rep_occ + rep_ext
    return RuntimeShapeSpec.from_spaces(
        dimensions=("occ", "ext", "aux"),
        derived=(("ri", "checked_add(occ, ext)"),),
        simple_spaces={
            "cabs_aux": "aux",
            "cabs_occ_can": "occ",
            "cabs_ext_can": "ext",
        },
        partitions={
            "cabs_ri": SpacePartition(
                boundaries={0: "0", rep_occ: "occ", rep_ri: "ri"},
                extents={
                    (0, rep_occ): "occ",
                    (rep_occ, rep_ri): "ext",
                    (0, rep_ri): "ri",
                },
            )
        },
    )


def _cabs_aot_functions(
    backend: str, *, spin_weight: int = 2, restricted: bool = True
) -> tuple[RuntimeAotFunction, ...]:
    occ, ext, aux = CABS_REP_OCC, CABS_REP_EXT, CABS_REP_AUX
    lagrangian = build_cabs_singles_lagrangian_program(
        occ, ext, spin_weight=spin_weight
    )
    canonical = build_cabs_singles_canonical_program(occ, ext, spin_weight=spin_weight)
    fock_vjp = build_cabs_singles_fock_vjp_program(occ, ext, spin_weight=spin_weight)
    ext_fock = build_extended_df_fock_program(occ, ext, aux, restricted=restricted)
    ext_fock_vjp = transpose_program(
        ext_fock,
        ("fock",),
        inputs=("hcore", "fit", "raw_coulomb_all"),
    ).program
    return (
        RuntimeAotFunction(
            "cabs_singles_eval", prepare_runtime_program(lagrangian, backend=backend)
        ),
        RuntimeAotFunction(
            "cabs_singles_solve", prepare_runtime_program(canonical, backend=backend)
        ),
        RuntimeAotFunction(
            "cabs_singles_fock_vjp", prepare_runtime_program(fock_vjp, backend=backend)
        ),
        RuntimeAotFunction(
            "extended_df_fock", prepare_runtime_program(ext_fock, backend=backend)
        ),
        RuntimeAotFunction(
            "extended_df_fock_vjp",
            prepare_runtime_program(ext_fock_vjp, backend=backend),
        ),
    )


def emit_cabs_singles_aot_cpu(
    *,
    spin_weight: int = 2,
    restricted: bool = True,
    namespace: str = "generativeqc::f12::cabs_generated",
) -> str:
    """Emit dynamic-dimension C++ (host BLAS) AOT kernels for #3199 HF+CABS singles."""
    return emit_runtime_aot_cpu(
        _cabs_aot_functions("cpu", spin_weight=spin_weight, restricted=restricted),
        cabs_singles_shape_spec(),
        namespace=namespace,
        banner="Generated by generativeqc_compiler.mp2.f12_cabs_singles (#3199); do not edit.",
    )


def emit_cabs_singles_aot_cuda(
    *,
    spin_weight: int = 2,
    restricted: bool = True,
    namespace: str = "generativeqc::f12::cabs_cuda_generated",
) -> str:
    """Emit dynamic-dimension CUDA/cuBLAS AOT kernels for #3199 HF+CABS singles."""
    return emit_runtime_aot_cuda(
        _cabs_aot_functions("cuda", spin_weight=spin_weight, restricted=restricted),
        cabs_singles_shape_spec(),
        namespace=namespace,
        banner="Generated by generativeqc_compiler.mp2.f12_cabs_singles (#3199); do not edit.",
    )
