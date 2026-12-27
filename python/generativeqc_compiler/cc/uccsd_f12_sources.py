"""Spin-resolved molecular source contractions and AOT lowering for fixed-cusp UCCSD-F12b."""

from __future__ import annotations

from fractions import Fraction

from generative_compiler.tensor.ad_program import transpose_program
from generative_compiler.tensor.ir import (
    Node,
    add,
    einsum,
    input_tensor,
    slice_tensor,
    transpose,
)
from generative_compiler.tensor.program import Program
from generative_compiler.tensor.robust_density_fit import robust_fitted_operator
from generative_compiler.tensor.runtime_aot import (
    RuntimeAotFunction,
    RuntimeShapeSpec,
    SpacePartition,
    emit_runtime_aot_cpu,
    emit_runtime_aot_cuda,
    prepare_runtime_program,
)
from generative_compiler.tensor.types import Index, IndexSpace, TensorSpec

from ..common.f12_spin import pair_frame_spins
from .f12_residual import _projected_v, assert_virtual_bounded
from .uccsd_equations import _SpinLowering
from .uccsd_layout import UCCSDLayout


def unrestricted_cc_obs_fit_direction(auxiliaries: int, obs: int) -> Program:
    """Differentiate the full OBS Coulomb fit J D = G in one spin frame.

    The supplied inverse Cholesky factor W satisfies W.T W = J^-1.
    Both the central fit and its tangent use this same metric inverse.
    """
    if any(type(n) is not int or n < 1 for n in (auxiliaries, obs)):
        raise ValueError("Positive Coulomb-fit and OBS dimensions are required")
    aux = IndexSpace("fitting_basis", "auxiliary", auxiliaries)
    a, b = Index("a", aux), Index("b", aux)
    p = Index("p", IndexSpace("orbital_pairs", "pair", obs * obs))
    metric = TensorSpec((a, b), role="input")
    columns = TensorSpec((b, p), role="input")
    whitener = input_tensor("metric_whitener", metric)
    dj = input_tensor("d_metric", metric)
    dg = input_tensor("d_three_center", columns)
    fit = input_tensor("fit", columns)
    rhs = add(dg, einsum("ab,bp->ap", dj, fit), coefficients=(1, -1))
    whitened = einsum("ab,bp->ap", whitener, rhs)
    return Program({"d_fit": einsum("ab,ap->bp", whitener, whitened)})


def unrestricted_f12_pair_sources(
    left: tuple[int, int, int],
    right: tuple[int, int, int],
    auxiliaries: int,
    *,
    channel: str,
) -> Program:
    """Build W, C and the linear occupied V source for one active UHF pair."""
    spin_left, spin_right = pair_frame_spins(left, right, channel)
    no_left, nv_left, nc_left = left
    no_right, nv_right, nc_right = right
    obs = no_left + nv_left
    extended = obs + nc_left
    if obs != no_right + nv_right or nc_left != nc_right:
        raise ValueError("Both spin frames must span the same OBS and CABS spaces")
    if type(auxiliaries) is not int or auxiliaries < 1:
        raise ValueError("A positive common fitting dimension is required")
    same_spin = spin_left == spin_right
    if same_spin and no_left < 2:
        raise ValueError("A same-spin geminal requires distinct occupied orbitals")

    ls = IndexSpace("extended_" + spin_left, "orbital", extended, spin=spin_left)
    rs = IndexSpace("extended_" + spin_right, "orbital", extended, spin=spin_right)
    aux = IndexSpace("f12_fitting_basis", "auxiliary", auxiliaries)
    p, u, r = Index("P", ls), Index("U", ls), Index("R", ls, 0, obs)
    q, v, s = Index("Q", rs), Index("V", rs), Index("S", rs, 0, obs)
    a, b = Index("A", aux), Index("B", aux)

    def field(name: str, *axes: Index, differentiable: bool = True) -> Node:
        return input_tensor(
            name,
            TensorSpec(axes, role="input", differentiable=differentiable),
        )

    fit_left, fit_right = field("fit_left", a, p), field("fit_right", a, q)
    raw_coulomb = field("raw_coulomb_right", a, q)
    select_i = field("select_i", p, differentiable=False)
    select_j = field("select_j", q, differentiable=False)
    cross_overlap = None if same_spin else field("cross_overlap", p, q)

    def dressed(column: Node) -> Node:
        if cross_overlap is None:
            return add(column, transpose(column, (1, 0)), coefficients=("1/4", "-1/4"))
        swapped = einsum("PV,UV->PU", cross_overlap, column)
        swapped = einsum("PU,UQ->PQ", swapped, cross_overlap)
        return add(column, swapped, coefficients=(Fraction(3, 8), Fraction(1, 8)))

    def fitted_dressed(name: str) -> Node:
        return dressed(
            robust_fitted_operator(
                fit_left,
                field("raw_" + name + "_left", a, p),
                fit_right,
                field("raw_" + name + "_right", a, q),
                field("metric_" + name, a, b),
            )
        )

    orb, cabs = (0, obs), (obs, extended)
    lo, ro = (0, no_left), (0, no_right)
    lv, rv = (no_left, obs), (no_right, obs)

    def view(value: Node, rows: tuple[int, int], cols: tuple[int, int]) -> Node:
        return slice_tensor(value, (rows, cols))

    geminal = fitted_dressed("geminal")
    geminal_coulomb = fitted_dressed("geminal_coulomb")
    geminal_obs = view(geminal, orb, orb)
    w_obs = _projected_v(
        view(geminal_coulomb, orb, orb),
        geminal_obs,
        field("fit_obs_left", a, r, Index("T", ls, 0, obs)),
        field("raw_coulomb_obs_right", a, s, Index("T", rs, 0, obs)),
    )
    fock_left = field("fock_left", p, u)
    fock_right = fock_left if same_spin else field("fock_right", q, v)
    coupling = add(
        einsum("ac,cb->ab", view(fock_left, lv, cabs), view(geminal, cabs, rv)),
        einsum("ad,bd->ab", view(geminal, lv, cabs), view(fock_right, rv, cabs)),
    )

    coulomb = einsum("AP,AQ->PQ", fit_left, raw_coulomb)
    complement = (geminal_obs, view(geminal, lo, cabs), view(geminal, cabs, ro))
    blocks = (view(coulomb, orb, orb), view(coulomb, lo, cabs), view(coulomb, cabs, ro))
    v_occupied = add(
        einsum("PQ,P,Q->", geminal_coulomb, select_i, select_j),
        *(einsum("pq,pq->", x, y) for x, y in zip(blocks, complement, strict=True)),
        coefficients=(2, -2, -2, -2),
    )
    return Program(
        {"w_obs": w_obs, "c_vv": coupling, "linear_v_energy": v_occupied},
        provenance={
            "operation": "molecular fixed-cusp UCCSD-F12b pair W, C and linear V",
            "channel": channel,
            "external_projection": "1-P_OBS,left(1)P_OBS,right(2)",
            "occupied_projection": "(1-O1)(1-O2)-V1 V2",
        },
    )


def unrestricted_f12_pair_geminals(
    left: tuple[int, int, int],
    right: tuple[int, int, int],
    auxiliaries: int,
    *,
    channel: str,
) -> Program:
    """Return unprojected OBS geminal/geminal-Coulomb tiles plus C and linear V for one pair."""
    spin_left, spin_right = pair_frame_spins(left, right, channel)
    no_left, nv_left, nc_left = left
    no_right, nv_right, nc_right = right
    obs = no_left + nv_left
    extended = obs + nc_left
    if obs != no_right + nv_right or nc_left != nc_right:
        raise ValueError("Both spin frames must span the same OBS and CABS spaces")
    if type(auxiliaries) is not int or auxiliaries < 1:
        raise ValueError("A positive common fitting dimension is required")
    same_spin = spin_left == spin_right
    if same_spin and no_left < 2:
        raise ValueError("A same-spin geminal requires distinct occupied orbitals")

    ls = IndexSpace("extended_" + spin_left, "orbital", extended, spin=spin_left)
    rs = IndexSpace("extended_" + spin_right, "orbital", extended, spin=spin_right)
    aux = IndexSpace("f12_fitting_basis", "auxiliary", auxiliaries)
    p, u = Index("P", ls), Index("U", ls)
    q, v = Index("Q", rs), Index("V", rs)
    a, b = Index("A", aux), Index("B", aux)

    def field(name: str, *axes: Index, differentiable: bool = True) -> Node:
        return input_tensor(
            name,
            TensorSpec(axes, role="input", differentiable=differentiable),
        )

    fit_left, fit_right = field("fit_left", a, p), field("fit_right", a, q)
    raw_coulomb = field("raw_coulomb_right", a, q)
    select_i = field("select_i", p, differentiable=False)
    select_j = field("select_j", q, differentiable=False)
    cross_overlap = None if same_spin else field("cross_overlap", p, q)

    def dressed(column: Node) -> Node:
        if cross_overlap is None:
            return add(column, transpose(column, (1, 0)), coefficients=("1/4", "-1/4"))
        swapped = einsum("PV,UV->PU", cross_overlap, column)
        swapped = einsum("PU,UQ->PQ", swapped, cross_overlap)
        return add(column, swapped, coefficients=(Fraction(3, 8), Fraction(1, 8)))

    def fitted_dressed(name: str) -> Node:
        return dressed(
            robust_fitted_operator(
                fit_left,
                field("raw_" + name + "_left", a, p),
                fit_right,
                field("raw_" + name + "_right", a, q),
                field("metric_" + name, a, b),
            )
        )

    orb, cabs = (0, obs), (obs, extended)
    lo, ro = (0, no_left), (0, no_right)
    lv, rv = (no_left, obs), (no_right, obs)

    def view(value: Node, rows: tuple[int, int], cols: tuple[int, int]) -> Node:
        return slice_tensor(value, (rows, cols))

    geminal = fitted_dressed("geminal")
    geminal_coulomb = fitted_dressed("geminal_coulomb")
    geminal_obs = view(geminal, orb, orb)
    geminal_coulomb_obs = view(geminal_coulomb, orb, orb)
    fock_left = field("fock_left", p, u)
    fock_right = fock_left if same_spin else field("fock_right", q, v)
    coupling = add(
        einsum("ac,cb->ab", view(fock_left, lv, cabs), view(geminal, cabs, rv)),
        einsum("ad,bd->ab", view(geminal, lv, cabs), view(fock_right, rv, cabs)),
    )
    coulomb = einsum("AP,AQ->PQ", fit_left, raw_coulomb)
    complement = (geminal_obs, view(geminal, lo, cabs), view(geminal, cabs, ro))
    blocks = (view(coulomb, orb, orb), view(coulomb, lo, cabs), view(coulomb, cabs, ro))
    v_occupied = add(
        einsum("PQ,P,Q->", geminal_coulomb, select_i, select_j),
        *(einsum("pq,pq->", x, y) for x, y in zip(blocks, complement, strict=True)),
        coefficients=(2, -2, -2, -2),
    )
    return Program(
        {
            "geminal_obs": geminal_obs,
            "geminal_coulomb_obs": geminal_coulomb_obs,
            "c_vv": coupling,
            "linear_v_energy": v_occupied,
        },
        provenance={
            "operation": "molecular fixed-cusp UCCSD-F12b pair unprojected geminals, C and linear V",
            "channel": channel,
        },
    )


def batched_obs_w_projection(obs: int, aux_tile: int, pair_batch: int) -> Program:
    """Apply the OBS Coulomb projection sum_{p,r,s} D[p,u,r] R[p,v,s] f[k,r,s] over a batch."""
    if any(type(n) is not int or n < 1 for n in (obs, aux_tile, pair_batch)):
        raise ValueError("positive obs, aux_tile, and pair_batch dimensions required")
    orb = IndexSpace("f12_obs", "orbital", obs)
    aux = IndexSpace("f12_aux_tile", "auxiliary", aux_tile)
    pair = IndexSpace("f12_pair_batch", "pair", pair_batch)
    k = Index("k", pair)
    p = Index("p", aux)
    u, v, r, s = Index("u", orb), Index("v", orb), Index("r", orb), Index("s", orb)

    def field(name: str, *axes: Index) -> Node:
        return input_tensor(name, TensorSpec(axes, role="input", differentiable=True))

    geminal_batch = field("geminal_obs_batch", k, r, s)
    fit_tile = field("fit_obs_left_tile", p, u, r)
    raw_tile = field("raw_coulomb_obs_right_tile", p, v, s)
    right = einsum("krs,pvs->kprv", geminal_batch, raw_tile)
    proj = einsum("pur,kprv->kuv", fit_tile, right)
    return Program(
        {"w_proj_batch": proj},
        provenance={
            "operation": "batched auxiliary-tiled OBS Coulomb projection for CC-F12 W"
        },
    )


def unrestricted_standard_v_tile(
    left_obs: int,
    right_obs: int,
    auxiliary: int,
    left: int,
    right: int,
    *,
    left_spin: str,
    right_spin: str,
) -> Program:
    """Project an ordered geminal column onto two spin-resolved external tiles."""
    if any(
        type(n) is not int or n < 1
        for n in (left_obs, right_obs, auxiliary, left, right)
    ):
        raise ValueError("positive OBS, auxiliary and free orbital dimensions required")
    if left_spin not in ("alpha", "beta") or right_spin not in ("alpha", "beta"):
        raise ValueError("external geminal legs require alpha or beta spin")
    if left_spin == right_spin and left_obs != right_obs:
        raise ValueError("same-spin geminal legs require one common OBS")

    r = Index("r", IndexSpace(f"f12_obs_{left_spin}", "orbital", left_obs, left_spin))
    s = Index(
        "s", IndexSpace(f"f12_obs_{right_spin}", "orbital", right_obs, right_spin)
    )
    p = Index("p", IndexSpace("f12_fitting_basis", "auxiliary", auxiliary))
    u = Index("u", IndexSpace("f12_left_tile", "orbital", left, left_spin))
    v = Index("v", IndexSpace("f12_right_tile", "orbital", right, right_spin))

    def source(name: str, *axes: Index) -> Node:
        return input_tensor(
            name,
            TensorSpec(
                axes, role="input", differentiable=True, representation="spin_orbital"
            ),
        )

    projected = _projected_v(
        source("geminal_coulomb", u, v),
        source("geminal_obs", r, s),
        source("fit_left", p, u, r),
        source("raw_coulomb_right", p, v, s),
    )
    return Program(
        {"v": projected},
        provenance={
            "operation": "spin-resolved standard projected CC-F12 V tile",
            "projection": "1-P_OBS,left(1)P_OBS,right(2)",
            "geminal_source": "one ordered column, optionally cusp dressed by the caller",
        },
    )


def build_uccsd_f12_correction_program(layout: UCCSDLayout) -> Program:
    """Fixed-cusp F12b energy and residual additions in the five UCCSD blocks."""
    if not isinstance(layout, UCCSDLayout):
        raise TypeError("UCCSD-F12 equations require UCCSDLayout")
    lower = _SpinLowering(layout)
    lower.amplitudes(layout)
    lower.inputs("w_vo", "oovo")
    lower.inputs("w_vv", "oovv")
    lower.inputs("c_f12", "oovv")
    lower.define("r1", "ov", ((1, "ijaj->ia", ("w_vo",)),))
    lower.define(
        "r2",
        "oovv",
        (
            (1, "ijab->ijab", ("w_vv",)),
            (1, "ijab->ijab", ("c_f12",)),
            (-1, "ijak,kb->ijab", ("w_vo", "t1")),
            (1, "ijbk,ka->ijab", ("w_vo", "t1")),
        ),
    )
    lower.define(
        "energy",
        "",
        (
            (Fraction(1, 4), "ijab,ijab->", ("c_f12", "t2")),
            (Fraction(1, 4), "ijab,ijab->", ("w_vv", "t2")),
            (Fraction(1, 2), "ijab,ia,jb->", ("w_vv", "t1", "t1")),
            (1, "ia,ia->", ("r1", "t1")),
        ),
    )
    outputs = {"correlation_energy": lower.tensors["energy"][()]}
    for block in layout.blocks:
        spins = tuple(
            "a" if index.space.spin == "alpha" else "b" for index in block.spec.indices
        )
        outputs[block.name.replace("t", "r", 1)] = lower.tensors[
            block.name[:2].replace("t", "r", 1)
        ][spins]
    fixed = input_tensor("fixed_geminal_energy", lower.spec("", ()))
    outputs["correlation_energy"] = add(outputs["correlation_energy"], fixed)
    return Program(
        outputs,
        provenance={
            "method": "unrestricted fixed-cusp CCSD-F12b correction",
            "reference": "Knizia thesis Eqs. (4.123)-(4.127), spin-orbital form",
            "domain": "fixed reference orbitals and supplied geminal sources",
        },
    )


_REP_NA = 2
_REP_NB = 3
_REP_OBS = 7
_REP_CABS = 4
_REP_AUX = 5
_REP_PAIRS = 6


def _ucc_pair_shape_spec(channel: str) -> RuntimeShapeSpec:
    ext = _REP_OBS + _REP_CABS
    if channel in ("alpha_alpha", "beta_beta"):
        spin = "alpha" if channel == "alpha_alpha" else "beta"
        part = SpacePartition(
            boundaries={0: "0", _REP_NA: "nocc", _REP_OBS: "obs", ext: "ri"},
            extents={
                (0, _REP_NA): "nocc",
                (_REP_NA, _REP_OBS): "nvir",
                (0, _REP_OBS): "obs",
                (_REP_OBS, ext): "cabs",
                (0, ext): "ri",
            },
        )
        return RuntimeShapeSpec.from_spaces(
            ("nocc", "nvir", "cabs", "aux"),
            derived=(
                ("obs", "checked_add(nocc, nvir)"),
                ("ri", "checked_add(obs, cabs)"),
            ),
            simple_spaces={"f12_fitting_basis": "aux"},
            partitions={f"extended_{spin}": part},
        )
    pa = SpacePartition(
        boundaries={0: "0", _REP_NA: "na", _REP_OBS: "obs", ext: "ri"},
        extents={
            (0, _REP_NA): "na",
            (_REP_NA, _REP_OBS): "va",
            (0, _REP_OBS): "obs",
            (_REP_OBS, ext): "cabs",
            (0, ext): "ri",
        },
    )
    pb = SpacePartition(
        boundaries={0: "0", _REP_NB: "nb", _REP_OBS: "obs", ext: "ri"},
        extents={
            (0, _REP_NB): "nb",
            (_REP_NB, _REP_OBS): "vb",
            (0, _REP_OBS): "obs",
            (_REP_OBS, ext): "cabs",
            (0, ext): "ri",
        },
    )
    return RuntimeShapeSpec.from_spaces(
        ("na", "nb", "obs", "cabs", "aux"),
        derived=(
            ("va", "obs - na"),
            ("vb", "obs - nb"),
            ("ri", "checked_add(obs, cabs)"),
        ),
        simple_spaces={"f12_fitting_basis": "aux"},
        partitions={"extended_alpha": pa, "extended_beta": pb},
    )


def _ucc_pair_functions(channel: str, backend: str) -> tuple[RuntimeAotFunction, ...]:
    left = (_REP_NA, _REP_OBS - _REP_NA, _REP_CABS)
    right = (
        left
        if channel in ("alpha_alpha", "beta_beta")
        else (_REP_NB, _REP_OBS - _REP_NB, _REP_CABS)
    )
    gem = unrestricted_f12_pair_geminals(left, right, _REP_AUX, channel=channel)
    gem_vjp = transpose_program(gem, tuple(gem.outputs)).program
    src = unrestricted_f12_pair_sources(left, right, _REP_AUX, channel=channel)
    src_vjp = transpose_program(src, tuple(src.outputs)).program
    out = []
    for name, prog in (
        (f"ucc_f12_pair_geminals_{channel}", gem),
        (f"ucc_f12_pair_geminals_{channel}_vjp", gem_vjp),
        (f"ucc_f12_pair_sources_{channel}", src),
        (f"ucc_f12_pair_sources_{channel}_vjp", src_vjp),
    ):
        prep = prepare_runtime_program(prog, backend=backend)
        assert_virtual_bounded(prep, max_virtual_rank=2)
        out.append(RuntimeAotFunction(name, prep))
    return tuple(out)


def emit_uccsd_f12_pair_sources_aot_cpu(
    *,
    channel: str = "alpha_beta",
    namespace: str = "generativeqc::cc::ucc_f12_sources_aot",
) -> str:
    """Emit dynamic-dimension FP64 C++/BLAS AOT kernels for UCCSD-F12b pair sources + VJP."""
    return emit_runtime_aot_cpu(
        _ucc_pair_functions(channel, "cpu"),
        _ucc_pair_shape_spec(channel),
        namespace=namespace,
        banner="Generated by generativeqc_compiler.cc.uccsd_f12_sources; do not edit.",
    )


def emit_uccsd_f12_pair_sources_aot_cuda(
    *,
    channel: str = "alpha_beta",
    namespace: str = "generativeqc::cc::ucc_f12_sources_cuda_aot",
) -> str:
    """Emit dynamic-dimension FP64 CUDA/cuBLAS AOT kernels for UCCSD-F12b pair sources + VJP."""
    return emit_runtime_aot_cuda(
        _ucc_pair_functions(channel, "cuda"),
        _ucc_pair_shape_spec(channel),
        namespace=namespace,
        banner="Generated by generativeqc_compiler.cc.uccsd_f12_sources; do not edit.",
    )


def emit_batched_obs_w_projection_aot_cpu(
    *, namespace: str = "generativeqc::cc::batched_w_proj_aot"
) -> str:
    """Emit dynamic-dimension FP64 C++/BLAS AOT kernels for batched OBS W projection + VJP."""
    primal = batched_obs_w_projection(_REP_OBS, _REP_AUX, _REP_PAIRS)
    vjp = transpose_program(primal, ("w_proj_batch",)).program
    spec = RuntimeShapeSpec.from_spaces(
        ("obs", "aux_tile", "pair_batch"),
        simple_spaces={
            "f12_obs": "obs",
            "f12_aux_tile": "aux_tile",
            "f12_pair_batch": "pair_batch",
        },
    )
    return emit_runtime_aot_cpu(
        (
            RuntimeAotFunction(
                "batched_obs_w_projection",
                prepare_runtime_program(primal, backend="cpu"),
            ),
            RuntimeAotFunction(
                "batched_obs_w_projection_vjp",
                prepare_runtime_program(vjp, backend="cpu"),
            ),
        ),
        spec,
        namespace=namespace,
        banner="Generated by generativeqc_compiler.cc.uccsd_f12_sources; do not edit.",
    )


def emit_batched_obs_w_projection_aot_cuda(
    *, namespace: str = "generativeqc::cc::batched_w_proj_cuda_aot"
) -> str:
    """Emit dynamic-dimension FP64 CUDA/cuBLAS AOT kernels for batched OBS W projection + VJP."""
    primal = batched_obs_w_projection(_REP_OBS, _REP_AUX, _REP_PAIRS)
    vjp = transpose_program(primal, ("w_proj_batch",)).program
    spec = RuntimeShapeSpec.from_spaces(
        ("obs", "aux_tile", "pair_batch"),
        simple_spaces={
            "f12_obs": "obs",
            "f12_aux_tile": "aux_tile",
            "f12_pair_batch": "pair_batch",
        },
    )
    return emit_runtime_aot_cuda(
        (
            RuntimeAotFunction(
                "batched_obs_w_projection",
                prepare_runtime_program(primal, backend="cuda"),
            ),
            RuntimeAotFunction(
                "batched_obs_w_projection_vjp",
                prepare_runtime_program(vjp, backend="cuda"),
            ),
        ),
        spec,
        namespace=namespace,
        banner="Generated by generativeqc_compiler.cc.uccsd_f12_sources; do not edit.",
    )
