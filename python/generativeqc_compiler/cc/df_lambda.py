"""Retained DF RCCSD Lambda and parameter actions from the audited residual.

The native owner composes these with every auxiliary slice of df_equations.
Virtual residual inputs are independent corrections, so their amplitude and
factor derivatives must be supplied by that separate chain exactly once.
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

from generative_compiler.tensor import (
    Node,
    Program,
    optimize,
    reassociate_einsums,
    transpose_program,
)

from .df_equations import (
    build_df_virtual_response_programs,
    build_df_virtual_tiled_response_programs,
)
from .doubles import build_ccsd_program
from .lambda_equations import AMPLITUDES, PARAMETERS, RESIDUALS, build_parameter_vjp

if TYPE_CHECKING:
    from generative_compiler.tensor.runtime_aot import (
        RuntimeAotFunction,
        RuntimeShapeSpec,
    )

RETAINED_PARAMETERS = tuple(name for name in PARAMETERS if name not in ("ovvv", "vvvv"))


def retained_response_programs(occupied: int, virtuals: int) -> dict[str, Program]:
    """Differentiate unpreconditioned equations, keeping shared/expanded audits.

    Neither solver iterates nor numerical denominators participate in AD.
    Outputs use the dense Frobenius metric and the original input symmetries.
    No action reconstructs the omitted three-/four-virtual integral blocks.
    """
    result = {}
    for form, prefix in (("shared", ""), ("expanded", "independent_")):
        primal = build_ccsd_program(
            occupied,
            virtuals,
            form=form,
            diagnostics=False,
            external_virtual_correction=True,
        )
        actions = {
            prefix + "rhs": transpose_program(
                primal, ("correlation_energy",), inputs=AMPLITUDES
            ).program,
            prefix + "transpose": transpose_program(
                primal, RESIDUALS, inputs=AMPLITUDES
            ).program,
        }
        if form == "shared":
            actions.update(
                {
                    "parameter_" + name: build_parameter_vjp(primal, name).program
                    for name in RETAINED_PARAMETERS
                }
            )
        for name, program in actions.items():
            prepared = optimize(
                reassociate_einsums(program, max_intermediate_axes={"virtual": 2}),
                allow_algebraic_contraction_rewrites=True,
            )
            if any(
                sum(i.space.kind == "virtual" for i in n.spec.indices) > 2
                for n in prepared.live_nodes
            ):
                raise ValueError("DF response reconstructed an omitted virtual block")
            result[name] = Program(
                prepared.outputs,
                provenance={
                    **prepared.provenance,
                    "native_execution_order": "dependencies",
                    "df_response_domain": "retained core; caller composes all virtual auxiliary actions",
                },
            )
    return result


def _df_rccsd_core_aot_functions(
    backend: str,
) -> tuple[tuple[RuntimeAotFunction, ...], RuntimeShapeSpec]:
    """Build dynamic-dimension DF-RCCSD core + virtual + Lambda/param VJP AOT specs."""
    from generative_compiler.tensor.runtime_aot import (
        RuntimeAotFunction,
        RuntimeShapeSpec,
        prepare_runtime_program,
    )

    rep_occ, rep_vir = 2, 3
    primal = build_ccsd_program(
        rep_occ,
        rep_vir,
        form="shared",
        diagnostics=False,
        external_virtual_correction=True,
    )
    retained = retained_response_programs(rep_occ, rep_vir)
    virtual_bundle = build_df_virtual_response_programs(rep_occ, rep_vir)
    shape_spec = RuntimeShapeSpec.from_spaces(
        dimensions=("nocc", "nvir"),
        simple_spaces={"occupied": "nocc", "virtual": "nvir"},
    )
    functions: list[RuntimeAotFunction] = [
        RuntimeAotFunction(
            "df_rccsd_core_primal",
            prepare_runtime_program(
                primal, backend=backend, preserve_reduction_order=False
            ),
        ),
        RuntimeAotFunction(
            "df_rccsd_virtual_primal",
            prepare_runtime_program(
                virtual_bundle.primal, backend=backend, preserve_reduction_order=False
            ),
        ),
        RuntimeAotFunction(
            "df_rccsd_virtual_amplitude_vjp",
            prepare_runtime_program(
                virtual_bundle.amplitude_vjp.program,
                backend=backend,
                preserve_reduction_order=False,
            ),
        ),
        RuntimeAotFunction(
            "df_rccsd_virtual_factor_vjp",
            prepare_runtime_program(
                virtual_bundle.factor_vjp.program,
                backend=backend,
                preserve_reduction_order=False,
            ),
        ),
    ]
    for key in (
        "rhs",
        "transpose",
        *(f"parameter_{name}" for name in RETAINED_PARAMETERS),
    ):
        functions.append(
            RuntimeAotFunction(
                f"df_rccsd_core_{key}",
                prepare_runtime_program(
                    retained[key], backend=backend, preserve_reduction_order=False
                ),
            )
        )
    return tuple(functions), shape_spec


def emit_df_rccsd_core_aot_cpu(
    *, namespace: str = "generativeqc::cc::df_rccsd_core_aot"
) -> str:
    """Emit dynamic-dimension BLAS-backed CPU AOT kernels for DF-RCCSD core + Lambda/param VJPs."""
    from generative_compiler.tensor.runtime_aot import emit_runtime_aot_cpu

    functions, shape_spec = _df_rccsd_core_aot_functions("cpu")
    return emit_runtime_aot_cpu(
        functions,
        shape_spec,
        namespace=namespace,
        banner="Generated by generativeqc_compiler.cc.df_lambda; do not edit.",
    )


def _df_rccsd_core_fp32_cuda_block(namespace: str) -> str:
    """Emit the strict FP32 Lambda-action CUDA namespace appended to DF-RCCSD core."""
    from generative_compiler.tensor.runtime_aot import (
        RuntimeAotFunction,
        RuntimeShapeSpec,
        prepare_runtime_program,
    )

    from .f12_runtime_aot import emit_f12_runtime_aot_cuda

    rep_occ, rep_vir = 2, 3
    retained = retained_response_programs(rep_occ, rep_vir)
    virtual_bundle = build_df_virtual_response_programs(rep_occ, rep_vir)
    shape_spec = RuntimeShapeSpec.from_spaces(
        dimensions=("nocc", "nvir"),
        simple_spaces={"occupied": "nocc", "virtual": "nvir"},
    )
    return emit_f12_runtime_aot_cuda(
        (
            RuntimeAotFunction(
                "df_rccsd_core_transpose_fp32",
                prepare_runtime_program(
                    retained["transpose"],
                    backend="cuda",
                    preserve_reduction_order=False,
                ),
            ),
            RuntimeAotFunction(
                "df_rccsd_virtual_amplitude_vjp_fp32",
                prepare_runtime_program(
                    virtual_bundle.amplitude_vjp.program,
                    backend="cuda",
                    preserve_reduction_order=False,
                ),
            ),
        ),
        shape_spec,
        namespace=f"{namespace}::fp32",
        scalar_type="float",
        include_header_preamble=False,
    )


def emit_df_rccsd_core_aot_cuda(
    *, namespace: str = "generativeqc::cc::df_rccsd_core_aot"
) -> str:
    """Emit dynamic-dimension cuBLAS-backed CUDA AOT kernels for DF-RCCSD core + Lambda/param VJPs."""
    from .f12_runtime_aot import emit_f12_runtime_aot_cuda

    functions, shape_spec = _df_rccsd_core_aot_functions("cuda")
    fp64_header = emit_f12_runtime_aot_cuda(
        functions,
        shape_spec,
        namespace=namespace,
        banner="Generated by generativeqc_compiler.cc.df_lambda; do not edit.",
    )
    fp32_header = _df_rccsd_core_fp32_cuda_block(namespace)
    return f"{fp64_header}\n{fp32_header}"


def emit_df_rccsd_core_aot_cpu_split(
    *,
    header_include: str,
    shard_count: int = 3,
    namespace: str = "generativeqc::cc::df_rccsd_core_aot",
) -> tuple[str, tuple[str, ...]]:
    """Emit compact declaration header + parallel CPU `.cpp` shards for DF-RCCSD core."""
    from generative_compiler.tensor.runtime_aot import emit_runtime_aot_cpu_split

    functions, shape_spec = _df_rccsd_core_aot_functions("cpu")
    return emit_runtime_aot_cpu_split(
        functions,
        shape_spec,
        namespace=namespace,
        header_include=header_include,
        shard_count=shard_count,
        banner="Generated by generativeqc_compiler.cc.df_lambda; do not edit.",
    )


def emit_df_rccsd_core_aot_cuda_split(
    *,
    header_include: str,
    shard_count: int = 3,
    namespace: str = "generativeqc::cc::df_rccsd_core_aot",
) -> tuple[str, tuple[str, ...]]:
    """Emit compact declaration header + parallel CUDA `.cu` shards for DF-RCCSD core."""
    from generative_compiler.tensor.runtime_aot import emit_runtime_aot_cuda_split

    functions, shape_spec = _df_rccsd_core_aot_functions("cuda")
    hdr, shards = emit_runtime_aot_cuda_split(
        functions,
        shape_spec,
        namespace=namespace,
        header_include=header_include,
        shard_count=shard_count,
        banner="Generated by generativeqc_compiler.cc.df_lambda; do not edit.",
    )
    fp32_block = _df_rccsd_core_fp32_cuda_block(namespace)
    full_hdr = (
        f"{hdr}\n"
        "#ifndef GENERATIVEQC_AOT_SHARD_IMPLEMENTATION\n"
        "#include <cmath>\n"
        "#include <string>\n"
        f"{fp32_block}\n"
        "#endif  // GENERATIVEQC_AOT_SHARD_IMPLEMENTATION\n"
    )
    guarded_shards = tuple(
        f"#define GENERATIVEQC_AOT_SHARD_IMPLEMENTATION 1\n{shard}" for shard in shards
    )
    return full_hdr, guarded_shards


def _build_hoisted_df_auxiliary_tiled_programs(
    nocc: int = 12, nvir: int = 120, naux: int = 8
) -> tuple[Program, Program, Program]:
    """Lift df_hoist prepare/auxiliary/core to Q-tiled auxiliary slices (no O(O^3 V^3) in Q)."""
    from fractions import Fraction
    from string import ascii_letters

    from generative_compiler.tensor import (
        Index,
        IndexSpace,
        Symmetry,
        TensorSpec,
        add,
        einsum,
        input_tensor,
    )

    from .df_hoist import build_df_auxiliary_reduction_programs

    hoist = build_df_auxiliary_reduction_programs(nocc, nvir)
    aux_prog = hoist.auxiliary
    q_space = IndexSpace("df_aux", "auxiliary", naux)
    in_map: dict[Node, Node] = {}
    for node in aux_prog.dependency_order:
        if node.op == "input":
            name = node.attrs["name"]
            if name in ("bov", "bvv"):
                idx = (Index("q", q_space),) + node.spec.indices
                sym = tuple(
                    Symmetry((0, *(p + 1 for p in s.permutation)))
                    for s in node.spec.symmetries
                )
                in_map[node] = input_tensor(
                    name,
                    TensorSpec(
                        idx,
                        symmetries=sym,
                        role=node.spec.role,
                        differentiable=node.spec.differentiable,
                        representation=node.spec.representation,
                    ),
                )
            else:
                in_map[node] = node
        elif node.op == "add":
            in_map[node] = add(
                *(in_map[c] for c in node.inputs),
                coefficients=tuple(Fraction(*c) for c in node.attrs["coefficients"]),
            )
        elif node.op == "einsum":
            used = {ascii_letters[x] for labs in node.attrs["labels"] for x in labs}
            q_ch = next(c for c in ascii_letters if c not in used)
            operands = []
            labels = []
            has_q = False
            for c, labs in zip(node.inputs, node.attrs["labels"], strict=True):
                mc = in_map[c]
                w = "".join(ascii_letters[x] for x in labs)
                if any(i.space.kind == "auxiliary" for i in mc.spec.indices):
                    w = q_ch + w
                    has_q = True
                operands.append(mc)
                labels.append(w)
            out_w = "".join(ascii_letters[x] for x in node.attrs["output"])
            if has_q and node not in aux_prog.outputs.values():
                out_w = q_ch + out_w
            in_map[node] = einsum(
                ",".join(labels) + "->" + out_w,
                *operands,
                coefficient=Fraction(*node.attrs["coefficient"]),
            )
        else:
            raise ValueError(f"unexpected op in df_hoist.auxiliary: {node.op!r}")

    final_outs = {}
    for k, v in aux_prog.outputs.items():
        mv = in_map[v]
        if any(i.space.kind == "auxiliary" for i in mv.spec.indices):
            w = "".join(ascii_letters[i] for i in range(len(mv.spec.indices)))
            mv = einsum(f"{w}->{w[1:]}", mv)
        final_outs[k] = mv

    no_d05_aux = optimize(
        reassociate_einsums(
            Program(
                {k: v for k, v in final_outs.items() if k != "df_D05_vv_ladder"},
                provenance=dict(aux_prog.provenance),
            ),
            max_intermediate_axes={"virtual": 2},
        )
    )
    if any(
        sum(i.space.kind == "virtual" for i in n.spec.indices) > 2
        for n in no_d05_aux.live_nodes
    ):
        raise ValueError(
            "DF hoisted tiled auxiliary schedule reconstructed >2 virtual axes"
        )
    return hoist.prepare, no_d05_aux, hoist.core


def _build_symmetric_d05_programs(
    npair: int = 16, nocc: int = 14, nvir: int = 120, naux: int = 16
) -> tuple[Program, Program]:
    """Build upper-triangle (i <= j) particle-exchange symmetric D05_vv_ladder programs.

    Uses M[q,a,c] = B_vv[q,a,c] - sum_k t1[k,a] B_ov[q,k,c], so:
      D05[p,a,b] = sum_q (M[q,a,c] M[q,b,d] - S[q,a,c] S[q,b,d]) tau[p,c,d],
    where S*S*tau is factored through H[p,k,l] = sum_{q,c,d} B_ov[q,k,c] B_ov[q,l,d] tau[p,c,d]
    of rank O << V, cutting total D05_vv_ladder FLOPs by >2.1x with exact equivalence.
    """
    from fractions import Fraction

    from generative_compiler.tensor import (
        Index,
        IndexSpace,
        TensorSpec,
        add,
        einsum,
        input_tensor,
    )

    p_sp = IndexSpace("pair", "pair", npair)
    o_sp = IndexSpace("occupied", "occupied", nocc)
    v_sp = IndexSpace("virtual", "virtual", nvir)
    q_sp = IndexSpace("df_aux", "auxiliary", naux)

    bov = input_tensor(
        "bov",
        TensorSpec(
            (Index("q", q_sp), Index("k", o_sp), Index("c", v_sp)),
            role="parameter",
            representation="restricted_spatial",
        ),
    )
    bvv = input_tensor(
        "bvv",
        TensorSpec(
            (Index("q", q_sp), Index("a", v_sp), Index("c", v_sp)),
            role="parameter",
            representation="restricted_spatial",
        ),
    )
    t1 = input_tensor(
        "t1",
        TensorSpec(
            (Index("k", o_sp), Index("a", v_sp)),
            role="parameter",
            representation="restricted_spatial",
        ),
    )
    tau_p = input_tensor(
        "tau_p",
        TensorSpec(
            (Index("p", p_sp), Index("c", v_sp), Index("d", v_sp)),
            role="parameter",
            representation="restricted_spatial",
        ),
    )
    s_eff = einsum("ka,qkc->qac", t1, bov)
    m_eff = add(bvv, s_eff, coefficients=(Fraction(1), Fraction(-1)))
    x_mid = einsum("qac,pcd->paqd", m_eff, tau_p)
    y_p = einsum("paqd,qbd->pab", x_mid, m_eff)
    g_mid = einsum("qkc,pcd->pkqd", bov, tau_p)
    h_p = einsum("pkqd,qld->pkl", g_mid, bov)
    tile_prog = optimize(
        reassociate_einsums(
            Program({"y_p": y_p, "h_p": h_p}),
            max_intermediate_axes={"virtual": 2},
        )
    )

    y_in = input_tensor(
        "y_p",
        TensorSpec(
            (Index("p", p_sp), Index("a", v_sp), Index("b", v_sp)),
            role="parameter",
            representation="restricted_spatial",
        ),
    )
    h_in = input_tensor(
        "h_p",
        TensorSpec(
            (Index("p", p_sp), Index("k", o_sp), Index("l", o_sp)),
            role="parameter",
            representation="restricted_spatial",
        ),
    )
    t1_fin = input_tensor(
        "t1",
        TensorSpec(
            (Index("k", o_sp), Index("a", v_sp)),
            role="parameter",
            representation="restricted_spatial",
        ),
    )
    corr_p = einsum("ka,lb,pkl->pab", t1_fin, t1_fin, h_in)
    d05_p = add(y_in, corr_p, coefficients=(Fraction(1), Fraction(-1)))
    fin_prog = optimize(
        reassociate_einsums(
            Program({"d05_p": d05_p}),
            max_intermediate_axes={"virtual": 2},
        )
    )
    return tile_prog, fin_prog


def _paired_virtual_term(term: Node) -> tuple | None:
    """Key a packed doubles contraction modulo simultaneous pair exchange (1, 0, 3, 2).

    Matches both direct ``einsum`` nodes and ``transpose(einsum)`` nodes where one
    operand is ``bar_df_virtual_doubles`` (optionally transposed and/or wrapped in
    unit ``add``s) and the simultaneous exchange produces a distinct axis view.
    """
    outer_attrs = None
    outer_sig = None
    product = term
    if term.op == "transpose":
        outer_attrs = term.attributes
        outer_sig = term.spec.signature
        product = term.inputs[0]
    if product.op != "einsum" or len(product.inputs) != 2:
        return None
    exchange = (1, 0, 3, 2)
    for pos in (0, 1):
        op = product.inputs[pos]
        seed = op
        axes = (0, 1, 2, 3)
        if op.op == "transpose":
            seed = op.inputs[0]
            axes = op.attrs["axes"]
        source = seed
        while source.op == "add" and source.attrs["coefficients"] == ((1, 1),):
            source = source.inputs[0]
        if source.op != "input" or source.attrs["name"] != "bar_df_virtual_doubles":
            continue
        if tuple(i.space.name for i in source.spec.indices) != (
            "occupied",
            "occupied",
            "virtual",
            "virtual",
        ):
            continue
        mate = tuple(exchange[i] for i in axes)
        if mate == axes:
            continue
        other = product.inputs[1 - pos]
        other_key: object = other
        if other.op == "transpose":
            other_key = (other.inputs[0], other.attributes, other.spec.signature)
        return (
            pos,
            seed,
            min(axes, mate),
            op.spec.signature,
            other_key,
            product.attributes,
            product.spec.signature,
            outer_attrs,
            outer_sig,
        )
    return None


def _paired_virtual_pullback(short_q: Program) -> Program:
    """Specialize the packed FP64 VJP for bitwise pair-symmetric doubles seeds.

    The caller checks the finite seed before dispatch. Shares contractions that
    differ only by simultaneous ``(1, 0, 3, 2)`` pair exchange on
    ``bar_df_virtual_doubles`` while keeping every downstream addition order and
    every surviving GEMM's packing/reduction order intact.
    """
    mapped: dict[Node, Node] = {}
    seen_terms: dict[tuple, Node] = {}
    shared = 0
    for node in short_q.dependency_order:
        inputs = tuple(mapped[i] for i in node.inputs)
        rebuilt = node if inputs == node.inputs else replace(node, inputs=inputs)
        key = _paired_virtual_term(rebuilt)
        if key is not None:
            prior = seen_terms.get(key)
            if prior is not None:
                mapped[node] = prior
                shared += 1
                continue
            seen_terms[key] = rebuilt
        mapped[node] = rebuilt
    if not shared:
        raise ValueError("no paired doubles contractions in short-Q graph")
    return Program(
        {name: mapped[node] for name, node in short_q.outputs.items()},
        provenance={
            **short_q.provenance,
            "pair_symmetric_doubles_seed": [1, 0, 3, 2],
            "paired_terms": shared,
        },
    )


def _build_hoisted_df_vjp_programs(
    hoist_prep: Program, hoist_aux_no_d05: Program, hoist_core: Program
) -> tuple[Program, Program, Program, Program]:
    """Derive memory-bounded (<=2 virtual axes) reverse-mode VJP programs for hoisted DF-RCCSD."""
    aux_outputs = (
        "df_singles_residual",
        "df_Lvv",
        "df_Wvoov",
        "df_Wvovo",
        "df_Xv",
    )

    def _bound_vjp(
        prog: Program, outs: tuple[str, ...], ins: tuple[str, ...], tag: str
    ) -> Program:
        vjp = transpose_program(prog, outs, inputs=ins).program
        prepared = optimize(
            reassociate_einsums(vjp, max_intermediate_axes={"virtual": 2})
        )
        if any(
            sum(i.space.kind == "virtual" for i in n.spec.indices) > 2
            for n in prepared.live_nodes
        ):
            raise ValueError(f"DF hoisted VJP {tag!r} reconstructed >2 virtual axes")
        return Program(
            prepared.outputs,
            provenance={
                **prepared.provenance,
                "native_execution_order": "dependencies",
            },
        )

    prep_vjp = _bound_vjp(hoist_prep, ("df_tau",), ("t1", "t2"), "prepare_vjp")
    aux_amp_vjp = _bound_vjp(hoist_aux_no_d05, aux_outputs, ("t1", "t2"), "aux_amp_vjp")
    aux_fac_vjp = _bound_vjp(
        hoist_aux_no_d05, aux_outputs, ("bov", "bvv"), "aux_fac_vjp"
    )
    core_vjp = _bound_vjp(
        hoist_core,
        ("singles_residual", "doubles_residual"),
        (
            "t1",
            "t2",
            "df_singles_residual",
            "df_Lvv",
            "df_D05_vv_ladder",
            "df_Wvoov",
            "df_Wvovo",
            "df_Xv",
        ),
        "core_vjp",
    )
    return prep_vjp, aux_amp_vjp, aux_fac_vjp, core_vjp


def emit_df_rccsd_virtual_tiled_aot_cuda(
    *, namespace: str = "generativeqc::cc::df_rccsd_tiled_aot"
) -> str:
    """Emit dynamic-shape CUDA/cuBLAS AOT auxiliary-tiled & hoisted DF-RCCSD virtual kernels."""
    from generative_compiler.tensor.runtime_aot import (
        RuntimeAotFunction,
        RuntimeShapeSpec,
        prepare_runtime_program,
    )

    from .f12_runtime_aot import F12RuntimeAotFunction, emit_f12_runtime_aot_cuda

    tiled_bundle = build_df_virtual_tiled_response_programs(2, 3, 5)
    hoist_prep, hoist_aux_no_d05, hoist_core = (
        _build_hoisted_df_auxiliary_tiled_programs(12, 120, 8)
    )
    hoist_prep_vjp, hoist_aux_amp_vjp, hoist_aux_fac_vjp, hoist_core_vjp = (
        _build_hoisted_df_vjp_programs(hoist_prep, hoist_aux_no_d05, hoist_core)
    )
    hoist_aux_prepared = prepare_runtime_program(
        hoist_aux_no_d05, backend="cuda", preserve_reduction_order=False
    )
    hoist_prep_vjp_prepared = prepare_runtime_program(
        hoist_prep_vjp, backend="cuda", preserve_reduction_order=False
    )
    hoist_aux_amp_vjp_prepared = prepare_runtime_program(
        hoist_aux_amp_vjp, backend="cuda", preserve_reduction_order=False
    )
    hoist_aux_fac_vjp_prepared = prepare_runtime_program(
        hoist_aux_fac_vjp, backend="cuda", preserve_reduction_order=False
    )
    hoist_core_vjp_prepared = prepare_runtime_program(
        hoist_core_vjp, backend="cuda", preserve_reduction_order=False
    )
    d05_tile, d05_fin = _build_symmetric_d05_programs(16, 14, 120, 16)
    d05_tile_prepared = prepare_runtime_program(
        d05_tile, backend="cuda", preserve_reduction_order=False
    )
    d05_fin_prepared = prepare_runtime_program(
        d05_fin, backend="cuda", preserve_reduction_order=False
    )
    tiled_shape = RuntimeShapeSpec.from_spaces(
        dimensions=("nocc", "nvir", "naux"),
        simple_spaces={"occupied": "nocc", "virtual": "nvir", "df_aux": "naux"},
    )
    d05_shape = RuntimeShapeSpec.from_spaces(
        dimensions=("npair", "nocc", "nvir", "naux"),
        simple_spaces={
            "pair": "npair",
            "occupied": "nocc",
            "virtual": "nvir",
            "df_aux": "naux",
        },
    )
    short_q = prepare_runtime_program(
        build_df_virtual_tiled_response_programs(8, 120, 4).amplitude_vjp.program,
        backend="cuda",
        preserve_reduction_order=False,
    )
    tiled_amp_vjp_prepared = prepare_runtime_program(
        tiled_bundle.amplitude_vjp.program,
        backend="cuda",
        preserve_reduction_order=False,
    )
    pair_q = _paired_virtual_pullback(short_q)
    tiled_fns = (
        RuntimeAotFunction(
            "df_rccsd_virtual_tiled_primal",
            prepare_runtime_program(
                tiled_bundle.primal, backend="cuda", preserve_reduction_order=False
            ),
        ),
        RuntimeAotFunction(
            "df_rccsd_virtual_tiled_amp_vjp",
            tiled_amp_vjp_prepared,
        ),
        # Same equations and FP64 reduction policy. Short auxiliary tiles
        # favor a different association of the occupied/virtual indices.
        RuntimeAotFunction("df_rccsd_virtual_short_q_amp_vjp", short_q),
        RuntimeAotFunction("df_rccsd_virtual_pair_q_amp_vjp", pair_q),
        RuntimeAotFunction(
            "df_rccsd_virtual_tiled_fac_vjp",
            prepare_runtime_program(
                tiled_bundle.factor_vjp.program,
                backend="cuda",
                preserve_reduction_order=False,
            ),
        ),
        RuntimeAotFunction(
            "df_rccsd_hoist_prepare",
            prepare_runtime_program(
                hoist_prep, backend="cuda", preserve_reduction_order=False
            ),
        ),
        F12RuntimeAotFunction(
            "df_rccsd_hoist_aux_no_d05_tiled",
            hoist_aux_prepared,
            fuse_ordered_outer_sums=True,
        ),
        RuntimeAotFunction(
            "df_rccsd_hoist_core",
            prepare_runtime_program(
                hoist_core, backend="cuda", preserve_reduction_order=False
            ),
        ),
        RuntimeAotFunction(
            "df_rccsd_hoist_prepare_vjp",
            hoist_prep_vjp_prepared,
        ),
        RuntimeAotFunction(
            "df_rccsd_hoist_aux_no_d05_amp_vjp",
            hoist_aux_amp_vjp_prepared,
        ),
        RuntimeAotFunction(
            "df_rccsd_hoist_aux_no_d05_fac_vjp",
            hoist_aux_fac_vjp_prepared,
        ),
        RuntimeAotFunction(
            "df_rccsd_hoist_core_vjp",
            hoist_core_vjp_prepared,
        ),
    )
    fp64_header = emit_f12_runtime_aot_cuda(
        tiled_fns,
        tiled_shape,
        namespace=namespace,
        banner="Auxiliary-tiled & hoisted DF-RCCSD CUDA AOT kernels (generated by df_lambda).",
    )
    fp32_aux_header = emit_f12_runtime_aot_cuda(
        (
            F12RuntimeAotFunction(
                "df_rccsd_hoist_aux_no_d05_tiled_fp32",
                hoist_aux_prepared,
                fuse_ordered_outer_sums=True,
            ),
            RuntimeAotFunction(
                "df_rccsd_hoist_prepare_vjp_fp32",
                hoist_prep_vjp_prepared,
            ),
            RuntimeAotFunction(
                "df_rccsd_hoist_aux_no_d05_amp_vjp_fp32",
                hoist_aux_amp_vjp_prepared,
            ),
            RuntimeAotFunction(
                "df_rccsd_hoist_core_vjp_fp32",
                hoist_core_vjp_prepared,
            ),
            RuntimeAotFunction(
                "df_rccsd_virtual_tiled_amp_vjp_fp32",
                tiled_amp_vjp_prepared,
            ),
            RuntimeAotFunction(
                "df_rccsd_virtual_short_q_amp_vjp_fp32",
                short_q,
            ),
            RuntimeAotFunction(
                "df_rccsd_virtual_pair_q_amp_vjp_fp32",
                pair_q,
            ),
        ),
        tiled_shape,
        namespace=f"{namespace}::fp32",
        scalar_type="float",
        include_header_preamble=False,
    )
    d05_fp64_header = emit_f12_runtime_aot_cuda(
        (
            RuntimeAotFunction("df_rccsd_d05_sym_tile", d05_tile_prepared),
            RuntimeAotFunction("df_rccsd_d05_sym_finalize", d05_fin_prepared),
        ),
        d05_shape,
        namespace=f"{namespace}::d05_sym",
        include_header_preamble=False,
    )
    d05_fp32_header = emit_f12_runtime_aot_cuda(
        (RuntimeAotFunction("df_rccsd_d05_sym_tile_fp32", d05_tile_prepared),),
        d05_shape,
        namespace=f"{namespace}::d05_sym_fp32",
        scalar_type="float",
        include_header_preamble=False,
    )
    return f"{fp64_header}\n{fp32_aux_header}\n{d05_fp64_header}\n{d05_fp32_header}"
