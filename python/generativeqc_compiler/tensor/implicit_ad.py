"""Unified multi-block implicit differentiation, Lagrangian synthesis, and 2nd-order HVP.

Given a scalar energy program ``E(x_1, ..., x_k, q_1, ..., q_m)`` and a coupled
stationarity / residual program ``R_1(x, q) = 0, ..., R_k(x, q) = 0`` in pure
TensorIR, this module automatically synthesizes:

1. **Lagrangian program**:
   ``L(x, lambda, q) = E(x, q) + sum_a <lambda_a, R_a(x, q)>``
2. **1st-order total gradient plan** (:class:`ImplicitFirstOrderPlan`):
   - ``lagrangian``: ``L(x, lambda, q)``
   - ``state_gradient``: ``dE/dx_a`` (RHS ``-dE/dx`` for the Z-vector / Lambda system)
   - ``residual_jvp``: ``J_x v = (dR/dx) v``
   - ``residual_vjp``: ``J_x^T lambda = (dR/dx)^T lambda``
   - ``total_gradient``: ``dL/dq = dE/dq + (dR/dq)^T lambda``
3. **2nd-order Hessian-Vector Product (HVP) plan** (:class:`ImplicitSecondOrderPlan`):
   Differentiating the stationarity conditions ``R(x*, q) = 0`` and
   ``L_x(x*, lambda*, q) = 0`` along a parameter direction ``dq`` via
   forward-over-reverse (JVP-over-VJP) in pure TensorIR yields:
   - ``response_rhs``: ``-R_q(x*, q) dq`` for solving ``R_x dx = -R_q dq``
   - ``adjoint_response_rhs``: ``-(L_xx dx + L_xq dq)`` for solving
     ``R_x^T dlambda = -(L_xx dx + L_xq dq)``
   - ``total_hvp``: ``L_qq dq + L_qx dx + L_q_lambda dlambda = (d^2 E / dq^2) dq``

All synthesized stages are pure, immutable, backend-neutral TensorIR
:class:`~generativeqc_compiler.tensor.program.Program` instances that can be
lowered directly to CPU or CUDA AOT.  Reference evaluation accepts explicit
linear-solver callbacks without importing any solver or native runtime.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import TYPE_CHECKING

import numpy as np

from generativeqc_compiler.common.provenance import canonical_hash

from .ad_program import ALPHABET, _rebuild, linearize, transpose_program
from .interpreter import execute
from .ir import Node, add, einsum, input_tensor
from .program import Program

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from .types import TensorSpec

_MULTIPLIER_PREFIX = "lambda_"
_TANGENT_PREFIX = "d_"


def _live_inputs(program: Program) -> dict[str, Node]:
    return {
        node.attrs["name"]: node for node in program.live_nodes if node.op == "input"
    }


def _inner_product(left: Node, right: Node) -> Node:
    """Emit exact Frobenius inner product <left, right> as a scalar TensorIR node."""
    rank = len(left.spec.indices)
    if rank != len(right.spec.indices):
        raise ValueError("inner product operands must have matching rank")
    if rank == 0:
        return einsum(",->", left, right)
    if rank > len(ALPHABET):
        raise ValueError("tensor rank exceeds alphabetic einsum label budget")
    labels = ALPHABET[:rank]
    return einsum(f"{labels},{labels}->", left, right)


def _negate(node: Node) -> Node:
    return add(node, coefficients=(-1,))


def _unify_inputs(
    program: Program, shared_inputs: Mapping[str, Node]
) -> dict[str, Node]:
    """Rebuild ``program`` so every input node with a shared name shares exact object identity."""
    substitutions: dict[Node, Node] = {}
    for node in program.nodes:
        if node.op == "input":
            name = node.attrs["name"]
            if name in shared_inputs:
                target = shared_inputs[name]
                if tuple(i.domain for i in node.spec.indices) != tuple(
                    i.domain for i in target.spec.indices
                ):
                    raise ValueError(
                        f"input {name!r} has mismatched index domains across energy and residual programs"
                    )
                if node.spec.dtype != target.spec.dtype:
                    raise ValueError(
                        f"input {name!r} has mismatched dtype across energy and residual programs"
                    )
                substitutions[node] = target
    rebuilt = _rebuild(program, substitutions)
    return dict(rebuilt.outputs)


@dataclass(frozen=True)
class CoupledImplicitSpec:
    """Multi-block coupled energy + stationarity residual specification.

    ``state_names`` and ``residual_names`` are paired one-to-one: residual block
    ``residual_names[a]`` must match the index domains of state block
    ``state_names[a]``.  Optional ``symmetries`` documents declared permutation
    symmetries per state/parameter name for downstream projection/verification.
    """

    energy_program: Program
    residual_program: Program
    state_names: tuple[str, ...]
    residual_names: tuple[str, ...]
    parameter_names: tuple[str, ...]
    energy_name: str = "energy"
    symmetries: tuple[tuple[str, tuple[tuple[int, ...], ...]], ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.energy_program, Program):
            raise TypeError("energy_program must be a TensorIR Program")
        if not isinstance(self.residual_program, Program):
            raise TypeError("residual_program must be a TensorIR Program")
        if self.energy_name not in self.energy_program.outputs:
            raise ValueError(f"energy_program must expose output {self.energy_name!r}")
        if self.energy_program.outputs[self.energy_name].spec.indices:
            raise ValueError("energy output must be a scalar (rank 0) tensor")

        state_names = tuple(self.state_names)
        residual_names = tuple(self.residual_names)
        parameter_names = tuple(self.parameter_names)
        if not state_names:
            raise ValueError("CoupledImplicitSpec requires at least one state block")
        if len(state_names) != len(residual_names):
            raise ValueError("state_names and residual_names must have equal length")
        if not parameter_names:
            raise ValueError("CoupledImplicitSpec requires at least one parameter")
        if len(set(state_names)) != len(state_names):
            raise ValueError("duplicate state block name")
        if len(set(residual_names)) != len(residual_names):
            raise ValueError("duplicate residual block name")
        if len(set(parameter_names)) != len(parameter_names):
            raise ValueError("duplicate parameter name")
        if set(state_names) & set(parameter_names):
            raise ValueError("state names and parameter names must be disjoint")

        r_inputs = _live_inputs(self.residual_program)
        e_inputs = _live_inputs(self.energy_program)
        all_inputs = {**e_inputs, **r_inputs}
        for name in all_inputs:
            if name.startswith(_MULTIPLIER_PREFIX):
                raise ValueError(
                    f"input name {name!r} conflicts with reserved multiplier prefix {_MULTIPLIER_PREFIX!r}"
                )

        for st, res in zip(state_names, residual_names, strict=True):
            if st not in r_inputs or not r_inputs[st].spec.differentiable:
                raise ValueError(
                    f"state {st!r} must be a live differentiable input of residual_program"
                )
            if res not in self.residual_program.outputs:
                raise ValueError(f"residual_program must expose output {res!r}")
            st_spec = r_inputs[st].spec
            res_spec = self.residual_program.outputs[res].spec
            if tuple(i.domain for i in st_spec.indices) != tuple(
                i.domain for i in res_spec.indices
            ):
                raise ValueError(
                    f"state {st!r} and residual {res!r} must have matching index domains"
                )
            if st_spec.dtype != "float64" or res_spec.dtype != "float64":
                raise NotImplementedError("coupled implicit AD requires float64 blocks")

        for param in parameter_names:
            if param not in all_inputs:
                raise ValueError(
                    f"parameter {param!r} must appear in energy_program or residual_program"
                )
            if not all_inputs[param].spec.differentiable:
                raise ValueError(f"parameter {param!r} must be differentiable")

        for sym_name, perms in self.symmetries:
            if sym_name not in all_inputs:
                raise ValueError(f"symmetry declared for unknown tensor {sym_name!r}")
            rank = len(all_inputs[sym_name].spec.indices)
            for perm in perms:
                if sorted(perm) != list(range(rank)):
                    raise ValueError(
                        f"invalid permutation {perm!r} for rank-{rank} tensor {sym_name!r}"
                    )

        object.__setattr__(self, "state_names", state_names)
        object.__setattr__(self, "residual_names", residual_names)
        object.__setattr__(self, "parameter_names", parameter_names)

    @property
    def multiplier_names(self) -> tuple[str, ...]:
        return tuple(f"{_MULTIPLIER_PREFIX}{res}" for res in self.residual_names)

    @property
    def state_specs(self) -> Mapping[str, TensorSpec]:
        r_inputs = _live_inputs(self.residual_program)
        return MappingProxyType(
            {name: r_inputs[name].spec for name in self.state_names}
        )

    @property
    def parameter_specs(self) -> Mapping[str, TensorSpec]:
        all_inputs = {
            **_live_inputs(self.energy_program),
            **_live_inputs(self.residual_program),
        }
        return MappingProxyType(
            {name: all_inputs[name].spec for name in self.parameter_names}
        )

    @property
    def identity(self) -> str:
        return canonical_hash(
            {
                "schema": "generativeqc.tensor.coupled-implicit-spec.v1",
                "energy_hash": self.energy_program.logical_hash,
                "residual_hash": self.residual_program.logical_hash,
                "state_names": list(self.state_names),
                "residual_names": list(self.residual_names),
                "parameter_names": list(self.parameter_names),
                "energy_name": self.energy_name,
                "symmetries": [
                    (name, [list(p) for p in perms]) for name, perms in self.symmetries
                ],
            }
        )


def synthesize_lagrangian(spec: CoupledImplicitSpec) -> Program:
    """Synthesize pure TensorIR ``L(x, lambda, q) = E(x, q) + sum_a <lambda_a, R_a(x, q)>``."""
    e_inputs = _live_inputs(spec.energy_program)
    r_inputs = _live_inputs(spec.residual_program)
    shared: dict[str, Node] = {}
    for name in sorted(set(e_inputs) | set(r_inputs)):
        base = r_inputs.get(name) or e_inputs[name]
        diff = bool(
            (name in e_inputs and e_inputs[name].spec.differentiable)
            or (name in r_inputs and r_inputs[name].spec.differentiable)
        )
        shared[name] = input_tensor(
            name, replace(base.spec, role="input", differentiable=diff)
        )

    e_outputs = _unify_inputs(spec.energy_program, shared)
    r_outputs = _unify_inputs(spec.residual_program, shared)

    terms: list[Node] = [e_outputs[spec.energy_name]]
    for res_name, mult_name in zip(
        spec.residual_names, spec.multiplier_names, strict=True
    ):
        res_node = r_outputs[res_name]
        lam = input_tensor(
            mult_name,
            replace(res_node.spec, role="input", differentiable=True, symmetries=()),
        )
        terms.append(_inner_product(lam, res_node))

    lagrangian = add(*terms) if len(terms) > 1 else terms[0]
    return Program(
        {"lagrangian": lagrangian},
        provenance={"coupled_implicit_spec": spec.identity, "stage": "lagrangian"},
    )


@dataclass(frozen=True)
class ImplicitFirstOrderPlan:
    """Pure TensorIR programs for 1st-order coupled implicit differentiation."""

    spec: CoupledImplicitSpec
    lagrangian: Program
    state_gradient: Program
    residual_jvp: Program
    residual_vjp: Program
    total_gradient: Program
    identity: str


def compile_implicit_first_order(spec: CoupledImplicitSpec) -> ImplicitFirstOrderPlan:
    """Synthesize all TensorIR programs for 1st-order coupled implicit gradients."""
    lagrangian = synthesize_lagrangian(spec)

    # 1) dE/dx_a (negated for RHS of R_x^T lambda = -dE/dx)
    e_vjp = transpose_program(
        spec.energy_program, [spec.energy_name], inputs=spec.state_names
    ).program
    state_grad_outputs = {
        f"rhs_{st}": _negate(e_vjp.outputs[f"bar_{st}"]) for st in spec.state_names
    }
    state_gradient = Program(
        state_grad_outputs,
        provenance={"coupled_implicit_spec": spec.identity, "stage": "state_gradient"},
    )

    # 2) Forward residual Jacobian-vector product J_x v
    residual_jvp = linearize(spec.residual_program, spec.state_names).program

    # 3) Adjoint residual Jacobian-transpose-vector product J_x^T lambda
    residual_vjp = transpose_program(
        spec.residual_program, spec.residual_names, inputs=spec.state_names
    ).program

    # 4) Total gradient dL/dq = dE/dq + (dR/dq)^T lambda
    total_gradient = transpose_program(
        lagrangian, ["lagrangian"], inputs=spec.parameter_names
    ).program

    identity = canonical_hash(
        {
            "schema": "generativeqc.tensor.implicit-first-order-plan.v1",
            "spec": spec.identity,
            "lagrangian": lagrangian.logical_hash,
            "state_gradient": state_gradient.logical_hash,
            "residual_jvp": residual_jvp.logical_hash,
            "residual_vjp": residual_vjp.logical_hash,
            "total_gradient": total_gradient.logical_hash,
        }
    )
    return ImplicitFirstOrderPlan(
        spec=spec,
        lagrangian=lagrangian,
        state_gradient=state_gradient,
        residual_jvp=residual_jvp,
        residual_vjp=residual_vjp,
        total_gradient=total_gradient,
        identity=identity,
    )


@dataclass(frozen=True)
class ImplicitSecondOrderPlan:
    """Pure TensorIR programs for exact 2nd-order coupled implicit Hessian-Vector Products.

    Synthesized via JVP-over-VJP (forward-over-reverse) of the Lagrangian
    stationarity system ``R(x*, q) = 0`` and ``L_x(x*, lambda*, q) = 0``.
    """

    spec: CoupledImplicitSpec
    first_order: ImplicitFirstOrderPlan
    response_rhs: Program
    adjoint_response_rhs: Program
    total_hvp: Program
    identity: str


def compile_implicit_second_order(spec: CoupledImplicitSpec) -> ImplicitSecondOrderPlan:
    """Synthesize exact 2nd-order HVP TensorIR programs via JVP-over-VJP."""
    first = compile_implicit_first_order(spec)

    # 1) Response RHS: -R_q(x*, q) dq for solving R_x dx = -R_q dq
    r_jvp_q = linearize(spec.residual_program, spec.parameter_names).program
    response_rhs = Program(
        {
            f"rhs_{res}": _negate(r_jvp_q.outputs[f"{_TANGENT_PREFIX}{res}"])
            for res in spec.residual_names
        },
        provenance={"coupled_implicit_spec": spec.identity, "stage": "response_rhs"},
    )

    # 2) 2nd-order adjoint response RHS: -(L_xx dx + L_xq dq) for R_x^T dlambda = rhs.
    #    Obtained by linearizing grad_x(L) along (x_1..x_k, q_1..q_m)!
    grad_x_L = transpose_program(
        first.lagrangian, ["lagrangian"], inputs=spec.state_names
    ).program
    lin_grad_x = linearize(grad_x_L, (*spec.state_names, *spec.parameter_names)).program
    adjoint_response_rhs = Program(
        {
            f"rhs_{st}": _negate(lin_grad_x.outputs[f"{_TANGENT_PREFIX}bar_{st}"])
            for st in spec.state_names
        },
        provenance={
            "coupled_implicit_spec": spec.identity,
            "stage": "adjoint_response_rhs",
        },
    )

    # 3) Total HVP: d/dt [L_q(x*, lambda*, q)] = L_qq dq + L_qx dx + L_q_lambda dlambda
    #    Obtained by linearizing grad_q(L) along (x, lambda, q)!
    lin_grad_q = linearize(
        first.total_gradient,
        (*spec.state_names, *spec.multiplier_names, *spec.parameter_names),
    ).program
    total_hvp = Program(
        {
            f"hvp_{param}": lin_grad_q.outputs[f"{_TANGENT_PREFIX}bar_{param}"]
            for param in spec.parameter_names
        },
        provenance={"coupled_implicit_spec": spec.identity, "stage": "total_hvp"},
    )

    identity = canonical_hash(
        {
            "schema": "generativeqc.tensor.implicit-second-order-plan.v1",
            "first_order": first.identity,
            "response_rhs": response_rhs.logical_hash,
            "adjoint_response_rhs": adjoint_response_rhs.logical_hash,
            "total_hvp": total_hvp.logical_hash,
        }
    )
    return ImplicitSecondOrderPlan(
        spec=spec,
        first_order=first,
        response_rhs=response_rhs,
        adjoint_response_rhs=adjoint_response_rhs,
        total_hvp=total_hvp,
        identity=identity,
    )


def _flatten_blocks(
    blocks: Mapping[str, np.ndarray], names: tuple[str, ...]
) -> np.ndarray:
    return np.concatenate(
        [np.asarray(blocks[n], dtype=np.float64).ravel() for n in names]
    )


def _unflatten_blocks(
    vec: np.ndarray,
    names: tuple[str, ...],
    shapes: Mapping[str, tuple[int, ...]],
) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    cursor = 0
    for name in names:
        shape = shapes[name]
        size = int(np.prod(shape, dtype=int))
        out[name] = vec[cursor : cursor + size].reshape(shape).copy()
        cursor += size
    return out


def _dense_linear_solve(
    matvec: Callable[[np.ndarray], np.ndarray], rhs: np.ndarray
) -> np.ndarray:
    """Reference small-system exact solve via matrix-free column probing."""
    dim = rhs.size
    mat = np.zeros((dim, dim), dtype=np.float64)
    basis = np.zeros(dim, dtype=np.float64)
    for col in range(dim):
        basis[col] = 1.0
        mat[:, col] = matvec(basis)
        basis[col] = 0.0
    return np.linalg.solve(mat, rhs)


def evaluate_implicit_first_order(
    plan: ImplicitFirstOrderPlan,
    state_values: Mapping[str, np.ndarray],
    parameter_values: Mapping[str, np.ndarray],
    *,
    solve_adjoint: Callable[
        [Callable[[np.ndarray], np.ndarray], np.ndarray], np.ndarray
    ]
    | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Reference evaluator for 1st-order coupled implicit total gradients.

    Returns ``(gradients_by_parameter, multipliers_by_residual)``.
    """
    spec = plan.spec
    solver = solve_adjoint or _dense_linear_solve
    base_feed = {**state_values, **parameter_values}
    state_shapes = {name: spec.state_specs[name].shape for name in spec.state_names}
    res_shapes = {
        res: spec.residual_program.outputs[res].spec.shape
        for res in spec.residual_names
    }

    # RHS = -dE/dx
    rhs_out = execute(
        plan.state_gradient,
        {**base_feed, f"bar_{spec.energy_name}": np.array(1.0)},
    ).outputs
    rhs_vec = _flatten_blocks(
        {st: rhs_out[f"rhs_{st}"] for st in spec.state_names}, spec.state_names
    )

    def _vjp_matvec(lam_vec: np.ndarray) -> np.ndarray:
        lam_blocks = _unflatten_blocks(lam_vec, spec.residual_names, res_shapes)
        feed = {
            **base_feed,
            **{f"bar_{res}": lam_blocks[res] for res in spec.residual_names},
        }
        out = execute(plan.residual_vjp, feed).outputs
        return _flatten_blocks(
            {st: out[f"bar_{st}"] for st in spec.state_names}, spec.state_names
        )

    lam_sol = solver(_vjp_matvec, rhs_vec)
    lam_blocks = _unflatten_blocks(lam_sol, spec.residual_names, res_shapes)
    mult_feed = {
        mult: lam_blocks[res]
        for res, mult in zip(spec.residual_names, spec.multiplier_names, strict=True)
    }

    grad_out = execute(
        plan.total_gradient,
        {**base_feed, **mult_feed, "bar_lagrangian": np.array(1.0)},
    ).outputs
    grads = {
        p: np.asarray(grad_out[f"bar_{p}"], dtype=np.float64)
        for p in spec.parameter_names
    }
    _ = state_shapes
    return grads, lam_blocks


def evaluate_implicit_second_order(
    plan: ImplicitSecondOrderPlan,
    state_values: Mapping[str, np.ndarray],
    parameter_values: Mapping[str, np.ndarray],
    parameter_tangents: Mapping[str, np.ndarray],
    *,
    solve_forward: Callable[
        [Callable[[np.ndarray], np.ndarray], np.ndarray], np.ndarray
    ]
    | None = None,
    solve_adjoint: Callable[
        [Callable[[np.ndarray], np.ndarray], np.ndarray], np.ndarray
    ]
    | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Reference evaluator for exact 2nd-order coupled implicit Hessian-Vector Products.

    Returns ``(hvp_by_parameter, dx_by_state, dlambda_by_residual)``.
    """
    spec = plan.spec
    first = plan.first_order
    fwd_solver = solve_forward or _dense_linear_solve
    adj_solver = solve_adjoint or _dense_linear_solve
    base_feed = {**state_values, **parameter_values}
    state_shapes = {name: spec.state_specs[name].shape for name in spec.state_names}
    res_shapes = {
        res: spec.residual_program.outputs[res].spec.shape
        for res in spec.residual_names
    }

    # Step 1: 1st-order multipliers lambda*
    _, lam_blocks = evaluate_implicit_first_order(
        first, state_values, parameter_values, solve_adjoint=adj_solver
    )
    mult_feed = {
        mult: lam_blocks[res]
        for res, mult in zip(spec.residual_names, spec.multiplier_names, strict=True)
    }
    dq_feed = {
        f"{_TANGENT_PREFIX}{p}": parameter_tangents[p] for p in spec.parameter_names
    }

    # Step 2: Solve forward state response R_x dx = -R_q dq
    resp_rhs_out = execute(plan.response_rhs, {**base_feed, **dq_feed}).outputs
    resp_rhs_vec = _flatten_blocks(
        {res: resp_rhs_out[f"rhs_{res}"] for res in spec.residual_names},
        spec.residual_names,
    )

    def _jvp_matvec(dx_vec: np.ndarray) -> np.ndarray:
        dx_blocks = _unflatten_blocks(dx_vec, spec.state_names, state_shapes)
        feed = {
            **base_feed,
            **{f"{_TANGENT_PREFIX}{st}": dx_blocks[st] for st in spec.state_names},
        }
        out = execute(first.residual_jvp, feed).outputs
        return _flatten_blocks(
            {res: out[f"{_TANGENT_PREFIX}{res}"] for res in spec.residual_names},
            spec.residual_names,
        )

    dx_vec = fwd_solver(_jvp_matvec, resp_rhs_vec)
    dx_blocks = _unflatten_blocks(dx_vec, spec.state_names, state_shapes)
    dx_feed = {f"{_TANGENT_PREFIX}{st}": dx_blocks[st] for st in spec.state_names}

    # Step 3: Solve 2nd-order adjoint response R_x^T dlambda = -(L_xx dx + L_xq dq)
    adj_rhs_out = execute(
        plan.adjoint_response_rhs,
        {
            **base_feed,
            **mult_feed,
            "bar_lagrangian": np.array(1.0),
            **dx_feed,
            **dq_feed,
        },
    ).outputs
    adj_rhs_vec = _flatten_blocks(
        {st: adj_rhs_out[f"rhs_{st}"] for st in spec.state_names}, spec.state_names
    )

    def _vjp_matvec(dlam_vec: np.ndarray) -> np.ndarray:
        dlam_blocks = _unflatten_blocks(dlam_vec, spec.residual_names, res_shapes)
        feed = {
            **base_feed,
            **{f"bar_{res}": dlam_blocks[res] for res in spec.residual_names},
        }
        out = execute(first.residual_vjp, feed).outputs
        return _flatten_blocks(
            {st: out[f"bar_{st}"] for st in spec.state_names}, spec.state_names
        )

    dlam_vec = adj_solver(_vjp_matvec, adj_rhs_vec)
    dlam_blocks = _unflatten_blocks(dlam_vec, spec.residual_names, res_shapes)
    dlam_feed = {
        f"{_TANGENT_PREFIX}{mult}": dlam_blocks[res]
        for res, mult in zip(spec.residual_names, spec.multiplier_names, strict=True)
    }

    # Step 4: Evaluate total HVP = L_qq dq + L_qx dx + L_q_lambda dlambda
    hvp_out = execute(
        plan.total_hvp,
        {
            **base_feed,
            **mult_feed,
            "bar_lagrangian": np.array(1.0),
            **dx_feed,
            **dlam_feed,
            **dq_feed,
        },
    ).outputs
    hvps = {
        p: np.asarray(hvp_out[f"hvp_{p}"], dtype=np.float64)
        for p in spec.parameter_names
    }
    return hvps, dx_blocks, dlam_blocks
