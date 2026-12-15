"""Numerical & AOT verification of coupled multi-block implicit AD, Lagrangian synthesis, and 2nd-order HVP."""

from __future__ import annotations

import numpy as np
import pytest
from generativeqc_compiler.tensor import (
    Index,
    IndexSpace,
    Program,
    TensorSpec,
    add,
    einsum,
    execute,
    exp,
    input_tensor,
    multiply,
)
from generativeqc_compiler.tensor.implicit_ad import (
    CoupledImplicitSpec,
    ImplicitFirstOrderPlan,
    compile_implicit_first_order,
    compile_implicit_second_order,
    evaluate_implicit_first_order,
    evaluate_implicit_second_order,
    synthesize_lagrangian,
)
from generativeqc_compiler.tensor.runtime_aot import (
    RuntimeAotFunction,
    RuntimeShapeSpec,
    emit_runtime_aot_cpu,
    prepare_runtime_program,
)


def _build_coupled_nonlinear_system(
    nx: int = 3, ny: int = 2, nq: int = 3
) -> tuple[CoupledImplicitSpec, Program, Program]:
    """Build a coupled 2-block nonlinear non-symmetric system (x, y) parameterized by (q, M).

    Mimics coupled (T1, T2) CC equations:
      R_x(x, y, q, M) = 3 x + M @ x + 0.25 * (x * x) + 0.3 * (y_coup) - q = 0
      R_y(x, y, q, M) = 4 y + 0.2 * exp(y) + 0.35 * (x_to_y) - 0.5 * q_sub = 0
      E(x, y, q, M)   = 0.5 <x, x> + <x, q> + 0.4 <y, y> + 0.2 <x, M @ x> + 0.15 <q, q>
    """
    sx = IndexSpace("sx", "orbital", nx)
    sy = IndexSpace("sy", "orbital", ny)

    i = Index("i", sx)
    j = Index("j", sx)
    a = Index("a", sy)

    x = input_tensor("x", TensorSpec((i,), role="input", differentiable=True))
    y = input_tensor("y", TensorSpec((a,), role="input", differentiable=True))
    q = input_tensor("q", TensorSpec((i,), role="input", differentiable=True))
    mat = input_tensor("mat", TensorSpec((i, j), role="input", differentiable=True))
    coup = input_tensor("coup", TensorSpec((i, a), role="input", differentiable=False))

    # Non-variational energy E(x, y, q, mat) (dE/dx != 0, dE/dy != 0!)
    e_xx = einsum("i,i->", x, x, coefficient="1/2")
    e_xq = einsum("i,i->", x, q)
    e_yy = einsum("a,a->", y, y, coefficient="2/5")
    e_xmx = einsum("i,ij,j->", x, mat, x, coefficient="1/5")
    e_xy = einsum("i,ia,a->", x, coup, y, coefficient="3/10")
    e_qq = einsum("p,p->", q, q, coefficient="3/20")
    energy_prog = Program({"energy": add(e_xx, e_xq, e_yy, e_xmx, e_xy, e_qq)})

    # Coupled nonlinear non-symmetric residuals R_x(x, y, q, mat) = 0, R_y(x, y, q, mat) = 0
    rx = add(
        x,
        einsum("ij,j->i", mat, x),
        multiply(x, x),
        einsum("ia,a->i", coup, y),
        q,
        coefficients=(3, 1, "1/4", "3/10", -1),
    )
    ry = add(
        y,
        exp(y),
        einsum("ia,i->a", coup, x),
        einsum("ia,i->a", coup, q),
        coefficients=(4, "1/5", "7/20", "-1/2"),
    )
    residual_prog = Program({"r_x": rx, "r_y": ry})

    spec = CoupledImplicitSpec(
        energy_program=energy_prog,
        residual_program=residual_prog,
        state_names=("x", "y"),
        residual_names=("r_x", "r_y"),
        parameter_names=("q", "mat"),
        symmetries=(("mat", ((1, 0),)),),
    )
    return spec, energy_prog, residual_prog


def _solve_newton(
    spec: CoupledImplicitSpec,
    first_plan: ImplicitFirstOrderPlan,
    params: dict[str, np.ndarray],
    x0: np.ndarray,
    y0: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Solve R(x*, y*, params) = 0 to < 1e-14 via Newton using compiled residual_jvp."""
    x = x0.copy()
    y = y0.copy()
    nx, ny = x.size, y.size
    for _ in range(30):
        res_out = execute(spec.residual_program, {"x": x, "y": y, **params}).outputs
        r_vec = np.concatenate([res_out["r_x"], res_out["r_y"]])
        if np.linalg.norm(r_vec) < 1e-14:
            return x, y
        jac = np.zeros((nx + ny, nx + ny), dtype=np.float64)
        for col in range(nx + ny):
            dx = np.zeros(nx)
            dy = np.zeros(ny)
            if col < nx:
                dx[col] = 1.0
            else:
                dy[col - nx] = 1.0
            jout = execute(
                first_plan.residual_jvp,
                {"x": x, "y": y, **params, "d_x": dx, "d_y": dy},
            ).outputs
            jac[:, col] = np.concatenate([jout["d_r_x"], jout["d_r_y"]])
        step = np.linalg.solve(jac, -r_vec)
        x = x + step[:nx]
        y = y + step[nx:]
    raise RuntimeError("Newton solve did not converge")


def test_coupled_implicit_first_and_second_order_hvp_matches_finite_differences() -> (
    None
):
    spec, energy_prog, _ = _build_coupled_nonlinear_system(nx=3, ny=2, nq=3)
    lagrangian = synthesize_lagrangian(spec)
    assert set(lagrangian.outputs) == {"lagrangian"}

    first_plan = compile_implicit_first_order(spec)
    second_plan = compile_implicit_second_order(spec)
    assert second_plan.identity == compile_implicit_second_order(spec).identity

    rng = np.random.default_rng(2026)
    q = np.array([0.4, -0.3, 0.5], dtype=np.float64)
    mat = np.array(
        [[0.3, 0.1, -0.05], [0.1, 0.2, 0.08], [-0.05, 0.08, 0.25]], dtype=np.float64
    )
    coup = rng.normal(0.0, 0.25, size=(3, 2))
    params = {"q": q, "mat": mat, "coup": coup}

    x_star, y_star = _solve_newton(spec, first_plan, params, np.zeros(3), np.zeros(2))
    states = {"x": x_star, "y": y_star}

    # 1) Verify 1st-order total gradient dE/dq and dE/dmat against central FD to < 1e-10!
    grads, _lam = evaluate_implicit_first_order(first_plan, states, params)
    eps = 1e-6

    def _total_energy(q_val: np.ndarray, m_val: np.ndarray) -> float:
        p = {"q": q_val, "mat": m_val, "coup": coup}
        xs, ys = _solve_newton(spec, first_plan, p, x_star, y_star)
        return float(execute(energy_prog, {"x": xs, "y": ys, **p}).outputs["energy"])

    fd_q = np.zeros_like(q)
    for k in range(q.size):
        dq_e = np.zeros_like(q)
        dq_e[k] = eps
        fd_q[k] = (_total_energy(q + dq_e, mat) - _total_energy(q - dq_e, mat)) / (
            2.0 * eps
        )
    np.testing.assert_allclose(grads["q"], fd_q, rtol=1e-9, atol=1e-10)

    fd_mat = np.zeros_like(mat)
    for r in range(mat.shape[0]):
        for c in range(mat.shape[1]):
            dm_e = np.zeros_like(mat)
            dm_e[r, c] = eps
            fd_mat[r, c] = (
                _total_energy(q, mat + dm_e) - _total_energy(q, mat - dm_e)
            ) / (2.0 * eps)
    np.testing.assert_allclose(grads["mat"], fd_mat, rtol=1e-9, atol=1e-10)

    # 2) Verify 2nd-order HVP (d^2 E / d(q, mat)^2) . (dq, dmat) against central FD of exact 1st-order gradient!
    dq = np.array([0.7, -0.4, 0.25], dtype=np.float64)
    dmat = np.array(
        [[0.2, -0.1, 0.05], [-0.1, 0.3, 0.04], [0.05, 0.04, -0.15]], dtype=np.float64
    )
    hvps, _dx, _dlam = evaluate_implicit_second_order(
        second_plan, states, params, {"q": dq, "mat": dmat}
    )

    h = 1e-6
    p_plus = {"q": q + h * dq, "mat": mat + h * dmat, "coup": coup}
    p_minus = {"q": q - h * dq, "mat": mat - h * dmat, "coup": coup}
    xs_p, ys_p = _solve_newton(spec, first_plan, p_plus, x_star, y_star)
    xs_m, ys_m = _solve_newton(spec, first_plan, p_minus, x_star, y_star)
    g_plus, _ = evaluate_implicit_first_order(
        first_plan, {"x": xs_p, "y": ys_p}, p_plus
    )
    g_minus, _ = evaluate_implicit_first_order(
        first_plan, {"x": xs_m, "y": ys_m}, p_minus
    )

    fd_hvp_q = (g_plus["q"] - g_minus["q"]) / (2.0 * h)
    fd_hvp_mat = (g_plus["mat"] - g_minus["mat"]) / (2.0 * h)

    np.testing.assert_allclose(hvps["q"], fd_hvp_q, rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(hvps["mat"], fd_hvp_mat, rtol=1e-9, atol=1e-10)

    # 3) Verify Hessian symmetry u^T H v == v^T H u to < 1e-12!
    dq2 = np.array([-0.3, 0.6, 0.15], dtype=np.float64)
    dmat2 = np.array(
        [[-0.1, 0.2, 0.03], [0.2, 0.15, -0.07], [0.03, -0.07, 0.22]], dtype=np.float64
    )
    hvps2, _, _ = evaluate_implicit_second_order(
        second_plan, states, params, {"q": dq2, "mat": dmat2}
    )
    u_H_v = float(np.sum(dq2 * hvps["q"]) + np.sum(dmat2 * hvps["mat"]))
    v_H_u = float(np.sum(dq * hvps2["q"]) + np.sum(dmat * hvps2["mat"]))
    assert abs(u_H_v - v_H_u) < 1e-12


def test_synthesized_hvp_program_lowers_directly_to_aot_cpp() -> None:
    spec, _, _ = _build_coupled_nonlinear_system(nx=3, ny=2, nq=3)
    second_plan = compile_implicit_second_order(spec)
    shape_spec = RuntimeShapeSpec.from_spaces(
        dimensions=("nx", "ny"),
        simple_spaces={"sx": "nx", "sy": "ny"},
    )
    cpp_hdr = emit_runtime_aot_cpu(
        (
            RuntimeAotFunction(
                "coupled_hvp",
                prepare_runtime_program(second_plan.total_hvp, backend="cpu"),
            ),
        ),
        shape_spec,
        namespace="coupled_hvp_aot",
    )
    assert "run_coupled_hvp_cpu" in cpp_hdr


def test_coupled_implicit_spec_validation_fails_closed() -> None:
    spec, energy_prog, residual_prog = _build_coupled_nonlinear_system()
    with pytest.raises(ValueError, match="equal length"):
        CoupledImplicitSpec(energy_prog, residual_prog, ("x",), ("r_x", "r_y"), ("q",))
    with pytest.raises(ValueError, match="disjoint"):
        CoupledImplicitSpec(
            energy_prog, residual_prog, ("x", "y"), ("r_x", "r_y"), ("x",)
        )
    with pytest.raises(ValueError, match="invalid permutation"):
        CoupledImplicitSpec(
            energy_prog,
            residual_prog,
            ("x", "y"),
            ("r_x", "r_y"),
            ("q",),
            symmetries=(("mat", ((0, 0),)),),
        )
    assert spec.multiplier_names == ("lambda_r_x", "lambda_r_y")
