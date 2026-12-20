"""Constrained internal-coordinate geometry optimization tests (Issue #3784)."""

from __future__ import annotations

import math

import numpy as np
import pytest
from generativeqc import Calculator
from generativeqc.constants import ANGSTROM_TO_BOHR
from generativeqc.geometry import (
    AngleConstraint,
    DihedralConstraint,
    DistanceConstraint,
    InternalConstraint,
    OptimizationOptions,
    evaluate_constraints,
    minimize_geometry,
    optimize_geometry,
    project_gradient_to_tangent_space,
)


def _independent_distance(coords: np.ndarray, i: int, j: int) -> float:
    return float(np.linalg.norm(coords[i] - coords[j]))


def _independent_angle(coords: np.ndarray, i: int, j: int, k: int) -> float:
    u = coords[i] - coords[j]
    v = coords[k] - coords[j]
    u = u / np.linalg.norm(u)
    v = v / np.linalg.norm(v)
    return math.atan2(
        float(np.linalg.norm(np.cross(u, v))),
        float(np.clip(np.dot(u, v), -1.0, 1.0)),
    )


def _independent_dihedral(
    coords: np.ndarray, i: int, j: int, k: int, l_idx: int
) -> float:
    b1 = coords[j] - coords[i]
    b2 = coords[k] - coords[j]
    b3 = coords[l_idx] - coords[k]
    n1 = np.cross(b1, b2)
    n2 = np.cross(b2, b3)
    b2_hat = b2 / np.linalg.norm(b2)
    return math.atan2(
        float(np.dot(b2_hat, np.cross(n1, n2))),
        float(np.dot(n1, n2)),
    )


def _wrap_rad(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


def _independent_verify_stationarity(
    coords: np.ndarray,
    forces: np.ndarray,
    constraints: tuple,
    expected_targets: list[float],
    *,
    force_tol: float,
    constraint_tol: float,
) -> tuple[float, float, float]:
    """Independently recompute ||c(q)||, P_T = I - J^T (J J^T)^{-1} J, and ||P_T grad E||."""
    # Independent finite-difference Jacobian J of shape (K, 3N).
    h = 1e-6
    n_cart = coords.size
    k = len(constraints)
    residuals = np.empty(k, dtype=np.float64)
    j_fd = np.empty((k, n_cart), dtype=np.float64)

    def _eval_q(c_obj: InternalConstraint, pos_n3: np.ndarray) -> float:
        if isinstance(c_obj, DistanceConstraint):
            return _independent_distance(pos_n3, *c_obj.atoms)
        if isinstance(c_obj, AngleConstraint):
            return _independent_angle(pos_n3, *c_obj.atoms)
        if isinstance(c_obj, DihedralConstraint):
            return _independent_dihedral(pos_n3, *c_obj.atoms)
        raise AssertionError(c_obj)

    for m, (c_obj, target) in enumerate(
        zip(constraints, expected_targets, strict=True)
    ):
        q0 = _eval_q(c_obj, coords)
        residuals[m] = (
            _wrap_rad(q0 - target)
            if isinstance(c_obj, DihedralConstraint)
            else (q0 - target)
        )
        for col in range(n_cart):
            p_plus = coords.reshape(-1).copy()
            p_minus = coords.reshape(-1).copy()
            p_plus[col] += h
            p_minus[col] -= h
            qp = _eval_q(c_obj, p_plus.reshape(-1, 3))
            qm = _eval_q(c_obj, p_minus.reshape(-1, 3))
            dq = (
                _wrap_rad(qp - qm)
                if isinstance(c_obj, DihedralConstraint)
                else (qp - qm)
            )
            j_fd[m, col] = dq / (2.0 * h)

    # Independent normal-equations tangent projector P_T = I - J^T (J J^T)^{-1} J.
    grad = -forces.reshape(-1)
    gram = j_fd @ j_fd.T
    lambdas = np.linalg.solve(gram, j_fd @ grad)
    proj_grad = grad - j_fd.T @ lambdas
    proj_max_force = float(np.max(np.linalg.norm(proj_grad.reshape(-1, 3), axis=1)))
    proj_grad_norm = float(np.linalg.norm(proj_grad))
    max_res = float(np.max(np.abs(residuals)))

    assert max_res <= constraint_tol
    assert proj_max_force <= force_tol
    assert np.linalg.norm(j_fd @ proj_grad) < 1e-9
    return max_res, proj_max_force, proj_grad_norm


def test_constraint_jacobians_match_central_finite_differences() -> None:
    """Analytical Jacobians for distance, angle, and dihedral (incl. +/-pi cut) match FD < 1e-8."""
    chain = np.array(
        [
            [0.1, 1.4, 0.3],
            [-0.2, 0.0, 0.1],
            [1.7, 0.2, -0.4],
            [2.3, -1.1, 0.9],
        ],
        dtype=np.float64,
    )
    constraints = (
        DistanceConstraint(0, 1, target_bohr=1.5),
        AngleConstraint(0, 1, 2, target_deg=105.0),
        DihedralConstraint(0, 1, 2, 3, target_deg=-120.0),
    )
    values, targets, residuals, jac, min_sv = evaluate_constraints(chain, constraints)
    assert min_sv > 0.1
    assert values.shape == (3,)
    assert targets.shape == (3,)
    assert residuals.shape == (3,)
    assert jac.shape == (3, 12)

    h = 1e-6
    for m, c_obj in enumerate(constraints):
        for col in range(12):
            p_plus = chain.reshape(-1).copy()
            p_minus = chain.reshape(-1).copy()
            p_plus[col] += h
            p_minus[col] -= h
            qp = evaluate_constraints(p_plus.reshape(4, 3), (c_obj,))[0][0]
            qm = evaluate_constraints(p_minus.reshape(4, 3), (c_obj,))[0][0]
            dq = (
                _wrap_rad(qp - qm)
                if isinstance(c_obj, DihedralConstraint)
                else (qp - qm)
            )
            fd = dq / (2.0 * h)
            assert math.isclose(jac[m, col], fd, abs_tol=1e-8)

    # Also verify dihedral Jacobian directly across the +/-180 deg branch cut.
    trans_cut = np.array(
        [
            [0.0, 1.2, 1e-7],
            [0.0, 0.0, 0.0],
            [1.8, 0.0, 0.0],
            [1.8, -1.2, -1e-7],
        ],
        dtype=np.float64,
    )
    tor = (DihedralConstraint(0, 1, 2, 3, target_deg=180.0),)
    _, _, res_cut, jac_cut, _ = evaluate_constraints(trans_cut, tor)
    assert abs(res_cut[0]) < 1e-6
    for col in range(12):
        p_plus = trans_cut.reshape(-1).copy()
        p_minus = trans_cut.reshape(-1).copy()
        p_plus[col] += h
        p_minus[col] -= h
        qp = _independent_dihedral(p_plus.reshape(4, 3), 0, 1, 2, 3)
        qm = _independent_dihedral(p_minus.reshape(4, 3), 0, 1, 2, 3)
        assert math.isclose(
            jac_cut[0, col], _wrap_rad(qp - qm) / (2.0 * h), abs_tol=1e-8
        )

    # Tangent-space projection identity: g == P_T g + J^T lambda and J (P_T g) == 0.
    g = np.cos(np.arange(1, 13, dtype=np.float64)).reshape(4, 3)
    proj_g, multipliers, sv = project_gradient_to_tangent_space(g, jac)
    assert sv == pytest.approx(min_sv, rel=1e-12)
    assert np.linalg.norm(jac @ proj_g.reshape(-1)) < 1e-13
    reconstructed = proj_g.reshape(-1) + jac.T @ multipliers
    assert np.allclose(reconstructed, g.reshape(-1), atol=1e-13)


def test_closed_shell_water_constrained_distance_and_angle_rhf() -> None:
    """Closed-shell H2O RHF/STO-3G constrained distance, angle, and combined solves."""
    water = [
        ("O", (0.0, 0.0, 0.0)),
        ("H", (1.90, 0.0, 0.0)),
        ("H", (-0.45, 1.80, 0.0)),
    ]
    calc = Calculator(method="rhf", basis="sto-3g", device="cpu")
    try:
        opts = OptimizationOptions(
            force_tolerance=5e-4, constraint_tolerance=1e-6, max_steps=60
        )

        # 1. Freeze O-H1 bond to 1.15 Angstrom (stretched beyond STO-3G equilibrium ~0.99 A).
        c_bond = (DistanceConstraint(0, 1, target_angstrom=1.15),)
        res_bond = optimize_geometry(calc, water, constraints=c_bond, options=opts)
        assert res_bond.converged is True
        assert res_bond.status == "converged"
        assert res_bond.has_valid_state is True
        assert res_bond.atoms is not None
        assert res_bond.forces is not None
        assert res_bond.projected_max_force is not None
        assert res_bond.max_force is not None
        assert res_bond.projected_max_force <= opts.force_tolerance
        assert res_bond.max_constraint_residual <= opts.constraint_tolerance
        # Unconstrained Cartesian force must NOT vanish because O-H1 is stretched.
        assert res_bond.max_force > 0.02

        target_bohr = 1.15 * ANGSTROM_TO_BOHR
        max_res, proj_fmax, proj_gnorm = _independent_verify_stationarity(
            res_bond.coordinates,
            res_bond.forces,
            c_bond,
            [target_bohr],
            force_tol=opts.force_tolerance,
            constraint_tol=opts.constraint_tolerance,
        )
        assert math.isclose(res_bond.max_constraint_residual, max_res, abs_tol=1e-12)
        assert math.isclose(res_bond.projected_max_force, proj_fmax, abs_tol=1e-9)
        assert res_bond.projected_gradient_norm is not None
        assert math.isclose(res_bond.projected_gradient_norm, proj_gnorm, abs_tol=1e-9)

        # Fresh independent Calculator.singlepoint at returned atoms matches exactly.
        verify_sp = calc.singlepoint(res_bond.atoms, properties=("energy", "forces"))
        assert math.isclose(verify_sp.energy, res_bond.energy or 0.0, abs_tol=1e-12)
        assert np.allclose(verify_sp.forces, res_bond.forces, atol=1e-12)

        # 2. Freeze H-O-H bond angle to 122.0 degrees and relax both O-H bonds.
        c_angle = (AngleConstraint(1, 0, 2, target_deg=122.0),)
        res_ang = optimize_geometry(calc, water, constraints=c_angle, options=opts)
        assert res_ang.converged is True
        assert res_ang.forces is not None
        assert res_ang.max_force is not None and res_ang.max_force > 0.01
        _independent_verify_stationarity(
            res_ang.coordinates,
            res_ang.forces,
            c_angle,
            [math.radians(122.0)],
            force_tol=opts.force_tolerance,
            constraint_tol=opts.constraint_tolerance,
        )

        # 3. Simultaneous frozen distance (at initial geometry) + frozen angle (110 deg).
        r0_init = _independent_distance(
            np.array([p for _, p in water], dtype=np.float64), 0, 1
        )
        c_both = (
            DistanceConstraint(0, 1),
            AngleConstraint(1, 0, 2, target_deg=110.0),
        )
        res_both = optimize_geometry(calc, water, constraints=c_both, options=opts)
        assert res_both.converged is True
        assert res_both.forces is not None
        assert len(res_both.constraint_diagnostics) == 2
        _independent_verify_stationarity(
            res_both.coordinates,
            res_both.forces,
            c_both,
            [r0_init, math.radians(110.0)],
            force_tol=opts.force_tolerance,
            constraint_tol=opts.constraint_tolerance,
        )
    finally:
        calc.clear_cache()


def test_closed_shell_h2o2_dihedral_branch_cut_rhf() -> None:
    """Closed-shell H2O2 RHF/STO-3G dihedral frozen across and on +/-180 deg branch cut."""
    phi0 = math.radians(172.0)
    h2o2 = [
        ("H", (-0.40, 1.85, 0.0)),
        ("O", (0.0, 0.0, 0.0)),
        ("O", (2.75, 0.0, 0.0)),
        ("H", (3.15, 1.85 * math.cos(phi0), 1.85 * math.sin(phi0))),
    ]
    calc = Calculator(method="rhf", basis="sto-3g", device="cpu")
    try:
        opts = OptimizationOptions(
            force_tolerance=2e-3, constraint_tolerance=1e-6, max_steps=80
        )

        # 1. Cross +/-180 deg cut from +172 deg to -175 deg.
        c_cross = (DihedralConstraint(0, 1, 2, 3, target_deg=-175.0),)
        res_cross = optimize_geometry(calc, h2o2, constraints=c_cross, options=opts)
        assert res_cross.converged is True
        assert res_cross.forces is not None
        _independent_verify_stationarity(
            res_cross.coordinates,
            res_cross.forces,
            c_cross,
            [math.radians(-175.0)],
            force_tol=opts.force_tolerance,
            constraint_tol=opts.constraint_tolerance,
        )

        # 2. Freeze directly on the +/-180 deg branch cut (target = +180 deg / 540 deg).
        c_cut = (DihedralConstraint(0, 1, 2, 3, target_deg=180.0),)
        res_cut = optimize_geometry(calc, h2o2, constraints=c_cut, options=opts)
        assert res_cut.converged is True
        assert res_cut.forces is not None
        _independent_verify_stationarity(
            res_cut.coordinates,
            res_cut.forces,
            c_cut,
            [math.pi],
            force_tol=opts.force_tolerance,
            constraint_tol=opts.constraint_tolerance,
        )
    finally:
        calc.clear_cache()


def test_open_shell_radicals_constrained_uhf() -> None:
    """Open-shell NH2•, CH3•, and OH• UHF/STO-3G constrained optimizations."""
    calc = Calculator(method="uhf", basis="sto-3g", device="cpu", max_iterations=200)
    try:
        opts = OptimizationOptions(
            force_tolerance=5e-4, constraint_tolerance=1e-6, max_steps=60
        )

        # 1. Open-shell NH2• (doublet): frozen N-H1 bond (2.20 Bohr), relax N-H2 & H-N-H.
        nh2 = [
            ("N", (0.0, 0.0, 0.0)),
            ("H", (2.15, 0.0, 0.0)),
            ("H", (-0.50, 1.95, 0.0)),
        ]
        c_nh = (DistanceConstraint(0, 1, target_bohr=2.20),)
        res_nh = optimize_geometry(
            calc, nh2, constraints=c_nh, options=opts, charge=0, multiplicity=2
        )
        assert res_nh.converged is True
        assert res_nh.steps > 0
        assert res_nh.forces is not None
        assert res_nh.max_force is not None and res_nh.max_force > 0.02
        _independent_verify_stationarity(
            res_nh.coordinates,
            res_nh.forces,
            c_nh,
            [2.20],
            force_tol=opts.force_tolerance,
            constraint_tol=opts.constraint_tolerance,
        )

        # 2. Open-shell NH2• (doublet): frozen H-N-H angle (95 deg), relax both N-H bonds.
        c_hnh = (AngleConstraint(1, 0, 2, target_deg=95.0),)
        res_hnh = optimize_geometry(
            calc, nh2, constraints=c_hnh, options=opts, charge=0, multiplicity=2
        )
        assert res_hnh.converged is True
        assert res_hnh.steps > 0
        assert res_hnh.forces is not None
        assert res_hnh.max_force is not None and res_hnh.max_force > 0.01
        _independent_verify_stationarity(
            res_hnh.coordinates,
            res_hnh.forces,
            c_hnh,
            [math.radians(95.0)],
            force_tol=opts.force_tolerance,
            constraint_tol=opts.constraint_tolerance,
        )

        # 3. Open-shell CH3• (doublet): frozen C-H1 bond (2.25 Bohr), relax remaining 5 DOF.
        ch3 = [
            ("C", (0.0, 0.0, 0.2)),
            ("H", (2.20, 0.0, 0.0)),
            ("H", (-1.00, 1.80, 0.0)),
            ("H", (-1.00, -1.80, 0.0)),
        ]
        c_ch = (DistanceConstraint(0, 1, target_bohr=2.25),)
        res_ch3 = optimize_geometry(
            calc, ch3, constraints=c_ch, options=opts, charge=0, multiplicity=2
        )
        assert res_ch3.converged is True
        assert res_ch3.steps > 0
        assert res_ch3.forces is not None
        assert res_ch3.max_force is not None and res_ch3.max_force > 0.02
        _independent_verify_stationarity(
            res_ch3.coordinates,
            res_ch3.forces,
            c_ch,
            [2.25],
            force_tol=opts.force_tolerance,
            constraint_tol=opts.constraint_tolerance,
        )

        # 4. Open-shell OH• diatomic with frozen O-H bond (0 free vibrational DOF).
        oh = [("O", (0.0, 0.0, 0.0)), ("H", (0.0, 0.0, 1.90))]
        c_oh = (DistanceConstraint(0, 1, target_bohr=2.25),)
        res_oh = optimize_geometry(
            calc, oh, constraints=c_oh, options=opts, charge=0, multiplicity=2
        )
        assert res_oh.converged is True
        assert res_oh.steps == 0
        assert res_oh.evaluations == 1
        assert res_oh.forces is not None
        assert res_oh.max_force is not None and res_oh.max_force > 0.05
        assert res_oh.projected_gradient_norm is not None
        assert res_oh.projected_gradient_norm < 1e-11
        _independent_verify_stationarity(
            res_oh.coordinates,
            res_oh.forces,
            c_oh,
            [2.25],
            force_tol=1e-10,
            constraint_tol=opts.constraint_tolerance,
        )
    finally:
        calc.clear_cache()


def test_fail_closed_singular_redundant_and_incompatible_constraints() -> None:
    """Near-linear, redundant, and infeasible constraints fail closed with converged=False."""
    calls = 0

    def zero_eval(coords: np.ndarray) -> tuple[float, np.ndarray]:
        nonlocal calls
        calls += 1
        return 0.0, np.zeros_like(coords)

    water = np.array([[0.0, 0.0, 0.0], [1.8, 0.0, 0.0], [-0.5, 1.7, 0.0]])
    linear_co2 = np.array([[0.0, 0.0, -2.2], [0.0, 0.0, 0.0], [0.0, 0.0, 2.2]])
    collinear_dihedral = np.array(
        [[0.0, 0.0, 0.0], [1.8, 0.0, 0.0], [3.6, 0.0, 0.0], [4.5, 1.5, 0.0]]
    )
    coincident = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 2.0, 0.0]])
    planar_bf3 = np.array(
        [
            [0.0, 0.0, 0.0],
            [2.4, 0.0, 0.0],
            [-1.2, 2.078460969, 0.0],
            [-1.2, -2.078460969, 0.0],
        ]
    )
    pyramidal_nh3 = np.array(
        [
            [0.0, 0.0, 0.7],
            [1.8, 0.0, 0.0],
            [-0.9, 1.5588457, 0.0],
            [-0.9, -1.5588457, 0.0],
        ]
    )

    # 1. Near-linear / singular geometries.
    for coords, cs in (
        (water, (AngleConstraint(1, 0, 2, target_deg=179.0),)),
        (water, (AngleConstraint(1, 0, 2, target_deg=1.0),)),
        (linear_co2, (AngleConstraint(0, 1, 2),)),
        (linear_co2, (AngleConstraint(0, 1, 2, target_deg=120.0),)),
        (collinear_dihedral, (DihedralConstraint(0, 1, 2, 3),)),
        (coincident, (DistanceConstraint(0, 1, target_bohr=1.5),)),
    ):
        res = minimize_geometry(coords, zero_eval, constraints=cs)
        assert res.converged is False
        assert res.status == "singular_constraint"
        assert res.has_valid_state is False

    # 2. Redundant constraints (duplicates, reversed duplicates, rank-deficient Jacobians).
    for coords, cs in (
        (
            water,
            (
                DistanceConstraint(0, 1, target_bohr=1.8),
                DistanceConstraint(1, 0, target_bohr=1.8),
            ),
        ),
        (
            water,
            (
                AngleConstraint(1, 0, 2, target_deg=105.0),
                AngleConstraint(2, 0, 1, target_deg=105.0),
            ),
        ),
        (
            pyramidal_nh3,
            (
                DihedralConstraint(0, 1, 2, 3, target_deg=60.0),
                DihedralConstraint(3, 2, 1, 0, target_deg=420.0),
            ),
        ),
        (
            planar_bf3,
            (
                AngleConstraint(1, 0, 2),
                AngleConstraint(2, 0, 3),
                AngleConstraint(3, 0, 1),
            ),
        ),
        (
            water,
            (
                DistanceConstraint(0, 1),
                DistanceConstraint(0, 2),
                DistanceConstraint(1, 2),
                AngleConstraint(1, 0, 2),
            ),
        ),
    ):
        res = minimize_geometry(coords, zero_eval, constraints=cs)
        assert res.converged is False
        assert res.status == "redundant_constraints"
        assert res.has_valid_state is False

    # 3. Incompatible / infeasible constraints.
    for coords, cs in (
        (
            water,
            (
                DistanceConstraint(0, 1, target_bohr=1.8),
                DistanceConstraint(1, 0, target_bohr=2.2),
            ),
        ),
        (
            pyramidal_nh3,
            (
                DihedralConstraint(0, 1, 2, 3, target_deg=30.0),
                DihedralConstraint(3, 2, 1, 0, target_deg=-30.0),
            ),
        ),
        (
            water,
            (
                DistanceConstraint(0, 1, target_bohr=1.5),
                DistanceConstraint(0, 2, target_bohr=1.5),
                DistanceConstraint(1, 2, target_bohr=4.0),
            ),
        ),
    ):
        res = minimize_geometry(coords, zero_eval, constraints=cs)
        assert res.converged is False
        assert res.status == "infeasible_constraints"
        assert res.has_valid_state is False

    # Geometrically impossible 3-angle sum > 360 deg at a single vertex (390 deg).
    res_390 = minimize_geometry(
        pyramidal_nh3,
        zero_eval,
        constraints=(
            AngleConstraint(1, 0, 2, target_deg=130.0),
            AngleConstraint(2, 0, 3, target_deg=130.0),
            AngleConstraint(3, 0, 1, target_deg=130.0),
        ),
    )
    assert res_390.converged is False
    assert res_390.status in ("infeasible_constraints", "redundant_constraints")
    assert res_390.has_valid_state is False

    # None of these preflight/projection failures should invoke electronic evaluations.
    assert calls == 0


def test_nonconverged_and_failed_evaluations_never_report_converged() -> None:
    """Step exhaustion, line-search failure, and callback errors never report converged=True."""
    water = np.array([[0.0, 0.0, 0.0], [2.2, 0.0, 0.0], [-0.5, 2.0, 0.0]])

    def quadratic(coords: np.ndarray) -> tuple[float, np.ndarray]:
        diff = coords - 0.1
        return float(0.5 * np.sum(diff * diff)), -diff

    # 1. max_steps=1 with tiny step limit cannot converge.
    res_steps = minimize_geometry(
        water,
        quadratic,
        constraints=(DistanceConstraint(0, 1, target_bohr=2.0),),
        options=OptimizationOptions(
            max_steps=1, max_atom_step=1e-4, force_tolerance=1e-8
        ),
    )
    assert res_steps.converged is False
    assert res_steps.status == "max_steps_exceeded"
    assert res_steps.has_valid_state is True
    assert res_steps.steps == 1

    # 2. Constant energy with nonzero force fails Armijo line search.
    res_ls = minimize_geometry(
        water,
        lambda c: (0.0, np.ones_like(c)),
        constraints=(DistanceConstraint(0, 1, target_bohr=2.0),),
        options=OptimizationOptions(max_backtracks=5, force_tolerance=1e-6),
    )
    assert res_ls.converged is False
    assert res_ls.status == "line_search_failed"

    # 3. Electronic failure / NaN energy fails closed with evaluation_failed.
    res_nan = minimize_geometry(
        water,
        lambda c: (math.nan, np.zeros_like(c)),
        constraints=(DistanceConstraint(0, 1, target_bohr=2.0),),
    )
    assert res_nan.converged is False
    assert res_nan.status == "evaluation_failed"
    assert res_nan.has_valid_state is False

    def boom(_coords: np.ndarray) -> tuple[float, np.ndarray]:
        raise RuntimeError("SCF did not converge")

    res_err = minimize_geometry(
        water,
        boom,
        constraints=(DistanceConstraint(0, 1, target_bohr=2.0),),
    )
    assert res_err.converged is False
    assert res_err.status == "evaluation_failed"
    assert "SCF did not converge" in res_err.detail


def test_constraint_input_validation_errors() -> None:
    """Malformed constraint definitions raise ValueError / TypeError immediately."""
    with pytest.raises(ValueError, match="distinct"):
        DistanceConstraint(0, 0)
    with pytest.raises(ValueError, match="at most one"):
        DistanceConstraint(0, 1, target_bohr=1.8, target_angstrom=1.0)
    with pytest.raises(ValueError, match="target_bohr"):
        DistanceConstraint(0, 1, target_bohr=-1.0)
    with pytest.raises(ValueError, match="non-negative integer"):
        DistanceConstraint(True, 1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="strictly in"):
        AngleConstraint(0, 1, 2, target_deg=180.0)
    with pytest.raises(ValueError, match="strictly in"):
        AngleConstraint(0, 1, 2, target_deg=0.0)
    with pytest.raises(ValueError, match="at most one"):
        AngleConstraint(0, 1, 2, target_deg=100.0, target_rad=1.7)
    with pytest.raises(ValueError, match="distinct"):
        DihedralConstraint(0, 1, 2, 1)
    with pytest.raises(ValueError, match="at most one"):
        DihedralConstraint(0, 1, 2, 3, target_deg=90.0, target_rad=1.5)

    water = np.array([[0.0, 0.0, 0.0], [1.8, 0.0, 0.0], [-0.5, 1.7, 0.0]])
    with pytest.raises(ValueError, match="out of range"):
        minimize_geometry(
            water,
            lambda c: (0.0, np.zeros_like(c)),
            constraints=(DistanceConstraint(0, 5, target_bohr=1.8),),
        )

    # rank_tolerance validation in project_gradient_to_tangent_space.
    g_zero = np.zeros_like(water)
    j_empty = np.empty((0, 9), dtype=np.float64)
    for bad_tol in (0.0, -1e-5, 1.0, 1.5, math.nan, math.inf):
        with pytest.raises(ValueError, match="rank_tolerance"):
            project_gradient_to_tangent_space(g_zero, j_empty, rank_tolerance=bad_tol)
    with pytest.raises(TypeError, match="rank_tolerance"):
        project_gradient_to_tangent_space(
            g_zero,
            j_empty,
            rank_tolerance=True,  # type: ignore[arg-type]
        )
