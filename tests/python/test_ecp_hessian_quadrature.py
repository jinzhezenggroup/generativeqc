"""Bounded validation must preserve the native ECP Hessian discretization."""

import types

import numpy as np
import pytest
from generativeqc.ecp_hessian import (
    HESSIAN_VALIDATION_POLAR_POINTS,
    HESSIAN_VALIDATION_RADIAL_POINTS,
    ECPSecondOrder,
)
from generativeqc_compiler.integral.ecp_policy import (
    COARSE_POLAR_POINTS,
    COARSE_RADIAL_POINTS,
    DERIVATIVE_ABS_TOLERANCE,
    REFINED_POLAR_POINTS,
    REFINED_RADIAL_POINTS,
)

GRIDS = {
    "coarse": (COARSE_RADIAL_POINTS, COARSE_POLAR_POINTS),
    "fine": (REFINED_RADIAL_POINTS, REFINED_POLAR_POINTS),
    "validation": (HESSIAN_VALIDATION_RADIAL_POINTS, HESSIAN_VALIDATION_POLAR_POINTS),
}


def owner_with_integrals(values: dict) -> tuple:
    """Supply grid-dependent integrals without depending on invocation order."""
    owner = object.__new__(ECPSecondOrder)
    owner._analytic_source = None
    owner.statistics = {"hvp_validation_refinements": 0}
    integrals = {GRIDS[name]: value for name, value in values.items()}

    def integrate(
        self: object,
        operation: str,
        *,
        radial: int = REFINED_RADIAL_POINTS,
        polar: int = REFINED_POLAR_POINTS,
        **options: object,
    ) -> np.ndarray:
        value = integrals[radial, polar]
        if isinstance(value, Exception):
            raise value
        return np.array(value, dtype=float, copy=True)

    owner._integrate = types.MethodType(integrate, owner)
    return owner, integrals


def apply(owner: ECPSecondOrder) -> dict:
    return owner.hvp(np.ones((2, 3)), np.eye(2), np.zeros((2, 2)))


def assert_native_output(result: dict, fine: np.ndarray) -> None:
    assert set(result) == {"ecp_local", "ecp_nonlocal"}
    for component, name in enumerate(("ecp_local", "ecp_nonlocal")):
        np.testing.assert_array_equal(result[name], fine[component])
        assert not result[name].flags.writeable


@pytest.mark.parametrize("error", (0.0, DERIVATIVE_ABS_TOLERANCE))
def test_original_gate_returns_native_output_without_requiring_validation(
    error: float,
) -> None:
    coarse = np.zeros((2, 2, 3))
    fine = coarse + error
    owner, _ = owner_with_integrals(
        {
            "coarse": coarse,
            "fine": fine,
            "validation": MemoryError("denser grid exceeds the available budget"),
        }
    )
    assert_native_output(apply(owner), fine)
    assert owner.statistics["hvp_validation_refinements"] == 0
    assert owner.statistics["hvp_coarse_error"] == error
    assert owner.statistics["hvp_validation_error"] is None


def test_finite_coarse_failure_validates_but_never_replaces_native_hvp() -> None:
    fine = np.arange(12, dtype=float).reshape(2, 2, 3)
    owner, _ = owner_with_integrals(
        {"coarse": fine + 1e-6, "fine": fine, "validation": fine + 1e-9}
    )
    assert_native_output(apply(owner), fine)
    assert owner.statistics["hvp_validation_refinements"] > 0
    assert owner.statistics["hvp_coarse_error"] > DERIVATIVE_ABS_TOLERANCE
    assert owner.statistics["hvp_validation_error"] < DERIVATIVE_ABS_TOLERANCE


def test_validation_equality_at_tolerance_remains_accepted() -> None:
    fine = np.zeros((2, 2, 3))
    owner, _ = owner_with_integrals(
        {
            "coarse": fine + 1e-6,
            "fine": fine,
            "validation": fine + DERIVATIVE_ABS_TOLERANCE,
        }
    )
    assert_native_output(apply(owner), fine)
    assert owner.statistics["hvp_validation_error"] == DERIVATIVE_ABS_TOLERANCE


@pytest.mark.parametrize("channel", (0, 1))
def test_unresolved_local_or_nonlocal_refinement_rejects(channel: int) -> None:
    fine = np.zeros((2, 2, 3))
    validation = fine.copy()
    validation[channel, 0, 0] = 2 * DERIVATIVE_ABS_TOLERANCE
    owner, _ = owner_with_integrals(
        {"coarse": fine + 1e-6, "fine": fine, "validation": validation}
    )
    with pytest.raises(ArithmeticError, match="quadrature convergence gate failed"):
        apply(owner)


def test_opposing_channel_errors_cannot_cancel_in_either_admission_gate() -> None:
    fine = np.zeros((2, 2, 3))
    coarse, validation = fine.copy(), fine.copy()
    coarse[:, 0, 0] = (1e-6, -1e-6)
    validation[:, 0, 0] = (
        2 * DERIVATIVE_ABS_TOLERANCE,
        -2 * DERIVATIVE_ABS_TOLERANCE,
    )
    np.testing.assert_array_equal((coarse - fine).sum(axis=0), 0)
    np.testing.assert_array_equal((validation - fine).sum(axis=0), 0)
    owner, _ = owner_with_integrals(
        {"coarse": coarse, "fine": fine, "validation": validation}
    )
    with pytest.raises(ArithmeticError, match="quadrature convergence gate failed"):
        apply(owner)


@pytest.mark.parametrize("grid", ("coarse", "fine", "validation"))
@pytest.mark.parametrize("bad", (np.nan, np.inf, -np.inf))
def test_nonfinite_grids_never_admit_or_require_further_refinement(
    grid: str, bad: float
) -> None:
    fine = np.zeros((2, 2, 3))
    values = {"coarse": fine + 1e-6, "fine": fine.copy(), "validation": fine.copy()}
    values[grid][0, 0, 0] = bad
    if grid != "validation":
        values["validation"] = AssertionError("a nonfinite grid cannot be refined")
    owner, _ = owner_with_integrals(values)
    with pytest.raises(ArithmeticError, match="quadrature convergence gate failed"):
        apply(owner)


@pytest.mark.parametrize("stage", ("original", "validation"))
def test_finite_subtraction_overflow_rejects(stage: str) -> None:
    largest = np.full((2, 2, 3), np.finfo(float).max)
    if stage == "original":
        values = {
            "coarse": largest,
            "fine": -largest,
            "validation": AssertionError("an overflowed comparison cannot be refined"),
        }
    else:
        values = {
            "coarse": np.zeros_like(largest),
            "fine": largest,
            "validation": -largest,
        }
    owner, _ = owner_with_integrals(values)
    with (
        np.errstate(over="ignore"),
        pytest.raises(ArithmeticError, match="quadrature convergence gate failed"),
    ):
        apply(owner)


def test_validation_budget_failure_propagates_and_same_owner_recovers() -> None:
    fine = np.zeros((2, 2, 3))
    owner, integrals = owner_with_integrals(
        {"coarse": fine + 1e-6, "fine": fine, "validation": fine + 1e-9}
    )
    assert_native_output(apply(owner), fine)
    assert owner.statistics["hvp_validation_error"] is not None

    integrals[GRIDS["validation"]] = MemoryError(
        "ECP radial-layer jets exceed grid_budget_bytes"
    )
    with pytest.raises(MemoryError, match="grid_budget_bytes"):
        apply(owner)
    assert owner.statistics["hvp_coarse_error"] > DERIVATIVE_ABS_TOLERANCE
    assert owner.statistics["hvp_validation_error"] is None

    # A failed action must not poison the owner or require the unavailable dense
    # grid when a subsequent action satisfies the original acceptance policy.
    integrals[GRIDS["coarse"]] = fine
    assert_native_output(apply(owner), fine)
    assert owner.statistics["hvp_coarse_error"] == 0
    assert owner.statistics["hvp_validation_error"] is None


def test_grid_ecp_second_order_matches_independent_finite_differences() -> None:
    """Verify matrix, frozen_fock, and hvp on both local and nonlocal channels."""
    rng = np.random.default_rng(2026)
    natom, nao = 4, 10
    ao_atoms = np.array([0, 0, 0, 1, 1, 1, 2, 2, 3, 3], dtype=int)
    freqs = rng.normal(scale=0.35, size=(nao, 3))
    phases = rng.uniform(0.0, 2.0 * np.pi, size=(nao,))
    amps = rng.normal(scale=0.4, size=(nao,))

    class AnalyticBasis:
        def __init__(self, centers: np.ndarray) -> None:
            self.nao = nao
            self.centers = centers

        def evaluate(
            self, points: np.ndarray, order: int, *, budget_bytes: int
        ) -> np.ndarray:
            del budget_bytes
            rel = points[:, None, :] - self.centers[ao_atoms][None, :, :]
            arg = np.einsum("paj,aj->pa", rel, freqs) + phases[None, :]
            c = amps[None, :] * np.cos(arg)
            s = amps[None, :] * np.sin(arg)
            rows = [c]
            if order >= 1:
                for i in range(3):
                    rows.append(-s * freqs[None, :, i])
            if order >= 2:
                for i, j in ((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)):
                    rows.append(-c * freqs[None, :, i] * freqs[None, :, j])
            return np.stack(rows, axis=0)

    centers0 = rng.normal(size=(natom, 3))
    terms = np.array(
        [
            [0, -1, 2, 1.4, -0.35],
            [0, 0, 2, 1.1, 0.25],
            [0, 1, 2, 0.9, 0.18],
            [2, -1, 2, 1.2, -0.20],
            [2, 2, 2, 0.85, 0.12],
        ]
    )

    def make_owner(centers: np.ndarray, selected_terms: np.ndarray) -> ECPSecondOrder:
        owner = object.__new__(ECPSecondOrder)
        owner.basis = AnalyticBasis(centers)
        owner.budget_bytes = 64 << 20
        owner.centers = centers
        owner.ao_atoms = ao_atoms
        owner.ecp_centers = np.array([0, 2], dtype=int)
        owner.terms = selected_terms
        owner.statistics = {"radial_layers": 0, "ao_points": 0}
        owner._analytic_source = None
        return owner

    radial, polar = 8, 4
    vector = rng.normal(size=(natom, 3))
    # Intentionally non-symmetric densities verify full bilinear handling.
    density = rng.normal(size=(nao, nao))
    delta_density = rng.normal(size=(nao, nao))

    owner = make_owner(centers0, terms)
    frozen = owner._integrate("frozen", vector=vector, radial=radial, polar=polar)
    hvp = owner._integrate(
        "hvp",
        vector=vector,
        density=density,
        delta_density=delta_density,
        radial=radial,
        polar=polar,
    )

    step = 1.0e-4
    plus = make_owner(centers0 + step * vector, terms)._integrate(
        "matrix", radial=radial, polar=polar
    )
    minus = make_owner(centers0 - step * vector, terms)._integrate(
        "matrix", radial=radial, polar=polar
    )
    np.testing.assert_allclose(
        frozen, (plus - minus) / (2.0 * step), atol=1e-8, rtol=1e-8
    )

    # Check local and nonlocal HVP channels independently against 2D central FD.
    channel_masks = (terms[:, 1] == -1, terms[:, 1] >= 0)
    for component, mask in enumerate(channel_masks):
        sub_terms = terms[mask]
        fd_hvp = np.zeros((natom, 3))
        for coord in range(3 * natom):
            e_coord = np.zeros_like(centers0)
            e_coord.reshape(-1)[coord] = 1.0
            acc = 0.0
            for s_l in (-1.0, 1.0):
                for s_r in (-1.0, 1.0):
                    shifted = centers0 + s_l * step * e_coord + s_r * step * vector
                    mat = make_owner(shifted, sub_terms)._integrate(
                        "matrix", radial=radial, polar=polar
                    )
                    energy = float(np.sum((density + s_r * step * delta_density) * mat))
                    acc += s_l * s_r * energy
            fd_hvp.reshape(-1)[coord] = acc / (4.0 * step * step)
        np.testing.assert_allclose(hvp[component], fd_hvp, atol=2e-6, rtol=2e-6)

    with pytest.raises(ValueError, match="finite"):
        owner._integrate(
            "frozen", vector=np.full((natom, 3), np.nan), radial=radial, polar=polar
        )
